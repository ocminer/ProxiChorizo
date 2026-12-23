#!/usr/bin/env python3
"""sched2.py - re-schedule the arithmetic run of a kernel's hot loop inside a cubin with register renaming.
The instruction words are kept except for their register / carry-predicate fields and the issue fields (stall, yield).
Private development tool.   sched2.py <cubin> <symbol> <out> [--window N] [--latadd N] [--pipe-alt] [--yield auto0|auto1]
                                                          [--prio crit|orig] [--maxlive N] [--seed N] [--quiet]"""
import re, struct, sys, collections, random
exec(open(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'sched.py')).read().replace('\nmain()\n', '\n'))
RPOS = [16, 24, 32, 64]
def toks_of(args): return [t.strip().replace('.reuse', '') for t in args.split(',') if t.strip()]
def kind(t): return 'R' if re.fullmatch(r'R(\d+|Z)', t) else 'P' if re.fullmatch(r'!?P(\d+|T)', t) else 'UR' if re.fullmatch(r'UR\d+', t) else 'I'
def learn(ins, a, b):
    forms = collections.defaultdict(list)
    for k in range(a, b):
        ad, op, args, lo, hi = ins[k]; tk = toks_of(args); forms[(op, tuple(kind(t) for t in tk))].append((tk, (int(hi, 16) << 64) | int(lo, 16)))
    fmap = {}
    for (op, shape), L in forms.items():
        pos = []; rseen = 0; ok = True; pidx = [i for i, kd in enumerate(shape) if kd == 'P']
        for oi, kd in enumerate(shape):
            if kd == 'R':
                vals = [255 if t[oi] == 'RZ' else int(t[oi][1:]) for t, _ in L]
                cand = [bit for bit in (16, 24, 32, 64) if all(((w >> bit) & 0xff) == v for (t, w), v in zip(L, vals))]
                # operands are encoded in order dest, a, b, c; an immediate in between takes the b slot
                want = [c for c in cand if c not in [p for p in pos if isinstance(p, int)]]
                if not want: ok = False; pos.append(None)
                else: pos.append(want[0])
            elif kd == 'P':
                vals = [(7 if 'T' in t[oi] else int(t[oi].lstrip('!')[1:])) for t, _ in L]
                if all(v == 7 for v in vals): pos.append('PT'); continue
                isdef = oi < len(shape) and all(k2 in ('R', 'P') for k2 in shape[:oi + 1]) and shape[0] == 'R' and all(k2 == 'P' for k2 in shape[1:oi + 1])
                order = ([81, 84] if isdef else [87, 77])
                n_before = sum(1 for j in pidx if j < oi and ((all(k2 == 'P' for k2 in shape[1:j + 1])) == isdef) and pos[j] != 'PT')
                bit = order[n_before] if n_before < len(order) else None
                if bit is None or not all(((w >> bit) & 7) == v for (t, w), v in zip(L, vals)): ok = False
                pos.append(('Pd' if isdef else 'Pu', bit))
            else: pos.append(kd)
        fmap[(op, shape)] = (pos, ok)
    return fmap
def main2():
    path, sym, out = sys.argv[1:4]; av = sys.argv[4:]; o = dict(window=64, latadd=0, pipealt=False, yld='auto0', prio='crit', maxlive=0, seed=0, quiet=False, lat=0, extra=0, arch=86, nogap=False)
    while av:
        f = av.pop(0)
        if f == '--window': o['window'] = int(av.pop(0))
        elif f == '--latadd': o['latadd'] = int(av.pop(0))
        elif f == '--lat': o['lat'] = int(av.pop(0))
        elif f == '--pipe-alt': o['pipealt'] = True
        elif f == '--yield': o['yld'] = av.pop(0)
        elif f == '--prio': o['prio'] = av.pop(0)
        elif f == '--maxlive': o['maxlive'] = int(av.pop(0))
        elif f == '--seed': o['seed'] = int(av.pop(0))
        elif f == '--quiet': o['quiet'] = True
        elif f == '--debug': o['debug'] = True
        elif f == '--unfuse': o['unfuse'] = True
        elif f == '--chainwait': o['chainwait'] = int(av.pop(0))
        elif f == '--forced': o['forced'] = True
        elif f == '--wide': o['wide'] = int(av.pop(0))
        elif f == '--widephase': o['widephase'] = int(av.pop(0))
        elif f == '--template': o['template'] = av.pop(0)
        elif f == '--tsym': o['tsym'] = av.pop(0)
        elif f == '--widemax': o['widemax'] = int(av.pop(0))
        elif f == '--cls': o['cls'] = av.pop(0)
        elif f == '--wait': o['wait'] = int(av.pop(0))
        elif f == '--strict': o['strict'] = True
        elif f == '--noparity': o['noparity'] = True
        elif f == '--arch': o['arch'] = int(av.pop(0))
        elif f == '--nogap': o['nogap'] = True
        elif f == '--loopfree': o['loopfree'] = int(av.pop(0))
        elif f == '--limit': o['limit'] = int(av.pop(0))
        elif f == '--noown': o['noown'] = True
        elif f == '--regs': o['regs'] = [int(x) for x in av.pop(0).split(',')]
        elif f == '--nop': o['nop'] = True
        elif f == '--extra': o['extra'] = int(av.pop(0))
        elif f == '--minlat-r': o['minlatr'] = int(av.pop(0))
        elif f == '--minlat-p': o['minlatp'] = int(av.pop(0))
        elif f == '--cap-ready0': o['capready0'] = int(av.pop(0))
        else: raise SystemExit('bad option ' + f)
    rnd = random.Random(o['seed'])
    ins = disasm(path, sym); a, b = region(ins); fmap = learn(ins, a, b)
    if o.get('limit'): b = a + o['limit']
    bad = [k for k, (pos, ok) in fmap.items() if not ok]
    if bad: raise SystemExit('unknown operand layout: %s' % bad)
    I, deps, lat, total, _ = analyse(ins, a, b); n = len(I)
    def L(j, kd):
        if o['lat']: return o['lat'] + o['latadd']
        op = I[j]['op']; fp = op.startswith(('IMAD', 'IDP')) or op.endswith('.X')
        if o['arch'] == 120: base = 4 if op.startswith('LOP3') else 5
        else: base = 5 if (fp or kd == 'P') else 4
        return base + o['latadd']
    sh = lambda op: 'ADDX' if op in ('IADD3.X', 'IADD.X') else op.split('.')[0]
    pl = {}; tt = 0; tms = []
    for x in I: tms.append(tt); tt += x['stall']
    for i2 in range(n):
        for (j2, k2, r2) in deps[i2]:
            if k2 == 'd':
                key = (sh(I[j2]['op']), r2[0], sh(I[i2]['op'])); pl[key] = min(pl.get(key, 99), tms[i2] - tms[j2])
    o['pl'] = pl
    pairmin = {}
    for x, y in zip(I, I[1:]):
        k2 = (x['op'], y['op']); pairmin[k2] = min(pairmin.get(k2, 99), x['stall'])
    gap = lambda p, q: (pairmin.get((I[p]['op'], I[q]['op']), 2) if not o['nogap'] else 1)
    # ---- values: (register name, defining instruction) ; live-in values have def -1
    cur = {}; val_of_use = []; defs_of = []; values = {}   # value id -> dict(name, kind, d, uses[])
    def newval(name, d): vid = len(values); values[vid] = dict(name=name, kd=name[0] if not name.startswith('U') else 'U', d=d, uses=[]); return vid
    OPSL = []
    for i in range(n):
        ad, op, args, lo, hi = ins[a + i]; tk = toks_of(args); shape = tuple(kind(t) for t in tk); pos, _ = fmap[(op, shape)]
        ops = []
        for oi, t in enumerate(tk):
            if shape[oi] == 'R' and t != 'RZ': ops.append((t, 'def' if oi == 0 else 'use', pos[oi]))
            elif shape[oi] == 'P' and pos[oi] != 'PT' and t.lstrip('!') != 'PT': ops.append((t.lstrip('!'), 'def' if pos[oi][0] == 'Pd' else 'use', pos[oi][1]))
        OPSL.append(ops)
    # ---- optional: turn every K-th 64-bit add (IADD3 with carry + IMAD.X) into IMAD.WIDE with a 64-bit addend + IMAD:
    #      {u.hi:u.lo} = a.lo * 1 + {y.hi:b.lo};  hi = x.hi * 1 + u.hi.  Both run on the multiply pipe.
    pair_req = []   # (instr of lo def, lo name, instr of hi def, hi name)
    if o.get('wide'):
        tins = disasm(o['template'], o.get('tsym', sym)); tw = tm = None
        cc = collections.Counter(toks_of(args)[2] for ad, op, args, lo, hi in tins if op == 'IMAD.WIDE.U32' and len(toks_of(args)) == 4 and toks_of(args)[3] == 'RZ' and toks_of(args)[2].startswith('c['))
        one = cc.most_common(1)[0][0] if cc else None   # the constant-bank slot that holds the multiplier 1
        for ad, op, args, lo, hi in tins:
            tk = toks_of(args)
            if tw is None and op == 'IMAD.WIDE.U32' and len(tk) == 4 and tk[3] == 'RZ' and tk[2] == one: tw = (int(hi, 16) << 64) | int(lo, 16)
            if tm is None and op == 'IMAD' and len(tk) == 4 and tk[2] == one and re.fullmatch(r'R\d+', tk[3]) and re.fullmatch(r'R\d+', tk[1]): tm = (int(hi, 16) << 64) | int(lo, 16)
        if tw is None or tm is None: raise SystemExit('template instructions not found')
        finaldef = {}
        for i in range(n):
            for t, role, bit in OPSL[i]:
                if role == 'def': finaldef[t] = i
        lastdef = {}; paired = set(); cnt = 0; conv = 0; skipj = set()
        for i in range(n):
            ops = OPSL[i]
            if I[i]['op'] == 'IADD3' and i not in skipj:
                dR = [t for t, r, b2 in ops if r == 'def' and t[0] == 'R']; dP = [t for t, r, b2 in ops if r == 'def' and t[0] == 'P']
                uA = [t for t, r, b2 in ops if r == 'use' and b2 == 24]; uB = [t for t, r, b2 in ops if r == 'use' and b2 == 32]
                if len(dR) == 1 and len(dP) == 1 and uA and uB and len(ops) == 4:
                    P = dP[0]; j = None
                    for q in range(i + 1, min(n, i + 400)):
                        us = [t for t, r, b2 in OPSL[q] if r == 'use']
                        if P in us:
                            if j is None and I[q]['op'] == 'IMAD.X': j = q
                            else: j = -1; break
                        if any(t == P and r == 'def' for t, r, b2 in OPSL[q]): break
                    if j is not None and j > 0 and finaldef.get(P) != i:
                        oj = OPSL[j]; X = [t for t, r, b2 in oj if r == 'use' and b2 == 24]; Y = [t for t, r, b2 in oj if r == 'use' and b2 == 64]; dH = [t for t, r, b2 in oj if r == 'def']
                        B = uB[0]
                        if X and Y and len(dH) == 1 and B in lastdef and Y[0] in lastdef and B != Y[0]:
                            kb, ky = (lastdef[B], B), (lastdef[Y[0]], Y[0])
                            ok = kb not in paired and ky not in paired and finaldef.get(B) != kb[0] and finaldef.get(Y[0]) != ky[0] and kb[0] != ky[0] and finaldef.get(dR[0]) != i
                            cnt += ok
                            if ok and (cnt % o['wide']) == o.get('widephase', 0) % o['wide'] and conv < o.get('widemax', 10 ** 9):
                                if o.get('debug'): print('CONVERT', i, j, [ins[a+i][1], ins[a+i][2].strip(), ins[a+j][1], ins[a+j][2].strip()], 'B', B, 'def@', kb[0], ins[a+kb[0]][1], ins[a+kb[0]][2].strip(), 'Y', Y[0], 'def@', ky[0], ins[a+ky[0]][2].strip())
                                syn = 'R%d' % (1000 + i)
                                OPSL[i] = [(dR[0], 'def', 16), (syn, 'def', None), (uA[0], 'use', 24), (B, 'use', 64), (Y[0], 'use', None)]
                                OPSL[j] = [(dH[0], 'def', 16), (X[0], 'use', 24), (syn, 'use', 64)]
                                I[i]['op'] = 'IMAD.WIDE.U32'; I[i]['base'] = 'IMAD'; I[i]['lo'] = tw & (2 ** 64 - 1); I[i]['hi'] = tw >> 64
                                I[j]['op'] = 'IMAD'; I[j]['base'] = 'IMAD'; I[j]['lo'] = tm & (2 ** 64 - 1); I[j]['hi'] = tm >> 64
                                paired.add(kb); paired.add(ky); paired.add((i, dR[0])); pair_req.append((kb[0], B, ky[0], Y[0])); pair_req.append((i, dR[0], i, syn)); skipj.add(j); conv += 1
            for t, role, bit in OPSL[i]:
                if role == 'def': lastdef[t] = i
        o['conv'] = conv
    PATCH = [[] for _ in range(n)]   # extra field writes per instruction: (bit, width, value)
    if o.get('unfuse'):
        lutbit = None; samples = []
        for i in range(n):
            if I[i]['op'] == 'LOP3.LUT':
                tk = toks_of(ins[a + i][2]); lut = [t for t in tk if t.startswith('0x')]
                if lut: samples.append((int(lut[0], 16), (I[i]['hi'] << 64) | I[i]['lo']))
        for bbit in range(0, 121):
            if samples and all(((w >> bbit) & 0xff) == l for l, w in samples) and len({l for l, w in samples}) > 1: lutbit = bbit; break
        if lutbit is None: raise SystemExit('LUT field not found')
        # pass A: who defines each source of every XOR
        lastd = {}; srcs = {}; xdef = {}; fused = []
        fin = {}
        for i in range(n):
            for t, role, bit in OPSL[i]:
                if role == 'def': fin[t] = i
        for i in range(n):
            ops = OPSL[i]
            if I[i]['op'] == 'LOP3.LUT':
                tk = toks_of(ins[a + i][2]); lut = [t for t in tk if t.startswith('0x')]; us = [(t, b2) for t, r, b2 in ops if r == 'use' and t[0] == 'R']; ds = [t for t, r, b2 in ops if r == 'def']
                if lut and len(ds) == 1 and all(t in lastd for t, b2 in us):
                    sd = [lastd[t] for t, b2 in us]
                    if int(lut[0], 16) == 0x3c and len(us) == 2 and sd[0] != sd[1]: xdef.setdefault(frozenset(sd), (i, ds[0]))
                    elif int(lut[0], 16) == 0x96 and len(us) == 3: fused.append((i, ds[0], us, sd))
            for t, role, bit in OPSL[i]:
                if role == 'def': lastd[t] = i
        nun = 0; move = {}   # instr j must be processed before instr i
        for i, dname, us, sd in fused:
            hit = None
            for x1 in range(3):
                for x2 in range(x1 + 1, 3):
                    key = frozenset([sd[x1], sd[x2]])
                    if len(key) == 2 and key in xdef and xdef[key][0] != i: hit = (xdef[key], us[3 - x1 - x2][0]); break
                if hit: break
            if not hit: continue
            (j, tname), third = hit
            if fin.get(tname) == j: continue        # the XOR result is a final value: leave it
            syn = 'R%d' % (2000 + j)
            if not any(t == syn for t, r, b2 in OPSL[j]):    # give the XOR result a private name for all its readers
                OPSL[j] = [((syn if (r == 'def' and t == tname) else t), r, b2) for t, r, b2 in OPSL[j]]
                for q in range(j + 1, n):
                    OPSL[q] = [((syn if (r == 'use' and t == tname) else t), r, b2) for t, r, b2 in OPSL[q]]
                    if any(t == tname and r == 'def' for t, r, b2 in OPSL[q]): break
            OPSL[i] = [(dname, 'def', 16), (syn, 'use', 24), (third, 'use', 32)]
            PATCH[i] = [(64, 8, 0xff), (lutbit, 8, 0x3c)]; nun += 1
            if j > i: move[j] = min(move.get(j, n), i)
        seq = [q for q in range(n) if q not in move]
        for j in sorted(move, reverse=True): seq.insert(seq.index(move[j]), j)
        o['seq'] = seq
        o['unfused'] = nun
    defvid = {}
    for i in (o.get('seq') or range(n)):
        ops = OPSL[i]
        uses = []
        for t, role, bit in ops:
            if role == 'use':
                if t not in cur: cur[t] = newval(t, -1)
                values[cur[t]]['uses'].append(i); uses.append((cur[t], bit))
        dl = []
        for t, role, bit in ops:
            if role == 'def': cur[t] = newval(t, i); dl.append((cur[t], bit)); defvid[(i, t)] = cur[t]
        val_of_use.append(uses); defs_of.append(dl)
    pair_hi = {}; pair_lo = {}
    for il, nl, ih, nh in pair_req: pair_hi[defvid[(il, nl)]] = defvid[(ih, nh)]; pair_lo[defvid[(ih, nh)]] = defvid[(il, nl)]
    for nm_ in [k_ for k_ in cur if int(k_[1:]) >= 1000 and k_[0] == 'R']: del cur[nm_]
    liveout = {vid: values[vid]['name'] for name, vid in cur.items() if values[vid]['d'] >= 0}
    livein = [vid for vid, v in values.items() if v['d'] < 0]
    poolR = sorted({v['name'] for v in values.values() if v['kd'] == 'R' and v['d'] >= 0 and int(v['name'][1:]) < 1000}, key=lambda s: int(s[1:])); poolP = sorted({v['name'] for v in values.values() if v['kd'] == 'P' and v['d'] >= 0})
    # registers / predicates never named anywhere in the function are free as well (below the function's own maximum)
    outside = set(); allr = set()
    for k, (ad, op, args, lo, hi) in enumerate(ins):
        for t in toks_of(args):
            m = re.fullmatch(r'!?(R|P)(\d+)', t)
            if m:
                allr.add(m.group(1) + m.group(2))
                if not (a <= k < b): outside.add(m.group(1) + m.group(2))
    maxr = max(int(x[1:]) for x in allr if x[0] == 'R') + o.get('extra', 0)
    extraR = ['R%d' % q for q in (o['regs'] if o.get('regs') else range(maxr + 1)) if 'R%d' % q not in allr]; extraP = ['P%d' % q for q in range(7) if 'P%d' % q not in allr]
    if o.get('loopfree'):   # registers the loop never names (reserved through the kernel source) may be used inside it
        back = [(int(re.search(r'0x([0-9a-f]+)', a2).group(1), 16), int(ad, 16)) for ad, op, a2, lo, hi in ins if op.endswith('BRA') and re.search(r'0x([0-9a-f]+)', a2) and int(re.search(r'0x([0-9a-f]+)', a2).group(1), 16) < int(ad, 16)]
        ls, le = max(back, key=lambda l: l[1] - l[0]); inloop = set()
        for ad, op, args, lo, hi in ins:
            if ls <= int(ad, 16) <= le:
                for t in toks_of(args):
                    m = re.fullmatch(r'!?(R)(\d+)', t)
                    if m: inloop.add('R' + m.group(2))
        extraR = ['R%d' % q for q in range(2, max(int(x[1:]) for x in allr if x[0] == 'R') + 1) if 'R%d' % q not in inloop][:o['loopfree']]
    poolR += extraR
    if not o.get('nop'): poolP += extraP
    else: extraP = []
    # ---- dependencies: data only (+ a live-out definition waits for the readers of the live-in value in its register)
    pred = [set() for _ in range(n)]
    for i in range(n):
        for vid, bit in val_of_use[i]:
            if values[vid]['d'] >= 0: pred[i].add(values[vid]['d'])
    lin_by_name = {values[v]['name']: v for v in livein}; lodef = {name: values[vid]['d'] for vid, name in liveout.items()}
    for vid, name in liveout.items():
        if name in lin_by_name:
            for rdr in values[lin_by_name[name]]['uses']:
                if rdr != values[vid]['d']: pred[values[vid]['d']].add(rdr)
    succ = [[] for _ in range(n)]
    for i in range(n):
        for j in pred[i]: succ[j].append(i)
    def edge_lat(j, i):
        r = 1
        for vid, bit in val_of_use[i]:
            if values[vid]['d'] == j:
                if o['lat']: r = max(r, o['lat'])
                elif I[j]['op'].startswith('IMAD.WIDE'): r = max(r, 8 + o['latadd'])
                else:
                    obs = min(o['pl'].get((sh(I[j]['op']), values[vid]['kd'], sh(I[i]['op'])), 6), 7)
                    if o.get('minlatr'):
                        fl = o['minlatp'] if values[vid]['kd'] == 'P' else o['minlatr']
                        r = max(r, max(obs, fl) + o['latadd'])
                    else:
                        r = max(r, obs + o['latadd'])
        return r
    crit = [0] * n
    for i in range(n - 1, -1, -1):
        for s in succ[i]: crit[i] = max(crit[i], crit[s] + edge_lat(i, s))
    logic = (lambda i: I[i]['base'] in ('LOP3', 'PRMT', 'SHF')) if o['arch'] == 120 or o.get('cls') == 'logic' else (lambda i: I[i]['base'] in ('LOP3', 'PRMT', 'SHF') or I[i]['op'] in ('IADD3', 'IADD'))
    # ---- bank (register parity) per value: sources of one instruction should sit in different banks
    nb = collections.defaultdict(lambda: collections.Counter())
    for i2 in range(n):
        slot = {b2: v2 for v2, b2 in val_of_use[i2] if values[v2]['kd'] == 'R'}   # operand slot (bit 24 = a, 32 = b, 64 = c) -> value
        prs = [(24, 32), (32, 64)] if 32 in slot else [(24, 64)]
        for q1, q2 in prs:
            if q1 in slot and q2 in slot and slot[q1] != slot[q2]: nb[slot[q1]][slot[q2]] += 1; nb[slot[q2]][slot[q1]] += 1
    fixedpar = {v2: int(values[v2]['name'][1:]) & 1 for v2 in livein if values[v2]['kd'] == 'R'}
    fixedpar.update({v2: int(nm2[1:]) & 1 for v2, nm2 in liveout.items() if nm2[0] == 'R'})
    fixedpar.update({v2: 0 for v2 in pair_hi}); fixedpar.update({v2: 1 for v2 in pair_lo})
    bank = {v2: fixedpar.get(v2, int(values[v2]['name'][1:]) & 1) for v2 in values if values[v2]['kd'] == 'R'}; reserved = {}
    seen2 = set(fixedpar); queue = list(fixedpar)
    for v0 in list(bank):
        if v0 not in seen2: queue.append(v0); seen2.add(v0)
        while queue:
            v2 = queue.pop()
            for u in nb[v2]:
                if u not in seen2 and u not in fixedpar: bank[u] = 1 - bank[v2]; seen2.add(u); queue.append(u)
    for _it in range(60):
        ch = 0
        for v2 in bank:
            if v2 in fixedpar or not nb[v2]: continue
            c0 = sum(w for u, w in nb[v2].items() if bank[u] == 0); c1 = sum(w for u, w in nb[v2].items() if bank[u] == 1)
            np_ = 1 if c0 > c1 else 0 if c1 > c0 else bank[v2]
            if np_ != bank[v2]: bank[v2] = np_; ch += 1
        if not ch: break
    viol = sum(w for v2 in bank for u, w in nb[v2].items() if u > v2 and bank[u] == bank[v2]); totp = sum(w for v2 in bank for u, w in nb[v2].items() if u > v2)
    o['bankinfo'] = 'planned same-bank pairs %d of %d' % (viol, totp)
    succ0 = [list(x) for x in succ]
    while True:
      try:
        # ---- list scheduling with allocation
        succ = [list(x) for x in succ0]; reserved.clear()
        freeR = [r for r in poolR if r not in lin_by_name]; freeP = [p for p in poolP if p not in lin_by_name]
        if o['maxlive']: freeR = freeR[:max(0, o['maxlive'] - sum(1 for v in livein if values[v]['kd'] == 'R' and values[v]['name'] in poolR))]
        loc = {v: values[v]['name'] for v in livein}; remaining = {v: len(values[v]['uses']) for v in values}
        earliest = [min(I[i]['ready0'], o['capready0']) if o.get('capready0') else I[i]['ready0'] for i in range(n)]; left = [len(pred[i]) for i in range(n)]; done = [None] * n
        ready = [i for i in range(n) if left[i] == 0]; order = []; t = 0; lastlogic = None; assign = [None] * n; nextun = 0; idle = 0
        while len(order) < n:
            while nextun < n and done[nextun] is not None: nextun += 1
            cand = [i for i in ready if earliest[i] <= t and i <= nextun + o['window'] and (not order or t >= done[order[-1]] + gap(order[-1], i))]
            if o['prio'].startswith('chain') and order:
                dep = [i for i in ready if i in succ[order[-1]] and i <= nextun + o['window'] and earliest[i] <= t + o.get('chainwait', 6)]
                if dep and not any(i in cand for i in dep): t += 1; continue
            pick = None
            if o.get('wait') and order and cand and all(logic(i) == lastlogic for i in cand):
                # only same-class instructions are ready: wait if one of the other class becomes ready soon
                if any(logic(i) != lastlogic and earliest[i] <= t + o['wait'] and i <= nextun + o['window'] for i in ready) and t - done[order[-1]] <= o['wait']:
                    t += 1; continue
            for i in sorted(cand, key=(lambda i: (i,)) if o['prio'] == 'orig' else (lambda i: (0 if (order and i in succ[order[-1]]) else 1, -crit[i], i)) if o['prio'] == 'chain' else (lambda i: (0 if (order and i in succ[order[-1]]) else 1, i)) if o['prio'] == 'chainorig' else (lambda i: (not logic(i), -crit[i], i)) if o['prio'] == 'alu' else (lambda i: (logic(i), -crit[i], i)) if o['prio'] == 'fma' else (lambda i: ((logic(i) == lastlogic) if o['pipealt'] else 0, (0 if (not o.get('forced')) else (I[i]['base'] != 'IMAD') if (lastlogic is False and not logic(i)) else (I[i]['base'] == 'IMAD') if not logic(i) else 0), -crit[i], rnd.random() if o['seed'] else 0, i))):
                def reach(src, dst):
                    st = [src]; seen = {src}
                    while st:
                        x = st.pop()
                        if x == dst: return True
                        for y in succ[x]:
                            if y not in seen and done[y] is None: seen.add(y); st.append(y)
                    return False
                def safe(x, vid):   # may value vid sit in register x until its last reader?
                    if x not in lodef or done[lodef[x]] is not None or lodef[x] == i or liveout.get(vid) == x: return True
                    ld = lodef[x]
                    return not any(done[r] is None and r != ld and reach(ld, r) for r in values[vid]['uses'])
                dying = [loc[vid] for vid, bit in val_of_use[i] if remaining[vid] == sum(1 for v2, _ in val_of_use[i] if v2 == vid) and vid not in liveout and (loc[vid] in poolR or loc[vid] in poolP)]
                plan = {}; okk = True; fr, fp = list(freeR), list(freeP); dy = list(dict.fromkeys(dying))
                for vid, bit in defs_of[i]:
                    kd = values[vid]['kd']; pool = fr if kd == 'R' else fp
                    if vid in liveout:
                        want = liveout[vid]
                        if want in pool: pool.remove(want); plan[vid] = want
                        elif want in dy: dy.remove(want); plan[vid] = want
                        else: okk = False; break
                    elif vid in reserved or ('reserve', vid) in plan:
                        plan[vid] = reserved[vid] if vid in reserved else plan.pop(('reserve', vid))
                    elif vid in pair_hi or vid in pair_lo:
                        islo = vid in pair_hi; partner = pair_hi[vid] if islo else pair_lo[vid]; got = None
                        for x in sorted(pool, key=lambda x: int(x[1:])):
                            rn = int(x[1:])
                            if (rn & 1) != (0 if islo else 1): continue
                            pr = 'R%d' % (rn + 1 if islo else rn - 1)
                            if pr in pool and pr not in plan.values() and safe(x, vid) and safe(pr, partner): got = (x, pr); break
                        if got is None: okk = False; break
                        pool.remove(got[0]); pool.remove(got[1]); plan[vid] = got[0]; plan[('reserve', partner)] = got[1]
                    else:
                        own = values[vid]['name']
                        nolo = lambda x: x not in lodef or done[lodef[x]] is not None
                        c = [x for x in dy if x[0] == kd and nolo(x)] + [x for x in pool if nolo(x)]
                        if own in pool or own in dy: c.append(own)
                        c += [x for x in dy if x[0] == kd] + list(pool)
                        got = None
                        if kd == 'R' and not o.get('noparity'):
                            # two register banks (even / odd): the sources of one instruction should come from different banks
                            c = list(dict.fromkeys(c)); c.sort(key=lambda x: (int(x[1:]) & 1) != bank[vid])   # stable: planned bank first
                            if o.get('strict') and vid not in liveout: c = [x for x in c if (int(x[1:]) & 1) == bank[vid]]
                        for x in c:
                            if (x in pool or x in dy) and safe(x, vid): got = x; break
                        if got is None: okk = False; break
                        (pool if got in pool else dy).remove(got); plan[vid] = got
                if okk: pick = (i, plan, dying); break
            if pick is None:
                t += 1; idle += 1
                if idle > 400:
                    if o.get('debug'):
                        print('STUCK t',t,'scheduled',len(order),'nextun',nextun,'ready',len(ready),'cand',cand[:8],'freeR',freeR,'freeP',freeP)
                        for i in cand[:4]: print('  cand',i,I[i]['op'],OPSL[i],'paired',[(v in pair_hi, v in pair_lo, v in reserved) for v,_ in defs_of[i]],'defs',[(values[v]['name'],v in liveout,liveout.get(v)) for v,_ in defs_of[i]],'uses',[(loc[v],remaining[v]) for v,_ in val_of_use[i]])
                        print('  ready not cand',[(i,earliest[i]) for i in ready if i not in cand][:6])
                        o['debug']=False
                    raise RuntimeError('pressure')
                continue
            idle = 0; i, plan, dying = pick; ready.remove(i); done[i] = t; order.append(i); lastlogic = logic(i)
            use_regs = [(loc[vid], bit) for vid, bit in val_of_use[i]]
            for vid, bit in val_of_use[i]:
                remaining[vid] -= 1
            for vid in {v for v, _ in val_of_use[i]}:
                if remaining[vid] == 0 and vid not in liveout:
                    r = loc[vid]
                    if r not in plan.values() and (r in poolR or r in poolP): (freeR if r[0] == 'R' else freeP).append(r)
            for key_, r in list(plan.items()):
                if isinstance(key_, tuple):
                    reserved[key_[1]] = r
                    if r in freeR: freeR.remove(r)
                    del plan[key_]
                    if r in lodef and done[lodef[r]] is None:   # the register's final value must wait for this reserved value's readers
                        ld = lodef[r]
                        for rd in values[key_[1]]['uses']:
                            if done[rd] is None and rd != ld and ld not in succ[rd]:
                                succ[rd].append(ld); left[ld] += 1
                                if ld in ready: ready.remove(ld)
            for vid in plan:
                if vid in reserved: del reserved[vid]
            for vid, r in plan.items():
                if r in lodef and done[lodef[r]] is None and lodef[r] != i and liveout.get(vid) != r:
                    ld = lodef[r]
                    for rd in values[vid]['uses']:
                        if done[rd] is None and rd != ld and ld not in succ[rd]:
                            succ[rd].append(ld); left[ld] += 1
                            if ld in ready: ready.remove(ld)
                if r in freeR: freeR.remove(r)
                if r in freeP: freeP.remove(r)
                loc[vid] = r
            for vid, r in plan.items():   # a result nobody reads (an unused carry) gives its register back at once
                if not values[vid]['uses'] and vid not in liveout and (r in poolR or r in poolP) and r not in (freeR if r[0] == 'R' else freeP): (freeR if r[0] == 'R' else freeP).append(r)
            assign[i] = (use_regs, [(plan[vid], bit) for vid, bit in defs_of[i]])
            for s in succ[i]:
                earliest[s] = max(earliest[s], t + edge_lat(i, s)); left[s] -= 1
                if left[s] == 0: ready.append(s)
            t += 1
        break
      except RuntimeError:
        if o['window'] == 0: raise SystemExit('no schedule even in the original order')
        o['window'] //= 2
    end = max([done[order[-1]] + 1] + [done[values[v]['d']] + L(values[v]['d'], values[v]['kd']) for v in liveout])
    stalls = [min(15, (done[order[p + 1]] if p + 1 < n else end) - done[order[p]]) for p in range(n)]
    d, off, size = elf_text(path, sym); assert size == 16 * len(ins)
    for p, i in enumerate(order):
        x = I[i]; w = (x['hi'] << 64) | x['lo']; uses, dfs = assign[i]
        for r, bit in uses + dfs:
            if bit is None: continue
            if r[0] == 'R': w = (w & ~(0xff << bit)) | (int(r[1:]) << bit)
            else: w = (w & ~(0x7 << bit)) | (int(r[1:]) << bit)
        for pb, pw, pv in PATCH[i]: w = (w & ~(((1 << pw) - 1) << pb)) | (pv << pb)
        st = stalls[p]; y = (1 if st == 1 else 0) if o['yld'] == 'auto0' else (1 if 1 <= st <= 6 else 0)
        if st >= 12 or st == 0: y = 0
        hi = setctl(w >> 64, st, y); struct.pack_into('<QQ', d, off + 16 * (a + p), w & (2**64 - 1), hi)
    if o.get('extra'):   # the function now uses more registers: raise its register count (attribute 0x2f in .nv.info)
        shoff, = struct.unpack_from('<Q', d, 40); es, ns, si = struct.unpack_from('<HHH', d, 58)
        secs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + q * es) for q in range(ns)]; so = secs[si][4]
        nm = lambda x: d[so + x:d.index(b'\0', so + x)].decode()
        symtab = [q for q in secs if q[1] == 2][0]; strtab = secs[symtab[6]]
        symidx = None
        for q in range(symtab[5] // 24):
            st_name, = struct.unpack_from('<I', d, symtab[4] + 24 * q)
            if d[strtab[4] + st_name:d.index(b'\0', strtab[4] + st_name)].decode() == sym: symidx = q
        info = [q for q in secs if nm(q[0]) == '.nv.info'][0]; p = info[4]; patched = 0
        while p < info[4] + info[5]:
            fmt, attr, val = struct.unpack_from('<BBH', d, p)
            if fmt == 4:
                if attr == 0x2f and struct.unpack_from('<I', d, p + 4)[0] == symidx:
                    oldc, = struct.unpack_from('<I', d, p + 8); newc = max(oldc, (max(int(x[1:]) for x in poolR) + 1 + 7) // 8 * 8); struct.pack_into('<I', d, p + 8, newc); patched = (oldc, newc)
                p += 4 + val
            else: p += 4
        if not patched: raise SystemExit('register count attribute not found')
        finfo = [q for q in secs if nm(q[0]) == '.nv.info.' + sym][0]; p = finfo[4]; got = False
        while p < finfo[4] + finfo[5]:
            fmt, attr, val = struct.unpack_from('<BBH', d, p)
            if fmt == 4: p += 4 + val
            else:
                if attr == 0x1b: struct.pack_into('<H', d, p + 2, max(val, patched[1])); got = True
                p += 4
        if not got: raise SystemExit('per-function register limit not found')
        if not o['quiet']: print('register count %d -> %d' % patched)
    open(out, 'wb').write(d)
    if not o['quiet']: print('window %d: region %d, regs %d (%s) preds %d (%s), stall sum %d -> %d, critical path %d; ' % (o['window'], n, len(poolR), ' '.join(extraR), len(poolP), ' '.join(extraP), total, sum(stalls), max(crit)) + o['bankinfo'] + ('; wide adds %d' % o['conv'] if o.get('wide') else '') + ('; unfused %d' % o['unfused'] if o.get('unfuse') else ''))
main2()
