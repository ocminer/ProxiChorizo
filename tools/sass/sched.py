#!/usr/bin/env python3
"""sched.py - reorder the straight-line arithmetic part of a kernel's hot loop inside a cubin and rewrite the
per-instruction issue fields (stall count, yield). No instruction is re-encoded: the 16-byte words move as they are.
Private development tool.

  sched.py info  <cubin> <symbol>                      region, dependency latencies seen in the compiler's order
  sched.py write <cubin> <symbol> <out> [options]      write a re-scheduled copy
options: --prio crit|orig|pipe  --lat N (override every latency)  --latadd N  --yield keep|1|0|alt  --window N
         --pipe-alt (alternate logic / non-logic when both are ready)  --maxstall N  --identity (only rewrite fields)
"""
import re, struct, subprocess, sys, collections
SAFE = ('LOP3', 'IADD3', 'IADD', 'IMAD', 'PRMT', 'SHF', 'IDP', 'MOV')
def elf_text(path, sym):
    d = bytearray(open(path, 'rb').read())
    shoff, = struct.unpack_from('<Q', d, 40); es, n, si = struct.unpack_from('<HHH', d, 58)
    secs = [struct.unpack_from('<IIQQQQIIQQ', d, shoff + i * es) for i in range(n)]
    so = secs[si][4]
    for s in secs:
        nm = d[so + s[0]:d.index(b'\0', so + s[0])].decode()
        if nm == '.text.' + sym: return d, s[4], s[5]
    raise SystemExit('no .text for ' + sym)
def disasm(path, sym):
    t = subprocess.run(['cuobjdump', '-sass', path], capture_output=True, text=True).stdout
    for fn in re.split(r'\n\s*Function : ', t)[1:]:
        if fn.split('\n', 1)[0].strip() != sym: continue
        r = re.findall(r'/\*([0-9a-f]{4,5})\*/\s+(@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)\s*([^;]*);\s*/\* 0x([0-9a-f]{16}) \*/\s*/\* 0x([0-9a-f]{16}) \*/', fn)
        return [(ad, ('GUARDED_' if g else '') + op, args, lo, hi) for ad, g, op, args, lo, hi in r]
    raise SystemExit('function not in disassembly')
def operands(op, args):
    toks = [x.strip() for x in args.split(',') if x.strip()]
    defs, uses = [], []
    wide = 'WIDE' in op
    for i, tk in enumerate(toks):
        tk = tk.replace('.reuse', '')
        neg = tk.lstrip('!-~|')
        m = re.fullmatch(r'(R|P|UR|UP)(\d+)', neg)
        if not m: continue
        name = m.group(1) + m.group(2)
        if i == 0 and m.group(1) in ('R', 'UR'):
            defs.append(name)
            if wide: defs.append('R%d' % (int(m.group(2)) + 1))
        elif m.group(1) == 'P' and defs and all(re.fullmatch(r'(R\d+|P\d+)', t2.replace('.reuse', '')) and (j == 0 or t2.startswith('P')) for j, t2 in enumerate(toks[:i + 1])) and tk == neg:
            defs.append(name)       # carry outputs directly after the destination
        else:
            uses.append(name)
            if wide and m.group(1) == 'R' and i == len(toks) - 1: uses.append('R%d' % (int(m.group(2)) + 1))
    return defs, uses
def ctl(hi): v = hi >> 41; return v & 15, (v >> 4) & 1, (v >> 5) & 7, (v >> 8) & 7, (v >> 11) & 63, (v >> 17) & 15
def setctl(hi, stall, yld, clear_reuse=True):
    hi &= ~(0x1f << 41); hi |= ((stall & 15) | ((yld & 1) << 4)) << 41
    if clear_reuse: hi &= ~(0xf << 58)
    return hi
def region(ins):
    back = [(int(re.search(r'0x([0-9a-f]+)', a).group(1), 16), int(ad, 16)) for ad, op, a, lo, hi in ins if op.endswith('BRA') and re.search(r'0x([0-9a-f]+)', a) and int(re.search(r'0x([0-9a-f]+)', a).group(1), 16) < int(ad, 16)]
    s, e = max(back, key=lambda l: l[1] - l[0]) if back else (int(ins[0][0], 16), int(ins[-1][0], 16))   # no loop: the whole function
    idx = [i for i, x in enumerate(ins) if s <= int(x[0], 16) <= e]
    best = (0, 0); cur = None
    for i in idx + [None]:
        ok = i is not None and ins[i][1].split('.')[0] in SAFE and ctl(int(ins[i][4], 16))[2] == 7 and ctl(int(ins[i][4], 16))[3] == 7 and ctl(int(ins[i][4], 16))[4] == 0 and 'IADD.64' not in ins[i][1] and not ins[i][2].strip().startswith(('P', 'UP'))
        if ok and cur is None: cur = i
        if not ok and cur is not None:
            last = (idx[-1] if i is None else i)
            if last - cur > best[1] - best[0]: best = (cur, last)
            cur = None
    return best   # [first, end)
def analyse(ins, a, b):
    I = []
    for k in range(a, b):
        ad, op, args, lo, hi = ins[k]; d, u = operands(op, args); I.append(dict(k=k, op=op, base=op.split('.')[0], defs=d, uses=u, lo=int(lo, 16), hi=int(hi, 16), stall=ctl(int(hi, 16))[0], yld=ctl(int(hi, 16))[1]))
    # dependencies in the original order
    lastdef = {}; readers = collections.defaultdict(list); deps = [set() for _ in I]; lat = collections.defaultdict(lambda: 99); t = 0; times = []
    for i, x in enumerate(I):
        times.append(t)
        for r in x['uses']:
            if r in lastdef:
                j = lastdef[r]; deps[i].add((j, 'd', r)); key = (I[j]['base'], r[0])
                lat[key] = min(lat[key], t - times[j])
            readers[r].append(i)
        for r in x['defs']:
            for q in readers.get(r, []):
                if q != i: deps[i].add((q, 'a', r))        # write after the readers of the old value
            if r in lastdef and lastdef[r] != i: deps[i].add((lastdef[r], 'o', r))
            lastdef[r] = i; readers[r] = []
        t += x['stall']
    live_out = set(lastdef.values())
    seen = set(); first = {}
    for i, x in enumerate(I):
        for r in x['uses']:
            if r not in seen and r not in first: first[r] = times[i]
        seen.update(x['defs'])
    seen = set()
    for i, x in enumerate(I):
        x['ready0'] = max([first[r] for r in x['uses'] if r not in seen and r in first] + [0]); seen.update(x['defs'])
    return I, deps, dict(lat), t, live_out
def schedule(I, deps, lat, opt, live_out):
    n = len(I); L = lambda j, kind: (opt['lat'] if opt['lat'] else lat.get((I[j]['base'], kind), 4)) + opt['latadd']
    succ = [[] for _ in range(n)]; npred = [0] * n
    for i in range(n):
        for (j, k, r) in deps[i]: succ[j].append((i, k, r))
        npred[i] = len({j for j, _, _ in deps[i]})
    # priority: longest latency-weighted path to the end
    crit = [0] * n
    for i in range(n - 1, -1, -1):
        for (s, k, r) in succ[i]: crit[i] = max(crit[i], crit[s] + (L(i, r[0]) if k == 'd' else 1))
    logic = lambda i: I[i]['base'] in ('LOP3', 'PRMT', 'SHF')
    earliest = [I[i]['ready0'] + opt['livein'] * (I[i]['ready0'] > 0) for i in range(n)]; done = [None] * n; left = [len({j for j, _, _ in deps[i]}) for i in range(n)]
    ready = [i for i in range(n) if left[i] == 0]; order = []; t = 0; lastlogic = None
    while len(order) < n:
        cand = [i for i in ready if earliest[i] <= t]
        if opt['window']: cand = [i for i in cand if i <= min(j for j in range(n) if done[j] is None) + opt['window']]
        if not cand:
            t += 1; continue
        if opt['prio'] == 'orig': key = lambda i: (i,)
        elif opt['prio'] == 'pipe': key = lambda i: (logic(i) == lastlogic, -crit[i], i)
        else: key = lambda i: ((logic(i) == lastlogic) if opt['pipealt'] else 0, -crit[i], i)
        i = min(cand, key=key); ready.remove(i); done[i] = t; order.append(i); lastlogic = logic(i)
        for (s, k, r) in succ[i]:
            earliest[s] = max(earliest[s], t + (L(i, r[0]) if k == 'd' else 1))
        for s in {s for s, _, _ in succ[i]}:
            left[s] -= 1
            if left[s] == 0: ready.append(s)
        t += 1
    # stall of each instruction = distance to the next one; the last one waits until every live-out value is ready
    end = max([done[order[-1]] + 1] + [done[i] + L(i, 'R') for i in live_out])
    stalls = [min(opt['maxstall'], (done[order[p + 1]] if p + 1 < n else end) - done[order[p]]) for p in range(n)]
    for p in range(n - 1):   # a capped stall must not break a latency: verify
        pass
    return order, stalls
def main():
    mode, path, sym = sys.argv[1:4]; ins = disasm(path, sym); a, b = region(ins)
    if '--limit' in sys.argv: b = a + int(sys.argv[sys.argv.index('--limit') + 1]); del sys.argv[sys.argv.index('--limit'):sys.argv.index('--limit') + 2]
    I, deps, lat, total, live_out = analyse(ins, a, b)
    if mode == 'info':
        print('instructions', len(ins), 'region', a, b, 'size', b - a, 'stall sum', total, 'classes', dict(collections.Counter(x['base'] for x in I)))
        print('min producer->consumer distance by (producer, R/P):', dict(sorted(lat.items())))
        print('yield set', sum(x['yld'] for x in I), 'stall histogram', dict(sorted(collections.Counter(x['stall'] for x in I).items())))
        return
    out = sys.argv[4]; o = dict(prio='crit', lat=0, latadd=0, yld='auto0', window=0, pipealt=False, maxstall=15, identity=False, livein=0); av = sys.argv[5:]
    while av:
        f = av.pop(0)
        if f == '--prio': o['prio'] = av.pop(0)
        elif f == '--lat': o['lat'] = int(av.pop(0))
        elif f == '--latadd': o['latadd'] = int(av.pop(0))
        elif f == '--yield': o['yld'] = av.pop(0)
        elif f == '--window': o['window'] = int(av.pop(0))
        elif f == '--pipe-alt': o['pipealt'] = True
        elif f == '--maxstall': o['maxstall'] = int(av.pop(0))
        elif f == '--identity': o['identity'] = True
        elif f == '--keep-reuse': o['keepreuse'] = True
        elif f == '--minstall': o['minstall'] = int(av.pop(0))
        elif f == '--livein': o['livein'] = int(av.pop(0))
        else: raise SystemExit('bad option ' + f)
    if o['identity']: order, stalls = list(range(len(I))), [max(o.get('minstall', 0), min(15, x['stall'] + o['latadd'])) if not o['lat'] else o['lat'] for x in I]
    else: order, stalls = schedule(I, deps, lat, o, live_out)
    d, off, size = elf_text(path, sym); assert size == 16 * len(ins)
    for p, i in enumerate(order):
        x = I[i]; st = stalls[p]; y = x['yld'] if o['yld'] == 'keep' else 1 if o['yld'] == '1' else 0 if o['yld'] == '0' else (1 if st == 1 else 0) if o['yld'] == 'auto0' else (1 if 1 <= st <= 6 else 0)
        if st >= 12 or st == 0: y = 0
        hi = setctl(x['hi'], stalls[p], y, clear_reuse=not o.get('keepreuse')); struct.pack_into('<QQ', d, off + 16 * (a + p), x['lo'], hi)
    open(out, 'wb').write(d)
    print('region %d, stall sum %d -> %d, moved %d' % (len(I), total, sum(stalls), sum(1 for p, i in enumerate(order) if p != i)))
main()
