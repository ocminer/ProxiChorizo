import struct,sys
path,sym,new,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
d=bytearray(open(path,'rb').read()); shoff,=struct.unpack_from('<Q',d,40); es,ns,si=struct.unpack_from('<HHH',d,58)
secs=[struct.unpack_from('<IIQQQQIIQQ',d,shoff+q*es) for q in range(ns)]; so=secs[si][4]; nm=lambda x:d[so+x:d.index(b'\0',so+x)].decode()
s=[q for q in secs if nm(q[0])=='.nv.info.'+sym][0]; p=s[4]; ok=False
while p<s[4]+s[5]:
    fmt,attr,val=struct.unpack_from('<BBH',d,p)
    if fmt==4:
        if attr==0x05: print('max threads',struct.unpack_from('<III',d,p+4),'->',new); struct.pack_into('<I',d,p+4,new); ok=True
        p+=4+val
    else: p+=4
assert ok; open(out,'wb').write(d)
