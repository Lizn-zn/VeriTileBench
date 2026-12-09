#!/usr/bin/env python3
"""Register a family's BufferBounds tables for positional lookup. usage: add_port_table.py SRC DST"""
import sys,re
s=open(sys.argv[1]).read()
IMP='import bench.support.FP.PortTable'
INST='''/-- Positional capacity lookup for `kernel_decide` (see `bench/support/FP/PortTable.lean`). -/
instance : VeriTile.Bench.PortTable io.buffers regionSizes := ⟨by decide +kernel, by decide +kernel⟩

'''
if 'PortTable' in s or 'regionSizes' not in s: print(0); sys.exit()
lines=s.split('\n'); last=max(i for i,l in enumerate(lines) if l.startswith('import ')); lines.insert(last+1,IMP); s='\n'.join(lines)
import re as _re
m=[x for x in _re.finditer(r'^end\b.*$',s,_re.M)]
bare=[x for x in m if x.group(0).strip()=='end']
i=(bare[-1] if bare else m[-1]).start()-1  # before the close of the section (or of the namespace)
s=s[:i+1]+INST+s[i+1:]
open(sys.argv[2],'w').write(s); print(1)
