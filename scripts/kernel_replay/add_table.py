#!/usr/bin/env python3
"""Register `ExactPortBounds.Table io` next to a family's `declared` / `distinct` facts.
usage: add_table.py SRC DST -> prints 1 (and writes DST) if the instance was added, else 0."""
import re, sys
IMPORT = 'import bench.pretrain_kernels.tasks.local_mla_fa4_absorb_sink_dsink.Proofs.FP.ExactPortBoundsIndex'
text = open(sys.argv[1]).read(); lines = text.split('\n')
m = re.search(r'^\s*abbrev\s+\w+\s*:=\s*ExactPortBounds\.bounds\s+(\S+)\s*$', text, re.M)
def find(name, typ):
    for n, l in enumerate(lines):
        if re.match(rf'^(private\s+)?theorem\s+{name}\s*:\s*{typ}', l): return n
    return None
if not m or 'ExactPortBounds.Table' in text: print(0); sys.exit()
io = m.group(1)
d = find('declared', rf'\(ExactPortBounds\.capacities {re.escape(io)}\)\.map Prod\.fst = {re.escape(io)}\.buffers')
n = find('distinct', rf'{re.escape(io)}\.buffers\.Nodup')
if d is None or n is None: print(0); sys.exit()
end = max(d, n) + 1
while end < len(lines) and lines[end].strip() and lines[end].startswith(' '): end += 1   # body of the later theorem
lines[end:end] = ['', '/-- Positional capacity lookup for `kernel_decide` (see `ExactPortBoundsIndex`). -/',
                  f'instance : ExactPortBounds.Table {io} := ⟨declared, distinct⟩']
last = max(k for k, l in enumerate(lines) if l.startswith('import '))
lines.insert(last + 1, IMPORT)
open(sys.argv[2], 'w').write('\n'.join(lines)); print(1)
