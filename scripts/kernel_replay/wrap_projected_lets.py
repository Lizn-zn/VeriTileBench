#!/usr/bin/env python3
"""Wrap tactic proofs that bind `let x := …` and later project it (`x.val`, `x.property`, `x.1`, `x.2`).
usage: wrap_projected_lets.py SRC [DST]  — prints the number of newly wrapped proofs; writes DST only if >0."""
import re, sys
DECL = re.compile(r'^(\s*)(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s')
LET = re.compile(r'^\s+let\s+([\w\']+)(\s*:[^=]*)?\s*:=')
IMPORT = 'import bench.support.FP.KernelReplay'
def rewrite(text):
    lines = text.split('\n'); out = []; i = 0; wrapped = 0
    while i < len(lines):
        m = DECL.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1; continue
        ind = len(m.group(1)); j = i
        while j < len(lines) and not lines[j].rstrip().endswith(':= by'):
            if j > i and lines[j].strip() and len(lines[j]) - len(lines[j].lstrip()) <= ind: j = None; break
            j += 1
        if j is None or j >= len(lines):
            out.append(lines[i]); i += 1; continue
        k = j + 1
        while k < len(lines) and (not lines[k].strip() or len(lines[k]) - len(lines[k].lstrip()) > ind): k += 1
        while k > j + 1 and not lines[k - 1].strip(): k -= 1
        body = lines[j + 1:k]; joined = '\n'.join(body)
        names = [m2.group(1) for b in body for m2 in [LET.match(b)] if m2]
        hit = any(re.search(r'(?<![\w.])' + re.escape(n) + r'\.(val|property|1|2)\b', joined) for n in names)
        if hit and 'inline_lets' not in joined:
            out += lines[i:j + 1] + [' ' * (ind + 2) + 'inline_lets =>'] + [('  ' + b if b.strip() else b) for b in body]
            wrapped += 1
        else:
            out += lines[i:k]
        i = k
    if wrapped and IMPORT not in text:
        last = max(n for n, l in enumerate(out) if l.startswith('import '))
        out.insert(last + 1, IMPORT)
    return '\n'.join(out), wrapped
if __name__ == '__main__':
    new, n = rewrite(open(sys.argv[1]).read())
    if n and len(sys.argv) > 2: open(sys.argv[2], 'w').write(new)
    print(n)
