#!/usr/bin/env python3
"""Wrap tactic proofs that bind a dependent `let` in `inline_lets => …` (see bench/support/FP/KernelReplay.lean).

usage: wrap_lets.py SRC DST   — writes the rewritten file to DST and prints the number of wrapped proofs.
"""
import re, sys
DECL = re.compile(r'^(\s*)(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma)\s')
# only proofs that name the result of running a program: `let b := … run… `
LET = re.compile(r'^\s+let\s+[\w¡-\U0010ffff\'.]+(\s*:[^=]*)?\s*:=.*\brun')
IMPORT = 'import bench.support.FP.KernelReplay'

def rewrite(text):
    lines = text.split('\n'); out = []; i = 0; wrapped = 0
    while i < len(lines):
        m = DECL.match(lines[i])
        if not m:
            out.append(lines[i]); i += 1; continue
        ind = len(m.group(1))
        # the signature ends at the first line (from here) that ends with ":= by"
        j = i
        while j < len(lines) and not lines[j].rstrip().endswith(':= by'):
            # stop if another top-level item starts: this declaration is not a tactic proof
            if j > i and lines[j].strip() and len(lines[j]) - len(lines[j].lstrip()) <= ind: j = None; break
            j += 1
        if j is None or j >= len(lines):
            out.append(lines[i]); i += 1; continue
        k = j + 1
        while k < len(lines) and (not lines[k].strip() or len(lines[k]) - len(lines[k].lstrip()) > ind): k += 1
        while k > j + 1 and not lines[k - 1].strip(): k -= 1        # keep trailing blank lines outside
        body = lines[j + 1:k]
        if any(LET.match(b) for b in body) and not any('inline_lets' in b for b in body):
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
    if n: open(sys.argv[2], 'w').write(new)
    print(n)
