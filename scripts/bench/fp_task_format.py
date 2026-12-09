"""Format rules shared by the bug_detection and pretrain_kernels task checkers.

A task directory holds the public problem files, the backend connection, a
validation module, and exactly one result marker:

* ``Proofs/FPEquiv.lean`` with one headline, either
  ``specification equivalence (R : Rules) : original ≡[R] candidate`` (proved) or
  ``refutation inequivalence (R : Rules) : original ≡[R] candidate`` (refuted);
* or ``Proofs/NOTES.md`` alone (open; the notes record the missing condition).

Tasks are self-contained: a task module may import only its own task, the
VeriTile library, Mathlib/Lean, and the shared bench modules listed in
``SHARED_PREFIXES``. Rule violations are collected, not raised one at a time,
so a run lists every task that breaks a rule.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import json
import re

REQUIRED = (
    'Kernels.lean', 'IO.lean', 'Contract.lean', 'Correct.lean', 'FPEquiv.lean',
    'Proofs/Backend.lean', 'Misc/Validation.lean',
)
PROBLEM_FILES = ('Kernels.lean', 'IO.lean', 'Contract.lean', 'Correct.lean', 'FPEquiv.lean')
LIBRARY_PREFIXES = ('VeriTile.', 'Mathlib.', 'Mathlib', 'Lean.', 'Lean')
SHARED_PREFIXES = (
    'bench.bug_detection.RoundedKernelPair',
    'bench.bug_detection.RoundedStrictBridge',
    'bench.bug_detection.evidence.',
    'bench.support.FP.',
)
LEAN_KEYS = (
    'namespace', 'inputs', 'programs', 'contract', 'real_problem', 'problem',
    'backend_connection', 'validation', 'correctness_goal', 'equivalence_goal',
    'inequivalence_goal',
)
HEADLINE = re.compile(
    r'^(specification equivalence|refutation inequivalence) \(R : Rules\) : '
    r'original ≡\[R\] candidate :=', re.M)
ANY_HEADLINE = re.compile(r'^\s*(?:@\[[^\]]*\]\s*)?(?:private\s+)?(specification|refutation)\s', re.M)
FORBIDDEN = re.compile(r'\b(sorry|admit)\b|^\s*(?:private\s+)?axiom\s', re.M)


def imports(path: Path) -> list[str]:
    return re.findall(r'^import\s+(\S+)', path.read_text(), re.M)


def is_shared(module: str) -> bool:
    return module.startswith(SHARED_PREFIXES)


def is_library(module: str) -> bool:
    return module in ('Lean', 'Mathlib') or module.startswith(('VeriTile.', 'Mathlib.', 'Lean.'))


class Report:
    """Violations grouped by rule, each with the tasks (and details) that break it."""

    def __init__(self):
        self.violations: dict[str, list[str]] = defaultdict(list)
        self.status: dict[str, str] = {}

    def add(self, rule: str, detail: str):
        self.violations[rule].append(detail)

    def ok(self) -> bool:
        return not self.violations

    def tasks_with_violations(self) -> set[str]:
        return {item.split(':', 1)[0] for items in self.violations.values() for item in items}

    def summary(self) -> dict:
        counts = defaultdict(int)
        for status in self.status.values():
            counts[status] += 1
        return {
            'tasks': len(self.status),
            'proved': counts['proved'], 'refuted': counts['refuted'], 'open': counts['open'],
            'violations': {rule: {'items': len(items),
                                  'tasks': len({item.split(':', 1)[0] for item in items})}
                           for rule, items in sorted(self.violations.items())},
        }

    def print_violations(self, limit: int = 20):
        for rule, items in sorted(self.violations.items()):
            tasks = len({item.split(':', 1)[0] for item in items})
            print(f'[{rule}] {len(items)} in {tasks} tasks')
            for item in items[:limit]:
                print('  ' + item)
            if len(items) > limit:
                print(f'  ... {len(items) - limit} more')


def check_task(root: Path, collection: str, namespace: str, ident: str,
               metadata: dict, report: Report):
    """Check one task directory; `namespace` is e.g. ``VeriTile.Bench.BugDetection``."""
    directory = root / 'bench' / collection / 'tasks' / ident
    prefix = f'bench.{collection}.tasks.{ident}.'
    fail = lambda rule, detail='': report.add(rule, ident + (': ' + detail if detail else ''))

    # Layout.
    missing = [name for name in REQUIRED if not (directory / name).is_file()]
    if missing:
        fail('layout: missing required file', ', '.join(missing))
        report.status[ident] = 'missing'
        return
    if any(p.is_symlink() for p in directory.rglob('*')):
        fail('layout: symlink')
    lean_files = sorted(directory.rglob('*.lean'))
    for path in lean_files:
        rel = path.relative_to(directory).as_posix()
        if rel not in REQUIRED and not rel.startswith('Proofs/'):
            fail('layout: extra module outside Proofs/', rel)

    proof = directory / 'Proofs/FPEquiv.lean'
    notes = directory / 'Proofs/NOTES.md'
    headline = None
    if proof.is_file():
        text = proof.read_text()
        found = HEADLINE.findall(text)
        if len(found) != 1 or len(ANY_HEADLINE.findall(text)) != 1:
            fail('proof: Proofs/FPEquiv.lean must state exactly one headline '
                 '`specification equivalence` or `refutation inequivalence` '
                 'on `original ≡[R] candidate`')
            report.status[ident] = 'invalid'
        else:
            headline = found[0].split()[1]
            report.status[ident] = 'proved' if headline == 'equivalence' else 'refuted'
            if not re.search(rf'^#axiomsClean {headline}$', text, re.M):
                fail('proof: missing #axiomsClean on the headline', headline)
        if f'{prefix}FPEquiv' not in imports(proof):
            fail('proof: Proofs/FPEquiv.lean must import the task problem FPEquiv')
    elif notes.is_file():
        report.status[ident] = 'open'
    else:
        fail('result: neither Proofs/FPEquiv.lean nor Proofs/NOTES.md')
        report.status[ident] = 'missing'

    # Sources and imports.
    for path in lean_files:
        rel = path.relative_to(directory).as_posix()
        source = path.read_text()
        if FORBIDDEN.search(source):
            fail('source: sorry/admit/axiom', rel)
        for module in imports(path):
            if module.startswith(prefix):
                if not (root / (module.replace('.', '/') + '.lean')).is_file():
                    fail('imports: missing own-task module', f'{rel} -> {module}')
            elif module.startswith('bench.') and not is_shared(module):
                fail('self-containment: imports another task or unshared bench module',
                     f'{rel} -> {module}')
            elif not module.startswith('bench.') and not is_library(module):
                fail('imports: unknown module', f'{rel} -> {module}')
            if rel in PROBLEM_FILES and (module.startswith(prefix + 'Proofs.')
                                         or module.startswith(prefix + 'Misc.')):
                fail('imports: problem file depends on Proofs/ or Misc/', f'{rel} -> {module}')
            if rel.startswith('Proofs/') and (module.startswith(prefix + 'Misc.')
                                              or module == prefix + 'Correct'):
                fail('imports: Proofs/ depends on Misc/ or Correct', f'{rel} -> {module}')

    backend = imports(directory / 'Proofs/Backend.lean')
    if f'{prefix}FPEquiv' not in backend or any(
            m.startswith(prefix) and m != f'{prefix}FPEquiv' for m in backend):
        fail('backend: Proofs/Backend.lean must import only the task problem FPEquiv')
    problem_imports = imports(directory / 'FPEquiv.lean')
    if sorted(problem_imports) != sorted(['bench.bug_detection.RoundedKernelPair', f'{prefix}IO']):
        fail('problem: FPEquiv.lean must import exactly RoundedKernelPair and the task IO')

    # Statement shapes.
    kernel = (directory / 'Kernels.lean').read_text()
    if 'def original : ComputeKernel' not in kernel or 'def candidate : ComputeKernel' not in kernel:
        fail('kernels: original/candidate ComputeKernel definitions')
    if kernel.count('triton {') < 2:
        fail('kernels: fewer than two triton blocks')
    if re.search(r'List\.(take|drop)|\.surfaceBody\.(map|filter)', kernel):
        fail('kernels: truncated or filtered source body')
    real = (directory / 'Correct.lean').read_text()
    if not ('def correctnessProblem' in real and 'Spec.Real (' in real
            and ('⊨ fun' in real or '.ImplementsOn Contract.Allowed' in real)):
        fail('correct: correctnessProblem is not a Spec.Real ⊨ statement')
    io = (directory / 'IO.lean').read_text()
    for needle in ('core.Ctx ≃ Inputs', 'LogicalScheduledKernelIO Inputs OutputIndex', 'ProgramIO α α'):
        if needle not in io:
            fail('io: missing ' + needle)
    fp = (directory / 'FPEquiv.lean').read_text()
    for needle in ('launches := fun _ => [.single Kernels.original]',
                   'launches := fun _ => [.single Kernels.candidate]',
                   'abbrev Rules := RoundedKernelPair.Rules',
                   'def equivalenceProblem (R : Rules) : Prop := original ≡[R] candidate',
                   'abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem R'):
        if needle not in fp:
            fail('problem: FPEquiv.lean missing `' + needle + '`')
    if re.search(r'^\s*(theorem|lemma|specification|refutation)\s', fp, re.M):
        fail('problem: FPEquiv.lean contains a proof')

    validation = (directory / 'Misc/Validation.lean').read_text()
    if headline == 'equivalence':
        goal = 'example (R : Rules) : equivalenceProblem R := equivalence R'
    elif headline == 'inequivalence':
        goal = 'example (R : Rules) : inequivalenceProblem R := inequivalence R'
    else:
        goal = None
    if goal and goal not in validation:
        fail('validation: missing the catalog-goal check', goal)

    # Metadata.
    if metadata.get('id') != ident or metadata.get('self_contained') is not True:
        fail('task.json: id/self_contained')
    lean = metadata.get('lean')
    if not isinstance(lean, dict) or tuple(lean) != LEAN_KEYS:
        fail('task.json: lean block keys', str(list(lean) if isinstance(lean, dict) else lean))
    else:
        if lean['namespace'] != f'{namespace}.{ident}':
            fail('task.json: lean.namespace', lean['namespace'])
        for key in LEAN_KEYS[1:8]:
            if not (root / 'bench' / collection / lean[key]).is_file():
                fail('task.json: lean path does not exist', f'{key}={lean[key]}')
        if (lean['correctness_goal'], lean['equivalence_goal'], lean['inequivalence_goal']) != (
                'correctnessProblem', 'equivalenceProblem', 'inequivalenceProblem'):
            fail('task.json: lean goal names')
        if not re.search(rf'^namespace {re.escape(lean["namespace"])}$', io, re.M):
            fail('task.json: lean.namespace does not match IO.lean')


def shared_closure(root: Path, task_files: list[Path]) -> list[Path]:
    """Shared bench modules (and their bench imports) used by the given task files."""
    seen: dict[str, Path] = {}
    stack = [m for p in task_files for m in imports(p) if is_shared(m)]
    while stack:
        module = stack.pop()
        if module in seen:
            continue
        path = root / (module.replace('.', '/') + '.lean')
        if not path.is_file():
            continue
        seen[module] = path
        stack += [m for m in imports(path) if m.startswith('bench.')]
    return sorted(seen.values())


def load_metadata(directory: Path) -> dict:
    return json.loads((directory / 'task.json').read_text())
