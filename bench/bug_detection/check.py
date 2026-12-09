#!/usr/bin/env python3
"""Check independent Triton/Real/FP problem interfaces; optionally compile."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.bench.library_source import library_root, project_source
from scripts.bench.fp_task_format import Report, check_task, load_metadata, shared_closure
BENCH = ROOT / 'bench/bug_detection'


def imports(path):
    return set(re.findall(r'^import\s+(\S+)', path.read_text(), re.M))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    manifest = json.loads((BENCH / 'manifest.json').read_text())
    ids = [t['id'] for t in manifest['tasks']]
    assert len(ids) == len(set(ids)) == 65
    assert manifest['schema_version'] == 3
    assert dict(Counter(t['suite'] for t in manifest['tasks'])) == manifest['counts']
    assert not (BENCH / 'Shared').exists()
    assert set(ids) == {p.name for p in (BENCH / 'tasks').iterdir() if p.is_dir()}
    report = Report()
    paths = []
    for ident in ids:
        directory = BENCH / 'tasks' / ident
        task = load_metadata(directory)
        check_task(ROOT, 'bug_detection', 'VeriTile.Bench.BugDetection', ident, task, report)
        if task.get('proof_status') != 'UNSOLVED':
            report.add('task.json: proof_status', ident)
        if task.get('backend_binding_status') != 'PENDING' or task.get('numerical_admission') != 'NONE':
            report.add('task.json: backend_binding_status/numerical_admission', ident)
        paths += sorted(directory.rglob('*.lean'))
    return manifest, ids, paths, report


def evidence_paths():
    task_files = sorted((BENCH / 'tasks').rglob('*.lean'))
    return sorted(p for p in BENCH.rglob('*') if p.is_file()
                  and p.name != 'validation.json' and '__pycache__' not in p.parts) + [
        p for p in shared_closure(ROOT, task_files) if not p.is_relative_to(BENCH)] + [
        ROOT / 'VeriTile/Triton/Float/ProgramIO.lean',
        ROOT / 'VeriTile/Triton/Float/ProgramEquivalenceSyntax.lean',
        ROOT / 'VeriTile/Triton/Memory/LogicalScheduledKernelIO.lean']


def compile_all(lean, output, jobs, library_path, paths, ids, joint, resume):
    output.mkdir(parents=True, exist_ok=True)
    run = output / 'current' if resume else Path(tempfile.mkdtemp(prefix='isolated-', dir=output))
    run.mkdir(parents=True, exist_ok=True)
    assert library_path.is_dir(), library_path
    # No benchmark products are accepted as library dependencies.
    for collection in ('bug_detection', 'pretrain_kernels'):
        assert not (library_path / 'bench' / collection).exists(), library_path

    def build_group(group, target_root, reuse=True):
        env = os.environ.copy()
        env['LEAN_PATH'] = os.pathsep.join([str(target_root), str(library_path),
                                            *filter(None, [env.get('LEAN_PATH')])])
        env['LEAN_NUM_THREADS'] = '1'
        pending = {str(p.relative_to(ROOT).with_suffix('')).replace('/', '.'): p for p in group}
        # A changed local dependency invalidates all of its importers, even
        # when the importer itself has the same source hash.
        dirty = set()
        for module, source in pending.items():
            target = target_root / (module.replace('.', '/') + '.olean')
            stamp = target.with_suffix('.sha256')
            if not (resume and reuse and target.exists() and stamp.exists() and stamp.read_text() == sha256(source)):
                dirty.add(module)
        while True:
            importers = {m for m, p in pending.items() if imports(p) & dirty}
            if importers <= dirty:
                break
            dirty |= importers
        count = 0
        while pending:
            ready = [(m, p) for m, p in pending.items() if not imports(p) & set(pending)]
            assert ready, 'cyclic import graph'
            for module, source in ready:
                target = target_root / (module.replace('.', '/') + '.olean')
                target.parent.mkdir(parents=True, exist_ok=True)
                stamp = target.with_suffix('.sha256')
                digest = sha256(source)
                if module in dirty:
                    # Some rounded kernel checks recurse past Lean's default thread stack.
                    proc = subprocess.run([lean, '--tstack=4000000', '--root=' + str(ROOT), '-o', str(target), str(source)],
                                          cwd=ROOT, env=env, text=True, capture_output=True)
                    if proc.returncode:
                        raise RuntimeError(module + '\n' + proc.stdout + proc.stderr)
                    assert not re.search(r"declaration uses 'sorry'", proc.stdout), module
                    assert sha256(source) == digest, 'source changed during compilation: ' + module
                    if proc.stdout.strip():
                        print(proc.stdout, end='', flush=True)
                    stamp.write_text(digest)
                del pending[module]
                count += 1
        return count

    # Shared bench modules (rule table, bridge, bench/support/FP) build once;
    # each task then builds with only its own products, these and the library.
    shared = run / 'shared'
    count = build_group(shared_closure(ROOT, paths), shared)
    outputs = {ident: run / 'tasks' / ident for ident in ids}
    errors = []
    # Lean resolves every `bench.*` module under the first search root that
    # contains `bench/`, so each task root receives a copy of the shared products.
    for destination in outputs.values():
        shutil.copytree(shared, destination, dirs_exist_ok=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(build_group,
                   [p for p in paths if p.is_relative_to(BENCH / 'tasks' / ident)], outputs[ident]): ident
                   for ident in ids}
        for future in as_completed(pending):
            try:
                count += future.result()
                print('Independent task: ' + pending[future], flush=True)
            except Exception as error:
                errors.append(str(error))
                print('Failed task: ' + pending[future] + '\n' + str(error), flush=True)
    if errors:
        raise RuntimeError('\n\n'.join(errors))
    if joint:
        aggregate = run / 'aggregate'
        for directory in [shared, *outputs.values()]:
            shutil.copytree(directory, aggregate, dirs_exist_ok=True)
        count += build_group([BENCH / 'All.lean', BENCH / 'Validation.lean'], aggregate, reuse=False)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lean', help='Lean 4.29 executable; enables compilation')
    parser.add_argument('--library-path', type=Path, help='compiled VeriTile and Mathlib modules')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--output', type=Path, default=ROOT / '.veritile-cache/bug-detection-build/check')
    parser.add_argument('--task', action='append', help='compile selected independent problems')
    parser.add_argument('--resume', action='store_true', help='reuse unchanged outputs during development')
    parser.add_argument('--record', action='store_true', help='write complete compilation evidence')
    parser.add_argument('--verify-record', action='store_true')
    parser.add_argument('--allow-violations', action='store_true',
                        help='report format violations without failing (compilation still refuses)')
    args = parser.parse_args()
    manifest, ids, paths, violations = inventory()
    print(json.dumps(violations.summary(), indent=2))
    if not violations.ok():
        violations.print_violations()
        # A selected build may proceed when none of the selected tasks breaks a rule.
        selected_clean = bool(args.task) and not (set(args.task) & violations.tasks_with_violations())
        if not selected_clean and (args.lean or not args.allow_violations):
            print('Format violations found; see the list above.', file=sys.stderr)
            return 1
    if args.task:
        assert not args.record, 'partial compilation cannot replace the collection record'
        assert set(args.task) <= set(ids)
        ids = args.task
    before = {str(p.relative_to(ROOT)): sha256(project_source(ROOT, p.relative_to(ROOT).as_posix())) for p in evidence_paths()}
    if args.verify_record:
        record = json.loads((BENCH / 'validation.json').read_text())
        assert record['compilation'] == 'PASS' and record['sha256'] == before
        print('Compilation record matches current sources; compilation was not rerun.')
    summary = violations.summary()
    report = dict(schema_version=3, tasks=len(ids), layout='PASS' if violations.ok() else 'FAIL',
                  independence='PASS' if violations.ok() else 'FAIL',
                  results={k: summary[k] for k in ('proved', 'refuted', 'open')},
                  compilation='NOT_RUN', proof_status='UNSOLVED',
                  source_translation='PENDING', backend_bindings='PENDING', new_numerical_admissions=0)
    if args.lean:
        lean = str(Path(args.lean).resolve())
        report['compiler'] = subprocess.check_output([lean, '--version'], text=True).strip()
        assert 'version 4.29.0,' in report['compiler']
        library_path = args.library_path or library_root(ROOT) / '.lake/build/lib/lean'
        report['compiled_modules'] = compile_all(lean, args.output.resolve(), args.jobs,
                                               library_path.resolve(), paths, ids, not args.task, args.resume)
        report['compilation'] = 'PASS'
        report['isolated_tasks'] = len(ids)
        report['joint_import'] = 'PASS' if not args.task else 'NOT_RUN'
        assert before == {str(p.relative_to(ROOT)): sha256(project_source(ROOT, p.relative_to(ROOT).as_posix())) for p in evidence_paths()}, 'sources changed during build'
        report['sha256'] = before
    if args.record:
        assert args.lean, '--record requires a full Lean compilation'
        (BENCH / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'sha256'}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
