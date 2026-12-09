"""Integration tests for routine gates using the real official comparator."""
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ComparatorGateTests(unittest.TestCase):
    def test_kernel_isolation_denies_writes_tcp_and_unix_sockets(self):
        filesystem = '''
from pathlib import Path
import sys
try:
    Path(sys.argv[1]).write_text("changed")
except PermissionError:
    print("filesystem denied")
else:
    raise SystemExit("read-only filesystem allowed a write")
'''
        tcp = '''
import socket
import sys
for operation, port in [("bind", 0), ("connect", int(sys.argv[1]))]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as connection:
        connection.settimeout(2)
        try:
            getattr(connection, operation)(("127.0.0.1", port))
        except PermissionError:
            continue
        raise SystemExit("TCP " + operation + " was allowed")
print("TCP denied")
'''
        unix = '''
import errno
import socket
try:
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
except OSError as error:
    if error.errno != errno.EAFNOSUPPORT:
        raise
    print("AF_UNIX denied")
else:
    connection.close()
    raise SystemExit("AF_UNIX was allowed")
'''
        with tempfile.TemporaryDirectory(prefix='veritile-isolation-test-') as temp, \
                socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, \
                socket.socket(socket.AF_UNIX, socket.SOCK_STREAM):
            marker = Path(temp) / 'read-only.txt'
            marker.write_text('original')
            listener.bind(('127.0.0.1', 0))
            listener.listen(1)
            landlock = ['landrun', '--best-effort', '--rox', '/', sys.executable, '-c']
            probes = [
                ('filesystem denied', landlock + [filesystem, str(marker)]),
                ('TCP denied', landlock + [tcp, str(listener.getsockname()[1])]),
                ('AF_UNIX denied', ['systemd-run', '--user', '--pipe', '--wait', '--collect',
                                   '--property=RestrictAddressFamilies=~AF_UNIX',
                                   sys.executable, '-c', unix]),
            ]
            for expected, command in probes:
                with self.subTest(control=expected):
                    result = subprocess.run(command, text=True, capture_output=True, timeout=30)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(result.stdout.strip(), expected)
            self.assertEqual(marker.read_text(), 'original')

    def project(self, root, source):
        (root / 'scripts' / 'bench').mkdir(parents=True)
        (root / 'bench/tritonbench_g/fixture').mkdir(parents=True)
        for name in ('check_comparator.py', 'check_comparator_batch.py', 'comparator_common.py', 'audit_process.py', 'check-artifact.sh', 'source_axioms.py'):
            shutil.copyfile(ROOT / 'scripts' / name, root / 'scripts' / name)
        for name in ('audit_trust_prep.py', 'audit_source.py', 'check_ports.sh', 'audit_trust.sh', 'check_worker_results.py', 'port_layout.py'):
            shutil.copyfile(ROOT / 'scripts' / 'bench' / name, root / 'scripts' / 'bench' / name)
        # The trust-path fixture has a real Lean command boundary without
        # importing this project's Mathlib-heavy library into tiny regressions.
        (root / 'VeriTile/Meta').mkdir(parents=True)
        (root / 'VeriTile/Meta/StatementAudit.lean').write_text(
            'import Lean\nopen Lean Elab Command\n'
            'syntax "alias" ident : command\n'
            'def fixtureExternal : Bool → Nat | true => 1 | false => 0\n'
            'elab "#auditModuleAxioms" : command => logInfo "Axiom audit: fixture"\n'
            'elab "#auditModuleSpecs" : command => logInfo "Spec audit: fixture"\n'
            # Names read by the audit of an already compiled module.
            'namespace VeriTile.Meta\n'
            'initialize headlineAttr : TagAttribute ← registerTagAttribute `kernel_headline "fixture"\n'
            'initialize independentSpecAttr : TagAttribute ← registerTagAttribute `kernel_spec "fixture"\n'
            'initialize standaloneSpecAttr : TagAttribute ← registerTagAttribute `standalone_spec "fixture"\n'
            'initialize kernelDenotationAttr : TagAttribute ← registerTagAttribute `kernel_denotation "fixture"\n'
            'def auditAxioms (name : Name) : CommandElabM Unit := logInfo m!"{name}: fixture axioms"\n'
            'def projValueClosure (_ : Environment) (_ : Array Name) (seen : NameSet) : NameSet := seen\n'
            'end VeriTile.Meta\n')
        (root / 'bench/tritonbench_g/fixture/Fixture.lean').write_text(source)
        shutil.copyfile(ROOT / 'lean-toolchain', root / 'lean-toolchain')
        (root / 'lakefile.toml').write_text(
            'name = "comparatorgates"\n[[lean_lib]]\nname = "VeriTile"\nglobs = ["VeriTile.+"]\n'
            '[[lean_lib]]\nname = "VeriTileFull"\nglobs = []\n')
        (root / 'lake-manifest.json').write_text(json.dumps({
            'version': '1.1.0', 'packagesDir': '.lake/packages', 'packages': [],
            'name': 'comparatorgates', 'lakeDir': '.lake'}))
        subprocess.run(['git', 'init', '-q', str(root)], check=True)

    def run_check(self, source, script=None, library=False, env=None, dependencies=None):
        with tempfile.TemporaryDirectory(prefix='veritile-check-regression-') as temp:
            root = Path(temp)
            self.project(root, source)
            for name, body in (dependencies or {}).items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body)
            if library:
                (root / 'VeriTile/Fixture.lean').write_text(source)
                (root / 'scripts/kernel-manifest.tsv').write_text(
                    'fixture\tVeriTile/Fixture.lean\ttarget\tcorrect\tproven\tinternal\t-\t-\tFixture\tRegression\n')
                # Keep the artifact's unrelated documentation checks empty;
                # compile, inventory, and comparator remain real executions.
                (root / 'scripts/artifact-doc-terms.tsv').write_text('')
                (root / 'scripts/artifact-axiom-whitelist.txt').write_text(
                    'VeriTile/Fixture.lean:injected\n' if 'axiom injected' in source else '')
                (root / 'site/scripts').mkdir(parents=True)
                (root / 'site/scripts/check-doc-api.py').write_text('pass\n')
                command = ['bash', 'scripts/check-artifact.sh']
            elif script:
                command = ['bash', script, 'fixture']
            else:
                command = ['python3', 'scripts/check_comparator.py', '--file',
                           'bench/tritonbench_g/fixture/Fixture.lean']
            result = subprocess.run(command, cwd=root, text=True, capture_output=True,
                                    timeout=120, env={**os.environ, 'AUDIT_TRUST_REPLAY': 'individual', **(env or {})})
            reports = [json.loads(p.read_text()) for p in root.glob('Logs/*/*/result.json')]
            inventories = [json.loads(p.read_text()) for p in root.glob('Logs/*/*/targets.json')]
            return result, reports, inventories

    def test_private_quoted_and_macro_generated_targets(self):
        result, reports, inventories = self.run_check(
            'private theorem «a.b» : True := True.intro\n'
            'macro "fixtureTheorem" : command => `(theorem generated : True := True.intro)\n'
            'fixtureTheorem\n', script='scripts/bench/check_ports.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(reports), 1)
        self.assertTrue(reports[0]['accepted'])
        self.assertGreaterEqual(reports[0]['theorem_count'], 2)
        self.assertTrue(any('a.b' in name for name in inventories[0]['theorems']))

    def test_module_header_and_private_imports_are_replayed(self):
        source = (ROOT / 'bench/tritonbench_g/fast_layernorm/Proofs/Settings.lean').read_text()
        result, reports, inventories = self.run_check(
            source, script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        names = inventories[0]['theorems']
        self.assertTrue(any(name.endswith('Settings.nextPower_covers') for name in names), names)
        self.assertTrue(any('.nextPower_covers.go' in name for name in names), names)

    def test_string_literal_reduction_is_replayed(self):
        result, reports, _ = self.run_check('''
def strTag (s : String) : Nat := if s = "live" then 1 else 0
theorem strTag_live : strTag "live" = 1 := rfl
theorem dtype_distinct : ("int32" = "int64") = False := by decide
theorem region_distinct : ("Q" = "O") = False := by decide
theorem append_literal : "abc" ++ "def" = "abcdef" := by decide
''', script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        self.assertGreaterEqual(reports[0]['theorem_count'], 4)

    def test_core_module_audit_rejects_axioms_and_specifications(self):
        for declaration, diagnostic in [
            ('axiom injected : False\ntheorem target : False := injected\n', 'axiom'),
            ('theorem target : False := by sorry\n', 'DISALLOWED axiom'),
            ('def expectedSpec : Nat := 0\n', 'specification declarations'),
            ('def VeriTile.Triton.ComputeKernel : Nat := 0\n', 'kernel declarations')]:
            with self.subTest(declaration=declaration):
                result, reports, _ = self.run_check(
                    'module\npublic import Init\npublic section\n' + declaration,
                    script='scripts/bench/audit_trust.sh')
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)
                self.assertFalse(any(report['accepted'] for report in reports))

    def test_compiling_unapproved_proofs_fail_in_every_gate(self):
        for script in ('scripts/bench/check_ports.sh', 'scripts/bench/audit_trust.sh', None):
            with self.subTest(script=script):
                # This compiles without warnings. It is deliberately not named
                # *_correct: comparator must cover more than the headline net.
                result, reports, _ = self.run_check(
                    'axiom injected : False\ntheorem target : False := injected\n',
                    script=script, library=script is None)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(report['accepted'] for report in reports))
                self.assertTrue('Illegal axiom detected' in result.stderr or
                                'DISALLOWED axiom' in result.stderr, result.stdout + result.stderr)

    def test_realized_private_match_equations_are_replayed(self):
        result, reports, inventories = self.run_check('''
structure Model where
  binary : Nat → Option Nat → Nat
  choose : Option Nat → Nat
private def model : Model where
  binary := fun x y => match x, y with
    | 0, none => 1
    | 0, some _ => 2
    | _, _ => 3
  choose := fun x => match x with
    | some n => n
    | none => 0
theorem binary_none : model.binary 0 none = 1 := by simp [model]
theorem binary_some : model.binary 0 (some 7) = 2 := by simp [model]
theorem chosen : model.choose (some 7) = 7 := by simp [model]
''')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(reports[0]['accepted'])
        names = inventories[0]['theorems']
        self.assertTrue(any('model.match_' in n and '.eq_' in n for n in names), names)
        self.assertTrue({'binary_none', 'binary_some', 'chosen'}.issubset(names))

    def test_sorry_rejected(self):
        result, reports, _ = self.run_check('theorem target : True := by sorry\n')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('sorryAx', result.stderr)

    def test_public_entry_replay_checks_imported_proof_dependencies(self):
        for helper, accepted in [
            ('theorem helper : True := True.intro\n', True),
            ('axiom injected : True\ntheorem helper : True := injected\n', False)]:
            with self.subTest(accepted=accepted):
                result, reports, inventories = self.run_check(
                    'import VeriTile.Helper\ntheorem target : True := helper\n',
                    dependencies={'VeriTile/Helper.lean': helper})
                self.assertEqual(inventories[0]['theorems'], ['target'])
                self.assertEqual(result.returncode == 0, accepted, result.stdout + result.stderr)
                self.assertEqual(reports[0]['accepted'], accepted)
                if not accepted:
                    self.assertIn('Illegal axiom detected', result.stderr)
        self.assertFalse(reports[0]['accepted'])

    def test_library_manifest_passes(self):
        result, reports, _ = self.run_check('theorem target : True := True.intro\n', library=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reports[0]['theorem_count'], 1)

    def test_definition_only_fixture_reports_zero_targets(self):
        result, reports, inventories = self.run_check('def value : Nat := 42\n', script='scripts/bench/audit_trust.sh')
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(reports[0]['theorem_count'], 0)
        self.assertEqual(inventories[0]['aliases'], ['veritile_comparator_empty_module'])

    def test_missing_comparator_is_a_failure(self):
        result, reports, _ = self.run_check('theorem target : True := True.intro\n',
                                            env={'COMPARATOR_BIN': '/missing/comparator'})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Official comparator is required', result.stderr)
        self.assertEqual(reports, [])

    def run_batch(self, source, extra=None, *, all_reports=False, files_mode=False):
        with tempfile.TemporaryDirectory(prefix='veritile-batch-regression-') as temp:
            root = Path(temp)
            self.project(root, source)
            with (root / 'lakefile.toml').open('a') as output:
                output.write('\n[[lean_lib]]\nname = "BatchFixtures"\n'
                             'globs = ["bench.tritonbench_g.+"]\n')
            for name, body in (extra or {}).items():
                path = root / 'bench/tritonbench_g/fixture' / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body)
            arguments = ['--task', 'fixture']
            if files_mode:
                selected = root / 'selected.txt'
                selected.write_text('\n'.join(p.relative_to(root).as_posix() for p in sorted(
                    (root/'bench/tritonbench_g/fixture').rglob('*.lean'))) + '\n')
                arguments = ['--files-from', str(selected), '--batch-size', '2']
            result = subprocess.run(['python3', 'scripts/check_comparator_batch.py',
                                     *arguments], cwd=root, text=True,
                                    capture_output=True, timeout=180)
            reports = [json.loads(p.read_text()) for p in root.glob(
                'Logs/*/*/result.json' if all_reports else 'Logs/*/Batch_*/result.json')]
            return result, reports

    def test_explicit_project_root_rejects_another_projects_workspace(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            library = directory / 'library'
            self.project(library, 'theorem target : True := True.intro\n')
            selected = directory / 'selected.txt'
            selected.write_text('bench/tritonbench_g/fixture/Fixture.lean\n')
            judge = directory / 'judge'
            judge.mkdir()
            (judge / 'ready.json').write_text(json.dumps({'root': str(ROOT)}))
            result = subprocess.run([
                sys.executable, str(ROOT / 'scripts/check_comparator_batch.py'),
                '--files-from', str(selected), '--project-root', str(library),
                '--workspace', str(judge)
            ], cwd=directory, text=True, capture_output=True, timeout=15)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('workspace belongs to another project', result.stderr)
            self.assertFalse((library / 'Logs').exists())

    def test_batch_covers_private_generated_and_unimported_helpers(self):
        result, reports = self.run_batch('''
import VeriTile.Meta.StatementAudit
theorem external_true : fixtureExternal true = 1 := by simp [fixtureExternal]
structure BatchModel where
  choose : Option Nat → Nat
private def batchModel : BatchModel where
  choose := fun x => match x with
    | some n => n
    | none => 0
theorem chosen : batchModel.choose (some 7) = 7 := by simp [batchModel]
private theorem «a.b» : True := True.intro
''', {'Proofs/Unused.lean': 'private theorem unused : True := True.intro\n',
      'Kernels.lean': 'def batchDtype : Nat := 32\n'})
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(reports), 1)
        report = reports[0]
        self.assertTrue(report['accepted'])
        self.assertEqual(report['module_count'], 3)
        names = [name for names in report['modules'].values() for name in names]
        self.assertTrue(any('batchModel.match_' in name and '.eq_' in name for name in names), names)
        self.assertTrue(any(name.endswith('.unused') for name in names), names)
        self.assertTrue(any('a.b' in name for name in names), names)
        self.assertEqual(report['modules']['bench/tritonbench_g/fixture/Kernels.lean'], [])
        self.assertTrue(any('fixtureExternal.eq_' in name for name in report['batch_targets']))

    def test_batch_rejects_unreferenced_private_bad_helper(self):
        for proof in ('injected', 'by sorry'):
            with self.subTest(proof=proof):
                result, reports = self.run_batch('theorem target : True := True.intro\n', {
                    'Proofs/Unused.lean': 'axiom injected : False\n'
                    f'private theorem forgotten : False := {proof}\n'})
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(any(report['accepted'] for report in reports))
                self.assertIn('DISALLOWED axiom', result.stderr)

    def test_batch_cannot_hide_bad_proof_behind_same_named_valid_theorem(self):
        result, reports = self.run_batch('theorem target : True := True.intro\n', {
            'Good.lean': 'theorem duplicated_helper : True := True.intro\n',
            'Bad.lean': 'theorem duplicated_helper : True := by sorry\n'})
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse(any(report['accepted'] for report in reports))
        self.assertIn('DISALLOWED axiom', result.stderr)

    def test_hygienic_targets_receive_complete_individual_replay(self):
        result, reports = self.run_batch('''
macro "batchFixtureTheorem" : command => `(theorem generatedBatch : True := True.intro)
batchFixtureTheorem
''', all_reports=True, files_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        selection, = (r for r in reports if r['mode'] == 'selected-files-batch-replay')
        self.assertTrue(selection['accepted'])
        self.assertEqual(len(selection['individual']), 1)
        self.assertTrue(any('._hyg' in name for name in selection['individual'][0]['theorems']))
        self.assertIn('individual-required', result.stdout)

    def test_selected_files_include_zero_and_unused_private_targets(self):
        result, reports = self.run_batch('theorem target : True := True.intro\n', {
            'Proofs/Unused.lean': 'private theorem unused : True := True.intro\n',
            'Kernels.lean': 'def value : Nat := 3\n'}, all_reports=True, files_mode=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        selection, = (r for r in reports if r['mode'] == 'selected-files-batch-replay')
        actual = [f for r in selection['batches'] for f in r['modules']]
        actual += [r['source'] for r in selection['individual']]
        self.assertCountEqual(actual, selection['files'])
        self.assertEqual(len(actual), 3)
        self.assertTrue(any('.unused' in name for r in selection['batches']
                            for names in r['modules'].values() for name in names))

    def test_module_header_uses_individual_replay_in_batch_selection(self):
        source=(ROOT/'bench/tritonbench_g/fast_layernorm/Proofs/Settings.lean').read_text()
        result,reports=self.run_batch(source,all_reports=True,files_mode=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)
        selection,=(r for r in reports if r['mode']=='selected-files-batch-replay')
        self.assertEqual(len(selection['individual']),1)
        self.assertEqual(selection['batches'],[])
        self.assertTrue(selection['individual'][0]['all_theorems_axioms_checked'])
        self.assertTrue(any('.nextPower_covers' in n for n in selection['individual'][0]['theorems']))

    def test_timeout_cleans_up_real_systemd_service(self):
        sys.path.insert(0, str(ROOT))
        from scripts.audit_process import AuditTimeout, run_logged, service_unit
        from scripts.bench.measure_replay import sample
        from unittest.mock import patch
        import contextlib
        import io
        unit = service_unit()
        observed = set()
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            def observe(*args, **kwargs):
                _, services = sample(os.getpid(), Path(temp))
                observed.update(services)
            with patch('scripts.audit_process.progress', side_effect=observe), self.assertRaises(AuditTimeout):
                run_logged(['systemd-run', '--user', '--pipe', '--wait', '--collect',
                            '--unit='+unit, '--working-directory='+temp, 'sleep', '60'],
                           cwd=temp, log=Path(temp)/'unit.log',
                           source='timeout.lean', stage='replay', unit=unit, timeout=1, heartbeat=.1)
        self.assertTrue(any(unit in path.split('/') for path in observed), observed)
        result = subprocess.run(['systemctl', '--user', 'is-active', unit], capture_output=True)
        self.assertNotEqual(result.returncode, 0, 'timed-out comparator service remains active')


if __name__ == '__main__':
    unittest.main()
