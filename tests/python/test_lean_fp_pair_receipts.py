"""Regression tests for the portable per-module theorem inventories."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.bench.check_lean_fp_pairs import PairInventory, check_refutation_evidence, check_target_receipts, composed_receipt_key, summarize_targets


from scripts.bench.record_lean_fp_pair_replays import finish_save, module_targets


class ReplayImportTest(unittest.TestCase):
    def test_refutation_requires_evidence_for_the_same_pair(self):
        statement = (
            'theorem refutationEvidence (R : Rules) :\n'
            '    AdmittedKernelPair.Program.RefutationEvidence R original candidate := witness\n'
            'refutation fp_inequivalence (R : Rules) :\n'
            '    original ≡[R] candidate := (refutationEvidence R).refutes\n'
        )
        check_refutation_evidence(statement)
        for bad in [statement.replace('Evidence R original candidate', 'Evidence R candidate original'),
                    statement.replace('(refutationEvidence R).refutes', 'by exact someNegation')]:
            with self.assertRaisesRegex(ValueError, 'lacks typed evidence'):
                check_refutation_evidence(bad)

    def test_owned_helpers_and_reference_targets_are_both_preserved(self):
        module = 'bench/Pair.lean'
        batch = {'accepted': True, 'coverage_matches': True, 'all_theorems_axioms_checked': True,
                 'comparator_exit': 0, 'owned_modules': [{'module': 'bench.Pair', 'theorems': ['Pair.helper']}],
                 'modules': {module: ['Pair.headline']}, 'batch_targets': ['Pair.headline', 'Pair.helper']}
        report = {'batches': [batch], 'individual': [], 'module_count': 1, 'files': [module]}
        self.assertEqual(module_targets(report), {module: ['Pair.headline', 'Pair.helper']})
        batch['batch_targets'].remove('Pair.helper')
        with self.assertRaisesRegex(ValueError, 'Incomplete batch theorem inventory'):
            module_targets(report)

    def test_pending_publication_completes_after_first_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pending = root / '.pair-publication'
            pending.mkdir()
            (root / 'results.tsv').write_text('new rows')
            (root / 'evidence.json.gz').write_bytes(b'old evidence')
            (pending / 'evidence.json.gz').write_bytes(b'new evidence')
            finish_save(root)
            finish_save(root)
            self.assertEqual((root / 'results.tsv').read_text(), 'new rows')
            self.assertEqual((root / 'evidence.json.gz').read_bytes(), b'new evidence')
            self.assertFalse(pending.exists())


class TargetReceiptsTest(unittest.TestCase):
    def setUp(self):
        self.bench = '1' * 64
        self.core = '2' * 64
        self.public = 'bench/example/FPEquiv.lean'
        self.helper = 'bench/example/Proofs/Step.lean'
        self.definitions = 'bench/example/Proofs/Definitions.lean'
        self.library = 'VeriTile/Step.lean'
        self.modules = {
            self.public: {'receipt': self.bench, 'targets': ['Example.fp_equivalence']},
            self.helper: {'receipt': self.bench, 'targets': ['Example.step', '_private.Example.aux']},
            self.definitions: {'receipt': self.bench, 'targets': []},
            self.library: {'receipt': self.core, 'targets': ['VeriTile.step']},
        }
        files = [self.public, self.helper, self.definitions]
        self.evidence = {
            'replayed_modules': self.modules,
            'additional_core_modules': [self.library],
            'batch_receipts': {'case': {self.bench: files}},
            'receipt_inventories': {
                self.bench: summarize_targets(self.modules, files),
                self.core: summarize_targets(self.modules, [self.library]),
            },
        }

    def test_bench_and_core_receipts(self):
        check_target_receipts(self.evidence)

    def test_replaced_goal_preserves_both_receipt_inventories(self):
        receipt = '3' * 64
        original = self.modules[self.public]
        self.evidence['superseded_targets'] = {self.bench: {self.public: original['targets']}}
        self.modules[self.public] = {'receipt': receipt, 'targets': ['Example.new_claim']}
        self.evidence['batch_receipts']['amended'] = {receipt: [self.public]}
        self.evidence['receipt_inventories'][receipt] = summarize_targets(self.modules, [self.public])
        check_target_receipts(self.evidence)
        inventory = PairInventory.__new__(PairInventory)
        inventory.evidence = self.evidence
        self.assertNotIn(self.public, inventory.audited_batch('case'))
        self.assertIn(self.public, inventory.audited_batch('amended'))
        self.evidence['superseded_targets'][self.bench][self.public] = ['Example.new_claim']
        with self.assertRaisesRegex(ValueError, 'theorem inventory differs'):
            check_target_receipts(self.evidence)

    def test_withdrawn_theorem_cannot_be_reused(self):
        old = self.modules.pop(self.public)
        self.evidence['superseded_targets'] = {self.bench: {self.public: old['targets']}}
        check_target_receipts(self.evidence)
        self.modules[self.public] = old
        with self.assertRaisesRegex(ValueError, 'saved modules differ'):
            check_target_receipts(self.evidence)

    def test_composition_binds_unchanged_helper_source_and_goal(self):
        row = {'public_theorem': 'Example.equiv', 'lean_result': 'PROVED'}
        def key():
            return composed_receipt_key('example', row, 'spec', self.bench,
                                        {self.bench: [self.public]}, self.sources)
        self.sources = {self.helper: 'original'}
        original = key()
        self.sources[self.helper] = 'edited'
        self.assertNotEqual(original, key())
        self.sources[self.helper] = 'original'
        row['lean_result'] = 'REFUTED'
        self.assertNotEqual(original, key())

    def test_missing_private_auxiliary(self):
        self.modules[self.helper]['targets'].pop()
        with self.assertRaisesRegex(ValueError, 'theorem inventory differs'):
            check_target_receipts(self.evidence)

    def test_same_targets_assigned_to_another_module(self):
        auxiliary = self.modules[self.helper]['targets'].pop()
        self.modules[self.public]['targets'].append(auxiliary)
        with self.assertRaisesRegex(ValueError, 'theorem inventory differs'):
            check_target_receipts(self.evidence)

    def test_wrong_receipt_for_a_helper(self):
        self.modules[self.helper]['receipt'] = self.core
        with self.assertRaisesRegex(ValueError, 'Wrong underlying receipt'):
            check_target_receipts(self.evidence)

    def test_duplicate_target(self):
        self.modules[self.helper]['targets'].append('_private.Example.aux')
        with self.assertRaisesRegex(ValueError, 'Invalid comparator targets'):
            check_target_receipts(self.evidence)

    def test_module_with_an_empty_target_list_is_still_required(self):
        self.evidence['batch_receipts']['case'][self.bench].remove(self.definitions)
        del self.modules[self.definitions]
        with self.assertRaisesRegex(ValueError, 'theorem inventory differs'):
            check_target_receipts(self.evidence)


if __name__ == '__main__':
    unittest.main()
