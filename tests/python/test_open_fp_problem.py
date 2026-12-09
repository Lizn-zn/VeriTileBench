"""A rounded-real FPEquiv.lean is an open problem; its proofs stay in the legacy file."""
from pathlib import Path
import tempfile
import unittest

from scripts.bench.port_layout import fp_proof_entry, open_fp_problem

OPEN = 'def equivalenceProblem (R : Rules) : Prop :=\n  original ≡[R] candidate\n'
PROVED = 'specification pair_equiv : True := by trivial\n'


class OpenFPProblemTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.task = Path(self.temp.name)
        (self.task / 'Proofs').mkdir()

    def test_proved_entry_is_its_own_proof(self):
        (self.task / 'FPEquiv.lean').write_text(PROVED)
        self.assertFalse(open_fp_problem(self.task / 'FPEquiv.lean'))
        self.assertEqual(fp_proof_entry(self.task), self.task / 'FPEquiv.lean')

    def test_open_problem_uses_its_legacy_specification(self):
        (self.task / 'FPEquiv.lean').write_text(OPEN)
        (self.task / 'Proofs/LegacyFPEquiv.lean').write_text(PROVED)
        self.assertTrue(open_fp_problem(self.task / 'FPEquiv.lean'))
        self.assertEqual(fp_proof_entry(self.task), self.task / 'Proofs/LegacyFPEquiv.lean')

    def test_open_problem_without_legacy_is_rejected(self):
        (self.task / 'FPEquiv.lean').write_text(OPEN)
        with self.assertRaisesRegex(ValueError, 'without its legacy specification'):
            fp_proof_entry(self.task)


if __name__ == '__main__':
    unittest.main()
