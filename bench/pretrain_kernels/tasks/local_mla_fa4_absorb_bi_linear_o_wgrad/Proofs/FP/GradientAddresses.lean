import Mathlib
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_absorb_bi_linear_o_wgrad.GradientAddresses

def upstream (lane row : Nat) : Nat :=
  let address := lane * 512 + row
  address / 65536 % 2 * 65536 + address / 512 % 128 * 512 + row % 512

private def batch (lane column : Nat) : Nat := (lane * 1024 + column) / 131072 % 2

private def rowInBatch (lane column : Nat) : Nat := (lane * 1024 + column) / 1024 % 128

private def packed (lane column : Nat) : Nat :=
  batch lane column * 131072 + rowInBatch lane column * 1024 + column % 1024

def reference (lane column : Nat) : Nat :=
  batch lane column * 131072 + packed lane column / 128 % 8 * 16384 +
    rowInBatch lane column * 128 + packed lane column % 128

def candidate (lane column : Nat) : Nat :=
  packed lane column / 128 % 8 * 32768 + batch lane column * 16384 +
    rowInBatch lane column * 128 + packed lane column % 128

theorem upstream_exact (lane row : Nat) (laneLt : lane < 256) (rowLt : row < 512) :
    upstream lane row = lane * 512 + row := by
  dsimp only [upstream]
  omega

theorem upstream_bound (lane row : Nat) (laneLt : lane < 256) (rowLt : row < 512) :
    upstream lane row < 131072 := by
  rw [upstream_exact lane row laneLt rowLt]
  omega

theorem reference_bound (lane column : Nat) : reference lane column < 262144 := by
  unfold reference batch rowInBatch
  omega

theorem candidate_bound (lane column : Nat) : candidate lane column < 262144 := by
  unfold candidate batch rowInBatch
  omega

theorem reference_cell_zero (lane : Nat) (fit : lane < 256) :
    reference lane 0 = lane / 128 * 131072 + lane % 128 * 128 := by
  unfold reference packed batch rowInBatch
  omega

theorem candidate_cell_zero (lane : Nat) (fit : lane < 256) :
    candidate lane 0 = lane * 128 := by
  unfold candidate packed batch rowInBatch
  omega

#axiomsClean upstream_exact
#axiomsClean upstream_bound
#axiomsClean reference_bound
#axiomsClean candidate_bound
#axiomsClean reference_cell_zero
#axiomsClean candidate_cell_zero

end VeriTile.Bench.PretrainKernels.local_mla_fa4_absorb_bi_linear_o_wgrad.GradientAddresses
