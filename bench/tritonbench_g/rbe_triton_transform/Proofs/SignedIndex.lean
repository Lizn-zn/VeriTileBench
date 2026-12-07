import bench.tritonbench_g.rbe_triton_transform.Proofs.Sources.Kernels
import VeriTile.Meta.StatementAudit
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt

namespace VeriTile.Bench.Repairs.RbeTritonTransform.SignedIndex
/-- These identities concern only exact integer address/control arithmetic. -/
theorem nat_not_negative (n : Nat) : ¬ (n : Int) < 0 := by omega
alias add_nat := VeriTile.Bench.Lemmas.IntCast.natCast_add
alias mul_nat := VeriTile.Bench.Lemmas.IntCast.natCast_mul
alias lt_nat := VeriTile.Bench.Lemmas.IntCast.natCast_lt_iff
alias twice_nat := VeriTile.Bench.Lemmas.IntCast.natCast_mul_two
theorem one_add_nat (a : Nat) : 1+(a : Int) = ((1+a : Nat) : Int) := by omega

alias ceil_nat := VeriTile.Bench.Lemmas.IntCast.ceil_div_int_eq_nat

alias mod_nat := VeriTile.Bench.Lemmas.IntCast.sub_mul_div_eq_mod

alias mod_nat_pulled := VeriTile.Bench.Lemmas.IntCast.sub_natCast_mul_div_eq_mod

theorem mod128_nat (a : Nat) :
    (a : Int)-128*((a : Int)/128) = ((a%128 : Nat) : Int) := by
  exact mod_nat a 128

theorem mod128_nat_pulled (a : Nat) :
    (a : Int)-128*((a/128 : Nat) : Int) = ((a%128 : Nat) : Int) := by
  simpa only [Int.natCast_mul] using mod_nat_pulled a 128

theorem emod128_nat (a : Nat) : (a : Int)%128 = ((a%128 : Nat) : Int) := by
  exact (Int.natCast_emod a 128).symm

#axiomsClean ceil_nat
#axiomsClean mod_nat
end VeriTile.Bench.Repairs.RbeTritonTransform.SignedIndex
