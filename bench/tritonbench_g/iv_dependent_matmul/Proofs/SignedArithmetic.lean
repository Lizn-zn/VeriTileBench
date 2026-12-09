import bench.tritonbench_g.iv_dependent_matmul.Proofs.Sources.Mathematical_FPReference
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt

namespace VeriTile.Bench.TritonBenchG.IvDependentMatmul.SourceArithmetic
open VeriTile.Triton FP.Structural

/-- These identities concern only exact integer address/control arithmetic. -/
theorem nat_not_negative (n : Nat) : ¬ (n : Int) < 0 := by omega
alias add_nat := VeriTile.Bench.Lemmas.IntCast.natCast_add
alias mul_nat := VeriTile.Bench.Lemmas.IntCast.natCast_mul

alias ceil_nat := VeriTile.Bench.Lemmas.IntCast.ceil_div_int_eq_nat

alias mod_nat := VeriTile.Bench.Lemmas.IntCast.sub_mul_div_eq_mod

alias mod_nat_pulled := VeriTile.Bench.Lemmas.IntCast.sub_natCast_mul_div_eq_mod

theorem mask_nat (lane inner cur width : Nat) :
    (lane : Int) < (inner : Int)-(cur : Int)*(width : Int) ↔ lane < inner-cur*width := by
  rw [mul_nat]
  omega

theorem exec_surface {α : Type} [Inhabited α] (M : Algebra α) (k : ComputeKernel) (s : State α) :
    FP.Structural.exec M k s = run M k.surfaceBody s := by
  cases k
  rfl

theorem stopOp_eval {α : Type} [Inhabited α] (M : Algebra α)
    (p : FPValue.Parameters) (s : State α) :
    FP.Structural.evalOp M none (FPValue.stopOp p) s =
      some (fun _ => (((p.inner+p.blockInner-1)/p.blockInner : Nat) : Int)) := by
  simp [FPValue.stopOp,FPValue.source,FPValue.typed,FPValue.commonView,
    VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.preLoadSource,
    VeriTile.Bench.Repairs.IvDependentMatmulDotShape.Kernel.iv_dependent_matmul_kernel_i64Kernel,
    ComputeKernel.surfaceBody,evalOp_unfold,numeric,bop,natLt,numericLt,
    integralFloorDiv,integralMod,Option.bind,ceil_nat]

theorem loop_run {α : Type} [Inhabited α] (M : Algebra α) (p : FPValue.Parameters)
    (code : List ComputeStmt) (s : State α) :
    run M [ComputeStmt.forRangeInt "k" (.constInt 0) (FPValue.stopOp p) (.constNat 1) code] s =
      FP.Structural.rangeInt M "k" 0 (((p.inner+p.blockInner-1)/p.blockInner : Nat) : Int) 1 code s := by
  simp only [run,step,stopOp_eval M p s,evalOp_unfold,bind,pure,Option.bind]
  cases FP.Structural.rangeInt M "k" 0 (((p.inner+p.blockInner-1)/p.blockInner : Nat) : Int) 1 code s <;> rfl

#axiomsClean ceil_nat
#axiomsClean mask_nat
end VeriTile.Bench.TritonBenchG.IvDependentMatmul.SourceArithmetic
