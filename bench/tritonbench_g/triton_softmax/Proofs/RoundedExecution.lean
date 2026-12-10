import bench.tritonbench_g.triton_softmax.FPEquiv
import bench.tritonbench_g.triton_softmax.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
import VeriTile.Triton.Float.MaskedScatter
namespace VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton1 hiding softmax_kernel numWarps
open RawKernel
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem actual_same (M : Algebra Ext) (x y : View) (B : Nat) (s : State Ext) :
    FP.Structural.exec M (sourceOf Bool.false x y B) s=
      FP.Structural.exec M (sourceOf Bool.true x y B) s := by
  simp [sourceOf,softmax_kernel,softmax_kernel_candidateKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,
    bop,TileShape.axisDim,Option.bind,Function.comp_def,ComputeDType.eraseDType,Int.mul_comm,Nat.mul_comm]

theorem actual_runs (M : Algebra Ext) (x y : View) (B : Nat) (positive : 0<B) (s : State Ext) :
    ∃ t,FP.Structural.exec M (sourceOf Bool.false x y B) s = some t := by
  obtain ⟨k,rfl⟩:=Nat.exists_eq_succ_of_ne_zero positive.ne'
  simp [sourceOf,softmax_kernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,
    bop,TileShape.axisDim,Option.bind,Function.comp_def,ComputeDType.eraseDType]

theorem actual_frame (M : Algebra Ext) (x y : View) (B : Nat) (positive : 0<B) (s t : State Ext)
    (ran : FP.Structural.exec M (sourceOf Bool.false x y B) s=some t) (reg : RegionName) (off : Nat)
    (miss : ∀ i : Fin B,i.val<x.cols → ¬(y.region=reg ∧ y.index (s.pids 0) i.val=off)) :
    t.mem reg off=s.mem reg off := by
  obtain ⟨k,rfl⟩:=Nat.exists_eq_succ_of_ne_zero positive.ne'
  simp [sourceOf,softmax_kernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,
    bop,TileShape.axisDim,Option.bind,Function.comp_def,ComputeDType.eraseDType] at ran
  subst t
  apply State.masked_scatter_frame
  by_cases eq : reg=y.region
  · right;intro i _ hi ho
    apply miss i.1 hi
    exact ⟨eq.symm,by simpa [View.index] using ho.symm⟩
  · exact Or.inl eq

#axiomsClean actual_same
#axiomsClean actual_runs
#axiomsClean actual_frame
end
end VeriTile.Bench.Repairs.TritonSoftmax.RoundedFP
