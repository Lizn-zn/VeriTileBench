import bench.tritonbench_g.fast_layernorm.FPEquiv
import bench.tritonbench_g.fast_layernorm.Proofs.IOPair
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelMemory KernelRows Safety
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem forward (M : Algebra Ext) (N B : Nat) (eps : ℝ) (bias : Bool)
    (u : State Ext) (bounds : RegionName → Nat)
    (hx : ∀ j : Fin B,j.val<N → u.pids 0*N+j.val<bounds "x")
    (hw : ∀ j : Fin B,j.val<N → j.val<bounds "w")
    (hb : bias=Bool.true → ∀ j : Fin B,j.val<N → j.val<bounds "b")
    (hy : ∀ j : Fin B,j.val<N → u.pids 0*N+j.val<bounds "y")
    (hr : u.pids 0<bounds "r") (hm : u.pids 0<bounds "mu") :
    TraceSafe M bounds (forwardKernel "y" "x" "w" "b" "r" "mu" N B eps bias) u := by
  cases bias
  all_goals
    simp [TraceSafe,forwardKernel,layernorm_forwardKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ScalarArgument.fp32,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      ComputeDType.eraseDType,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,
      FP.Structural.store,TileShape.axisDim,TileShape.eraseAxis,TileShape.insertAxisIndex,
      ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,
      hx,hw,hb,hy,hr,hm]
  · exact ⟨hx,hw,hy⟩
  · exact ⟨hx,hw,hb rfl,hy⟩

theorem backward (M : Algebra Ext) (N B : Nat) (u : State Ext) (bounds : RegionName → Nat)
    (hx : ∀ j : Fin B,j.val<N → u.pids 0*N+j.val<bounds "x")
    (hdy : ∀ j : Fin B,j.val<N → u.pids 0*N+j.val<bounds "dy")
    (hw : ∀ j : Fin B,j.val<N → j.val<bounds "w")
    (hdx : ∀ j : Fin B,j.val<N → u.pids 0*N+j.val<bounds "dx")
    (hr : u.pids 0<bounds "r") (hm : u.pids 0<bounds "mu") :
    TraceSafe M bounds (backwardKernel "dx" "dy" "x" "w" "r" "mu" N B) u := by
  simp [TraceSafe,backwardKernel,layernorm_backwardKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    ComputeDType.eraseDType,
    numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,
    FP.Structural.store,TileShape.axisDim,TileShape.eraseAxis,TileShape.insertAxisIndex,
    ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,
    hx,hdy,hw,hdx,hr,hm]
  exact ⟨hdy,hx,hw,hdx⟩

#axiomsClean forward
#axiomsClean backward
end
end VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
