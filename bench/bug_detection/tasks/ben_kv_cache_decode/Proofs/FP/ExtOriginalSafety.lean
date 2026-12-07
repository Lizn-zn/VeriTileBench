import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericSafety
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import VeriTile.Triton.Float.StructuralSafetyLoops
namespace VeriTile.Triton.FP.KVCacheDecode.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 15000000
set_option linter.unusedSimpArgs false

theorem original_instance :
    VeriTile.Bench.BugDetection.ben_kv_cache_decode.Kernels.original.surfaceBody =
    (source Bool.false 16 32 128).surfaceBody := rfl

theorem decode_original_body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (head : Nat) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 65536≤bounds "q") (hk : 65536≤bounds "k") (hv : 65536≤bounds "v") (ho : 65536≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 32 128 initial) :
    Safety.traceSafeList rest bounds (body Bool.false 16 32 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  unfold DotSupport at supported
  simp [body,VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt.originalBody,originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,integralFloorDiv,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    change (head*32+i.val)*128+j.val < bounds "q"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*32+j.val)*128+i.val < bounds "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*32+i.val)*128+j.val < bounds "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (i.val*16+head)*128+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega
#axiomsClean decode_original_body_safe
theorem decode_original_loop_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (bounds : RegionName → Nat)
    (hq : 65536≤bounds "q") (hk : 65536≤bounds "k") (hv : 65536≤bounds "v") (ho : 65536≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 32 128 initial) :
    Safety.rangeSafe rest bounds "head" 0 16 1 (body Bool.false 16 32 128) initial := by
  apply Safety.rangeSafe_of_invariant rest bounds "head" 16 1 (body Bool.false 16 32 128)
    (fun _ s=>Ready rest dot supported 32 128 s)
  · intro head bound s ready
    exact decode_original_body_safe rest dot supported head bound bounds hq hk hv ho s ready
  · intro head bound s ready t ran
    have same : (bodyExecution rest dot supported Bool.false 16 32 128 head (by decide) s ready).val=t :=
      Option.some.inj ((bodyExecution rest dot supported Bool.false 16 32 128 head (by decide) s ready).property.symm.trans ran)
    rw [←same]
    exact body_ready rest dot supported Bool.false 16 32 128 head (by decide) s ready
  · exact ready
#axiomsClean decode_original_loop_safe

theorem decode_original_safety (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (bounds : RegionName → Nat)
    (hq : 65536≤bounds "q") (hk : 65536≤bounds "k") (hv : 65536≤bounds "v") (ho : 65536≤bounds "out")
    (initial : State Ext) :
    Safety.traceSafeList rest bounds (source Bool.false 16 32 128).surfaceBody initial := by
  rw [source_code,Safety.traceSafeList_append]
  refine ⟨?_,?_⟩
  · simp [setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
    all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]
  · intro s ran
    have same : (setupExecution rest dot supported 32 128 initial).val=s :=
      Option.some.inj ((setupExecution rest dot supported 32 128 initial).property.symm.trans ran)
    rw [←same]
    have remaining:=decode_original_loop_safe rest dot supported bounds hq hk hv ho
      (setupExecution rest dot supported 32 128 initial).val (setup_ready rest dot supported 32 128 initial)
    rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using remaining
    · intro t ran
      simp [Safety.traceSafeList]
#axiomsClean decode_original_safety

end
end VeriTile.Triton.FP.KVCacheDecode.OnExt
