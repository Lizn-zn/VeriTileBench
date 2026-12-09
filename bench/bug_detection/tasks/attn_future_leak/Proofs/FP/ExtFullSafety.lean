import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.ExtGenericSafety
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (head : Nat) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 32768≤bounds "q") (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 16 128 initial) :
    Safety.traceSafeList rest bounds (body fill 16 16 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  cases fill
  · exact original_body_safe rest dot supported head headBound bounds hq hk hv ho initial ready
  · exact candidate_body_safe rest dot supported head headBound bounds hq hk hv ho initial ready

theorem loop_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (bounds : RegionName → Nat)
    (hq : 32768≤bounds "q") (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported 16 128 initial) :
    Safety.rangeSafe rest bounds "head" 0 16 1 (body fill 16 16 128) initial := by
  apply Safety.rangeSafe_of_invariant rest bounds "head" 16 1 (body fill 16 16 128)
    (fun _ s=>Ready rest dot supported 16 128 s)
  · intro head bound s ready
    exact body_safe rest dot supported fill head bound bounds hq hk hv ho s ready
  · intro head bound s ready t ran
    have same : (bodyExecution rest dot supported fill 16 16 128 head (by decide) s ready).val=t :=
      Option.some.inj ((bodyExecution rest dot supported fill 16 16 128 head (by decide) s ready).property.symm.trans ran)
    rw [←same]
    exact body_ready rest dot supported fill 16 16 128 head (by decide) s ready
  · exact ready
#axiomsClean body_safe
#axiomsClean loop_safe

theorem source_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (bounds : RegionName → Nat)
    (hq : 32768≤bounds "q") (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) :
    Safety.traceSafeList rest bounds (source fill 16 16 128).surfaceBody initial := by
  rw [source_code,Safety.traceSafeList_append]
  refine ⟨?_,?_⟩
  · simp [setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
    all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]
  · intro s ran
    have same : (setupExecution rest dot supported 16 128 initial).val=s :=
      Option.some.inj ((setupExecution rest dot supported 16 128 initial).property.symm.trans ran)
    rw [←same]
    have remaining:=loop_safe rest dot supported fill bounds hq hk hv ho
      (setupExecution rest dot supported 16 128 initial).val (setup_ready rest dot supported 16 128 initial)
    rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using remaining
    · intro t ran
      simp [Safety.traceSafeList]
#axiomsClean source_safe
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt
