import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtRun
import bench.bug_detection.tasks.moe_router_softmax_swap.IO

/-! The sample input of `moe_topk_renorm_skipped` (zero router) run through both
routing-score variants. -/
namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 15000000

theorem payload_of_sample (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem) : Payload mem := by
  refine preserve_sample mem (withoutRouter mem) sample ?_
  intro r i _ _ _ _
  by_cases h : r = "router"
  · subst h
    simp only [withoutRouter, if_true]
    exact (sample.router i).symm
  · simp only [withoutRouter, h, if_false]

def job (rest : Algebra Ext) (candidate : Bool) : Invocation Ext :=
  {kernel:=kernel candidate,backend:=model rest,pids:=fun _=>0}

theorem executions (rest : Algebra Ext) :
    ScheduleSafe bounds [job rest Bool.false] witnessState ∧
    ScheduleSafe bounds [job rest Bool.true] witnessState ∧
    ∃ left right, runSchedule [job rest Bool.false] witnessState=some left ∧
      runSchedule [job rest Bool.true] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (outWord Bool.false) ∧
      right.mem "out" 0=Cell.mk .bf16 (outWord Bool.true) := by
  let seed := (job rest Bool.false).initial witnessState
  have sample := witness_sample (job rest Bool.false)
  have inputs : Payload seed.mem := payload_of_sample _ sample
  have router : ∀ i, seed.mem "router" i=Cell.mk .real (value32 (routerWord i)) := sample.router
  have accesses : Bounds bounds :=
    ⟨le_of_eq bound_x.symm,le_of_eq bound_router.symm,le_of_eq bound_gate.symm,le_of_eq bound_up.symm,
      le_of_eq bound_down.symm,le_of_eq bound_shared_gate.symm,le_of_eq bound_shared_up.symm,
      le_of_eq bound_shared_down.symm,le_of_eq bound_out.symm,le_of_eq bound_route_index.symm,
      le_of_eq bound_route_score.symm,le_of_eq bound_route_prob.symm⟩
  obtain ⟨left,oldRun,oldSafe,oldWord⟩ := run_source rest Bool.false bounds accesses seed inputs router
  obtain ⟨right,newRun,newSafe,newWord⟩ := run_source rest Bool.true bounds accesses seed inputs router
  refine ⟨?_,?_,left,right,?_,?_,oldWord,newWord⟩
  · rw [scheduleSafe_singleton]; exact oldSafe
  · rw [scheduleSafe_singleton]; exact newSafe
  · rw [runSchedule_singleton]; exact oldRun
  · rw [runSchedule_singleton]; exact newRun

end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
