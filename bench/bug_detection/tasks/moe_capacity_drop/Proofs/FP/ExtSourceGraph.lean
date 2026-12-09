import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtRun
import bench.bug_detection.tasks.moe_capacity_drop.IO
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 9500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem typed_io_matches :
    IO.FP.io Ext=MoETopKRenorm.OnExt.interface Ext := rfl

def invocation (rest : Algebra Ext) (candidate : Bool) : Invocation Ext where
  kernel := source candidate
  backend := profile rest
  pids := fun _=>0

theorem witness_runs (rest : Algebra Ext) :
    ScheduleSafe bounds [invocation rest Bool.false] witnessState ∧
    ScheduleSafe bounds [invocation rest Bool.true] witnessState ∧
    ∃ left right, runSchedule [invocation rest Bool.false] witnessState=some left ∧
      runSchedule [invocation rest Bool.true] witnessState=some right ∧
      left.mem "out" 2048=Cell.mk .bf16 (value16 (out16 Bool.false)) ∧
      right.mem "out" 2048=Cell.mk .bf16 (value16 zero16) := by
  have safeBounds : Bounds bounds :=
    ⟨le_of_eq bound_x.symm,le_of_eq bound_router.symm,le_of_eq bound_gate.symm,le_of_eq bound_up.symm,
      le_of_eq bound_down.symm,le_of_eq bound_shared_gate.symm,le_of_eq bound_shared_up.symm,
      le_of_eq bound_shared_down.symm,le_of_eq bound_out.symm,le_of_eq bound_route_index.symm,
      le_of_eq bound_route_score.symm,le_of_eq bound_route_prob.symm⟩
  obtain ⟨left,oldRun,oldSafe,oldWords⟩ := executions rest bounds safeBounds Bool.false
    ((invocation rest Bool.false).initial witnessState) (witness_sample (invocation rest Bool.false))
  obtain ⟨right,newRun,newSafe,newWords⟩ := executions rest bounds safeBounds Bool.true
    ((invocation rest Bool.true).initial witnessState) (witness_sample (invocation rest Bool.true))
  refine ⟨?_,?_,left,right,?_,?_,?_,?_⟩
  · rw [scheduleSafe_singleton]
    exact oldSafe
  · rw [scheduleSafe_singleton]
    exact newSafe
  · rw [runSchedule_singleton]
    exact oldRun
  · rw [runSchedule_singleton]
    exact newRun
  · exact oldWords (1 : Fin 16)
  · exact newWords (1 : Fin 16)


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
