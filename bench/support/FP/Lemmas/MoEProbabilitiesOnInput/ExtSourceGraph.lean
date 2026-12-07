import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtRun
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.Reference
import bench.support.FP.Lemmas.MoETopKRenorm.Reference
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtWords
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.Reference
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 9500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem typed_io_matches :
    VeriTile.Triton.FP.MoETopKRenorm.Reference.IO.FP.io Ext=MoETopKRenorm.OnExt.interface Ext := rfl

def invocation (rest : Algebra Ext) (candidate : Bool) : Invocation Ext where
  kernel := if candidate then Kernels.candidate else Kernels.original
  backend := profile rest
  pids := fun _=>0

theorem executions (rest : Algebra Ext) :
    ScheduleSafe bounds [invocation rest Bool.false] witnessState ∧
    ScheduleSafe bounds [invocation rest Bool.true] witnessState ∧
    ∃ left right, runSchedule [invocation rest Bool.false] witnessState=some left ∧
      runSchedule [invocation rest Bool.true] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.false)) ∧
      right.mem "out" 0=Cell.mk .bf16 (value16 candidateWord) := by
  have first : invocation rest Bool.false=MoETopKRenorm.OnExt.job (extra rest) Bool.false := by
    unfold invocation
    rw [if_neg (by decide : Bool.false≠Bool.true),reference_source]
    rfl
  obtain ⟨oldSafe,_,left,_,oldRun,_,oldWord,_⟩ := MoETopKRenorm.OnExt.executions (extra rest)
  let seed := (invocation rest Bool.true).initial witnessState
  have inputs := witness_sample (invocation rest Bool.true)
  have safeBounds : Bounds bounds :=
    ⟨le_of_eq bound_x.symm,le_of_eq bound_router.symm,le_of_eq bound_gate.symm,le_of_eq bound_up.symm,
      le_of_eq bound_down.symm,le_of_eq bound_shared_gate.symm,le_of_eq bound_shared_up.symm,
      le_of_eq bound_shared_down.symm,le_of_eq bound_out.symm,le_of_eq bound_route_index.symm,
      le_of_eq bound_route_score.symm,le_of_eq bound_route_prob.symm⟩
  obtain ⟨right,newRun,newSafe,newWord⟩ := candidate_run rest bounds safeBounds seed inputs
  refine ⟨?_,?_,left,right,?_,?_,oldWord,newWord⟩
  · rw [first]
    exact oldSafe
  · rw [scheduleSafe_singleton]
    exact newSafe
  · rw [first]
    exact oldRun
  · rw [runSchedule_singleton]
    exact newRun


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
