import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Rounded.Exact
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtLoads
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtProjection
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtStore
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtValues
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtWords
import bench.support.FP.Lemmas.MoETopKRenorm.Choice
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertAlgebra
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbability
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Probability
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.RouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.RouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
import bench.support.FP.Lemmas.MoETopKRenorm.SharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (emptyLoop)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def expectedBefore (slot : Nat) : Ext := if slot=0 then zero16 else candidateWord

open VeriTile.Bench.RoundedExt.Exact in
theorem update_word (rest : Algebra Ext) (s : State Ext)
    (sample : SampleMemory s.mem) (token slot : Nat) (w : Probability s token slot)
    (old : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedBefore slot))) :
    let d := downState (profile rest) (dot16 (extra rest)) s token slot
    let delta := inputDelta (profile rest) (dot16 (extra rest)) s token slot
    storeValues (profile rest) d token delta (0,0,PUnit.unit)=value16 candidateWord := by
  have same : (downState (profile rest) (dot16 (extra rest)) s token slot).mem=s.mem := rfl
  have off : token*2048+(0:Fin 2048).val=token*2048 := by rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
  dsimp only
  simp only [storeValues,combineTiles,previousTile,MoETopKRenorm.OnExt.expertOffset,same,off,old,read_word,
    delta_word rest s sample token slot w,expectedBefore]
  by_cases h : slot=0
  · simp only [h,if_true,back_add,back_cast,zero_add]
  · simp only [h,if_false,back_add,back_cast,add_zero]

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem preserve_x (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat) :
    (stored M (downState M dot s token slot) token (inputDelta M dot s token slot)).regs .bf16 [16,2048] "x"=
      s.regs .bf16 [16,2048] "x" := by
  simp [stored,writeRow,registersForStore,downState,projectDownState,activated,projected,expertPointwiseState,
    expertDotsState,projectedInputs,picked,State.setReg,State.scatter_regs]

theorem preserve_token (M : Algebra Ext) (dot : DotOracle) (s : State Ext) (token slot : Nat)
    (old : s.regs .nat [] "token"=some (fun _=>token)) :
    (stored M (downState M dot s token slot) token (inputDelta M dot s token slot)).regs .nat [] "token"=
      some (fun _=>token) := by
  simp [stored,writeRow,registersForStore,down_token M dot s token slot old,State.setReg,State.scatter_regs]

attribute [local irreducible] stored writeRow in
theorem expert_step (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : DispatchReady Bool.false s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (old : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedBefore slot))) :
    ∃ t, run (profile rest) slots (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList (profile rest) b slots (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady Bool.false t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedBefore (slot+1))) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  let M := profile rest
  let dot : DotOracle := dot16 (extra rest)
  let good := dot16_available (extra rest)
  let input : Dispatch s token slot :=
    ⟨tokenReg,ready.shared.axes,ready.routed.index ⟨token,tokenInside⟩ slot slotInside⟩
  let first := picked M s token slot
  let mid := projectedInputs first slot
  let active := activated M dot s token slot
  let down := downState M dot s token slot
  let delta := inputDelta M dot s token slot
  let last := stored M down token delta
  have axes1 := picked_axes M s token slot input
  have axes4 := down_axes M dot s token slot ready.shared.axes
  have expert : first.regs .nat [] "expert"=some (fun _=>slot) := rfl
  have same : down.mem=s.mem := rfl
  have frame (r : RegionName) (i : Nat) (outside : r≠"out" ∨ ∀ c : Fin 2048, i≠token*2048+c.val) :
      last.mem r i=s.mem r i :=
    (row_frame M down token delta r i outside).trans (congrFun (congrFun same r) i)
  have w : Probability s token slot := ready.probability ⟨token,tokenInside⟩ ⟨slot,slotInside⟩
  have word := row_result M down token delta (0:Fin 2048)
  simp only [show (0:Fin 2048).val=0 by rfl,Nat.add_zero] at word
  have result := word.trans (congrArg (Cell.mk .bf16) (update_word rest s ready.sample token slot w old))
  have sameInput : xValues last.mem=xValues s.mem := by
    funext i
    exact congrArg (Cell.read .bf16) (frame "x" (i.1.val*2048+i.2.1.val) (Or.inl (by decide)))
  have x : last.regs .bf16 [16,2048] "x"=some (xValues last.mem) :=
    (preserve_x M dot s token slot).trans (ready.shared.input.trans (congrArg some sameInput.symm))
  have surviving : DispatchReady Bool.false last := by
    constructor
    · exact ⟨row_regs M down token delta axes4,x⟩
    · exact preserve_sample s.mem last.mem ready.sample (fun r i out _ _ _=>frame r i (Or.inl out))
    · constructor
      · intro i j le
        exact (frame "route_index" _ (Or.inl (by decide))).trans (ready.routed.index i j le)
      · intro i j le
        exact (frame "route_score" _ (Or.inl (by decide))).trans (ready.routed.score i j le)
    · intro i j
      exact (frame "route_prob" _ (Or.inl (by decide))).trans (ready.probability i j)
  refine ⟨last,?_,?_,surviving,preserve_token M dot s token slot tokenReg,?_,frame⟩
  · rw [slots_code]
    exact append_run _ _ _ _ _ _ (pick_run M s token slot input)
      (append_run _ _ _ _ _ _ (weights_run M first slot axes1 expert)
        (append_run _ _ _ _ _ _ (run_activation M dot good s token slot)
          (append_run _ _ _ _ _ _ (run_down M dot good s token slot ready.shared.axes)
            (row_run M down token delta axes4.hidden (down_token M dot s token slot tokenReg) (down_delta M dot s token slot)))))
  · rw [slots_code]
    refine append_safe _ _ _ _ _ _ (pick_run M s token slot input)
      (pick_safe M s token slot input tokenInside slotInside b valid.index valid.probability valid.token) ?_
    refine append_safe _ _ _ _ _ _ (weights_run M first slot axes1 expert)
      (weights_safe M first slot slotInside axes1 expert b valid.gate valid.up) ?_
    refine append_safe _ _ _ _ _ _ (run_activation M dot good s token slot) (activation_safe M b mid) ?_
    exact append_safe _ _ _ _ _ _ (run_down M dot good s token slot ready.shared.axes)
      (down_safe M dot good b s token slot slotInside valid.down ready.shared.axes)
      (row_safe M down token tokenInside b valid.output delta axes4.hidden (down_token M dot s token slot tokenReg)
        (down_delta M dot s token slot))
  · have nonzero : slot+1≠0 := Nat.succ_ne_zero slot
    simpa only [expectedBefore,nonzero,if_false] using result


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

