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
/-! The candidate's expert branch on the sample input in the backend that never
rounds: the token input is scaled by the routing weight before the gate and up
projections, so expert 0 contributes `candidateReal` to column 0. -/
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 6800000
set_option linter.unusedSimpArgs false

def Probability (s : State Ext) (token slot : Nat) : Prop :=
  s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 selectedWeight)

theorem weighted_row (rest : Algebra Ext) (s : State Ext)
    (sample : SampleMemory s.mem) (token slot : Nat) (p : Probability s token slot) (i : Fin 2048) :
    weightedInput (profile rest) s token slot (0,i,PUnit.unit)=singleWord (Ext.fin selected) i.val := by
  have w : weightAt s token slot=Ext.fin selected := by
    unfold weightAt
    rw [p,read_word]
    rfl
  simp only [weightedInput,w,x_sparse s.mem sample,single_fin,back_mul,back_cast]
  by_cases h : i.val=0 <;> simp [h]

theorem first_tile (rest : Algebra Ext) (s : State Ext) (sample : SampleMemory s.mem)
    (token slot : Nat) (p : Probability s token slot) (zone : RegionName)
    (atInput : ∀ off, s.mem zone off=Cell.mk .bf16 (value16 (singleWord one16 off))) (j : Fin 640) :
    castDot (profile rest) (dot16 (extra rest)) (weightedInput (profile rest) s token slot)
      (gateInput s.mem zone slot) (0,j,PUnit.unit)=
      Ext.fin (if slot=0 ∧ j.val=0 then selected else 0) := by
  have h := dot_single rest (by decide) (weightedInput (profile rest) s token slot)
    (gateInput s.mem zone slot) j selected (if slot=0 ∧ j.val=0 then 1 else 0)
    (weighted_row rest s sample token slot p)
    (fun i => (gate_sparse s.mem zone one16 atInput slot i j).trans (by rw [choose_fin]))
  show dotOutput rest _ _ _ = _
  rw [h]
  by_cases a : slot=0 ∧ j.val=0 <;> simp [a]

theorem activationWith_fin (g u : ℝ) :
    activationWith back (Ext.fin g) (Ext.fin u) = Ext.fin (g * logistic g * u) := by
  simp only [activationWith, siluWith, back_cast, back_sigmoid, back_mul, logistic]

/-- The activation of expert 0 on the scaled input. -/
def activatedReal : ℝ := selected * logistic selected * selected

theorem sparse_activation (rest : Algebra Ext) (s : State Ext) (sample : SampleMemory s.mem)
    (token slot : Nat) (p : Probability s token slot) (j : Fin 640) :
    inputActivation (profile rest) (dot16 (extra rest)) s token slot (0,j,PUnit.unit)=
      singleWord (Ext.fin (if slot=0 then activatedReal else 0)) j.val := by
  unfold inputActivation gateTile upTile
  rw [first_tile rest s sample token slot p "gate" sample.gate,
    first_tile rest s sample token slot p "up" sample.up, activationWith_fin, single_fin]
  by_cases hs : slot = 0 <;> by_cases hj : j.val = 0 <;> simp [hs, hj, activatedReal]

theorem delta_word (rest : Algebra Ext) (s : State Ext) (sample : SampleMemory s.mem)
    (token slot : Nat) (p : Probability s token slot) :
    inputDelta (profile rest) (dot16 (extra rest)) s token slot (0,0,PUnit.unit)=
      Ext.fin (if slot=0 then candidateReal else 0) := by
  have h := dot_single rest (by decide) (inputActivation (profile rest) (dot16 (extra rest)) s token slot)
    (downInput s.mem slot) (0 : Fin 2048) (if slot=0 then activatedReal else 0) (if slot=0 then 1 else 0)
    (sparse_activation rest s sample token slot p)
    (fun j => (down_sparse s.mem sample slot j).trans (by rw [choose_fin]))
  show dotOutput rest _ _ _ = _
  rw [h]
  by_cases hs : slot = 0 <;> simp [hs, candidateReal, activatedReal]

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

