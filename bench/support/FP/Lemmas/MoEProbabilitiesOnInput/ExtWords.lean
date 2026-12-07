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
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.Source
set_option autoImplicit false
/-! `moe_probs_on_input` on the rounded-real carrier, in the backend that never
rounds. The routing weight of every slot is `selected = 1/2 / (3 + ε) · 2.826`.
The original scales the expert output by it; the candidate scales the expert
input, which passes through the nonlinear activation. -/
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section

abbrev DotOracle := {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n]
def DotSupport (M : Algebra Ext) (dot : DotOracle) : Prop :=
  ∀ (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot a b)

abbrev extra (rest : Algebra Ext) : Algebra Ext := rest
abbrev profile (rest : Algebra Ext) : Algebra Ext := MoETopKRenorm.OnExt.profile rest

/-- The routing weight, as a real number. -/
def selected : ℝ := weightReal Bool.false

theorem selected_pos : 0 < selected := by
  simp only [selected, weightReal, Bool.false_eq_true, if_false, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin]
  norm_num

abbrev selectedWeight : Ext := weight16 Bool.false

/-- Output cell 0 of the candidate: the activation of the scaled input. -/
def candidateReal : ℝ := selected * logistic selected * selected * 1

abbrev candidateWord : Ext := Ext.fin candidateReal

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

/-! `moe_probs_on_input` on the rounded-real carrier, in the backend that never
rounds. The routing weight of every slot is `selected = 1/2 / (3 + ε) · 2.826`.
The original scales the expert output by it; the candidate scales the expert
input, which passes through the nonlinear activation. -/
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section

theorem supports (rest : Algebra Ext) : DotSupport (profile rest) (dot16 (extra rest)) :=
  fun p _ _ _ a b => dot16_available rest p a b

theorem selected_lt : selected < 1 / 2 := by
  simp only [selected, weightReal, Bool.false_eq_true, if_false, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin]
  norm_num

/-- The original's output `selected · silu(1)` differs from the candidate's. -/
theorem different : weightReal Bool.false * unit ≠ candidateReal := by
  have pos := selected_pos
  have small := selected_lt
  have one : 1 / 2 < logistic 1 := by
    have lt : (2 : ℝ) ^ (-((1:ℝ) * 1.4426950408889634)) < 1 :=
      Real.rpow_lt_one_of_one_lt_of_neg (by norm_num) (by norm_num)
    have p := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-((1:ℝ) * 1.4426950408889634))
    unfold logistic
    generalize (2 : ℝ) ^ (-((1:ℝ) * 1.4426950408889634)) = q at lt p ⊢
    rw [show (1 / 2 : ℝ) = (2 : ℝ)⁻¹ by norm_num]
    exact (inv_lt_inv₀ (by norm_num) (by linarith)).mpr (by linarith)
  have below : logistic selected < 1 := by
    have p := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-(selected * 1.4426950408889634))
    unfold logistic
    exact inv_lt_one_of_one_lt₀ (by linarith)
  have lp := logistic_pos selected
  show selected * unit ≠ candidateReal
  unfold unit candidateReal
  intro h
  nlinarith [mul_pos pos lp, mul_pos pos pos]

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

