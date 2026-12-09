import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! The expert branch on the sample input in the backend that never rounds.
Only expert 0 has nonzero weights, each `1` on the first hidden unit, so its
output in column 0 is the activation `unit = silu(1)` and every other expert
contributes `0`. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 6300000
set_option linter.unusedSimpArgs false

theorem single_fin (w : ℝ) (off : Nat) :
    singleWord (Ext.fin w) off = Ext.fin (if off = 0 then w else 0) := by
  unfold singleWord; split_ifs <;> rfl

theorem choose_fin (c : Prop) [Decidable c] (a b : ℝ) :
    (if c then Ext.fin a else Ext.fin b) = Ext.fin (if c then a else b) := by
  split_ifs <;> rfl

theorem sparse_sum (k : Nat) (pos : 0 < k) (a b : ℝ) :
    ∑ i : Fin k, (if i.val = 0 then a else 0) * (if i.val = 0 then b else 0) = a * b := by
  rw [Finset.sum_eq_single (⟨0, pos⟩ : Fin k)]
  · simp
  · intro i _ h
    have : i.val ≠ 0 := fun e => h (Fin.ext e)
    simp [this]
  · intro h; exact absurd (Finset.mem_univ _) h

theorem x_sparse (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) (token : Nat) (i : Fin 2048) :
    tokenInput mem token (0,i,PUnit.unit)=value16 (singleWord one16 i.val) := by
  have pos := i.isLt
  have lane : (token*2048+i.val)%2048=i.val := by omega
  simp only [tokenInput,sample.token,read_word,xWord,lane,singleWord]

theorem gate_sparse (mem : RegionName → Nat → Cell Ext) (zone : RegionName) (sampleWord : Ext)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (singleWord sampleWord off)))
    (slot : Nat) (i : Fin 2048) (j : Fin 640) :
    gateInput mem zone slot (i,j,PUnit.unit)=
      value16 (singleWord (if slot=0 ∧ j.val=0 then sampleWord else zero16) i.val) := by
  have index : (slot*1310720+j.val*2048+i.val=0) ↔ (slot=0 ∧ j.val=0) ∧ i.val=0 := by omega
  simp only [gateInput,atInput,read_word,singleWord,index]
  by_cases h : i.val=0 <;> simp [h]

theorem down_sparse (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (slot : Nat) (j : Fin 640) :
    downInput mem slot (j,0,PUnit.unit)=value16 (singleWord (if slot=0 then one16 else zero16) j.val) := by
  have index : slot*1310720+(0 : Fin 2048).val*640+j.val=0 ↔ slot=0 ∧ j.val=0 := by
    have zero : (0 : Fin 2048).val=0 := rfl
    rw [zero,Nat.zero_mul,Nat.add_zero]
    omega
  simp only [downInput,sample.down,read_word,singleWord,index]
  by_cases active : j.val=0 <;> simp [active]

/-- A product whose two factors each have a single nonzero entry, at index 0. -/
theorem dot_single (rest : Algebra Ext) {k c : Nat} (pos : 0 < k) (x : Values Ext .bf16 [1,k])
    (m : Values Ext .bf16 [k,c]) (j : Fin c) (a b : ℝ)
    (hx : ∀ i : Fin k, x (0,i,PUnit.unit) = singleWord (Ext.fin a) i.val)
    (hm : ∀ i : Fin k, m (i,j,PUnit.unit) = singleWord (Ext.fin b) i.val) :
    dotOutput rest x m (0,j,PUnit.unit) = Ext.fin (a * b) := by
  have h := dot16_fin rest x m 0 j (fun i => if i.val = 0 then a else 0) (fun i => if i.val = 0 then b else 0)
    (fun i => (hx i).trans (single_fin a _)) (fun i => (hm i).trans (single_fin b _))
  rw [sparse_sum k pos] at h
  unfold dotOutput
  rw [h]
  exact back_cast _ _ _ _

theorem first_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (zone : RegionName)
    (sample : SampleMemory mem)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (singleWord one16 off)))
    (token slot : Nat) (j : Fin 640) :
    dotOutput rest (tokenInput mem token) (gateInput mem zone slot) (0,j,PUnit.unit)=
      Ext.fin (if slot=0 ∧ j.val=0 then 1 else 0) := by
  have h := dot_single rest (by decide) (tokenInput mem token) (gateInput mem zone slot) j 1
    (if slot=0 ∧ j.val=0 then 1 else 0) (x_sparse mem sample token)
    (fun i => (gate_sparse mem zone one16 atInput slot i j).trans (by rw [choose_fin]))
  rw [one_mul] at h
  exact h

/-- The logistic function as the backend computes it at fp32. -/
def logistic (x : ℝ) : ℝ := (1 + (2 : ℝ) ^ (-(x * 1.4426950408889634)))⁻¹

theorem logistic_pos (x : ℝ) : 0 < logistic x := by
  have := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-(x * 1.4426950408889634))
  unfold logistic; positivity

theorem activation_fin (rest : Algebra Ext) (g u : ℝ) :
    activationValue rest (Ext.fin g) (Ext.fin u) = Ext.fin (g * logistic g * u) := by
  simp only [activationValue, siluValue, back_cast, back_sigmoid, back_mul, logistic]

/-- The output of expert 0 in column 0. -/
def unit : ℝ := 1 * logistic 1 * 1

theorem unit_pos : 0 < unit := by
  have := logistic_pos 1
  unfold unit; positivity

theorem activation_sparse (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token slot : Nat) (j : Fin 640) :
    expertActivation rest mem token slot (0,j,PUnit.unit)=
      singleWord (Ext.fin (if slot=0 then unit else 0)) j.val := by
  unfold expertActivation
  rw [first_value rest mem "gate" sample sample.gate, first_value rest mem "up" sample sample.up,
    activation_fin, single_fin]
  by_cases hs : slot = 0 <;> by_cases hj : j.val = 0 <;> simp [hs, hj, unit]

theorem expert_word (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token slot : Nat) :
    expertValue rest mem token slot (0,0,PUnit.unit)=Ext.fin (if slot=0 then unit else 0) := by
  have h := dot_single rest (by decide) (expertActivation rest mem token slot) (downInput mem slot)
    (0 : Fin 2048) (if slot=0 then unit else 0) (if slot=0 then 1 else 0)
    (activation_sparse rest mem sample token slot)
    (fun j => (down_sparse mem sample slot j).trans (by rw [choose_fin]))
  unfold expertValue
  rw [h]
  by_cases hs : slot = 0 <;> simp [hs]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

