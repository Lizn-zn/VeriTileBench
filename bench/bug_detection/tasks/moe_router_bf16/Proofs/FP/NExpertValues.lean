import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
set_option autoImplicit false
/-! The expert branch on the sample input in the backend that rounds to nearest.
Only expert 0 has nonzero weights, each `1` on the first hidden unit, so its
output in column 0 is the bf16 activation `unit = 187/256` and every other expert
contributes `0`. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 6300000
set_option linter.unusedSimpArgs false

alias sparse_sum := VeriTile.Triton.FP.MoETopKRenorm.OnExt.sparse_sum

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

theorem unit24 : nearestIn f24 unit = Ext.fin unit :=
  near24 187 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])

/-- A product whose two factors each have a single nonzero entry, at index 0,
and whose value is kept by fp32 and by bf16. -/
theorem dot_single (rest : Algebra Ext) {k c : Nat} (x : Values Ext .bf16 [1,k+1])
    (m : Values Ext .bf16 [k+1,c]) (j : Fin c) (a b : ℝ)
    (hx : ∀ i : Fin (k+1), x (0,i,PUnit.unit) = singleWord (Ext.fin a) i.val)
    (hm : ∀ i : Fin (k+1), m (i,j,PUnit.unit) = singleWord (Ext.fin b) i.val)
    (r24 : nearestIn f24 (a * b) = Ext.fin (a * b)) (r8 : nearestIn f8 (a * b) = Ext.fin (a * b)) :
    dotOutput rest x m (0,j,PUnit.unit) = Ext.fin (a * b) := by
  have h := dot16_first rest x m 0 j (fun i => if i.val = 0 then a else 0) (fun i => if i.val = 0 then b else 0)
    (fun i => (hx i).trans (single_fin a _)) (fun i => (hm i).trans (single_fin b _))
    (by simpa using r24) (by intro t; simp)
  simp only [Fin.val_zero, if_true] at h
  unfold dotOutput
  rw [h, back_cast16, r8]

theorem first_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (zone : RegionName)
    (sample : SampleMemory mem)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (singleWord one16 off)))
    (token slot : Nat) (j : Fin 640) :
    dotOutput rest (tokenInput mem token) (gateInput mem zone slot) (0,j,PUnit.unit)=
      Ext.fin (if slot=0 ∧ j.val=0 then 1 else 0) := by
  have h := dot_single rest (k := 2047) (tokenInput mem token) (gateInput mem zone slot) j 1
    (if slot=0 ∧ j.val=0 then 1 else 0) (x_sparse mem sample token)
    (fun i => (gate_sparse mem zone one16 atInput slot i j).trans (by rw [choose_fin]))
    (by rw [one_mul]; exact keep_choice f24 (slot=0 ∧ j.val=0) 1 one24)
    (by rw [one_mul]; exact keep_choice f8 (slot=0 ∧ j.val=0) 1 one8)
  rw [one_mul] at h
  exact h

theorem activation_sparse (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token slot : Nat) (j : Fin 640) :
    expertActivation rest mem token slot (0,j,PUnit.unit)=
      singleWord (Ext.fin (if slot=0 then unit else 0)) j.val := by
  unfold expertActivation
  rw [first_value rest mem "gate" sample sample.gate, first_value rest mem "up" sample sample.up,
    activation_pair, single_fin]
  by_cases hs : slot = 0 <;> by_cases hj : j.val = 0 <;> simp [hs, hj]

theorem expert_word (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token slot : Nat) :
    expertValue rest mem token slot (0,0,PUnit.unit)=Ext.fin (if slot=0 then unit else 0) := by
  have kept (f : VeriTile.Bench.RoundedExt.Format) (hv : nearestIn f unit = Ext.fin unit) :
      nearestIn f ((if slot=0 then unit else 0) * (if slot=0 then 1 else 0)) =
        Ext.fin ((if slot=0 then unit else 0) * (if slot=0 then 1 else 0)) := by
    by_cases hs : slot = 0
    · simp only [hs, if_true, mul_one]; exact hv
    · simp only [hs, if_false, mul_zero]; exact nearestIn_zero _
  have h := dot_single rest (k := 639) (expertActivation rest mem token slot) (downInput mem slot)
    (0 : Fin 2048) (if slot=0 then unit else 0) (if slot=0 then 1 else 0)
    (activation_sparse rest mem sample token slot)
    (fun j => (down_sparse mem sample slot j).trans (by rw [choose_fin]))
    (kept _ unit24) (kept _ unit8)
  unfold expertValue
  rw [h]
  by_cases hs : slot = 0 <;> simp [hs]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

