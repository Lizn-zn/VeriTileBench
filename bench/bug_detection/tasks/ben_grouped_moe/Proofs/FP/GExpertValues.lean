import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertModel
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GScalar
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues

/-! The expert branch on the sample input in the backend that rounds to nearest.
Every expert has gate and up weight `1` on the first hidden unit, so its
activation is `unit = 187/256` on intermediate unit 0. Its output in column 0 is
the bf16 rounding of `unit` times its down weight: `79/64` for expert 5,
`79/8192` for experts 0 and 1, and `0` for every other expert. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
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

alias sparse_sum := VeriTile.Triton.FP.MoETopKRenorm.OnExt.sparse_sum

theorem x_sparse (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) (token : Nat) (i : Fin 2048) :
    tokenInput mem token (0,i,PUnit.unit)=value16 (singleWord one16 i.val) := by
  have pos := i.isLt
  have lane : (token*2048+i.val)%2048=i.val := by omega
  simp only [tokenInput,sample.token,read_word,xWord,lane,singleWord]

theorem gate_sparse (mem : RegionName → Nat → Cell Ext) (zone : RegionName)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (gateWord off)))
    (expert : Nat) (i : Fin 2048) (j : Fin 640) :
    gateInput mem zone expert (i,j,PUnit.unit)=
      value16 (singleWord (if j.val=0 then one16 else zero16) i.val) := by
  have hi := i.isLt
  have hj := j.isLt
  have index : (expert*1310720+j.val*2048+i.val)%1310720=0 ↔ j.val=0 ∧ i.val=0 := by omega
  simp only [gateInput,atInput,read_word,gateWord,singleWord,index]
  by_cases h : i.val=0 <;> by_cases h' : j.val=0 <;> simp [h, h']

theorem down_sparse (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (expert : Nat) (j : Fin 640) :
    downInput mem expert (j,0,PUnit.unit)=value16 (singleWord (Ext.fin (downReal expert)) j.val) := by
  have hj := j.isLt
  have zero : (0 : Fin 2048).val=0 := rfl
  have index : (expert*1310720+(0 : Fin 2048).val*640+j.val)%1310720=0 ↔ j.val=0 := by
    rw [zero]; omega
  have quotient : j.val=0 → (expert*1310720+(0 : Fin 2048).val*640+j.val)/1310720=expert := by
    intro h; rw [zero, h]; omega
  simp only [downInput,sample.down,read_word,downWord,singleWord,index]
  by_cases active : j.val=0
  · simp [active, quotient active]
  · simp [active]

theorem unit8 : nearestIn f8 unit = Ext.fin unit :=
  near8 187 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])
theorem unit24 : nearestIn f24 unit = Ext.fin unit :=
  near24 187 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])

/-- Either a kept value or zero is kept. -/
theorem keep_choice (f : VeriTile.Bench.RoundedExt.Format) (c : Prop) [Decidable c] (v : ℝ) (hv : nearestIn f v = Ext.fin v) :
    nearestIn f (if c then v else 0) = Ext.fin (if c then v else 0) := by
  by_cases h : c
  · rw [if_pos h]; exact hv
  · rw [if_neg h]; exact nearestIn_zero _

/-- A product whose two factors each have a single nonzero entry, at index 0,
and whose value is kept by fp32; the result is its bf16 rounding. -/
theorem dot_single (rest : Algebra Ext) {k c : Nat} (x : Values Ext .bf16 [1,k+1])
    (m : Values Ext .bf16 [k+1,c]) (j : Fin c) (a b : ℝ)
    (hx : ∀ i : Fin (k+1), x (0,i,PUnit.unit) = singleWord (Ext.fin a) i.val)
    (hm : ∀ i : Fin (k+1), m (i,j,PUnit.unit) = singleWord (Ext.fin b) i.val)
    (r24 : nearestIn f24 (a * b) = Ext.fin (a * b)) :
    dotOutput rest x m (0,j,PUnit.unit) = nearestIn f8 (a * b) := by
  have h := dot16_first rest x m 0 j (fun i => if i.val = 0 then a else 0) (fun i => if i.val = 0 then b else 0)
    (fun i => (hx i).trans (single_fin a _)) (fun i => (hm i).trans (single_fin b _))
    (by simpa using r24) (by intro t; simp)
  simp only [Fin.val_zero, if_true] at h
  unfold dotOutput
  rw [h, back_cast16]

theorem first_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (zone : RegionName)
    (sample : SampleMemory mem)
    (atInput : ∀ off, mem zone off=Cell.mk .bf16 (value16 (gateWord off)))
    (token expert : Nat) (j : Fin 640) :
    dotOutput rest (tokenInput mem token) (gateInput mem zone expert) (0,j,PUnit.unit)=
      Ext.fin (if j.val=0 then 1 else 0) := by
  have h := dot_single rest (k := 2047) (tokenInput mem token) (gateInput mem zone expert) j 1
    (if j.val=0 then 1 else 0) (x_sparse mem sample token)
    (fun i => (gate_sparse mem zone atInput expert i j).trans (by rw [choose_fin]))
    (by rw [one_mul]; exact keep_choice f24 (j.val=0) 1 one24)
  rw [one_mul, keep_choice f8 (j.val=0) 1 one8] at h
  exact h

theorem silu_one (rest : Algebra Ext) : siluValue rest (Ext.fin 1) = Ext.fin unit := by
  obtain ⟨s, hs, r⟩ := sigmoid_one
  show back.cast none .real .bf16 (back.binary p32 .real .mul (back.cast p32 .bf16 .real (Ext.fin 1))
    (back.unary p32 .sigmoid (back.cast p32 .bf16 .real (Ext.fin 1)))) = _
  rw [back_widen, hs, back_mul, back_cast16, r]

theorem silu_zero (rest : Algebra Ext) : siluValue rest (Ext.fin 0) = Ext.fin 0 := by
  show back.cast none .real .bf16 (back.binary p32 .real .mul (back.cast p32 .bf16 .real (Ext.fin 0))
    (back.unary p32 .sigmoid (back.cast p32 .bf16 .real (Ext.fin 0)))) = _
  rw [back_widen, sigmoid_zero rest, back_mul, back_cast16, zero_mul, nearestIn_zero]

/-- The activation when gate and up projections are both `1` or both `0`. -/
theorem activation_pair (rest : Algebra Ext) (c : Prop) [Decidable c] :
    activationValue rest (Ext.fin (if c then 1 else 0)) (Ext.fin (if c then 1 else 0)) =
      Ext.fin (if c then unit else 0) := by
  by_cases h : c
  · rw [if_pos h, if_pos h]
    show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .mul (siluValue rest (Ext.fin 1)) (Ext.fin 1)) = _
    rw [silu_one, back_mul16s, mul_one, unit8, back_cast16, unit8]
  · rw [if_neg h, if_neg h]
    show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .mul (siluValue rest (Ext.fin 0)) (Ext.fin 0)) = _
    rw [silu_zero, back_mul16s, mul_zero, nearestIn_zero, back_cast16, nearestIn_zero]

theorem activation_sparse (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token expert : Nat) (j : Fin 640) :
    expertActivation rest mem token expert (0,j,PUnit.unit)=singleWord (Ext.fin unit) j.val := by
  unfold expertActivation
  rw [first_value rest mem "gate" sample sample.gate, first_value rest mem "up" sample sample.up,
    activation_pair, single_fin]

/-- The bf16 output of an expert in column 0. -/
def yReal (expert : Nat) : ℝ := if expert = 5 then 79 / 64 else if expert < 2 then 79 / 8192 else 0

theorem y_round (expert : Nat) : nearestIn f8 (unit * downReal expert) = Ext.fin (yReal expert) := by
  unfold downReal yReal
  by_cases five : expert = 5
  · simp only [five, if_true]
    have two : (2 : ℝ) ^ ((0 : ℤ) - 7) = 1 / 128 := by norm_num
    have h := near8_at 0 158 (x := unit * (27 / 16)) (by norm_num) (by norm_num)
      (by norm_num [unit]) (by norm_num [unit])
      (by rw [two, abs_lt]; constructor <;> norm_num [unit])
    rw [h, two]; norm_num
  · by_cases low : expert < 2
    · simp only [five, low, if_true, if_false]
      have two : (2 : ℝ) ^ ((-7 : ℤ) - 7) = 1 / 16384 := by norm_num
      have h := near8_at (-7) 158 (x := unit * (27 / 2048)) (by norm_num) (by norm_num)
        (by norm_num [unit]) (by norm_num [unit])
        (by rw [two, abs_lt]; constructor <;> norm_num [unit])
      rw [h, two]; norm_num
    · simp only [five, low, if_false, mul_zero]
      exact nearestIn_zero _

theorem product_kept (expert : Nat) : nearestIn f24 (unit * downReal expert) = Ext.fin (unit * downReal expert) := by
  unfold downReal
  by_cases five : expert = 5
  · simp only [five, if_true]
    exact near24 5049 (-12) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])
  · by_cases low : expert < 2
    · simp only [five, low, if_true, if_false]
      exact near24 5049 (-19) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])
    · simp only [five, low, if_false, mul_zero]
      exact nearestIn_zero _

theorem expert_word (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (token expert : Nat) :
    expertValue rest mem token expert (0,0,PUnit.unit)=Ext.fin (yReal expert) := by
  have h := dot_single rest (k := 639) (expertActivation rest mem token expert) (downInput mem expert)
    (0 : Fin 2048) unit (downReal expert)
    (activation_sparse rest mem sample token expert)
    (fun j => down_sparse mem sample expert j)
    (product_kept expert)
  unfold expertValue
  rw [h, y_round]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
