import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtModel
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded

/-! Values of the original kernel on the witness memory, in the backend that
keeps fp32 arithmetic exact and rounds everything else to nearest. Queries and
keys are zero and the value at key 0 is `65/128` in every lane, so query row 2
weighs keys 0, 1 and 2 equally. The original stores the probability `1/3` as
the bf16 value `171/512` before the product with the values, and writes
`87/512`. -/
namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (c roundP_at)
noncomputable section
set_option maxRecDepth 17500
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The value stored at key 0. -/
def aV : ℝ := 65 / 128

def valueWord (key : Nat) : ℝ := if key=0 then aV else 0

structure SampleMemory (mem : RegionName → Nat → Cell Ext) : Prop where
  q : ∀ n, mem "q" n=Cell.mk .bf16 (Ext.fin 0)
  k : ∀ n, mem "k" n=Cell.mk .bf16 (Ext.fin 0)
  v : ∀ n, mem "v" n=Cell.mk .bf16 (Ext.fin (valueWord (n/128%64)))

/-- What the original writes at row 2, lane 0 of head 0. -/
abbrev materializedCell : Cell Ext := Cell.mk .bf16 (Ext.fin (87/512))

abbrev selectedRow : Fin 64 := 2

theorem value_input (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (head : Nat) (row : Fin 64) (col : Fin 128) :
    OnExt.vValues mem 64 128 head (row,col,PUnit.unit)=Ext.fin (valueWord row.val) := by
  have j := col.isLt
  have k := row.isLt
  have exactIndex : ((head*64+row.val)*128+col.val)/128%64=row.val := by omega
  simp only [OnExt.vValues,sample.v,read_written,exactIndex]

theorem scale_c (rest : Algebra Ext) :
    OnExt.scale (profile rest) (dot16 rest) (dot16_available rest)=Ext.fin c := by
  simp only [OnExt.scale, profile, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]
  rfl

alias round0 := VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.single_zero

/-- Any product of a zero query row with a key tile is zero. -/
theorem zero_product (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (head : Nat) {n : Nat} (b : Values Ext .bf16 [128,n]) (hb : ∀ t j, b (t,j,PUnit.unit)=Ext.fin 0)
    (row : Fin 64) (key : Fin n) :
    dot16 rest (OnExt.qValues mem 64 128 head) b (row,key,PUnit.unit)=Ext.fin 0 :=
  dot_zero _ _ row key (fun _=>0) (fun _=>0)
    (fun t=>by simp only [OnExt.qValues,sample.q,read_written])
    (fun t=>hb t key) (fun _=>by norm_num)

def logit (row key : Nat) : Ext := if row<key then Ext.negInf else Ext.fin 0

theorem original_score (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) (row key : Fin 64) :
    OnExt.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (row,key,PUnit.unit)=logit row.val key.val := by
  have product := zero_product rest mem sample head (OnExt.kValues mem 64 128 head)
    (fun t j=>by simp only [OnExt.kValues,sample.k,read_written]) row key
  show back.cast (some .fp32) .real .real (back.binary (some .fp32) .real .add
    (back.binary (some .fp32) .real .mul
      (back.cast (some .fp32) .bf16 .real (back.cast none .fp32 .bf16
        (dot16 rest (OnExt.qValues mem 64 128 head) (OnExt.kValues mem 64 128 head) (row,key,PUnit.unit))))
      (OnExt.scale (profile rest) (dot16 rest) (dot16_available rest)))
    (if row.val < key.val then back.negInf else back.literal (some .fp32) .real 0))=_
  rw [product, scale_c, back_cast16, nearestIn_zero, back_widen, back_mul, zero_mul]
  by_cases h : row.val < key.val
  · rw [if_pos h, back_negInf, back_add_negInf, back_cast_negInf]
    simp [logit, h]
  · rw [if_neg h, back_literal, back_add, back_widen]
    simp [logit, h]

theorem selected_max (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) :
    back.reduceMax (some .fp32) (shape:=[64,64]) 1 Bool.true
      (OnExt.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head)
      (selectedRow,(0:Fin 1),PUnit.unit)=Ext.fin 0 := by
  apply max_row_le (n := 63) _ _ 0
  · show OnExt.scores _ _ _ _ _ _ _ _ (selectedRow,0,PUnit.unit) = _
    rw [original_score rest mem sample]
    simp [logit]
  · intro k
    show OnExt.scores _ _ _ _ _ _ _ _ (selectedRow,k,PUnit.unit) = _ ∨
      ∃ y ≤ 0, OnExt.scores _ _ _ _ _ _ _ _ (selectedRow,k,PUnit.unit) = _
    rw [original_score rest mem sample]
    unfold logit
    split_ifs
    · left; rfl
    · right; exact ⟨0, le_refl _, rfl⟩

def originalExp (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head : Nat) :
    Values Ext .real [64,64] :=
  let M := profile rest
  let scores := OnExt.scores M (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
  fun i=>M.unary (some .fp32) .exp (M.binary (some .fp32) .real .sub
    (scores i) (M.reduceMax (some .fp32) (shape:=[64,64]) 1 Bool.true scores (i.1,(0:Fin 1),PUnit.unit)))

def e64 (key : Fin 64) : ℝ := if key.val<3 then 1 else 0

theorem selected_exp (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) (k : Fin 64) :
    originalExp rest mem head (selectedRow,k,PUnit.unit)=Ext.fin (e64 k) := by
  show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (OnExt.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head (selectedRow,k,PUnit.unit))
    (back.reduceMax (some .fp32) (shape:=[64,64]) 1 Bool.true
      (OnExt.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head)
      (selectedRow,(0:Fin 1),PUnit.unit)))=_
  rw [original_score rest mem sample, selected_max rest mem sample]
  unfold logit e64
  by_cases hk : k.val<3
  · rw [if_neg (show ¬ (selectedRow.val<k.val) by change ¬ 2<k.val; omega), if_pos hk, back_sub]
    simp only [neg_zero, add_zero]
    exact back_exp_zero
  · rw [if_pos (show selectedRow.val<k.val by change 2<k.val; omega), if_neg hk, back_sub_negInf,
      back_exp_negInf]

theorem sum_three : (∑ k : Fin 64, e64 k)=3 := by
  unfold e64
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
  have : (Finset.univ.filter (fun k : Fin 64 => k.val < 3)).card = 3 := by decide
  rw [this]; norm_num

theorem selected_sum (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) :
    back.reduceSum (some .fp32) (shape:=[64,64]) 1 Bool.true (originalExp rest mem head)
      (selectedRow,(0:Fin 1),PUnit.unit)=Ext.fin 3 := by
  rw [Single.sum_row _ _ e64 (fun k => selected_exp rest mem sample head k), sum_three]

theorem third8 : nearestIn f8 (1/3)=Ext.fin (171/512) := by
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) (-2) (x := (1:ℝ)/3) (by norm_num) (by norm_num) 171
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  show Ext.fin (roundP 8 _) = _
  rw [r]; norm_num

def p64 (key : Fin 64) : ℝ := if key.val<3 then 171/512 else 0

theorem selected_probability (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) (k : Fin 64) :
    OnExt.probabilities (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (selectedRow,k,PUnit.unit)=Ext.fin (p64 k) := by
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (originalExp rest mem head (selectedRow,k,PUnit.unit))
    (back.reduceSum (some .fp32) (shape:=[64,64]) 1 Bool.true
      (originalExp rest mem head) (selectedRow,(0:Fin 1),PUnit.unit)))=_
  rw [selected_exp rest mem sample head k, selected_sum rest mem sample head,
    back_div _ _ (by norm_num), back_store]
  unfold e64 p64
  split_ifs
  · exact third8
  · rw [zero_div]; exact nearestIn_zero _

theorem materialized8 : nearestIn f8 (171/512 * aV)=Ext.fin (87/512) := by
  unfold aV
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) (-3) (x := (171:ℝ)/512 * (65/128)) (by norm_num) (by norm_num) 174
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  show Ext.fin (roundP 8 _) = _
  rw [r]; norm_num

theorem original_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head : Nat) (col : Fin 128) :
    OnExt.resultValues (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (selectedRow,col,PUnit.unit)=Ext.fin (87/512) := by
  have h := dot_first (k := 63)
    (OnExt.probabilities (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head)
    (OnExt.vValues mem 64 128 head) selectedRow col p64 (fun t=>valueWord t.val)
    (selected_probability rest mem sample head) (fun t=>value_input mem sample head t col)
    (by simp only [p64, valueWord, Fin.val_zero, show (0:Nat)<3 by decide, if_true]
        exact near24 11115 (-16) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [aV]))
    (by intro t; simp [valueWord, Fin.val_succ])
  show back.cast none .fp32 .bf16 (dot16 rest
    (OnExt.probabilities (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head)
    (OnExt.vValues mem 64 128 head) (selectedRow,col,PUnit.unit))=_
  rw [show dot16 rest = dot from rfl, h, back_cast16]
  simpa [p64, valueWord] using materialized8

#axiomsClean original_value
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
