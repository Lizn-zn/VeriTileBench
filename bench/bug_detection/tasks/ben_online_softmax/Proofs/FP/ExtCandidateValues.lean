import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtBlockProjection
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalValues

/-! Values of the candidate's online loop at query row 2, in the backend that
keeps fp32 arithmetic exact and rounds everything else to nearest. Block 0
holds the three visible keys; after it the running maximum is `0`, the running
sum is `3` and the running numerator in lane 0 is `65/128`, and later blocks,
fully masked, keep them. The candidate then writes `(65/128)/3`, stored as
`173/1024`. -/
namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at back_cast16s)
noncomputable section
set_option maxRecDepth 17500
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def activeScore (block : Nat) (j : Fin 16) : Ext :=
  if block=0 ∧ j.val<3 then Ext.fin 0 else Ext.negInf

def blockExp (block : Nat) (j : Fin 16) : ℝ :=
  if block=0 ∧ j.val<3 then 1 else 0

def keyValue (block : Nat) (j : Fin 16) : ℝ :=
  if block=0 ∧ j.val=0 then aV else 0

structure Selected (block : Nat) (acc : Accumulator) : Prop where
  maximum : acc.max (selectedRow,0,PUnit.unit)=(if block=0 then Ext.negInf else Ext.fin 0)
  normalizer : acc.sum (selectedRow,0,PUnit.unit)=Ext.fin (if block=0 then 0 else 3)
  value : acc.numerator (selectedRow,0,PUnit.unit)=Ext.fin (if block=0 then 0 else aV)

theorem initial_selected (rest : Algebra Ext) : Selected 0 (initialAccumulator rest) := by
  constructor
  · simp [initialAccumulator, profile, back_negInf]
  · simp [initialAccumulator, profile, back_literal]
  · simp [initialAccumulator, profile, back_literal]

/-! ### Row reductions over a block of 16 keys -/

theorem max_row_first {rows n : Nat} (xs : Values Ext .real [rows,n+1]) (i : TileIndex [rows,1]) (a : ℝ)
    (h0 : xs (TileShape.replaceAxisIndex [rows,n+1] 1 i (0 : Fin (n+1)))=.fin a)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,n+1] 1 i k)=.negInf ∨
      ∃ y ≤ a, xs (TileShape.replaceAxisIndex [rows,n+1] 1 i k)=.fin y) :
    back.reduceMax (some .fp32) (shape := [rows,n+1]) 1 Bool.true xs i=.fin a := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [rows,n+1] 1 Bool.true xs i))=_
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [rows,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _=_
  have first : axisLanes [rows,n+1] 1 Bool.true xs i (0 : Fin (n+1))=.fin a := h0
  rw [first]
  apply Exact.foldl_max_le
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

theorem foldl_max_negInf (l : List Ext) (h : ∀ x ∈ l, x=.negInf) :
    l.foldl Ext.maxNum .negInf=.negInf := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons, h x (List.mem_cons_self ..)]
    have step : Ext.maxNum .negInf .negInf=.negInf := by simp [Ext.maxNum, Ext.lt]
    rw [step]
    exact ih fun y hy => h y (List.mem_cons_of_mem _ hy)

theorem max_row_negInf {rows n : Nat} (xs : Values Ext .real [rows,n+1]) (i : TileIndex [rows,1])
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,n+1] 1 i k)=.negInf) :
    back.reduceMax (some .fp32) (shape := [rows,n+1]) 1 Bool.true xs i=.negInf := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [rows,n+1] 1 Bool.true xs i))=_
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [rows,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _=_
  have first : axisLanes [rows,n+1] 1 Bool.true xs i (0 : Fin (n+1))=.negInf := h (show Fin (TileShape.axisDim [rows,n+1] 1) from (0 : Fin (n+1)))
  rw [first]
  apply foldl_max_negInf
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

theorem max_negInf_zero : back.binary (some .fp32) .real .max .negInf (.fin 0)=.fin 0 := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.maxNum, Ext.lt, round0]

theorem max_zero_negInf : back.binary (some .fp32) .real .max (.fin 0) .negInf=.fin 0 := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.maxNum, Ext.lt, round0]

/-! ### Products of real tiles -/

/-- One fused step of an fp32 `tl.dot`: inputs rounded to tf32, sum rounded to fp32. -/
def step32 (acc x y : Ext) : Ext :=
  N.apply (some Fn.mma) (some .fp32) .real
    (acc.add ((N.apply (some Fn.tf32) (some .fp32) .real x).mul (N.apply (some Fn.tf32) (some .fp32) .real y)))

theorem dot32_entry {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) (i : Fin m) (j : Fin n) :
    dot32 a b (i,j,PUnit.unit)=(List.finRange k).foldl (fun acc t=>step32 acc (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)))
      (Ext.fin 0) := by
  rw [← round0]
  simp [dot32, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, dotValues, dotEntry, plans]
  rfl

abbrev ftf : VeriTile.Bench.RoundedExt.Format := tf32Of f24

theorem step32_fin (s x y : ℝ) (hx : nearestIn ftf x=.fin x) (hy : nearestIn ftf y=.fin y) :
    step32 (.fin s) (.fin x) (.fin y)=nearestIn f24 (s + x * y) := by
  have tx : N.apply (some Fn.tf32) (some .fp32) .real (.fin x)=nearestIn ftf x := by
    simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]
  have ty : N.apply (some Fn.tf32) (some .fp32) .real (.fin y)=nearestIn ftf y := by
    simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]
  unfold step32
  rw [tx, ty, hx, hy]
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format, Ext.add, Ext.mul]

theorem chain32 {k : Nat} (x y : Fin k → Ext) (f g : Fin k → ℝ)
    (hx : ∀ t, x t=.fin (f t)) (hy : ∀ t, y t=.fin (g t))
    (rx : ∀ t, nearestIn ftf (f t)=.fin (f t)) (ry : ∀ t, nearestIn ftf (g t)=.fin (g t))
    (l : List (Fin k)) (s : ℝ) (rep : nearestIn f24 s=.fin s) (zero : ∀ t ∈ l, f t * g t=0) :
    l.foldl (fun acc t=>step32 acc (x t) (y t)) (.fin s)=.fin s := by
  induction l with
  | nil => rfl
  | cons t ts ih =>
    rw [List.foldl_cons, hx, hy, step32_fin _ _ _ (rx t) (ry t), zero t (List.mem_cons_self ..), add_zero, rep]
    exact ih fun u hu => zero u (List.mem_cons_of_mem _ hu)

theorem dot32_first {m k n : Nat} (a : Values Ext .real [m,k+1]) (b : Values Ext .real [k+1,n])
    (i : Fin m) (j : Fin n) (f g : Fin (k+1) → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit)=Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit)=Ext.fin (g t))
    (rx : ∀ t, nearestIn ftf (f t)=.fin (f t)) (ry : ∀ t, nearestIn ftf (g t)=.fin (g t))
    (rep : nearestIn f24 (f 0 * g 0)=.fin (f 0 * g 0)) (zero : ∀ t : Fin k, f t.succ * g t.succ=0) :
    dot32 a b (i,j,PUnit.unit)=Ext.fin (f 0 * g 0) := by
  rw [dot32_entry, List.finRange_succ, List.foldl_cons, ha, hb, step32_fin _ _ _ (rx 0) (ry 0), zero_add, rep]
  apply chain32 _ _ f g ha hb rx ry _ _ rep
  intro t ht
  obtain ⟨u, -, rfl⟩ := List.mem_map.mp ht
  exact zero u

theorem tf_zero : nearestIn ftf 0=.fin 0 := nearestIn_zero _
theorem tf_one : nearestIn ftf 1=.fin 1 := by
  simpa using nearestIn_rep ftf (by norm_num [tf32Of]) 1 0 (by norm_num [tf32Of])
    (by norm_num [Format.jmin, tf32Of]) (by norm_num [tf32Of])
theorem tf_a : nearestIn ftf aV=.fin aV := by
  have h := nearestIn_rep ftf (by norm_num [tf32Of]) 65 (-7) (by norm_num [tf32Of])
    (by norm_num [Format.jmin, tf32Of]) (by norm_num [tf32Of])
  have e : ((65 : ℤ) : ℝ) * (2 : ℝ) ^ (-7 : ℤ)=aV := by norm_num [aV]
  rwa [e] at h

/-! ### One block at query row 2 -/

theorem selected_score (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (k : Fin 16) :
    blockLogits rest mem head block (selectedRow,k,PUnit.unit)=activeScore block k := by
  have product := zero_product rest mem sample head (blockKey mem head block)
    (fun t j=>by simp only [blockKey,sample.k,read_written]) selectedRow k
  have active : (selectedRow.val<block*16+k.val) ↔ ¬(block=0 ∧ k.val<3) := by
    change 2<block*16+k.val ↔ ¬(block=0 ∧ k.val<3)
    omega
  show back.binary p32 .real .add (back.binary p32 .real .mul
      (back.cast p32 .bf16 .real (back.cast p32 .fp32 .bf16
        (dot16 rest (OnExt.qValues mem 64 128 head) (blockKey mem head block) (selectedRow,k,PUnit.unit))))
      (OnExt.scale (profile rest) (dot16 rest) (dot16_available rest)))
    (if selectedRow.val<block*16+k.val then back.negInf else back.literal p32 .real 0)=_
  rw [product, scale_c, back_cast16s, nearestIn_zero, back_widen, back_mul, zero_mul]
  by_cases blocked : selectedRow.val<block*16+k.val
  · rw [if_pos blocked, activeScore, if_neg (active.mp blocked), back_negInf, back_add_negInf]
  · have visible : block=0 ∧ k.val<3 := not_not.mp (fun h=>blocked (active.mpr h))
    rw [if_neg blocked, activeScore, if_pos visible, back_literal, back_add, add_zero]

theorem selected_block_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (limit : block<4) (k : Fin 16) :
    blockValue rest mem head block (k,0,PUnit.unit)=Ext.fin (keyValue block k) := by
  have small := k.isLt
  have outer : ((head*64+(block*16+k.val))*128+(0 : Fin 128).val)/128%64=block*16+k.val := by
    change ((head*64+(block*16+k.val))*128+0)/128%64=block*16+k.val
    omega
  have first : (block*16+k.val=0) ↔ (block=0 ∧ k.val=0) := by omega
  show back.cast p32 .bf16 .real
    ((mem "v" ((head*64+(block*16+k.val))*128+(0 : Fin 128).val)).read .bf16)=_
  rw [sample.v, read_written, outer, back_widen]
  simp only [valueWord, keyValue, first]

theorem block_max_value (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) :
    back.reduceMax p32 (shape:=[64,16]) 1 Bool.true (blockLogits rest mem head block)
      (selectedRow,0,PUnit.unit)=(if block=0 then Ext.fin 0 else Ext.negInf) := by
  by_cases first : block=0
  · rw [if_pos first]
    apply max_row_first (n := 15) _ _ 0
    · show blockLogits rest mem head block (selectedRow,0,PUnit.unit)=_
      rw [selected_score rest mem sample, activeScore, if_pos ⟨first, by decide⟩]
    · intro k
      show blockLogits rest mem head block (selectedRow,k,PUnit.unit)=_ ∨
        ∃ y ≤ 0, blockLogits rest mem head block (selectedRow,k,PUnit.unit)=_
      rw [selected_score rest mem sample]
      unfold activeScore
      split_ifs
      · right; exact ⟨0, le_refl _, rfl⟩
      · left; rfl
  · rw [if_neg first]
    apply max_row_negInf (n := 15)
    intro k
    show blockLogits rest mem head block (selectedRow,k,PUnit.unit)=_
    rw [selected_score rest mem sample, activeScore, if_neg (fun h=>first h.1)]

theorem block_max_at (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (acc : Accumulator)
    (inv : Selected block acc) :
    blockNextMax rest mem head block acc (selectedRow,0,PUnit.unit)=Ext.fin 0 := by
  show back.binary p32 .real .max (acc.max (selectedRow,0,PUnit.unit))
    (back.reduceMax p32 (shape:=[64,16]) 1 Bool.true (blockLogits rest mem head block)
      (selectedRow,0,PUnit.unit))=_
  rw [inv.maximum, block_max_value rest mem sample]
  by_cases h : block=0
  · rw [if_pos h, if_pos h]; exact max_negInf_zero
  · rw [if_neg h, if_neg h]; exact max_zero_negInf

theorem alpha_at (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (acc : Accumulator)
    (inv : Selected block acc) :
    blockAlpha rest mem head block acc (selectedRow,0,PUnit.unit)=Ext.fin (if block=0 then 0 else 1) := by
  show back.unary p32 .exp (back.binary p32 .real .sub (acc.max (selectedRow,0,PUnit.unit))
    (blockNextMax rest mem head block acc (selectedRow,0,PUnit.unit)))=_
  rw [inv.maximum, block_max_at rest mem sample head block acc inv]
  by_cases h : block=0
  · rw [if_pos h, if_pos h, back_sub_negInf, back_exp_negInf]
  · rw [if_neg h, if_neg h, back_sub]
    simp only [neg_zero, add_zero]
    exact back_exp_zero

theorem block_weight_at (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (acc : Accumulator)
    (inv : Selected block acc) (j : Fin 16) :
    blockWeights rest mem head block acc (selectedRow,j,PUnit.unit)=Ext.fin (blockExp block j) := by
  show back.unary p32 .exp (back.binary p32 .real .sub (blockLogits rest mem head block (selectedRow,j,PUnit.unit))
    (blockNextMax rest mem head block acc (selectedRow,0,PUnit.unit)))=_
  rw [selected_score rest mem sample, block_max_at rest mem sample head block acc inv]
  unfold activeScore blockExp
  by_cases h : block=0 ∧ j.val<3
  · rw [if_pos h, if_pos h, back_sub]
    simp only [neg_zero, add_zero]
    exact back_exp_zero
  · rw [if_neg h, if_neg h, back_sub_negInf, back_exp_negInf]

theorem block_sum (block : Nat) : (∑ j : Fin 16, blockExp block j)=(if block=0 then 3 else 0) := by
  unfold blockExp
  by_cases first : block=0
  · simp only [first, true_and, if_true]
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul, mul_one]
    have : (Finset.univ.filter (fun k : Fin 16 => k.val < 3)).card = 3 := by decide
    rw [this]; norm_num
  · simp [first]

theorem block_sum_at (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (acc : Accumulator)
    (inv : Selected block acc) :
    blockNextSum rest mem head block acc (selectedRow,0,PUnit.unit)=Ext.fin 3 := by
  have total : back.reduceSum p32 (shape:=[64,16]) 1 Bool.true (blockWeights rest mem head block acc)
      (selectedRow,0,PUnit.unit)=Ext.fin (if block=0 then 3 else 0) := by
    rw [Single.sum_row _ _ (blockExp block) (fun k => block_weight_at rest mem sample head block acc inv k),
      block_sum]
  show back.binary p32 .real .add (back.binary p32 .real .mul (acc.sum (selectedRow,0,PUnit.unit))
    (blockAlpha rest mem head block acc (selectedRow,0,PUnit.unit)))
    (back.reduceSum p32 (shape:=[64,16]) 1 Bool.true (blockWeights rest mem head block acc)
      (selectedRow,0,PUnit.unit))=_
  rw [inv.normalizer, alpha_at rest mem sample head block acc inv, total, back_mul, back_add]
  by_cases h : block=0 <;> simp [h]

theorem block_numerator_at (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (head block : Nat) (limit : block<4) (acc : Accumulator)
    (inv : Selected block acc) :
    blockNextNumerator rest mem head block acc (selectedRow,0,PUnit.unit)=Ext.fin aV := by
  have product : dot32 (blockWeights rest mem head block acc) (blockValue rest mem head block)
      (selectedRow,0,PUnit.unit)=Ext.fin (if block=0 then aV else 0) := by
    have h := dot32_first (k := 15) (blockWeights rest mem head block acc) (blockValue rest mem head block)
      selectedRow 0 (blockExp block) (keyValue block)
      (block_weight_at rest mem sample head block acc inv) (fun t=>selected_block_value rest mem sample head block limit t)
      (by intro t; unfold blockExp; split_ifs; exacts [tf_one, tf_zero])
      (by intro t; unfold keyValue; split_ifs; exacts [tf_a, tf_zero])
      (by
        unfold blockExp keyValue
        by_cases first : block=0
        · simp only [first, Fin.val_zero, show (0:Nat)<3 by decide, and_self, if_true, one_mul]
          exact near24 65 (-7) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [aV])
        · simp only [first, false_and, if_false, mul_zero]
          exact nearestIn_zero _)
      (by intro t; simp [keyValue, Fin.val_succ])
    rw [h]
    unfold blockExp keyValue
    by_cases first : block=0 <;> simp [first]
  show back.binary p32 .real .add (back.binary p32 .real .mul (acc.numerator (selectedRow,0,PUnit.unit))
    (blockAlpha rest mem head block acc (selectedRow,0,PUnit.unit)))
    (dot32 (blockWeights rest mem head block acc) (blockValue rest mem head block) (selectedRow,0,PUnit.unit))=_
  rw [inv.value, alpha_at rest mem sample head block acc inv, product, back_mul, back_add]
  by_cases h : block=0 <;> simp [h]

theorem selected_step (rest : Algebra Ext) (head block : Nat) (limit : block<4) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) (sample : SampleMemory s.mem)
    (inv : Selected block acc) : Selected (block+1) (nextAccumulator rest head block acc s given) := by
  have maxValue := (block_max_source rest head block acc s given selectedRow).trans
    (block_max_at rest s.mem sample head block acc inv)
  have sumValue := (block_sum_source rest head block acc s given selectedRow).trans
    (block_sum_at rest s.mem sample head block acc inv)
  have numerator := (block_numerator_source rest head block acc s given selectedRow 0).trans
    (block_numerator_at rest s.mem sample head block limit acc inv)
  have positive : block+1≠0 := Nat.succ_ne_zero block
  exact ⟨by simpa only [positive,if_false] using maxValue,
    by simpa only [positive,if_false] using sumValue,
    by simpa only [positive,if_false] using numerator⟩

/-- The candidate's final division and store at row 2, lane 0. -/
theorem online_write :
    back.cast none .real .bf16 (back.binary p32 .real .div (Ext.fin aV) (Ext.fin 3))=Ext.fin (173/1024) := by
  rw [back_div _ _ (by norm_num), back_store]
  unfold aV
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) (-3) (x := (65:ℝ)/128/3) (by norm_num) (by norm_num) 173
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  show Ext.fin (roundP 8 _) = _
  rw [r]; norm_num

#axiomsClean selected_step
#axiomsClean online_write
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
