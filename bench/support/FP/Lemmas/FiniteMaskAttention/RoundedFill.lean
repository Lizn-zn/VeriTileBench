import bench.support.FP.Rounded.SingleRows
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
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
set_option autoImplicit false
/-! The causal attention pair of the `attention__*` tasks in the backend that
keeps fp32 arithmetic exact and rounds everything else to nearest. Shared by
their counterexamples.

Query element 0 is `512`, key element 0 is `-512`, value element 0 is `1`;
everything else is zero. Row 0 of head 0 has one visible key, whose score is
`-262144 · 128^(-1/2)`, stored as `-23168` by both kernels. The original masks
the other keys by adding `-(2 - 2^-7)·2^127`, so the softmax puts all weight on
key 0 and the output is its value, `1`. The candidate fills masked scores with
the bf16 value `-9984` instead, which exceeds `-23168`: the softmax puts all
weight on the masked keys, whose values are zero, and the output is `0`. -/
namespace VeriTile.Triton.FP.FiniteMaskAttention.FillWitness
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.FiniteMaskAttention.OnExt
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (c c_lo c_hi c_pos sigma tiny_zero back_exp_fin
  back_add_none mask mask24 scale_value dot_ok roundP_at back_cast16s)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Reading output cell 0 after the whole loop -/

theorem body_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth : Nat)
    (seqPositive : 0<seq) (headsPositive : 0<heads) (depthPositive : 0<depth)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth 0 seqPositive initial ready).val.mem "out" 0 =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0
        (⟨0,seqPositive⟩,⟨0,depthPositive⟩,PUnit.unit)) := by
  rw [body_memory]
  have read := State.scatter_readback "out" (headOffset heads depth 0)
    (fun i=>Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i)) initial
    ((⟨0,seqPositive⟩:Fin seq),(⟨0,depthPositive⟩:Fin depth),PUnit.unit)
    (headOffset_injective heads seq depth 0 headsPositive depthPositive)
  simpa only [headOffset,Fin.val_mk,Nat.zero_mul,Nat.zero_add,Nat.add_zero] using read

theorem later_heads_preserve_first (rest : Algebra Ext) (dot : DotOracle)
    (supported : DotSupport rest dot) (fill : Bool) (heads seq depth start count : Nat)
    (seqPositive : 0<seq) (depthPositive : 0<depth) (after : 0<start)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (loopExecution rest dot supported fill heads seq depth start count seqPositive initial ready).val.mem "out" 0 =
      initial.mem "out" 0 := by
  inline_lets =>
    induction count generalizing start initial with
    | zero => rfl
    | succ count ih =>
      let next := bodyExecution rest dot supported fill heads seq depth start seqPositive initial ready
      let nextReady := body_ready rest dot supported fill heads seq depth start seqPositive initial ready
      change (loopExecution rest dot supported fill heads seq depth (start+1) count seqPositive next.val nextReady).val.mem "out" 0 = _
      refine (ih (start+1) (by omega) next.val nextReady).trans ?_
      apply body_frame
      right
      intro i equal
      have headPositive : 0 < i.1.val*heads+start := by omega
      have product := Nat.mul_pos headPositive depthPositive
      simp only [headOffset] at equal
      omega

theorem execution_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (tailHeads seq depth : Nat) (seqPositive : 0<seq) (depthPositive : 0<depth)
    (initial : State Ext) :
    (execution rest dot supported fill (tailHeads+1) seq depth seqPositive initial).val.mem "out" 0 =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0
        (⟨0,seqPositive⟩,⟨0,depthPositive⟩,PUnit.unit)) := by
  inline_lets =>
    let pre := setupExecution rest dot supported seq depth initial
    have preReady := setup_ready rest dot supported seq depth initial
    let next := bodyExecution rest dot supported fill (tailHeads+1) seq depth 0 seqPositive pre.val preReady
    have nextReady := body_ready rest dot supported fill (tailHeads+1) seq depth 0 seqPositive pre.val preReady
    change (loopExecution rest dot supported fill (tailHeads+1) seq depth 1 tailHeads seqPositive next.val nextReady).val.mem "out" 0 = _
    exact (later_heads_preserve_first rest dot supported fill (tailHeads+1) seq depth 1 tailHeads
      seqPositive depthPositive (by decide) next.val nextReady).trans
      (body_first rest dot supported fill (tailHeads+1) seq depth seqPositive (by omega) depthPositive pre.val preReady)

/-! ### The witness -/

def start : State Ext where
  mem := fun q a =>
    if q = "q" then Cell.mk .bf16 (Ext.fin (if a = 0 then 512 else 0))
    else if q = "k" then Cell.mk .bf16 (Ext.fin (if a = 0 then -512 else 0))
    else if q = "v" then Cell.mk .bf16 (Ext.fin (if a = 0 then 1 else 0))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def row0 (n : Nat) : Fin (n+2) := ⟨0, by omega⟩
def lane0 : Fin 128 := ⟨0, by decide⟩

theorem q_row (n : Nat) (d : Fin 128) :
    qValues start.mem (n+2) 128 0 (row0 n,d,PUnit.unit) = Ext.fin (if d.val = 0 then 512 else 0) := by
  have e : (0*(n+2)+(row0 n).val)*128+d.val = d.val := by simp [row0]
  show Cell.read .bf16 (start.mem "q" ((0*(n+2)+(row0 n).val)*128+d.val)) = _
  rw [e]; simp [start, Cell.read]

theorem k_col (n : Nat) (j : Fin (n+2)) (d : Fin 128) :
    kValues start.mem (n+2) 128 0 (d,j,PUnit.unit) =
      Ext.fin (if j.val = 0 ∧ d.val = 0 then -512 else 0) := by
  have e : ((0*(n+2)+j.val)*128+d.val = 0) ↔ (j.val = 0 ∧ d.val = 0) := by omega
  show Cell.read .bf16 (start.mem "k" ((0*(n+2)+j.val)*128+d.val)) = _
  simp [start, Cell.read, e]

theorem v_col (n : Nat) (t : Fin (n+2)) :
    vValues start.mem (n+2) 128 0 (t,lane0,PUnit.unit) = Ext.fin (if t.val = 0 then 1 else 0) := by
  have e : (0*(n+2)+t.val)*128+lane0.val = t.val*128 := by simp [lane0]
  show Cell.read .bf16 (start.mem "v" ((0*(n+2)+t.val)*128+lane0.val)) = _
  rw [e]; simp [start, Cell.read]

theorem big24 : nearestIn f24 (-262144) = Ext.fin (-262144) :=
  near24 (-1) 18 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem big8 : nearestIn f8 (-262144) = Ext.fin (-262144) :=
  near8 (-1) 18 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

theorem product (n : Nat) (j : Fin (n+2)) :
    dot (qValues start.mem (n+2) 128 0) (kValues start.mem (n+2) 128 0) (row0 n,j,PUnit.unit) =
      Ext.fin (if j.val = 0 then -262144 else 0) := by
  by_cases hj : j.val = 0
  · have h := dot_first (k := 127) (qValues start.mem (n+2) 128 0) (kValues start.mem (n+2) 128 0)
      (row0 n) j (fun d => if d.val = 0 then 512 else 0)
      (fun d => if j.val = 0 ∧ d.val = 0 then -512 else 0) (q_row n) (k_col n j)
      (by simp only [hj, Fin.val_zero, true_and, ↓reduceIte]; norm_num; exact big24)
      (by intro u; simp)
    simp only [hj, Fin.val_zero, true_and, ↓reduceIte] at h
    rw [if_pos hj, h]; norm_num
  · rw [if_neg hj]
    exact dot_zero _ _ (row0 n) j (fun d => if d.val = 0 then 512 else 0)
      (fun d => if j.val = 0 ∧ d.val = 0 then -512 else 0) (q_row n) (k_col n j) (by intro u; simp [hj])

/-! ### Scalar facts -/

theorem s23168_8 : nearestIn f8 (-23168) = Ext.fin (-23168) :=
  near8 (-181) 7 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem s23168_24 : nearestIn f24 (-23168) = Ext.fin (-23168) :=
  near24 (-181) 7 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem fill8 : nearestIn f8 (-10000.0) = Ext.fin (-9984) := by
  have r := roundP_at (p := 8) 13 (x := (10000 : ℝ)) (by norm_num) (by norm_num) 156
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  rw [nearestIn_mid f8 _ (by norm_num) (by norm_num) (by norm_num) (by norm_num [Format.jmin])]
  rw [show (-10000.0 : ℝ) = -10000 by norm_num, roundP_neg, r]; norm_num

theorem lit16 (x : ℝ) : back.literal none .bf16 x = nearestIn f8 x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem scaled_original (ok) :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul (back.cast none .fp32 .bf16 (Ext.fin (-262144)))
      (back.cast (some .fp32) .real .bf16 (scale back dot ok))) = Ext.fin (-23168) := by
  rw [scale_value, back_cast16, big8, back_cast16s, sigma, back_mul16s,
    show (-262144 : ℝ) * (181 / 2048) = -23168 by norm_num, s23168_8, back_cast16, s23168_8]

theorem scaled_zero (ok) :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul (back.cast none .fp32 .bf16 (Ext.fin 0))
      (back.cast (some .fp32) .real .bf16 (scale back dot ok))) = Ext.fin 0 := by
  rw [scale_value, back_cast16, nearestIn_zero, back_cast16s, sigma, back_mul16s, zero_mul, nearestIn_zero,
    back_cast16, nearestIn_zero]

theorem scaled_candidate (ok) :
    back.cast none .real .bf16 (back.binary (some .fp32) .real .mul
      (back.cast (some .fp32) .fp32 .real (Ext.fin (-262144))) (scale back dot ok)) = Ext.fin (-23168) := by
  rw [scale_value, back_widen, back_mul, back_store]
  have lo := c_lo
  have hi := c_hi
  have pos : 0 < 262144 * c := by linarith
  rw [nearestIn_mid f8 _ (by rw [abs_of_neg (by linarith)]; norm_num; linarith)
    (by rw [abs_of_neg (by linarith)]; norm_num; linarith) (by norm_num) (by norm_num [Format.jmin])]
  have e : 262144 * c / (2 : ℝ) ^ ((14 : ℤ) - (((8 : ℕ) : ℤ) - 1)) = 2048 * c := by norm_num; ring
  have r := roundP_at (p := 8) 14 (x := 262144 * c) (by norm_num; linarith) (by norm_num; linarith) 181
    (rne_unique _ _ (Or.inl (by rw [e, abs_lt]; constructor <;> push_cast <;> linarith)))
  rw [show (-262144 : ℝ) * c = -(262144 * c) by ring, roundP_neg, r]; norm_num

/-! ### Scores of row 0 -/

theorem original_score (n : Nat) (j : Fin (n+2)) :
    scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (row0 n,j,PUnit.unit) =
      Ext.fin (if j.val = 0 then -23168 else mask) := by
  have pr := product n j
  show (back.cast (some .fp32) .real .real
      (back.binary none .real .add (back.cast (some .fp32) .bf16 .real
        (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul
          (back.cast none .fp32 .bf16 (dot (qValues start.mem (n+2) 128 0)
            (kValues start.mem (n+2) 128 0) (row0 n,j,PUnit.unit)))
          (back.cast (some .fp32) .real .bf16 (scale back dot dot_ok)))))
        (if row0 n < j then back.literal (some .fp32) .real mask
         else back.literal (some .fp32) .real 0))) = _
  rw [pr]
  by_cases h0 : j.val = 0
  · have nb : ¬ row0 n < j := by rw [Fin.lt_def]; show ¬ 0 < j.val; omega
    rw [if_pos h0, if_pos h0, if_neg nb, scaled_original, back_widen, back_literal, back_add_none, add_zero,
      s23168_24, back_widen]
  · have b : row0 n < j := by rw [Fin.lt_def]; show 0 < j.val; omega
    rw [if_neg h0, if_neg h0, if_pos b, scaled_zero, back_widen, back_literal, back_add_none,
      zero_add, mask24, back_widen]

theorem candidate_score (n : Nat) (j : Fin (n+2)) :
    scores back dot dot_ok Bool.true start.mem (n+2) 128 0 (row0 n,j,PUnit.unit) =
      Ext.fin (if j.val = 0 then -23168 else -9984) := by
  have pr := product n j
  show back.cast (some .fp32) .bf16 .real
      (if row0 n < j then back.literal none .bf16 (-10000.0)
       else back.cast none .real .bf16 (back.binary (some .fp32) .real .mul
          (back.cast (some .fp32) .fp32 .real (dot (qValues start.mem (n+2) 128 0)
            (kValues start.mem (n+2) 128 0) (row0 n,j,PUnit.unit)))
          (scale back dot dot_ok))) = _
  rw [pr]
  by_cases h0 : j.val = 0
  · have nb : ¬ row0 n < j := by rw [Fin.lt_def]; show ¬ 0 < j.val; omega
    rw [if_pos h0, if_pos h0, if_neg nb, scaled_candidate, back_widen]
  · have b : row0 n < j := by rw [Fin.lt_def]; show 0 < j.val; omega
    rw [if_neg h0, if_neg h0, if_pos b, lit16, fill8, back_widen]

/-! ### Row reductions -/

theorem foldl_max_reach (a b : ℝ) (hab : a < b) : ∀ (l : List Ext) (x : Ext),
    (∀ y ∈ l, y = .fin b) → (l ≠ [] ∨ x = .fin b) → (x = .fin a ∨ x = .fin b) →
      l.foldl Ext.maxNum x = .fin b := by
  intro l
  induction l with
  | nil => intro x _ h _; simpa using h
  | cons y ys ih =>
    intro x hl _ hx
    rw [List.foldl_cons, hl y (List.mem_cons_self ..)]
    have step : Ext.maxNum x (.fin b) = .fin b := by
      rcases hx with rfl | rfl <;> simp [Ext.maxNum, Ext.lt, hab]
    rw [step]
    exact ih _ (fun z hz => hl z (List.mem_cons_of_mem _ hz)) (Or.inr rfl) (Or.inr rfl)

/-- The maximum of a row whose first entry is below the common value `b` of
all the others. -/
theorem max_row_rest {n : Nat} (xs : Values Ext .real [n+2,n+2]) (i : TileIndex [n+2,1]) (a b : ℝ) (hab : a < b)
    (h0 : xs (TileShape.replaceAxisIndex [n+2,n+2] 1 i (0 : Fin (n+2))) = .fin a)
    (h1 : ∀ k : Fin (n+1), xs (TileShape.replaceAxisIndex [n+2,n+2] 1 i k.succ) = .fin b) :
    back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true xs i = .fin b := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+2)).map
    (axisLanes [n+2,n+2] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [n+2,n+2] 1 Bool.true xs i (0 : Fin (n+2))) _ = _
  have first : axisLanes [n+2,n+2] 1 Bool.true xs i (0 : Fin (n+2)) = .fin a := h0
  rw [first]
  apply foldl_max_reach a b hab
  · intro x hx
    obtain ⟨k, hk, rfl⟩ := List.mem_map.mp hx
    obtain ⟨u, -, rfl⟩ := List.mem_map.mp hk
    exact h1 u
  · left
    exact List.ne_nil_of_mem (List.mem_map_of_mem (List.mem_map_of_mem (List.mem_finRange (0 : Fin (n+1)))))
  · left; rfl

theorem far_weight {x : ℝ} (hx : x ≤ -200) : nearestIn f24 ((2 : ℝ) ^ (x * 1.4426950408889634)) = Ext.fin 0 := by
  apply tiny_zero (Real.rpow_pos_of_pos (by norm_num) _)
  have mono : (2 : ℝ) ^ (x * 1.4426950408889634) ≤ (2 : ℝ) ^ (((-200 : ℤ) : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; nlinarith)
  rwa [Real.rpow_intCast] at mono

/-- Row 0 of the probabilities: the exponentials `e`, normalised by their sum. -/
theorem probability_row (fill : Bool) (n : Nat) (m : ℝ) (e : Fin (n+2) → ℝ)
    (hmax : back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (scores back dot dot_ok fill start.mem (n+2) 128 0) (row0 n,(0 : Fin 1),PUnit.unit) = Ext.fin m)
    (hexp : ∀ k : Fin (n+2), back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (scores back dot dot_ok fill start.mem (n+2) 128 0 (row0 n,k,PUnit.unit)) (Ext.fin m)) = Ext.fin (e k))
    (pos : (∑ k, e k) ≠ 0) (t : Fin (n+2)) :
    probabilities back dot dot_ok fill start.mem (n+2) 128 0 (row0 n,t,PUnit.unit) =
      nearestIn f8 (e t / ∑ k, e k) := by
  have sum : back.reduceSum (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (fun i : TileIndex [n+2,n+2] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (scores back dot dot_ok fill start.mem (n+2) 128 0 i)
        (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
          (scores back dot dot_ok fill start.mem (n+2) 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (row0 n,(0 : Fin 1),PUnit.unit) = Ext.fin (∑ k, e k) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (scores back dot dot_ok fill start.mem (n+2) 128 0 (row0 n,k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
        (scores back dot dot_ok fill start.mem (n+2) 128 0) (row0 n,(0 : Fin 1),PUnit.unit))) = _
    rw [hmax, hexp]
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (scores back dot dot_ok fill start.mem (n+2) 128 0 (row0 n,t,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
        (scores back dot dot_ok fill start.mem (n+2) 128 0) (row0 n,(0 : Fin 1),PUnit.unit))))
    (back.reduceSum (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (fun i : TileIndex [n+2,n+2] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (scores back dot dot_ok fill start.mem (n+2) 128 0 i)
        (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
          (scores back dot dot_ok fill start.mem (n+2) 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (row0 n,(0 : Fin 1),PUnit.unit))) = _
  rw [sum, hmax, hexp, back_div _ _ pos, back_store]

theorem sum_first (n : Nat) (a b : ℝ) :
    (∑ k : Fin (n+2), if k.val = 0 then a else b) = a + (n + 1) * b := by
  rw [Fin.sum_univ_succ]
  simp [Fin.succ_ne_zero]

/-! ### The two stored values -/

theorem candidate_result (n : Nat) (pos : 0 < n+2) (lp : 0 < 128) :
    resultValues back dot dot_ok Bool.true start.mem (n+2) 128 0 (⟨0,pos⟩,⟨0,lp⟩,PUnit.unit) =
      Ext.fin 0 := by
  rw [show ((⟨0,pos⟩ : Fin (n+2)),(⟨0,lp⟩ : Fin 128),PUnit.unit) = (row0 n,lane0,PUnit.unit) from rfl]
  have maximum : back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (scores back dot dot_ok Bool.true start.mem (n+2) 128 0) (row0 n,(0 : Fin 1),PUnit.unit) =
        Ext.fin (-9984) := by
    apply max_row_rest (n := n) _ _ (-23168) (-9984) (by norm_num)
    · show scores back dot dot_ok Bool.true start.mem (n+2) 128 0 (row0 n,(0 : Fin (n+2)),PUnit.unit) = _
      rw [candidate_score]; simp
    · intro k
      show scores back dot dot_ok Bool.true start.mem (n+2) 128 0 (row0 n,k.succ,PUnit.unit) = _
      rw [candidate_score]; simp [Fin.succ_ne_zero]
  have weight (k : Fin (n+2)) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (scores back dot dot_ok Bool.true start.mem (n+2) 128 0 (row0 n,k,PUnit.unit)) (Ext.fin (-9984))) =
        Ext.fin (if k.val = 0 then 0 else 1) := by
    rw [candidate_score]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, back_sub, back_exp_fin]
      exact far_weight (by norm_num)
    · rw [if_neg h0, if_neg h0, back_sub, add_neg_cancel, back_exp_zero]
  have total : (∑ k : Fin (n+2), if k.val = 0 then (0 : ℝ) else 1) = n + 1 := by
    rw [sum_first]; ring
  have row := probability_row Bool.true n (-9984) (fun k => if k.val = 0 then 0 else 1) maximum weight
    (by rw [total]; positivity)
  obtain ⟨y, hy⟩ := nearestIn_finite f8 (by norm_num) (by norm_num) (1 / ((n : ℝ) + 1)) (by
    rw [abs_of_nonneg (by positivity)]
    have : 1 / ((n : ℝ) + 1) ≤ 1 := by rw [div_le_one (by positivity)]; linarith [(Nat.cast_nonneg n : (0 : ℝ) ≤ n)]
    have big : (1 : ℝ) ≤ (2 : ℝ) ^ (127 : ℤ) := one_le_zpow₀ (by norm_num) (by norm_num)
    exact le_trans this big)
  have prob (t : Fin (n+2)) : probabilities back dot dot_ok Bool.true start.mem (n+2) 128 0 (row0 n,t,PUnit.unit) =
      Ext.fin (if t.val = 0 then 0 else y) := by
    rw [row, total]
    by_cases h0 : t.val = 0
    · simp only [h0, ↓reduceIte, zero_div]; exact nearestIn_zero _
    · simp only [h0, ↓reduceIte]; exact hy
  have h := dot_first (k := n+1) (probabilities back dot dot_ok Bool.true start.mem (n+2) 128 0)
    (vValues start.mem (n+2) 128 0) (row0 n) lane0
    (fun t => if t.val = 0 then 0 else y) (fun t => if t.val = 0 then 1 else 0) prob (v_col n)
    (by simp only [Fin.val_zero, ↓reduceIte, zero_mul]; exact nearestIn_zero _)
    (by intro u; simp)
  simp only [Fin.val_zero, ↓reduceIte, zero_mul] at h
  show back.cast none .fp32 .bf16 (dot (probabilities back dot dot_ok Bool.true start.mem (n+2) 128 0)
    (vValues start.mem (n+2) 128 0) (row0 n,lane0,PUnit.unit)) = _
  rw [h, back_cast16, nearestIn_zero]

/-! ### Output cell 0 of each kernel -/

theorem candidate_cell (n : Nat) (pos : 0 < n+2) :
    (execution back dot dot_ok Bool.true (15+1) (n+2) 128 pos start).val.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0) := by
  rw [execution_first back dot dot_ok Bool.true 15 (n+2) 128 pos (by decide) start,
    candidate_result n pos]

end
end VeriTile.Triton.FP.FiniteMaskAttention.FillWitness

namespace VeriTile.Triton.FP.FiniteMaskAttention.FillWitness
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.FiniteMaskAttention.OnExt
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (c c_lo c_hi c_pos sigma tiny_zero back_exp_fin
  back_add_none mask mask24 scale_value dot_ok roundP_at back_cast16s)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Reading output cell 0 after the whole loop -/

/-! ### The witness -/

/-! ### Scalar facts -/

/-! ### Scores of row 0 -/

/-! ### Row reductions -/

/-! ### The two stored values -/

theorem original_result (n : Nat) (pos : 0 < n+2) (lp : 0 < 128) :
    resultValues back dot dot_ok Bool.false start.mem (n+2) 128 0 (⟨0,pos⟩,⟨0,lp⟩,PUnit.unit) =
      Ext.fin 1 := by
  rw [show ((⟨0,pos⟩ : Fin (n+2)),(⟨0,lp⟩ : Fin 128),PUnit.unit) = (row0 n,lane0,PUnit.unit) from rfl]
  have maximum : back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (scores back dot dot_ok Bool.false start.mem (n+2) 128 0) (row0 n,(0 : Fin 1),PUnit.unit) =
        Ext.fin (-23168) := by
    apply max_row_le (n := n+1)
    · show scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (row0 n,(0 : Fin (n+2)),PUnit.unit) = _
      rw [original_score]; simp
    · intro k
      refine Or.inr ?_
      show ∃ y ≤ (-23168 : ℝ), scores back dot dot_ok Bool.false start.mem (n+2) 128 0
        (row0 n,k,PUnit.unit) = Ext.fin y
      rw [original_score]
      refine ⟨_, ?_, rfl⟩
      split_ifs <;> norm_num [mask]
  have weight (k : Fin (n+2)) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (row0 n,k,PUnit.unit)) (Ext.fin (-23168))) =
        Ext.fin (if k.val = 0 then 1 else 0) := by
    rw [original_score]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, back_sub, add_neg_cancel, back_exp_zero]
    · rw [if_neg h0, if_neg h0, back_sub, back_exp_fin]
      exact far_weight (by norm_num [mask])
  have row := probability_row Bool.false n (-23168) (fun k => if k.val = 0 then 1 else 0) maximum weight
    (by rw [sum_first]; norm_num)
  have prob (t : Fin (n+2)) : probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0 (row0 n,t,PUnit.unit) =
      Ext.fin (if t.val = 0 then 1 else 0) := by
    rw [row, sum_first]
    by_cases h0 : t.val = 0
    · simp only [h0, ↓reduceIte]; norm_num; exact one8
    · simp only [h0, ↓reduceIte]; norm_num; exact nearestIn_zero _
  have h := dot_first (k := n+1) (probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0)
    (vValues start.mem (n+2) 128 0) (row0 n) lane0
    (fun t => if t.val = 0 then 1 else 0) (fun t => if t.val = 0 then 1 else 0) prob (v_col n)
    (by simp only [Fin.val_zero, ↓reduceIte, mul_one]; exact one24)
    (by intro u; simp)
  simp only [Fin.val_zero, ↓reduceIte, mul_one] at h
  show back.cast none .fp32 .bf16 (dot (probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0)
    (vValues start.mem (n+2) 128 0) (row0 n,lane0,PUnit.unit)) = _
  rw [h, back_cast16, one8]

/-! ### Output cell 0 of each kernel -/

theorem original_cell (n : Nat) (pos : 0 < n+2) :
    (execution back dot dot_ok Bool.false (15+1) (n+2) 128 pos start).val.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1) := by
  rw [execution_first back dot dot_ok Bool.false 15 (n+2) 128 pos (by decide) start,
    original_result n pos]

end
end VeriTile.Triton.FP.FiniteMaskAttention.FillWitness

