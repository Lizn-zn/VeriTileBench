import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.ExtCandidateLoop
import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.ExtOriginalSafety
import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.RowOne
import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames
import bench.bug_detection.tasks.ben_kv_cache_decode.FPEquiv
import bench.support.FP.Rounded.Exact

/-! `ben_kv_cache_decode` is inequivalent under the rule table.

The original computes every decode row against all 32 keys and masks the
future keys with `-inf`; the candidate computes row `r` against its first
`r + 1` keys only. The two kernels therefore accumulate the final product
`p · v` over different lengths and, under a different accumulation plan,
in a different order: the original over 32 terms, the candidate over `r + 1`.

The counterexample rounding is exact everywhere except that an fp32
tensor-core step whose exact result is `1` returns `1 + 2^-23`. That is within
the `near` bound of a tensor-core step, and the rounding admits the whole
table, including MMA-ADD-ZERO: it fixes every value it returns, and it keeps
`0` exact. The hardware is free to pick the accumulation plan per length; the
witness takes the sequential chain for every length except `2`, where it
adds the two rounded products along a tree.

Inputs: `q = k = 0`, and `v` is `2` at offsets `0` and `128` (keys 0 and 1 of
head 0, column 0) and `0` elsewhere. At row 1 of head 0 both kernels see
probabilities `1/2, 1/2` on keys 0 and 1, so both products are `1`.
- Original, chain over 32 keys: `0 + 1 ↦ 1 + 2^-23`, then `+ 1 ↦ 2 + 2^-23`,
  and the 30 masked keys add `0`, which leaves it unchanged.
- Candidate, tree over 2 keys: each product `1 ↦ 1 + 2^-23`, and their sum is
  `2 + 2 · 2^-23`.
The final cast to bf16 is exact in this backend, so output offset 2048
differs. Row 0 cannot separate the kernels under MMA-ADD-ZERO; row 1 can. -/
namespace VeriTile.Bench.BugDetection.ben_kv_cache_decode.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
  (DotOracle DotSupport execution source resultValues probabilities scores
    vValues qValues kValues scale headOffset)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt renaming dotValues → maskDot
open VeriTile.Triton.FP.KVCacheDecode.OnExt
  (decodeProb decodeScores decodeResult decodeV decodeQ decodeK decode_original_safety)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

/-! ### The counterexample rounding -/

def eps : ℝ := 2 ^ (-23 : ℤ)

theorem eps_pos : 0 < eps := zpow_pos (by norm_num) _

/-- Exact, except that an fp32 tensor-core step with exact result `1` returns `1 + 2^-23`. -/
def oneMma : Rounding where
  grid _ _ := Set.univ
  round k _ d x := if k = some .mma ∧ d = .fp32 ∧ x = 1 then .fin (1 + eps) else .fin x
  into _ _ _ _ _ _ := trivial
  exactOn p d x _ := by simp
  near k p d x y h := by
    by_cases c : k = some .mma ∧ d = .fp32 ∧ x = 1
    · obtain ⟨rfl, rfl, rfl⟩ := c
      simp only [and_self, if_true] at h
      injection h with h
      subst h
      have r : roundoff p .fp32 = 2 ^ (-24 : ℤ) := by
        rcases p with _ | c
        · rfl
        · cases c <;> rfl
      have t : 0 < tiny p .fp32 := zpow_pos (by norm_num) _
      have two : eps = 2 * 2 ^ (-24 : ℤ) := by
        simp only [eps]; norm_num
      rw [show (1 : ℝ) + eps - 1 = eps by ring, abs_of_pos eps_pos, r,
        show slack (some .mma) = 2 from rfl, two]
      norm_num
      linarith
    · simp only [c, if_false] at h
      injection h with h; subst h; simpa using allowance_nonneg k p d x
  finite k p d x _ := by
    by_cases c : k = some .mma ∧ d = .fp32 ∧ x = 1
    · exact ⟨1 + eps, by simp only [c, and_self, if_true]⟩
    · exact ⟨x, by simp only [c, if_false]⟩
  odd p d x := by simp [Ext.neg]
  mono p d x x' y y' h hy hy' := by
    simp only [reduceCtorEq, false_and, if_false] at hy hy'
    injection hy with hy; injection hy' with hy'; subst hy hy'; exact h

theorem one_ne_one_add_eps : (1 : ℝ) + eps ≠ 1 := by linarith [eps_pos]

theorem oneMma_admitsTable : AdmitsTable oneMma :=
  ⟨admits_of_exact_single _ (fun _ => by simp [oneMma]) (fun _ => by simp [oneMma]),
    fmaContract_of_exact_single _ (fun _ => by simp [oneMma]),
    ⟨fun p d x y hy => by
        simp only [oneMma] at hy ⊢
        split_ifs at hy with c
        · injection hy with hy; subst hy
          simp [one_ne_one_add_eps]
        · injection hy with hy; subst hy
          simp only [ite_eq_right_iff]
          intro c'; exact absurd ⟨c'.1, c'.2.1, c'.2.2⟩ c,
      fun p d => by simp [oneMma]⟩⟩

/-- Sequential accumulation for every length except `2`, which adds along a tree. -/
def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => if k = 2 then .tree (FP.Equational.ReductionPlan.withSeed k)
    else .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

abbrev back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf oneMma plans) plans.sums

/-! ### Scalar arithmetic outside the tensor cores is exact -/

theorem back_add (p d) (a b : ℝ) : back.binary p d .add (.fin a) (.fin b) = .fin (a + b) := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.add]
theorem back_sub (p d) (a b : ℝ) : back.binary p d .sub (.fin a) (.fin b) = .fin (a + -b) := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.add, Ext.neg]
theorem back_mul (p d) (a b : ℝ) : back.binary p d .mul (.fin a) (.fin b) = .fin (a * b) := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.mul]
theorem back_div (a b : ℝ) (h : b ≠ 0) :
    back.binary (some .fp32) .real .div (.fin a) (.fin b) = .fin (a / b) := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.div, h]
theorem back_pow (p d) (a b : ℝ) (h : 0 < a) : back.binary p d .pow (.fin a) (.fin b) = .fin (a ^ b) := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.pow, h]
theorem back_literal (p d) (x : ℝ) : back.literal p d x = .fin x := by
  simp [FP.ScalarReduction.algebra, algebraOf, oneMma]
theorem back_cast (p s d) (a : ℝ) : back.cast p s d (.fin a) = .fin a := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma]
theorem back_add_negInf (p d) (a : ℝ) : back.binary p d .add (.fin a) .negInf = .negInf := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.add]
theorem back_sub_negInf (p d) (a : ℝ) : back.binary p d .sub .negInf (.fin a) = .negInf := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.add, Ext.neg]
theorem back_cast_negInf (p s d) : back.cast p s d .negInf = .negInf := by
  simp [FP.ScalarReduction.algebra, algebraOf, Rounding.apply, oneMma]
theorem back_exp_zero : back.unary (some .fp32) .exp (.fin 0) = .fin 1 := by
  simp [FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply, oneMma, Ext.mul]
theorem back_exp_negInf : back.unary (some .fp32) .exp .negInf = .fin 0 := by
  have c : (0:ℝ) < 1.4426950408889634 := by norm_num
  simp [FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply, oneMma,
    Ext.mul, Ext.isZero, Ext.positive, c, c.ne']

theorem scale_fin (dot : DotOracle) (supp : DotSupport back dot) :
    ∃ c, scale back dot supp = .fin c := by
  simp only [scale, back_literal]
  rw [back_pow _ _ _ _ (by norm_num), back_cast]
  exact ⟨_, rfl⟩

theorem back_negInf : back.negInf = Ext.negInf := rfl

theorem setupScale_fin : ∃ c, VeriTile.Triton.FP.KVCacheDecode.OnExt.setupScale back = .fin c := by
  simp only [VeriTile.Triton.FP.KVCacheDecode.OnExt.setupScale, back_literal]
  rw [back_pow _ _ _ _ (by norm_num), back_cast]
  exact ⟨_, rfl⟩

/-! ### Row reductions -/

alias foldl_max_zero := VeriTile.Bench.RoundedExt.Exact.foldl_max_zero

theorem max_row {m n : Nat} (xs : Values Ext .real [m,n+1]) (i : TileIndex [m,1])
    (h0 : xs (TileShape.replaceAxisIndex [m,n+1] 1 i (0 : Fin (n+1))) = .fin 0)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [m,n+1] 1 i k) = .fin 0 ∨
      xs (TileShape.replaceAxisIndex [m,n+1] 1 i k) = .negInf) :
    back.reduceMax (some .fp32) (shape := [m,n+1]) 1 Bool.true xs i = .fin 0 := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [m,n+1] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [m,n+1] 1 Bool.true xs i (0 : Fin (n+1))) _ = _
  have first : axisLanes [m,n+1] 1 Bool.true xs i (0 : Fin (n+1)) = .fin 0 := h0
  rw [first]
  apply foldl_max_zero
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  exact h k

theorem add_fin (d) (a b : ℝ) :
    FP.ScalarArithmetic.add (algebraOf oneMma d) (.fin a) (.fin b) = .fin (a + b) := by
  simp [FP.ScalarArithmetic.add, algebraOf, Rounding.apply, oneMma, binaryExact, Ext.add]

theorem zero_fin (d) : FP.ScalarArithmetic.zero (algebraOf oneMma d) = .fin 0 := by
  simp [FP.ScalarArithmetic.zero, algebraOf, oneMma]

theorem tree_value {n : Nat} (xs : Fin n → Ext) (f : Fin n → ℝ) (h : ∀ i, xs i = .fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf oneMma plans) xs
        (FP.ScalarArithmetic.zero (algebraOf oneMma plans)) t =
      .fin ((t.leaves.map fun o => o.elim 0 f).sum) := by
  induction t with
  | input i => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, h]
  | zero => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, zero_fin]
  | add a b iha ihb =>
      simp only [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, iha, ihb, add_fin,
        List.map_append, List.sum_append]

alias plan_sum := VeriTile.Bench.RoundedExt.Exact.plan_sum

theorem sum_row {rows width : Nat} (xs : Values Ext .real [rows,width]) (i : TileIndex [rows,1])
    (f : Fin width → ℝ)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,width] 1 i k) = .fin (f k)) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true xs i = .fin (∑ k, f k) := by
  show FP.ScalarReduction.value (algebraOf oneMma plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true xs i) f h _).trans ?_
  exact congrArg Ext.fin (plan_sum f _)

/-! ### Matrix products -/

def backDot : DotOracle := fun {_ _ _} a b i =>
  ofFloat .fp32 (dotValues oneMma none ⟨id, some .mma, some .mma, .fp32⟩ plans.dots []
    (fun j => toFloat .bf16 (a j)) (fun j => toFloat .bf16 (b j)) none i)

theorem apply_p (k : Kind) (p : Option ComputeDType) (d : FloatDType) :
    oneMma.apply k p d = oneMma.apply k none d := by
  funext e; cases e <;> rfl

theorem round_p (k : Kind) (p : Option ComputeDType) (d : FloatDType) (x : ℝ) :
    oneMma.round k p d x = oneMma.round k none d x := rfl

theorem treeSum_p (p : Option ComputeDType) (d : FloatDType) (kind : Kind) {k : Nat} (term : Fin k → Ext)
    (t : FP.Equational.ReductionTree k) :
    treeSum oneMma p d kind term t = treeSum oneMma none d kind term t := by
  induction t with
  | input i => rfl
  | zero => rfl
  | add l r ihl ihr => simp only [treeSum, ihl, ihr, apply_p (p := p)]

theorem back_dot : DotSupport back backDot := by
  intro p m k n a b
  show (algebraOf oneMma plans).dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = _
  simp only [algebraOf, dotSpec, format]
  simp
  funext ⟨i, j, u⟩
  cases u
  show ofFloat .fp32 (dotEntry oneMma p ⟨id, some .mma, some .mma, .fp32⟩ (plans.dots k) none _ _) =
    ofFloat .fp32 (dotEntry oneMma none ⟨id, some .mma, some .mma, .fp32⟩ (plans.dots k) none _ _)
  cases plans.dots k with
  | tree pl => simp only [dotEntry, treeSum_p p, apply_p (p := p)]
  | fusedChain o h => simp only [dotEntry, apply_p (p := p), round_p (p := p)]

theorem backDot_eq {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) :
    backDot a b (i,j,PUnit.unit) = ofFloat .fp32 (dotEntry oneMma none ⟨id, some .mma, some .mma, .fp32⟩
      (plans.dots k) none (fun t => toFloat .bf16 (a (i,t,PUnit.unit)))
      (fun t => toFloat .bf16 (b (t,j,PUnit.unit)))) := rfl

theorem plans_chain {k : Nat} (hk : k ≠ 2) :
    plans.dots k = .fusedChain (List.finRange k) (List.Perm.refl _) := by
  simp [plans, hk]

theorem plans_two : plans.dots 2 = .tree (FP.Equational.ReductionPlan.withSeed 2) := rfl

theorem round_zero : oneMma.round none none .fp32 0 = .fin 0 := by simp [oneMma]

theorem fin_add (a b : ℝ) : (Ext.fin a).add (.fin b) = .fin (a + b) := rfl

theorem keep (u : ℝ) (hu : u ≠ 1) : oneMma.apply (some .mma) none .fp32 (.fin u) = .fin u := by
  simp [Rounding.apply, oneMma, hu]

theorem bump : oneMma.apply (some .mma) none .fp32 (.fin 1) = .fin (1 + eps) := by
  simp [Rounding.apply, oneMma]

theorem dot_chain {m k n : Nat} (hk : k ≠ 2) (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) :
    backDot a b (i,j,PUnit.unit) = (List.finRange k).foldl (fun acc t =>
      oneMma.apply (some .mma) none .fp32 (acc.add ((a (i,t,PUnit.unit)).mul (b (t,j,PUnit.unit))))) (.fin 0) := by
  rw [backDot_eq, plans_chain hk]
  simp only [dotEntry, ofFloat, toFloat, id_eq, Option.getD_none, ite_self, round_zero]

/-- Zero products leave an accumulator other than `1` unchanged. -/
theorem zero_tail {k : Nat} (x y : Fin k → Ext) (l : List (Fin k))
    (hz : ∀ t ∈ l, (x t).mul (y t) = .fin 0) (a : ℝ) (ha : a ≠ 1) :
    l.foldl (fun acc t => oneMma.apply (some .mma) none .fp32 (acc.add ((x t).mul (y t)))) (.fin a) =
      .fin a := by
  induction l with
  | nil => rfl
  | cons t l ih =>
    rw [List.foldl_cons, hz t (List.mem_cons_self ..)]
    have step : oneMma.apply (some .mma) none .fp32 ((Ext.fin a).add (.fin 0)) = .fin a := by
      simp only [Ext.add, add_zero]; exact keep a ha
    rw [step]
    exact ih (fun t ht => hz t (List.mem_cons_of_mem _ ht))

theorem dot_zero {m k n : Nat} (hk : k ≠ 2) (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n)
    (hz : ∀ t, (a (i,t,PUnit.unit)).mul (b (t,j,PUnit.unit)) = .fin 0) :
    backDot a b (i,j,PUnit.unit) = .fin 0 := by
  rw [dot_chain hk]
  exact zero_tail (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit)) _ (fun t _ => hz t) 0
    (by norm_num)

theorem two_ne : (2 : ℝ) + eps ≠ 1 := by linarith [eps_pos]

/-- The chain with two unit products and zero products after them: `2 + 2^-23`. -/
theorem dot_chain_two {m k n : Nat} (a : Values Ext .bf16 [m,k+1+1]) (b : Values Ext .bf16 [k+1+1,n])
    (i : Fin m) (j : Fin n) (hk : k+1+1 ≠ 2)
    (h0 : (a (i,0,PUnit.unit)).mul (b (0,j,PUnit.unit)) = .fin 1)
    (h1 : (a (i,(0 : Fin (k+1)).succ,PUnit.unit)).mul (b ((0 : Fin (k+1)).succ,j,PUnit.unit)) = .fin 1)
    (hz : ∀ t : Fin k, (a (i,t.succ.succ,PUnit.unit)).mul (b (t.succ.succ,j,PUnit.unit)) = .fin 0) :
    backDot a b (i,j,PUnit.unit) = .fin (2 + eps) := by
  rw [dot_chain hk]
  simp only [List.finRange_succ, List.foldl_cons, List.foldl_map]
  rw [h0, h1]
  have s1 : oneMma.apply (some .mma) none .fp32 ((Ext.fin 0).add (.fin 1)) = .fin (1 + eps) := by
    simp only [Ext.add, zero_add]; exact bump
  have s2 : oneMma.apply (some .mma) none .fp32 ((Ext.fin (1 + eps)).add (.fin 1)) = .fin (2 + eps) := by
    simp only [Ext.add]; rw [show (1 : ℝ) + eps + 1 = 2 + eps by ring]; exact keep _ two_ne
  rw [s1, s2]
  exact zero_tail (fun t => a (i,t.succ.succ,PUnit.unit)) (fun t => b (t.succ.succ,j,PUnit.unit)) _
    (fun t _ => hz t) _ two_ne

/-- The tree over two unit products: `2 + 2 · 2^-23`. -/
theorem dot_two {m n : Nat} (a : Values Ext .bf16 [m,2]) (b : Values Ext .bf16 [2,n]) (i : Fin m) (j : Fin n)
    (h0 : (a (i,0,PUnit.unit)).mul (b (0,j,PUnit.unit)) = .fin 1)
    (h1 : (a (i,1,PUnit.unit)).mul (b (1,j,PUnit.unit)) = .fin 1) :
    backDot a b (i,j,PUnit.unit) = .fin (2 + 2 * eps) := by
  have tree : (FP.Equational.ReductionPlan.withSeed 2).tree =
      .add (.input 0) (.add (.input 1) .zero) := rfl
  rw [backDot_eq, plans_two]
  simp only [dotEntry, tree, treeSum, ofFloat, toFloat, id_eq, round_zero, h0, h1, bump, fin_add,
    add_zero]
  rw [keep _ one_ne_one_add_eps, fin_add, show (1 : ℝ) + eps + (1 + eps) = 2 + 2 * eps by ring]
  exact keep _ (by linarith [eps_pos])

/-! ### The witness memory -/

def vval (n : Nat) : Ext := if n = 0 ∨ n = 128 then .fin 2 else .fin 0

def witnessMem : RegionName → Nat → Cell Ext :=
  fun r n => Cell.mk .bf16 (if r = "v" then vval n else .fin 0)

theorem read_q (n : Nat) : Cell.read .bf16 (witnessMem "q" n) = .fin 0 := by
  simp [witnessMem, Cell.read]
theorem read_k (n : Nat) : Cell.read .bf16 (witnessMem "k" n) = .fin 0 := by
  simp [witnessMem, Cell.read]
theorem read_v (n : Nat) : Cell.read .bf16 (witnessMem "v" n) = vval n := by
  simp [witnessMem, Cell.read]

theorem zero_mul_vval (n : Nat) : (Ext.fin 0).mul (vval n) = .fin 0 := by
  unfold vval; split <;> simp [Ext.mul]

theorem half_mul_two : (Ext.fin (1 / 2)).mul (.fin 2) = .fin 1 := by
  simp only [Ext.mul]; norm_num

theorem inv_two_mul_two : (Ext.fin 2⁻¹).mul (.fin 2) = .fin 1 := by
  simp only [Ext.mul]; norm_num

/-! ### Row 1 of head 0 in the original -/

theorem orig_scores (c : Fin 32) :
    scores back backDot back_dot Bool.false witnessMem 32 128 0 (⟨1, by decide⟩, c, PUnit.unit) =
      if c.val ≤ 1 then .fin 0 else .negInf := by
  obtain ⟨sc, hsc⟩ := scale_fin backDot back_dot
  have hp : maskDot back backDot back_dot (qValues witnessMem 32 128 0) (kValues witnessMem 32 128 0)
      (⟨1, by decide⟩, c, PUnit.unit) = .fin 0 :=
    dot_zero (by decide) _ _ _ _ fun t => by simp [qValues, kValues, read_q, read_k, Ext.mul]
  simp only [scores, hp, back_cast, hsc, back_mul, zero_mul]
  by_cases h : c.val ≤ 1
  · have : ¬ (1 < c.val) := by omega
    simp [h, this, back_literal, back_add, back_cast]
  · have : 1 < c.val := by omega
    simp [h, this, back_negInf, back_add_negInf, back_cast_negInf]

theorem prob_row {m n : Nat} (S : Values Ext .real [m,n+1+1]) (r : Fin m)
    (hS : ∀ k : Fin (n+1+1), S (r,k,PUnit.unit) = if k.val ≤ 1 then .fin 0 else .negInf)
    (c : Fin (n+1+1)) :
    let maximum := back.reduceMax (some .fp32) (shape:=[m,n+1+1]) 1 Bool.true S
    let e := fun i : TileIndex [m,n+1+1] =>
      back.unary (some .fp32) .exp
        (back.binary (some .fp32) .real .sub (S i) (maximum (i.1,(0 : Fin 1),PUnit.unit)))
    let total := back.reduceSum (some .fp32) (shape:=[m,n+1+1]) 1 Bool.true e
    back.cast none .real .bf16
      (back.binary (some .fp32) .real .div (e (r,c,PUnit.unit)) (total (r,(0 : Fin 1),PUnit.unit))) =
      if c.val ≤ 1 then .fin (1 / 2) else .fin 0 := by
  intro maximum e total
  have hmax : maximum (r,(0 : Fin 1),PUnit.unit) = .fin 0 :=
    max_row S (r,(0 : Fin 1),PUnit.unit) ((hS 0).trans (by simp))
      (fun k => by
        have h := hS k
        split_ifs at h
        · exact Or.inl h
        · exact Or.inr h)
  have he : ∀ k : Fin (n+1+1), e (r,k,PUnit.unit) = .fin (if k.val ≤ 1 then 1 else 0) := by
    intro k
    show back.unary (some .fp32) .exp
        (back.binary (some .fp32) .real .sub (S (r,k,PUnit.unit)) (maximum (r,(0 : Fin 1),PUnit.unit))) = _
    rw [hmax, hS k]
    by_cases h : k.val ≤ 1
    · simp only [h, if_true, back_sub, neg_zero, add_zero, back_exp_zero]
    · simp only [h, if_false, back_sub_negInf, back_exp_negInf]
  have htotal : total (r,(0 : Fin 1),PUnit.unit) = .fin 2 := by
    refine (sum_row e (r,(0 : Fin 1),PUnit.unit) (fun k => if k.val ≤ 1 then 1 else 0) (fun k => he k)).trans ?_
    rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp
    norm_num
  rw [he c, htotal, back_div _ _ two_ne_zero]
  by_cases h : c.val ≤ 1 <;> simp [h, back_cast]

theorem orig_prob (c : Fin 32) :
    probabilities back backDot back_dot Bool.false witnessMem 32 128 0 (⟨1, by decide⟩, c, PUnit.unit) =
      if c.val ≤ 1 then .fin (1 / 2) else .fin 0 :=
  prob_row (n := 30) _ ⟨1, by decide⟩ orig_scores c

theorem orig_value :
    resultValues back backDot back_dot Bool.false witnessMem 32 128 0 (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit) =
      .fin (2 + eps) := by
  have h := dot_chain_two (k := 30) (probabilities back backDot back_dot Bool.false witnessMem 32 128 0)
    (vValues witnessMem 32 128 0) ⟨1, by decide⟩ ⟨0, by decide⟩ (by decide)
    (by rw [orig_prob]; simp [vValues, read_v, vval, half_mul_two, inv_two_mul_two])
    (by rw [orig_prob]; simp [vValues, read_v, vval, half_mul_two, inv_two_mul_two])
    (fun t => by
      rw [orig_prob t.succ.succ]
      have : ¬ ((t.succ.succ : Fin 32).val ≤ 1) := by simp
      rw [if_neg this]
      simp only [vValues, read_v]
      exact zero_mul_vval _)
  simp only [resultValues, maskDot]
  rw [h, back_cast]

/-! ### Row 1 of head 0 in the candidate -/

theorem cand_scores (i : TileIndex [1,2]) :
    decodeScores back backDot witnessMem 1 2 128 0 i = .fin 0 := by
  obtain ⟨sc, hsc⟩ := setupScale_fin
  obtain ⟨a, b, ⟨⟩⟩ := i
  have hp : backDot (decodeQ witnessMem 1 128 0) (decodeK witnessMem 2 128 0) (a, b, PUnit.unit) = .fin 0 :=
    dot_zero (by decide) _ _ _ _ fun t => by simp [decodeQ, decodeK, Cell.read, witnessMem, Ext.mul]
  simp only [decodeScores, hp, back_cast, hsc, back_mul, zero_mul]

theorem cand_prob (c : Fin 2) : decodeProb back backDot witnessMem 1 2 128 0 (0, c, PUnit.unit) = .fin (1 / 2) := by
  have hmax : back.reduceMax (some .fp32) (shape:=[1,2]) 1 Bool.true
      (decodeScores back backDot witnessMem 1 2 128 0) (0,0,PUnit.unit) = .fin 0 :=
    max_row (n := 1) _ _ (cand_scores _) (fun k => Or.inl (cand_scores _))
  have he : ∀ b : Fin 2, back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (decodeScores back backDot witnessMem 1 2 128 0 (0, b, PUnit.unit))
      (back.reduceMax (some .fp32) (shape:=[1,2]) 1 Bool.true
        (decodeScores back backDot witnessMem 1 2 128 0) (0,0,PUnit.unit))) = .fin 1 := by
    intro b
    rw [hmax, cand_scores, back_sub, neg_zero, add_zero, back_exp_zero]
  have htotal : back.reduceSum (some .fp32) (shape:=[1,2]) 1 Bool.true
      (fun i : TileIndex [1,2] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (decodeScores back backDot witnessMem 1 2 128 0 (0, i.2.1, PUnit.unit))
        (back.reduceMax (some .fp32) (shape:=[1,2]) 1 Bool.true
          (decodeScores back backDot witnessMem 1 2 128 0) (0,0,PUnit.unit)))) (0,0,PUnit.unit) = .fin 2 :=
    (sum_row _ _ (fun _ => (1:ℝ)) (fun k => he _)).trans (by norm_num)
  simp only [decodeProb]
  rw [he c, htotal, back_div _ _ two_ne_zero, back_cast]

theorem cand_value :
    decodeResult back backDot witnessMem 1 2 128 0 (0, ⟨0, by decide⟩, PUnit.unit) = .fin (2 + 2 * eps) := by
  have h := dot_two (decodeProb back backDot witnessMem 1 2 128 0) (decodeV witnessMem 2 128 0)
    0 ⟨0, by decide⟩
    (by rw [cand_prob]; simp [decodeV, Cell.read, witnessMem, vval, half_mul_two, inv_two_mul_two])
    (by rw [cand_prob]; simp [decodeV, Cell.read, witnessMem, vval, half_mul_two, inv_two_mul_two])
  simp only [decodeResult]
  rw [h, back_cast]

/-- The candidate's result reads only `q`, `k` and `v`. -/
theorem decode_congr (M : Algebra Ext) (dot : DotOracle) (m m' : RegionName → Nat → Cell Ext)
    (hq : m "q" = m' "q") (hk : m "k" = m' "k") (hv : m "v" = m' "v") (row width depth head : Nat) :
    decodeResult M dot m row width depth head = decodeResult M dot m' row width depth head := by
  have eq : decodeQ m row depth head = decodeQ m' row depth head := by
    funext i; simp only [decodeQ, hq]
  have ek : decodeK m width depth head = decodeK m' width depth head := by
    funext i; simp only [decodeK, hk]
  have ev : decodeV m width depth head = decodeV m' width depth head := by
    funext i; simp only [decodeV, hv]
  unfold decodeResult decodeProb decodeScores
  rw [eq, ek, ev]

/-! ### The witness -/

abbrev interface := IO.FP.io Ext

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

alias original_source := VeriTile.Triton.FP.KVCacheDecode.OnExt.original_instance

def vals : interface.Inputs :=
  Fin.cases (fun _ => Ext.fin 0) (Fin.cases (fun _ => Ext.fin 0)
    (Fin.cases (fun j => vval (TileShape.linearIndex _ j)) (fun i => Fin.elim0 i)))

def witnessState : State Ext where
  mem := witnessMem
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def capacity (r : RegionName) : Nat :=
  if r = "q" then 65536 else if r = "k" then 65536 else if r = "v" then 65536
  else if r = "out" then 65536 else 0

def bounds (r : RegionName) : Nat := if r ∈ interface.buffers then capacity r else 0

theorem bound_q : bounds "q" = 65536 := by decide +kernel
theorem bound_k : bounds "k" = 65536 := by decide +kernel
theorem bound_v : bounds "v" = 65536 := by decide +kernel
theorem bound_out : bounds "out" = 65536 := by decide +kernel

private theorem inputFits (port : Fin interface.inputs.length) :
    TileShape.product interface.inputs[port].shape ≤ bounds interface.inputs[port].buf := by
  fin_cases port
  · decide +kernel
  · decide +kernel
  · decide +kernel
private theorem outputFits (port : Fin interface.outputs.length) :
    TileShape.product interface.outputs[port].shape ≤ bounds interface.outputs[port].buf := by
  fin_cases port
  decide +kernel
private theorem scratchFits (port : Fin interface.scratch.length) :
    TileShape.product interface.scratch[port].shape ≤ bounds interface.scratch[port].buf := by
  exact Fin.elim0 port

theorem bounded : interface.InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds,if_neg outside]
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (inputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (outputFits i)
  · intro i j _
    exact (TileShape.linearIndex_lt _ j).trans_le (scratchFits i)

theorem witness_typed : interface.InputCells vals witnessState := by
  intro port j _
  fin_cases port
  · rfl
  · rfl
  · rfl

theorem bounded_vval (n : Nat) : Bounded (vval n) := by
  unfold vval
  split
  · exact ⟨2, rfl, by norm_num [standardBound]⟩
  · exact ⟨0, rfl, by norm_num [standardBound]⟩

theorem standard_inputs : StandardInputs interface vals := by
  intro i j _
  fin_cases i
  · exact bounded_vval 1
  · exact bounded_vval 1
  · exact bounded_vval _

theorem fragment (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (heads seq depth : Nat) (pos : 0<seq) (depthPos : 0<depth) (s : State Ext) (i : TileIndex [seq,depth]) :
    ∃ t, run M (source Bool.false (heads+1) seq depth).surfaceBody s = some t ∧
      t.mem "out" (headOffset (heads+1) depth 0 i) = Cell.mk .bf16
        (resultValues M dot supports Bool.false s.mem seq depth 0 i) :=
  ⟨_, (execution M dot supports Bool.false (heads+1) seq depth pos s).property,
    RowOne.execution_row M dot supports Bool.false heads seq depth pos depthPos s i⟩

theorem original_fragment (s : State Ext) (hs : s.mem = witnessMem) :
    ∃ t, run back (source Bool.false 16 32 128).surfaceBody s = some t ∧
      t.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (2 + eps)) := by
  obtain ⟨t, ran, out⟩ := fragment back backDot back_dot 15 32 128 (by decide) (by decide) s
    (⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit)
  have offset : headOffset (15+1) 128 0 ((⟨1, by decide⟩, ⟨0, by decide⟩, PUnit.unit) : TileIndex [32,128]) =
    2048 := rfl
  rw [offset, hs, orig_value] at out
  exact ⟨t, ran, out⟩

theorem original_cell :
    ∃ a, runSchedule [job Kernels.original oneMma plans] witnessState = some a ∧
      ScheduleSafe bounds [job Kernels.original oneMma plans] witnessState ∧
      a.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (2 + eps)) := by
  have hmem : ((job Kernels.original oneMma plans).initial witnessState).mem = witnessMem :=
    Invocation.initial_mem _ _
  obtain ⟨a, runL, outL⟩ := original_fragment _ hmem
  have safeL := decode_original_safety back backDot back_dot bounds (by rw [bound_q]) (by rw [bound_k])
    (by rw [bound_v]) (by rw [bound_out]) ((job Kernels.original oneMma plans).initial witnessState)
  refine ⟨a, ?_, ?_, outL⟩
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,original_source] using runL
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,original_source] using safeL

theorem candidate_cell :
    ∃ b, runSchedule [job Kernels.candidate oneMma plans] witnessState = some b ∧
      ScheduleSafe bounds [job Kernels.candidate oneMma plans] witnessState ∧
      b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (2 + 2 * eps)) := by
  have hmem : ((job Kernels.candidate oneMma plans).initial witnessState).mem = witnessMem :=
    Invocation.initial_mem _ _
  obtain ⟨b, trace, mid, midMem, outR⟩ := RowOne.candidate_row_one back backDot back_dot 128
    (by decide) (by decide) bounds
    (by rw [bound_q]) (by rw [bound_k]) (by rw [bound_v]) (by rw [bound_out])
    ((job Kernels.candidate oneMma plans).initial witnessState)
  rw [hmem] at midMem
  rw [decode_congr back backDot mid.mem witnessMem (midMem "q" (by decide)) (midMem "k" (by decide))
    (midMem "v" (by decide)), cand_value] at outR
  refine ⟨b, ?_, ?_, outR⟩
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,VeriTile.Triton.FP.KVCacheDecode.candidate_source]
      using trace.ran
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,VeriTile.Triton.FP.KVCacheDecode.candidate_source]
      using trace.safe

theorem values_ne : (2 : ℝ) + eps ≠ 2 + 2 * eps := by
  intro h; linarith [eps_pos]

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (2 + eps)))
    (hr : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (2 + 2 * eps))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact values_ne values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨left, runLeft, safeLeft, cellLeft⟩ := original_cell
  obtain ⟨right, runRight, safeRight, cellRight⟩ := candidate_cell
  exact ⟨oneMma, oneMma_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨2048, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

#axiomsClean inequivalent

end
end VeriTile.Bench.BugDetection.ben_kv_cache_decode.Rounded
