import bench.support.FP.Rounded.SumBound

/-! Bounds for one entry of a tensor-core matrix product of bf16 inputs.

Under the table row `MMA-ADD-ZERO` (`MmaAddZero`: a tensor-core step adding zero
products leaves its accumulator unchanged, and maps `0` to `0`), adding a
padding zero to a partial sum is exact. Every entry of a product of `n ≤ 128`
terms whose inputs are bounded by `2^15` is then finite and at most `2^39` in
magnitude, for every accumulation plan: an addition tree with any number of
padding zeros, or a fused chain. Without the row the padding is unbounded and
an entry may overflow (see `NOTES.md`). -/
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondBound
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Triton.FP.Equational VeriTile.Triton.FP.ReductionSchedule
noncomputable section
set_option maxHeartbeats 4000000

theorem fmt (p : Option ComputeDType) : format p .fp32 = ⟨24, 127, -150⟩ := by
  rcases p with _ | p
  · rfl
  · cases p <;> rfl

variable (r : Rounding)

theorem round_facts (p : Option ComputeDType) :
    roundoff p .fp32 = 1 / 2 ^ 24 ∧ tiny p .fp32 = 1 / 2 ^ 150 ∧ safeMax p .fp32 = 2 ^ 127 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [roundoff, fmt]; norm_num
  · rw [tiny, fmt]; norm_num
  · rw [safeMax, fmt]; norm_num

/-- One rounding of slack at most 2 of a moderate value: finite, representable,
and within `2^-20` relative plus `2^-20` absolute. -/
theorem step (k : Kind) (hk : slack k ≤ 2) (p : Option ComputeDType) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round k p .fp32 x = .fin y ∧ y ∈ r.grid p .fp32 ∧
      |y| ≤ |x| + |x| / 2 ^ 20 + 1 / 2 ^ 20 := by
  obtain ⟨hu, ht, hS⟩ := round_facts p
  have fits : |x| ≤ safeMax p .fp32 := by rw [hS]; linarith [show (2 : ℝ) ^ 100 ≤ 2 ^ 127 by norm_num]
  obtain ⟨y, hy⟩ := r.finite k p .fp32 x fits
  have near := r.near k p .fp32 x y hy
  rw [hu, ht] at near
  have inner : 0 ≤ 1 / 2 ^ 24 * |x| + 1 / 2 ^ 150 := by positivity
  have near2 : |y - x| ≤ 2 * (1 / 2 ^ 24 * |x| + 1 / 2 ^ 150) :=
    near.trans (mul_le_mul_of_nonneg_right hk inner)
  refine ⟨y, hy, r.into _ _ _ _ _ hy, ?_⟩
  have tri : |y| ≤ |y - x| + |x| := by
    calc |y| = |(y - x) + x| := by ring_nf
      _ ≤ _ := abs_add_le _ _
  have ax := abs_nonneg x
  have c1 : (2 : ℝ) * (1 / 2 ^ 24 * |x|) ≤ |x| / 2 ^ 20 := by
    rw [div_eq_mul_inv]; nlinarith
  have c2 : (2 : ℝ) * (1 / 2 ^ 150) ≤ 1 / 2 ^ 20 := by norm_num
  linarith

theorem slack_mma : slack (some .mma) = 2 := rfl

/-- A partial sum that `MMA-ADD-ZERO` keeps fixed: `0`, or the output of a
tensor-core step. -/
def Fixed (p : Option ComputeDType) (y : ℝ) : Prop :=
  y = 0 ∨ ∃ x, r.round (some .mma) p .fp32 x = .fin y

theorem fixed_round (hm : MmaAddZero r) {p : Option ComputeDType} {y : ℝ} (h : Fixed r p y) :
    r.round (some .mma) p .fp32 y = .fin y := by
  rcases h with rfl | ⟨x, hx⟩
  · exact hm.2 p .fp32
  · exact hm.1 p .fp32 x y hx

/-- An addition tree of tensor-core steps over leaves of magnitude at most
`2^31` that are tensor-core outputs: padding zeros change nothing, and each
genuine addition grows the bound by less than one leaf. -/
theorem tree_bound (hm : MmaAddZero r) (p : Option ComputeDType) {n : ℕ} (term : Fin n → Ext)
    (c : Fin n → ℝ) (hc : ∀ i, term i = .fin (c i)) (hf : ∀ i, Fixed r p (c i))
    (hL : ∀ i, |c i| ≤ 2 ^ 31) (t : ReductionTree n) (ht : (lanes t).length ≤ 128) :
    ∃ y, treeSum r p .fp32 (some .mma) term t = .fin y ∧ Fixed r p y ∧
      ((lanes t).length = 0 → y = 0) ∧
      (1 ≤ (lanes t).length → |y| + 2 ^ 31 ≤ 2 * ((lanes t).length : ℝ) * 2 ^ 31) := by
  induction t with
  | input i =>
    refine ⟨c i, by simp [treeSum, hc], hf i, by simp [lanes], ?_⟩
    intro _
    simp only [lanes, List.length_singleton, Nat.cast_one]
    linarith [hL i]
  | zero =>
    have z := round_zero r p .fp32
    exact ⟨0, by simp [treeSum, z], Or.inl rfl, fun _ => rfl, by simp [lanes]⟩
  | add l rt ihl ihr =>
    have len : (lanes (ReductionTree.add l rt)).length = (lanes l).length + (lanes rt).length := by
      simp [lanes]
    obtain ⟨yl, vl, gl, zl, bl⟩ := ihl (by omega)
    obtain ⟨yr, vr, gr, zr, br⟩ := ihr (by omega)
    have node : treeSum r p .fp32 (some .mma) term (.add l rt) = r.round (some .mma) p .fp32 (yl + yr) := by
      simp [treeSum, vl, vr, Ext.add, Rounding.apply]
    rcases Nat.eq_zero_or_pos (lanes l).length with l0 | lpos
    · have := zl l0; subst this
      refine ⟨yr, ?_, gr, ?_, ?_⟩
      · rw [node, zero_add]; exact fixed_round r hm gr
      · intro h; exact zr (by omega)
      · intro h; rw [len, l0, Nat.zero_add]; exact br (by omega)
    rcases Nat.eq_zero_or_pos (lanes rt).length with r0 | rpos
    · have := zr r0; subst this
      refine ⟨yl, ?_, gl, ?_, ?_⟩
      · rw [node, add_zero]; exact fixed_round r hm gl
      · intro h; exact zl (by omega)
      · intro h; rw [len, r0, Nat.add_zero]; exact bl (by omega)
    have bl' := bl lpos
    have br' := br rpos
    have total : ((lanes l).length : ℝ) + (lanes rt).length ≤ 128 := by
      have : (lanes l).length + (lanes rt).length ≤ 128 := by omega
      exact_mod_cast this
    have sabs : |yl + yr| ≤ (2 * (((lanes l).length : ℝ) + (lanes rt).length) - 2) * 2 ^ 31 := by
      have := abs_add_le yl yr; nlinarith
    have small : |yl + yr| ≤ 2 ^ 100 := by
      have : (2 * (((lanes l).length : ℝ) + (lanes rt).length) - 2) * 2 ^ 31 ≤ 2 ^ 100 := by nlinarith
      linarith
    obtain ⟨y, vy, -, by'⟩ := step r (some .mma) (le_of_eq slack_mma) p (yl + yr) small
    refine ⟨y, by rw [node, vy], Or.inr ⟨_, vy⟩, by intro h; omega, ?_⟩
    intro _
    rw [len]
    push_cast
    have d1 : |yl + yr| / 2 ^ 20 ≤ (2 * (((lanes l).length : ℝ) + (lanes rt).length) - 2) * 2 ^ 11 := by
      rw [div_le_iff₀ (by norm_num)]; nlinarith
    nlinarith

/-- A fused chain of tensor-core steps over exact products of magnitude at most `2^30`. -/
theorem chain_bound (p : Option ComputeDType) {n : ℕ} (x y : Fin n → Ext) (a b : Fin n → ℝ)
    (hx : ∀ t, x t = .fin (a t)) (hy : ∀ t, y t = .fin (b t)) (hab : ∀ t, |a t * b t| ≤ 2 ^ 30) :
    ∀ (l : List (Fin n)) (acc : ℝ) (i : ℕ), |acc| ≤ 2 * (i : ℝ) * 2 ^ 31 → i + l.length ≤ 128 →
      ∃ v, l.foldl (fun acc t => r.apply (some .mma) p .fp32 (acc.add ((x t).mul (y t)))) (.fin acc) = .fin v ∧
        |v| ≤ 2 * ((i + l.length : ℕ) : ℝ) * 2 ^ 31 := by
  intro l
  induction l with
  | nil => intro acc i h _; exact ⟨acc, rfl, by simpa using h⟩
  | cons t l ih =>
    intro acc i h hi
    have il : (i : ℝ) ≤ 127 := by
      have : i ≤ 127 := by simp at hi; omega
      exact_mod_cast this
    have sabs : |acc + a t * b t| ≤ 2 * (i : ℝ) * 2 ^ 31 + 2 ^ 30 := by
      have := abs_add_le acc (a t * b t); linarith [hab t]
    have small : |acc + a t * b t| ≤ 2 ^ 100 := by nlinarith
    obtain ⟨v1, hv1, -, bv1⟩ := step r (some .mma) (le_of_eq slack_mma) p _ small
    have first : r.apply (some .mma) p .fp32 ((Ext.fin acc).add ((x t).mul (y t))) = .fin v1 := by
      simp [hx, hy, Ext.add, Ext.mul, Rounding.apply, hv1]
    have d1 : |acc + a t * b t| / 2 ^ 20 ≤ (2 * (i : ℝ) * 2 ^ 31 + 2 ^ 30) / 2 ^ 20 :=
      div_le_div_of_nonneg_right sabs (by norm_num)
    have b1 : |v1| ≤ 2 * ((i + 1 : ℕ) : ℝ) * 2 ^ 31 := by
      push_cast
      have : (2 * (i : ℝ) * 2 ^ 31 + 2 ^ 30) / 2 ^ 20 = (i : ℝ) * 2 ^ 12 + 2 ^ 10 := by ring
      nlinarith
    obtain ⟨v, hv, bv⟩ := ih v1 (i + 1) b1 (by simp at hi; omega)
    refine ⟨v, ?_, ?_⟩
    · simp only [List.foldl_cons]; rw [first]; exact hv
    · have : i + 1 + l.length = i + (t :: l).length := by simp; omega
      rw [this] at bv; exact bv

theorem plan_lanes {n : ℕ} (pl : ReductionPlan n) : (lanes pl.tree).length = n := by
  rw [lanes_filter]
  have h := (pl.valid.filterMap id).length_eq
  simpa [List.filterMap_append] using h

/-- Every entry of a tensor-core product of `n ≤ 128` bf16 terms bounded by
`2^15` is finite and at most `2^39`, for either accumulation plan. -/
theorem entry_bound (hm : MmaAddZero r) (p : Option ComputeDType) {n : ℕ} (hn : n ≤ 128)
    (plan : DotPlan n) (x y : Fin n → Ext) (a b : Fin n → ℝ)
    (hx : ∀ t, x t = .fin (a t)) (hy : ∀ t, y t = .fin (b t))
    (ha : ∀ t, |a t| ≤ 2 ^ 15) (hb : ∀ t, |b t| ≤ 2 ^ 15) :
    ∃ v, dotEntry r p ⟨id, some .mma, some .mma, .fp32⟩ plan none x y = .fin v ∧ |v| ≤ 2 ^ 39 := by
  have hab : ∀ t, |a t * b t| ≤ 2 ^ 30 := by
    intro t; rw [abs_mul]
    have := mul_le_mul (ha t) (hb t) (abs_nonneg _) (by norm_num)
    linarith
  have nreal : (n : ℝ) ≤ 128 := by exact_mod_cast hn
  cases plan with
  | tree pl =>
    have leaf : ∀ t, ∃ c, r.apply (some .mma) p .fp32 ((id (x t)).mul (id (y t))) = .fin c ∧
        Fixed r p c ∧ |c| ≤ 2 ^ 31 := by
      intro t
      obtain ⟨c, hc, -, bc⟩ := step r (some .mma) (le_of_eq slack_mma) p (a t * b t)
        ((hab t).trans (by norm_num))
      refine ⟨c, by simp [hx, hy, Ext.mul, Rounding.apply, hc], Or.inr ⟨_, hc⟩, ?_⟩
      have := hab t
      have : |a t * b t| / 2 ^ 20 ≤ 2 ^ 30 / 2 ^ 20 := div_le_div_of_nonneg_right this (by norm_num)
      norm_num at this ⊢
      linarith
    choose c hc gc bc using leaf
    obtain ⟨v, hv, -, zv, bv⟩ := tree_bound r hm p _ c hc gc bc pl.tree (by rw [plan_lanes]; exact hn)
    refine ⟨v, by simpa [dotEntry] using hv, ?_⟩
    rw [plan_lanes] at zv bv
    rcases Nat.eq_zero_or_pos n with n0 | npos
    · rw [zv n0]; norm_num
    · have := bv npos
      nlinarith [abs_nonneg v]
  | fusedChain order perm =>
    have len : order.length = n := by simpa using perm.length_eq
    obtain ⟨v, hv, bv⟩ := chain_bound r p x y a b hx hy hab order 0 0 (by simp) (by omega)
    refine ⟨v, ?_, ?_⟩
    · simpa [dotEntry, round_zero r p .fp32] using hv
    · rw [len] at bv; push_cast at bv; nlinarith

#axiomsClean entry_bound
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondBound
