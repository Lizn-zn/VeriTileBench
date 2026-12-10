import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalClamp
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source Formats
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def trunc (x : ℝ) : ℤ := if 0≤x then ⌊x⌋ else ⌈x⌉

theorem signed_trunc_bounds (x : ℝ) (lim : ℤ) (pos : 0<lim)
    (lo : -(lim:ℝ)-1 < x) (hi : x < lim) : -lim≤trunc x ∧ trunc x < lim := by
  unfold trunc
  split
  · have nonneg : 0 ≤ ⌊x⌋ := Int.floor_nonneg.mpr (by assumption)
    exact ⟨by omega,Int.floor_lt.mpr hi⟩
  · have ceilneg : ⌈x⌉ ≤ 0 := Int.ceil_le.mpr (by norm_num;linarith)
    constructor
    · apply Int.le_ceil_iff.mpr
      push_cast
      linarith
    · omega

theorem unsigned_trunc_bounds (x : ℝ) (lim : ℕ) (lo : 0≤x) (hi : x<lim) : ⌊x⌋.toNat<lim := by
  have q : ⌊x⌋ < (lim:ℤ) := Int.floor_lt.mpr (by exact_mod_cast hi)
  have nonneg : 0 ≤ ⌊x⌋ := Int.floor_nonneg.mpr lo
  omega

theorem clamp_integer (r : Rounding) (k : IntegerKind) (x : ℝ) (hx : |x|≤32769) :
    ∃ z, clamp r k.lower k.upper (.fin x)=.fin z ∧
      (k.signed=Bool.true → -(2:ℤ)^(k.bits-1)≤trunc z ∧ trunc z<(2:ℤ)^(k.bits-1)) ∧
      (k.signed=Bool.false → 0≤z ∧ ⌊z⌋.toNat<2^k.bits) := by
  have ⟨lo0,hi0,ord⟩ := integer_bounds k
  have lb : |(k.lower : ℝ)|≤(2:ℝ)^65 := by cases k <;> norm_num [IntegerKind.lower,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits]
  have ub : |(k.upper : ℝ)|≤(2:ℝ)^65 := by cases k <;> norm_num [IntegerKind.upper,IntegerKind.gap,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits]
  obtain ⟨l,hl⟩:=rounded_finite r k.lower lb
  obtain ⟨u,hu⟩:=rounded_finite r k.upper ub
  have lnear:=near32 r k.lower l hl
  have unear:=near32 r k.upper u hu
  have hl0 : l≤0:=r.mono _ _ _ _ _ _ (by exact_mod_cast lo0) hl (r.round_none_zero _ _)
  have hu0 : 0≤u:=r.mono _ _ _ _ _ _ (by exact_mod_cast hi0) (r.round_none_zero _ _) hu
  have hlb : |l|≤(2:ℝ)^65 := by
    have e := abs_add_le (l-(k.lower:ℝ)) (k.lower:ℝ)
    rw [sub_add_cancel] at e
    cases k <;> norm_num [IntegerKind.lower,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits] at lnear e ⊢ <;> linarith
  obtain ⟨z,hz,zl,zu,small⟩:=clamp_bounds r x k.lower k.upper l u hl hu (by exact_mod_cast le_trans lo0 hi0) hx hlb
  have zz:=small hl0 hu0
  have zl0 : k.signed=Bool.false → 0≤z := by
    intro h
    have h0 : (k.lower:ℝ)=0 := by simp [IntegerKind.lower,h]
    rw [h0] at hl
    have eq := r.round_none_zero (some .fp32) .real
    change r.round none (some .fp32) .real 0=.fin l at hl
    rw [eq] at hl
    cases hl
    exact zl
  refine ⟨z,hz,?_,?_⟩
  · intro hk
    apply signed_trunc_bounds
    · positivity
    all_goals cases k <;> (first | (simp [IntegerKind.signed] at hk; done) | norm_num [IntegerKind.lower,IntegerKind.upper,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits,IntegerKind.gap] at lnear unear ⊢)
    all_goals try linarith [(abs_le.mp lnear).1,(abs_le.mp lnear).2,(abs_le.mp unear).1,(abs_le.mp unear).2,(abs_le.mp zz).1,(abs_le.mp zz).2]
  · intro hk
    refine ⟨zl0 hk,unsigned_trunc_bounds z _ (zl0 hk) ?_⟩
    cases k <;> (first | (simp [IntegerKind.signed] at hk; done) | norm_num [IntegerKind.upper,IntegerKind.gap,IntegerKind.exponent,IntegerKind.signed,IntegerKind.bits] at unear ⊢)
    all_goals linarith [(abs_le.mp unear).1,(abs_le.mp unear).2,(abs_le.mp zz).2]
#axiomsClean clamp_integer
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
