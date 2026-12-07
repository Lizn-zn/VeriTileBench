import VeriTile.Math.RealErf
import Mathlib.Analysis.Real.Pi.Bounds
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.GeluComparison
open Set MeasureTheory Real
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 4200000

private theorem exp_lower_15 : (3000000:ℝ)<Real.exp 15 := by
  have factor : (2.71:ℝ)<Real.exp 1 := lt_trans (by norm_num) Real.exp_one_gt_d9
  have grow : (2.71:ℝ)^15<(Real.exp 1)^15 := pow_lt_pow_left₀ factor (by norm_num) (by decide)
  have special : Real.exp 15=(Real.exp 1)^15 := by simpa using (Real.exp_nat_mul 1 15)
  rw [special]
  exact lt_trans (by norm_num) grow

private theorem exp_upper_1514 : Real.exp 15.14<(4100000:ℝ) := by
  have factor : Real.exp 1<(2.719:ℝ) := lt_trans Real.exp_one_lt_d9 (by norm_num)
  have expSmall : Real.exp (0.14:ℝ)≤0.86 + 0.14*Real.exp 1 := by
    have h := convexOn_exp.2 (Set.mem_univ (0:ℝ)) (Set.mem_univ 1)
      (by norm_num : (0:ℝ)≤0.86) (by norm_num : (0:ℝ)≤0.14) (by norm_num : (0.86:ℝ)+0.14=1)
    simpa only [smul_eq_mul,mul_zero,mul_one,zero_add,Real.exp_zero] using h
  have exp15 : Real.exp 15=(Real.exp 1)^15 := by simpa using (Real.exp_nat_mul 1 15)
  rw [show (15.14:ℝ)=15+0.14 by norm_num,Real.exp_add,exp15]
  calc
    (Real.exp 1)^15*Real.exp 0.14 ≤ (2.719:ℝ)^15*(0.86+0.14*2.719) := by
      apply mul_le_mul
      · exact pow_le_pow_left₀ (Real.exp_pos _).le factor.le _
      · linarith
      · exact (Real.exp_pos _).le
      · positivity
    _ < 4100000 := by norm_num

private theorem exp_neg_lower_1514 : (1/4100000:ℝ)<Real.exp (-15.14) := by
  rw [Real.exp_neg,←one_div]
  exact one_div_lt_one_div_of_lt (Real.exp_pos _) exp_upper_1514

private theorem exp_neg_upper_15 : Real.exp (-15)<(1/3000000:ℝ) := by
  rw [Real.exp_neg,←one_div]
  exact one_div_lt_one_div_of_lt (by norm_num) exp_lower_15

private theorem exp_neg_88 : Real.exp (-8.8)<(1/256:ℝ) := by
  have exp8 : Real.exp 8=(Real.exp 1)^8 := by simpa using (Real.exp_nat_mul 1 8)
  have powers : (2:ℝ)^8<(Real.exp 1)^8 := pow_lt_pow_left₀ Real.exp_one_gt_two (by norm_num) (by decide)
  have bound : (256:ℝ)<Real.exp 8.8 := by
    calc
      (256:ℝ)=2^8 := by norm_num
      _ < Real.exp 8 := by rwa [exp8]
      _ < Real.exp 8.8 := Real.exp_lt_exp.mpr (by norm_num)
  rw [Real.exp_neg,←one_div]
  exact one_div_lt_one_div_of_lt (by norm_num) bound

private theorem multiplier :
    (1.12:ℝ) < 2 / Real.sqrt Real.pi ∧ 2 / Real.sqrt Real.pi < 2 := by
  have rootpos := VeriTile.Math.sqrt_pi_pos
  have root2 := Real.sq_sqrt Real.pi_pos.le
  have rootUpper : Real.sqrt Real.pi<1.78 := by nlinarith [Real.pi_lt_d2]
  have rootLower : 1<Real.sqrt Real.pi := by nlinarith [Real.pi_gt_three]
  constructor
  · apply (lt_div_iff₀ rootpos).2
    linarith
  · apply (div_lt_iff₀ rootpos).2
    linarith

private def lowerIntegrand (t : ℝ) : ℝ := Real.exp (-15.14 - 8.8*(t-3.891))

private theorem lower_integral :
    (∫ t in (3.891:ℝ)..4.891,lowerIntegrand t)=Real.exp (-15.14)*(1-Real.exp (-8.8))/8.8 := by
  let primitive := fun x : ℝ=>lowerIntegrand x/(-8.8)
  have derivative (x : ℝ) : HasDerivAt primitive (lowerIntegrand x) x := by
    have slope := ((hasDerivAt_id x).sub_const (3.891:ℝ)).const_mul (8.8:ℝ)
    have exponent := (hasDerivAt_const x (-15.14:ℝ)).sub slope
    have cert := (exponent.exp.div_const (-8.8:ℝ))
    convert cert using 1 <;> simp [primitive,lowerIntegrand] <;> ring
  have continuousLower : Continuous lowerIntegrand := by unfold lowerIntegrand; fun_prop
  have hi : IntervalIntegrable lowerIntegrand volume 3.891 4.891 := continuousLower.intervalIntegrable _ _
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _=>derivative x) hi]
  unfold primitive lowerIntegrand
  rw [show (4.891:ℝ)-3.891=1 by norm_num,sub_self,mul_zero,sub_zero,mul_one,
    show (-15.14 : ℝ) - 8.8 = (-15.14 : ℝ) + (-8.8) by ring, Real.exp_add]
  ring

private theorem lower_gaussian_tail (z : ℝ) (hz : z≤3.891) :
    (1/33554432:ℝ) < (2 / Real.sqrt Real.pi) * ∫ t in Ioi z,VeriTile.Math.gaussianKernel t := by
  have subset : Ioc (3.891:ℝ) 4.891 ⊆ Ioi z := by
    intro t ht
    exact lt_of_le_of_lt hz ht.1
  have hfi : IntegrableOn VeriTile.Math.gaussianKernel (Ioi z) := VeriTile.Math.integrableOn_gaussianKernel_Ioi z
  have smaller := setIntegral_mono_set hfi (Filter.Eventually.of_forall VeriTile.Math.gaussianKernel_nonneg)
    (Filter.Eventually.of_forall subset)
  have order (t : ℝ) (ht : t∈Ioc (3.891:ℝ) 4.891) : lowerIntegrand t≤VeriTile.Math.gaussianKernel t := by
    have lo : 3.891<t := ht.1
    have hi : t≤4.891 := ht.2
    have prod := mul_nonneg (sub_nonneg.mpr lo.le) (sub_nonneg.mpr hi)
    apply Real.exp_le_exp.mpr
    nlinarith
  have integralLo : (∫ t in (3.891:ℝ)..4.891,lowerIntegrand t) ≤
      ∫ t in Ioc (3.891:ℝ) 4.891,VeriTile.Math.gaussianKernel t := by
    rw [intervalIntegral.integral_of_le (by norm_num : (3.891:ℝ)≤4.891)]
    exact setIntegral_mono_on
      ((show Continuous lowerIntegrand by unfold lowerIntegrand; fun_prop).intervalIntegrable 3.891 4.891).1
      (VeriTile.Math.intervalIntegrable_gaussianKernel 3.891 4.891).1 measurableSet_Ioc order
  have raw : (1/37000000:ℝ) < ∫ t in (3.891:ℝ)..4.891,lowerIntegrand t := by
    rw [lower_integral]
    have e := exp_neg_lower_1514
    have q : (255/256:ℝ)<1-Real.exp (-8.8) := by linarith [exp_neg_88]
    have eq := mul_lt_mul_of_pos_left q (by norm_num : (0:ℝ)<1/4100000)
    have eq2 := mul_lt_mul_of_pos_right e (by linarith : 0<1-Real.exp (-8.8))
    apply (lt_div_iff₀ (by norm_num : (0:ℝ)<8.8)).2
    linarith
  have tail := lt_of_lt_of_le raw (integralLo.trans smaller)
  have lowerCoeff := mul_lt_mul_of_pos_right multiplier.1 (by norm_num : (0:ℝ)<1/37000000)
  have lowerTail := mul_lt_mul_of_pos_left tail VeriTile.Math.two_div_sqrt_pi_pos
  linarith

private theorem upper_gaussian_tail (z : ℝ) (hz : 3.88≤z) :
    (2 / Real.sqrt Real.pi) * (∫ t in Ioi z,VeriTile.Math.gaussianKernel t) < (3/33554432:ℝ) := by
  have zpos : 0<z := by linarith
  have aNeg : -2*z<0 := by linarith
  have expTerm : Real.exp (-(z*z)) < (1/3000000:ℝ) := by
    refine lt_trans (Real.exp_lt_exp.mpr ?_) exp_neg_upper_15
    nlinarith [sq_nonneg (z-3.88)]
  have gCompare (t : ℝ) (ht : t∈Ioi z) :
      VeriTile.Math.gaussianKernel t≤Real.exp (z*z)*Real.exp ((-2*z)*t) := by
    rw [← Real.exp_add]
    apply Real.exp_le_exp.mpr
    nlinarith [sq_nonneg (t-z)]
  have integrable := (integrableOn_exp_mul_Ioi aNeg z).const_mul (Real.exp (z*z))
  have gaussian := VeriTile.Math.integrableOn_gaussianKernel_Ioi z
  have upper := setIntegral_mono_on gaussian integrable measurableSet_Ioi gCompare
  rw [integral_const_mul,integral_exp_mul_Ioi aNeg,
    show -2*z=-(2*z) by ring,neg_div_neg_eq,←mul_div_assoc,←Real.exp_add,
    show z*z+(-(2*z))*z=-(z*z) by ring] at upper
  have one : Real.exp (-(z*z))/(2*z)<(1/23000000:ℝ) := by
    apply (div_lt_iff₀ (by positivity : (0:ℝ)<2*z)).2
    linarith
  have b := mul_lt_mul_of_pos_left (lt_of_le_of_lt upper one) VeriTile.Math.two_div_sqrt_pi_pos
  have coeff := mul_lt_mul_of_pos_right multiplier.2 (by norm_num : (0:ℝ)<1/23000000)
  linarith

theorem erf_rounding_interval (z : ℝ) (lo : 3.88≤z) (hi : z≤3.891) :
    -1 + 1/33554432 < VeriTile.Math.realErf (-z) ∧
      VeriTile.Math.realErf (-z) < -1 + 3/33554432 := by
  rw [VeriTile.Math.realErf_neg]
  have h := VeriTile.Math.one_sub_realErf_eq (show 0≤z by linarith)
  exact ⟨by linarith [lower_gaussian_tail z hi],by linarith [upper_gaussian_tail z lo]⟩

theorem tanh_rounding_interval (x : ℝ) (inside : x≤-10) :
    -1 - 1/16777216 < Real.tanh x ∧ Real.tanh x < -1 + 1/33554432 := by
  have ex := Real.exp_pos x
  have en := Real.exp_pos (-x)
  have denom : 0<Real.exp x+Real.exp (-x) := by positivity
  rw [Real.tanh_eq]
  constructor
  · apply (lt_div_iff₀ denom).2
    linarith
  · apply (div_lt_iff₀ denom).2
    have bound : Real.exp x < (1/67108864)*Real.exp (-x) := by
      have ratio : Real.exp x / Real.exp (-x) = Real.exp (2*x) := by
        rw [←Real.exp_sub]; ring_nf
      apply (div_lt_iff₀ en).1
      rw [ratio]
      have from20 : Real.exp (2*x)≤Real.exp (-20) := Real.exp_le_exp.mpr (by linarith)
      suffices Real.exp (-20)<(1/67108864:ℝ) from lt_of_le_of_lt from20 this
      rw [Real.exp_neg,←one_div]
      apply one_div_lt_one_div_of_lt (by norm_num)
      have power : Real.exp 20=(Real.exp 1)^20 := by simpa using (Real.exp_nat_mul 1 20)
      rw [power]
      exact lt_trans (by norm_num : (67108864:ℝ)<(2.7:ℝ)^20)
        (pow_lt_pow_left₀ (lt_trans (by norm_num) Real.exp_one_gt_d9) (by norm_num) (by decide))
    linarith

#axiomsClean erf_rounding_interval
#axiomsClean tanh_rounding_interval
end
end VeriTile.Triton.FP.GeluComparison
