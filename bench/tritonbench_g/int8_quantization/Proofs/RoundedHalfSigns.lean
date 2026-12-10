import bench.tritonbench_g.int8_quantization.FPEquiv
import bench.tritonbench_g.int8_quantization.Proofs.LegacyFPEquiv
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural FP.Guarded FP.ScalarArithmetic RoundedExt Revision002
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
def ops (r : Rounding) (plans : Plans) : Model.Primitives Ext where
  less := Ext.lt
  le := Ext.le
  minimum := Ext.minNum
  int8 := fun a=> (((model r plans).floatToInt (some .fp32) .real 8).getD (fun _=>none) a).getD 0

theorem literal_finite (r : Rounding) (x : ℝ) (hx : |x| ≤ safeMax (some .fp32) .real) :
    ∃ y, r.round none (some .fp32) .real x=.fin y := r.finite _ _ _ _ hx

theorem half_signs (r : Rounding) (admitted : AdmitsTable r) (plans : Plans) :
    BiasFold.HalfSigns (model r plans) := by
  obtain ⟨a,ha⟩:=literal_finite r 0.5 (by norm_num [safeMax,format])
  obtain ⟨b,hb⟩:=literal_finite r 1 (by norm_num [safeMax,format])
  have g : guards r .finite (.fin a) := ⟨a,r.into _ _ _ _ _ ha,rfl⟩
  have negA : r.round none (some .fp32) .real (-0.5)=.fin (-a) := by
    rw [r.odd,ha]
    rfl
  have negB : r.round none (some .fp32) .real (-1)=.fin (-b) := by
    rw [r.odd,hb]
    rfl
  have one : leftValue (algebraOf r plans) (.fin a) (.fin 0) (.fin 0) .mulOne =
      rightValue (algebraOf r plans) (.fin a) (.fin 0) (.fin 0) .mulOne :=
    admitted.1 .mulOne (by decide) _ _ _ (by simpa [Inputs] using g) plans
  have mulEq : r.round none (some .fp32) .real (a*b)=.fin a := by
    simpa [leftValue,rightValue,FP.ScalarArithmetic.mul,FP.ScalarArithmetic.one,algebraOf,
      binaryExact,Rounding.apply,Ext.mul,hb] using one
  constructor
  · simp only [scalar32,model,FP.ScalarReduction.algebra,algebraOf,binaryExact,show (1.0:ℝ)=1 by norm_num,
      Bool.false_eq_true,false_and,if_false]
    rw [ha,hb]
    exact mulEq
  · simp only [scalar32,model,FP.ScalarReduction.algebra,algebraOf,binaryExact,show (1.0:ℝ)=1 by norm_num,
      Bool.false_eq_true,false_and,if_false]
    rw [ha,negB,negA]
    change r.round none (some .fp32) .real (a * -b)=.fin (-a)
    rw [mul_neg,r.odd,mulEq]
    rfl
#axiomsClean half_signs
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
