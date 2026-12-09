import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
abbrev nan32 := FP.Value.qNaN .fp32
theorem add_nan (x : FP.Value .fp32) : FP.add .ieeeValue nan32 x=nan32 := by
  have decoded : nan32.decode=.nan Bool.false Bool.false (2^22) := by kernel_decide
  cases h : x.decode <;>
    simp only [FP.add,FP.prepare,FP.Config.ieeeValue,Bool.false_and,Bool.false_eq_true,↓reduceIte,decoded,h]
theorem nan_add (x : FP.Value .fp32) : FP.add .ieeeValue x nan32=nan32 := by
  rw [FP.ScalarOpsLaws.add_comm]
  exact add_nan x
theorem sub_nan (x : FP.Value .fp32) : FP.sub .ieeeValue nan32 x=nan32 := add_nan x.neg
theorem mul_nan (x : FP.Value .fp32) : FP.mul .ieeeValue nan32 x=nan32 := by
  have decoded : nan32.decode=.nan Bool.false Bool.false (2^22) := by kernel_decide
  cases h : x.decode <;>
    simp only [FP.mul,FP.prepare,FP.Config.ieeeValue,Bool.false_and,Bool.false_eq_true,↓reduceIte,decoded,h]
theorem div_nan (x : FP.Value .fp32) : FP.div .ieeeValue x nan32=nan32 := by
  have decoded : nan32.decode=.nan Bool.false Bool.false (2^22) := by kernel_decide
  cases h : x.decode <;>
    simp only [FP.div,FP.prepare,FP.Config.ieeeValue,Bool.false_and,Bool.false_eq_true,↓reduceIte,decoded,h]

theorem widen_nan : FP.cast .fp32 .ieeeValue nan16=nan32 := by kernel_decide
theorem narrow_nan : FP.cast .bf16 .ieeeValue nan32=nan16 := by kernel_decide
theorem product_zero_nan : FP.mul .ieeeValue zero32 nan32=nan32 := by kernel_decide
theorem product_zero_one : FP.mul .ieeeValue zero32 one32=zero32 := by kernel_decide
theorem max_zero_nan : FP.MaximumExact.maximumValue zero32 nan32=zero32 := by kernel_decide

theorem scale_product_zero : FP.mul .ieeeValue zero32 scaleWord=zero32 := by kernel_decide
/-- Half-ulp bounds certify the positive nearest FP32 root of 1/128. -/
theorem scale_root_bounds :
    ((scaleWord.toRat?.getD 0)-1/(2^28 : Rat))^2 < 1/128 ∧
      (1/128 : Rat)<((scaleWord.toRat?.getD 0)+1/(2^28 : Rat))^2 := by kernel_decide

theorem exp_nan (rest : Algebra Carrier) : FP.ExponentialExact.tlExp (expResidual rest) nan32=nan32 := by
  unfold FP.ExponentialExact.tlExp
  rw [mul_nan]
  rfl

theorem dot_nan (width : Nat) : wordDot (width+1) (fun _=>zero16) (fun _=>nan16)=nan32 := by
  simp only [wordDot,widen_zero,widen_nan,product_zero_nan]
  rw [List.finRange_succ_eq_map,List.foldl_cons,nan_add]
  apply fold_fixed
  intro k member
  exact add_nan _

theorem dot_indicator (width : Nat) :
    wordDot (width+1) (fun k=>if k.val=0 then one16 else zero16) (fun _=>one16)=one32 := by
  simp only [wordDot]
  rw [List.finRange_succ_eq_map width,List.foldl_cons]
  change ((List.finRange width).map Fin.succ).foldl _ (FP.add .ieeeValue zero32 (FP.mul .ieeeValue
    (FP.cast .fp32 .ieeeValue one16) (FP.cast .fp32 .ieeeValue one16)))=one32
  rw [widen_one,product_one,zero_add_one]
  apply fold_fixed
  intro k member
  obtain ⟨j,_,rfl⟩ := List.mem_map.mp member
  have notfirst : j.succ.val≠0 := by simp
  simp only [notfirst,↓reduceIte,widen_zero,widen_one,product_zero_one,one_add_zero]

#axiomsClean add_nan
#axiomsClean nan_add
#axiomsClean sub_nan
#axiomsClean mul_nan
#axiomsClean div_nan
#axiomsClean scale_root_bounds
#axiomsClean exp_nan
#axiomsClean dot_nan
#axiomsClean dot_indicator
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph

