import bench.support.FP.PortTable
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
abbrev zero32 := FP.Value.zero .fp32
abbrev one32 := FP.ScalarOpsLaws.one .fp32
abbrev inf32 := FP.Value.infinity .fp32 Bool.true
abbrev zero16 := FP.Value.zero .bf16
abbrev one16 := FP.ScalarOpsLaws.one .bf16
abbrev nan16 := FP.Value.qNaN .bf16

theorem widen_zero : FP.cast .fp32 .ieeeValue zero16=zero32 := by kernel_decide
theorem widen_one : FP.cast .fp32 .ieeeValue one16=one32 := by kernel_decide
theorem narrow_zero : FP.cast .bf16 .ieeeValue zero32=zero16 := by kernel_decide
theorem narrow_one : FP.cast .bf16 .ieeeValue one32=one16 := by kernel_decide
theorem product_zero : FP.mul .ieeeValue zero32 zero32=zero32 := by kernel_decide
theorem product_one : FP.mul .ieeeValue one32 one32=one32 := by kernel_decide
theorem zero_add_zero : FP.add .ieeeValue zero32 zero32=zero32 := by kernel_decide
theorem zero_add_one : FP.add .ieeeValue zero32 one32=one32 := by kernel_decide
theorem one_add_zero : FP.add .ieeeValue one32 zero32=one32 := by kernel_decide
theorem zero_sub_zero : FP.sub .ieeeValue zero32 zero32=zero32 := by kernel_decide
theorem inf_sub_zero : FP.sub .ieeeValue inf32 zero32=inf32 := by kernel_decide
theorem zero_div_one : FP.div .ieeeValue zero32 one32=zero32 := by kernel_decide
theorem one_div_one : FP.div .ieeeValue one32 one32=one32 := by kernel_decide
theorem max_inf_zero : FP.MaximumExact.maximumValue inf32 zero32=zero32 := by kernel_decide
theorem max_zero_inf : FP.MaximumExact.maximumValue zero32 inf32=zero32 := by kernel_decide
theorem max_zero_zero : FP.MaximumExact.maximumValue zero32 zero32=zero32 := by kernel_decide
theorem exp_zero (rest : Algebra Carrier) : FP.ExponentialExact.tlExp (expResidual rest) zero32=one32 :=
  FP.ExponentialExact.tl_exp_zero _ Bool.false
theorem exp_inf (rest : Algebra Carrier) : FP.ExponentialExact.tlExp (expResidual rest) inf32=zero32 :=
  FP.ExponentialExact.tl_exp_neg_inf _
abbrev fold_fixed := @VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.fold_fixed

def wordDot (width : Nat) (a b : Fin width → FP.Value .bf16) : FP.Value .fp32 :=
  (List.finRange width).foldl (fun acc k=>FP.add .ieeeValue acc
    (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (a k)) (FP.cast .fp32 .ieeeValue (b k)))) zero32

theorem dot_zero (width : Nat) : wordDot width (fun _=>zero16) (fun _=>zero16)=zero32 := by
  simp only [wordDot,widen_zero,product_zero]
  apply fold_fixed
  intro k member
  exact zero_add_zero

#axiomsClean exp_zero
#axiomsClean exp_inf
#axiomsClean dot_zero
end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph

