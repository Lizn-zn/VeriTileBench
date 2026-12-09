import bench.support.FP.DenseTile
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
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6500000

abbrev half32 := FP.Value.ofBits .fp32 0x3f000000
abbrev half16 := FP.Value.ofBits .bf16 0x3f00
abbrev tiny32 := FP.Value.ofBits .fp32 0x30800000
abbrev tiny16 := FP.Value.ofBits .bf16 0x3080
abbrev big16 := FP.Value.ofBits .bf16 0x4e80
abbrev two16 := FP.Value.ofBits .bf16 0x4000
abbrev scale32 := FP.round .fp32 .ieeeValue (2826/1000)
abbrev epsilon32 := FP.round .fp32 .ieeeValue (1/100000000000000000000)

def weight16 (candidate : Bool) :=
  FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue
    (if candidate then half32 else FP.div .ieeeValue half32
      (FP.add .ieeeValue (FP.Value.ofBits .fp32 0x40400000) epsilon32))
    scale32)

theorem tiny_widen : FP.cast .fp32 .ieeeValue tiny16=tiny32 := by decide +kernel

theorem exact_sigmoid_from_one :
    FP.div .ieeeValue one32 (FP.add .ieeeValue one32 one32)=half32 := by decide +kernel

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6500000

theorem tiny_exact : tiny32.toRat?=some (1/1073741824) := by decide +kernel
/-- FP32 round-to-nearest sends exp(-2^-30) to one. The lower
endpoint is the midpoint between one and its predecessor. -/
theorem rounded_negative_exp :
    (1-1/33554432 : ℝ)<Real.exp (-1/1073741824) ∧ Real.exp (-1/1073741824)<1+1/16777216 := by
  constructor
  · calc
      (1-1/33554432:ℝ)<(-1/1073741824)+1 := by norm_num
      _≤Real.exp (-1/1073741824) := Real.add_one_le_exp _
  · have below : Real.exp (-1/1073741824)<Real.exp 0 := Real.exp_lt_exp.mpr (by norm_num)
    rw [Real.exp_zero] at below
    linarith

theorem exact_sparse_activation :
    FP.mul .ieeeValue (FP.mul .ieeeValue tiny16 half16) big16=half16 := by decide +kernel

theorem exact_sparse_expert : FP.mul .ieeeValue half16 two16=one16 := by decide +kernel

theorem weights_differ : weight16 Bool.false≠weight16 Bool.true := by decide +kernel
theorem original_weight : (weight16 Bool.false).bits.toNat=0x3ef1 := by decide +kernel
theorem candidate_weight : (weight16 Bool.true).bits.toNat=0x3fb5 := by decide +kernel

#axiomsClean rounded_negative_exp
#axiomsClean weights_differ
end
end VeriTile.Triton.FP.MoETopKRenorm

