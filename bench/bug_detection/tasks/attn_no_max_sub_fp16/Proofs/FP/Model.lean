import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.Words
import VeriTile.Triton.DSL.PythonConstants
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.attn_no_max_sub_fp16.SourceGraph
open VeriTile.Bench.Lemmas.AttentionNoMaxSub VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier model value16 value32
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 7000000

def big16 : FP.Value .bf16 := FP.Value.ofBits .bf16 0x4600
def rawDot32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x4c800000
def largeScore : FP.Value .fp32 := FP.Value.ofBits .fp32 0x4ab504f3
def plusInf32 : FP.Value .fp32 := FP.Value.infinity .fp32

theorem half_supported (rest : Algebra Carrier) (p : Option ComputeDType) {shape : TileShape}
    (ax : Fin shape.length) (keep : Bool) (a : Values Carrier .fp16 shape) :
    (model rest).reduceSumTyped p .fp16 ax keep a = some (halfSum ax keep a) := rfl

theorem score_overflows_half : asHalf largeScore = plusInf32 := by decide +kernel

theorem half_zero : asHalf zero32 = zero32 := by decide +kernel

theorem half_positive_inf : asHalf plusInf32 = plusInf32 := by decide +kernel

theorem half_negative_inf : asHalf inf32 = inf32 := by decide +kernel

theorem half_nan : asHalf (FP.Value.qNaN .fp32) = FP.Value.qNaN .fp32 := by decide +kernel

#axiomsClean half_supported
#axiomsClean score_overflows_half
#axiomsClean half_zero
#axiomsClean half_positive_inf
#axiomsClean half_negative_inf
#axiomsClean half_nan
end
end VeriTile.Bench.BugDetection.attn_no_max_sub_fp16.SourceGraph

