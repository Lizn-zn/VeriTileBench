import VeriTile.Triton.Float.ScalarOpsLaws
import VeriTile.Triton.Float.CastExact.SameFormat
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.TEMlaPair
open VeriTile Triton FP
noncomputable section

def largeBF : Value .bf16 := Value.ofBits .bf16 0x7f7f
def residualBF : Value .bf16 := Value.ofBits .bf16 0x7b40
def oneBF : Value .bf16 := Value.ofBits .bf16 0x3f80
def largeSum : Value .fp32 := Value.ofBits .fp32 0x7f7fc000

def coefficient32 : Value .fp32 := round .fp32 .ieeeValue (7216878364870323 / 100000000000000000)
def finiteMask16 : Value .bf16 := Value.ofBits .bf16 0xff7f

theorem exact_score_before_storage :
    FP.add .ieeeValue
      (FP.add .ieeeValue (Value.zero .fp32)
        (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue largeBF) (FP.cast .fp32 .ieeeValue oneBF)))
      (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue residualBF) (FP.cast .fp32 .ieeeValue oneBF)) =
      largeSum := by kernel_decide

theorem zero_tail :
    FP.mul .ieeeValue (FP.Value.zero .fp32) (FP.cast .fp32 .ieeeValue oneBF) =
      Value.zero .fp32 ∧
    FP.add .ieeeValue largeSum (Value.zero .fp32) = largeSum := by kernel_decide

theorem scores_after_storage :
    FP.cast .bf16 .ieeeValue largeSum = .infinity .bf16 false ∧
    (match (FP.mul .ieeeValue largeSum coefficient32).decode with | .finite .. => true | _ => false) = true := by kernel_decide

theorem original_infinite_score :
    FP.mul .ieeeValue (.infinity .bf16 false) (FP.cast .bf16 .ieeeValue coefficient32) =
      .infinity .bf16 false ∧
    FP.add .ieeeValue (.infinity .bf16 false) finiteMask16 = .infinity .bf16 false ∧
    FP.add .ieeeValue (.infinity .bf16 false) (Value.zero .bf16) = .infinity .bf16 false ∧
    (FP.sub .ieeeValue (Value.infinity .fp32 false) (.infinity .fp32 false)).isNaN = true := by
  kernel_decide

#axiomsClean exact_score_before_storage
#axiomsClean zero_tail
#axiomsClean scores_after_storage
#axiomsClean original_infinite_score
end
end VeriTile.Triton.FP.TEMlaPair
