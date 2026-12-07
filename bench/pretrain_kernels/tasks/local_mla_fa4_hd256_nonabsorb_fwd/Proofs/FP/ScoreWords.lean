import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_fwd.ScoreWitness

open VeriTile.Triton

def query : FP.Value .bf16 := FP.Value.ofBits .bf16 0x5f81
def key : FP.Value .bf16 := FP.Value.ofBits .bf16 0x5f7e
def score : FP.Value .fp32 := FP.Value.ofBits .fp32 0x7f7ffc00
def scale : FP.Value .fp32 := FP.round .fp32 .ieeeValue (1 / 16 : Rat)
def scaled : FP.Value .fp32 := FP.Value.ofBits .fp32 0x7d7ffc00

def positiveInf16 : FP.Value .bf16 := FP.Value.ofBits .bf16 0x7f80
def positiveInf32 : FP.Value .fp32 := FP.Value.ofBits .fp32 0x7f800000
def positiveZero : FP.Value .fp32 := FP.Value.ofBits .fp32 0
def projectionScale : FP.Value .fp32 :=
  FP.round .fp32 .ieeeValue (2209708691207961 / 100000000000000000 : Rat)

theorem score_product :
    FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue query)
      (FP.cast .fp32 .ieeeValue key) = score := by
  kernel_decide

/-- The original BF16 score overflows before scaling. Subtracting the row
maximum from that same infinite score produces a NaN in FP32. -/
theorem narrowed_score :
    FP.cast .bf16 .ieeeValue score = positiveInf16 ∧
    FP.mul .ieeeValue positiveInf16 (FP.cast .bf16 .ieeeValue scale) = positiveInf16 ∧
    FP.cast .fp32 .ieeeValue positiveInf16 = positiveInf32 ∧
    (FP.sub .ieeeValue positiveInf32 positiveInf32).isNaN = true := by
  kernel_decide

/-- The candidate's 1/16 scaling preserves a finite score in FP32. -/
theorem wide_score :
    FP.mul .ieeeValue score scale = scaled ∧
    scaled.isNaN = false ∧ scaled.isInf = false ∧
    FP.sub .ieeeValue scaled scaled = positiveZero := by
  kernel_decide

/-- The zero output weights survive the HD256 projection scaling. Their
products preserve the distinction between a NaN input and positive zero. -/
theorem zero_projection :
    FP.mul .ieeeValue positiveZero projectionScale = positiveZero ∧
    (FP.mul .ieeeValue (FP.Value.qNaN .fp32) positiveZero).isNaN = true ∧
    FP.mul .ieeeValue positiveZero positiveZero = positiveZero := by
  kernel_decide

#axiomsClean score_product
#axiomsClean narrowed_score
#axiomsClean wide_score
#axiomsClean zero_projection

end VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_fwd.ScoreWitness
