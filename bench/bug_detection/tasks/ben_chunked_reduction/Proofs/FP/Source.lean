import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Model
import VeriTile.Triton.Float.StructuralSafetyLoops
namespace VeriTile.Triton.FP.ChunkedReduction
open VeriTile Triton FP.Structural
noncomputable section

abbrev originalSource (rows width : Nat) := VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.originalSource rows width 2048.0

def candidateSource (rows width piece pieces : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    k = tl.arange($(piece))
    ss = tl.zeros([$(rows), $(1)], dtype=tl.float32)
    for chunk in range($(pieces)) {
      q = $(pieces) - $(1) - chunk
      part = tl.load($(x_ptr) + r[:, None] * $(width) + q * $(piece) + k[None, :], dtype=tl.bfloat16)
      part = part.to(tl.float32)
      ss = ss + tl.sum(part * part, axis=1, keep_dims=true)
    }
    variance = ss / $(width)
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    y = w * z
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }


def prefixSource (rows width piece : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    k = tl.arange($(piece))
    ss = tl.zeros([$(rows), $(1)], dtype=tl.float32)
  }

def loopBody (rows width piece pieces : Nat) : List ComputeStmt :=
  match (candidateSource rows width piece pieces).surfaceBody[7]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

def suffixBody (rows width piece pieces : Nat) : List ComputeStmt :=
  (candidateSource rows width piece pieces).surfaceBody.drop 8

theorem candidate_split (rows width piece pieces : Nat) :
    (candidateSource rows width piece pieces).surfaceBody =
      (prefixSource rows width piece).surfaceBody ++
        [.forRangeDyn "chunk" (.constNat 0) (.constNat pieces) (.constNat 1)
          (loopBody rows width piece pieces)] ++
      suffixBody rows width piece pieces := by rfl

#axiomsClean candidate_split
end
end VeriTile.Triton.FP.ChunkedReduction
