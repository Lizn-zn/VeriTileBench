import bench.support.FP.Lemmas.RMSNorm.Source
namespace VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph
open VeriTile Triton
noncomputable section

def candidateSource (rows width divisor : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    mean = tl.sum(f, axis=1, keep_dims=true) / $(divisor)
    f = f - mean
    sq = f * f
    ss = tl.sum(sq, axis=1, keep_dims=true)
    variance = ss / 2048.0
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    y = w * z
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }

def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource 16 2048 2048
  else VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.originalSource 16 2048 2048.0

end
end VeriTile.Bench.BugDetection.rmsnorm_layernorm_swap.SourceGraph
