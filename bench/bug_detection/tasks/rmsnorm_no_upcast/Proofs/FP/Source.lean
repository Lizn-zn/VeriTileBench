import bench.support.FP.Lemmas.RMSNorm.Source
namespace VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph
open VeriTile Triton
noncomputable section

def candidateSource (rows width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.bfloat16)
    sq = f * f
    ss = tl.sum(sq, axis=1, keep_dims=true, dtype=tl.bfloat16)
    variance = ss / 2048.0
    variance = variance.to(tl.bfloat16)
    eps = tl.full([], 0.000001, dtype=tl.bfloat16)
    variance = (variance + eps).to(tl.bfloat16)
    inv = tl.rsqrt(variance).to(tl.bfloat16)
    z = (f * inv).to(tl.bfloat16)
    w = w.to(tl.bfloat16)
    y = w * z
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }
def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource 16 2048
  else VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.originalSource 16 2048 2048.0

end
end VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph
