import bench.support.FP.Lemmas.RMSNorm.Source
namespace VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph
open VeriTile Triton
noncomputable section

def originalSource (rows width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    sq = f * f
    ss = tl.sum(sq, axis=1, keep_dims=true)
    variance = ss / 2048.0
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    scale = 1.0 + w
    y = z * scale
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }

def candidateSource (rows width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    sq = f * f
    ss = tl.sum(sq, axis=1, keep_dims=true)
    variance = ss / 2048.0
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    z = z.to(tl.bfloat16)
    scale = (1.0 + w).to(tl.bfloat16)
    y = z * scale
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }

def source (candidate : Bool) (rows width : Nat) : ComputeKernel :=
  if candidate then candidateSource rows width else originalSource rows width

end
end VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph
