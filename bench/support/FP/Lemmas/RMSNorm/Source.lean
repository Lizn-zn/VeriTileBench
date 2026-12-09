import VeriTile.Triton.DSL

namespace VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile Triton
noncomputable section

def originalSource (rows width : Nat) (divisor : ℝ) : ComputeKernel :=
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
    variance = ss / $((divisor : ℝ))
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    y = w * z
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }

def candidateSource (rows width : Nat) (divisor : ℝ) : ComputeKernel :=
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
    variance = ss / $((divisor : ℝ))
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    w = w.to(tl.float16).to(tl.float32)
    y = w * z
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y)
  }

def source (candidate : Bool) (rows width : Nat) (divisor : ℝ) :=
  if candidate then candidateSource rows width divisor else originalSource rows width divisor

end
end VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
