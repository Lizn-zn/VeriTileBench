import VeriTile.Triton.DSL
set_option autoImplicit false
namespace VeriTile.Triton.FP.LogSoftmax
open VeriTile Triton
noncomputable section

def originalSource (rows width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    f = x.to(tl.float32)
    m = tl.max(f, axis=1, keep_dims=true)
    z = f - m
    e = tl.exp(z)
    s = tl.sum(e, axis=1, keep_dims=true)
    y = e / s
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y.to(tl.bfloat16))
  }

def candidateSource (rows width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(width))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + j[None, :], dtype=tl.bfloat16)
    f = x.to(tl.float32)
    m = tl.max(f, axis=1, keep_dims=true)
    z = f - m
    e = tl.exp(z)
    s = tl.sum(e, axis=1, keep_dims=true)
    y = tl.exp(z - tl.log(s))
    tl.store($(out_ptr) + r[:, None] * $(width) + j[None, :], y.to(tl.bfloat16))
  }

def source (candidate : Bool) (rows width : Nat) : ComputeKernel :=
  if candidate then candidateSource rows width else originalSource rows width

end
end VeriTile.Triton.FP.LogSoftmax

