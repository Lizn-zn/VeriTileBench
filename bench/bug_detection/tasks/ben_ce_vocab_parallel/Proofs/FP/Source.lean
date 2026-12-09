import VeriTile.Triton.DSL

namespace VeriTile.Triton.FP.VocabParallel
open VeriTile Triton
noncomputable section

def originalSource (rows half : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let target_ptr : RegionName := "target"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(half+half))
    x = tl.load($(x_ptr) + r[:, None] * $(half+half) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    target = tl.load($(target_ptr) + r, dtype=tl.uint32)
    xt = tl.load($(x_ptr) + r * $(half+half) + target, dtype=tl.bfloat16)
    xt = xt.to(tl.float32)
    m = tl.max(x, axis=1)
    z = x - m[:, None]
    logs = tl.log(tl.sum(tl.exp(z), axis=1))
    y = m + logs - xt
    tl.store($(out_ptr) + r, y.to(tl.bfloat16))
  }

def candidateSource (rows half : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let target_ptr : RegionName := "target"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(half+half))
    x = tl.load($(x_ptr) + r[:, None] * $(half+half) + j[None, :], dtype=tl.bfloat16)
    x = x.to(tl.float32)
    target = tl.load($(target_ptr) + r, dtype=tl.uint32)
    xt = tl.load($(x_ptr) + r * $(half+half) + target, dtype=tl.bfloat16)
    xt = xt.to(tl.float32)
    k = tl.arange($(half))
    a = tl.load($(x_ptr) + r[:, None] * $(half+half) + k[None, :], dtype=tl.bfloat16)
    a = a.to(tl.float32)
    b = tl.load($(x_ptr) + r[:, None] * $(half+half) + $(half) + k[None, :], dtype=tl.bfloat16)
    b = b.to(tl.float32)
    ma = tl.max(a, axis=1)
    mb = tl.max(b, axis=1)
    la = ma + tl.log(tl.sum(tl.exp(a - ma[:, None]), axis=1))
    lb = mb + tl.log(tl.sum(tl.exp(b - mb[:, None]), axis=1))
    m = tl.maximum(la, lb)
    lse = m + tl.log(tl.exp(la - m) + tl.exp(lb - m))
    y = lse - xt
    tl.store($(out_ptr) + r, y.to(tl.bfloat16))
  }

def source (candidate : Bool) (rows half : Nat) : ComputeKernel :=
  if candidate then candidateSource rows half else originalSource rows half

end
end VeriTile.Triton.FP.VocabParallel
