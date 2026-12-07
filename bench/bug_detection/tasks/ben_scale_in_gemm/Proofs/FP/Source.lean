import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model

namespace VeriTile.Triton.FP.ScaleInGemm
open VeriTile Triton FP.Structural
noncomputable section

abbrev originalSource := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic.originalSource

def candidateSource (heads seq depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(seq))
    j = tl.arange($(seq))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(heads)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(seq) + r[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(seq) + j[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
      q = (q * scale.to(tl.bfloat16)).to(tl.bfloat16)
      s = tl.dot(q, k)
      s = s.to(tl.bfloat16)
      s = s.to(tl.float32)
      blocked = j[None, :] > r[:, None]
      s = s + tl.where(blocked, -inf, 0.0)
      s = s.to(tl.float32)
      s = s - tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s)
      p = e / tl.sum(e, axis=1, keep_dims=true)
      p = p.to(tl.bfloat16)
      v = tl.load($(v_ptr) + (kv * $(seq) + j[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] * $(heads) + head) * $(depth) + h[None, :], y)
    }
  }

def candidateBody (heads seq depth : Nat) :=
  match (candidateSource heads seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []

def source (candidate : Bool) (heads seq depth : Nat) :=
  if candidate then candidateSource heads seq depth else originalSource heads seq depth

end
end VeriTile.Triton.FP.ScaleInGemm
