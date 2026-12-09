import bench.bug_detection.tasks.ben_online_softmax.Kernels
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 12500
set_option maxHeartbeats 5000000

abbrev originalSource := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt.originalSource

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
      m = tl.full([$(seq), $(1)], -inf, dtype=tl.float32)
      l = tl.zeros([$(seq), $(1)], dtype=tl.float32)
      acc = tl.zeros([$(seq), $(depth)], dtype=tl.float32)
      kaxis = tl.arange($(16))
      for block in range($(4)) {
        key = block * $(16) + kaxis
        k = tl.load($(k_ptr) + (kv * $(seq) + key[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
        v = tl.load($(v_ptr) + (kv * $(seq) + key[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
        v = v.to(tl.float32)
        s = tl.dot(q, k).to(tl.bfloat16).to(tl.float32) * scale
        s = s + tl.where(key[None, :] > r[:, None], -inf, 0.0)
        newm = tl.maximum(m, tl.max(s, axis=1, keep_dims=true))
        alpha = tl.exp(m - newm)
        p = tl.exp(s - newm)
        l = l * alpha + tl.sum(p, axis=1, keep_dims=true)
        acc = acc * alpha + tl.dot(p, v)
        m = newm
      }
      y = (acc / l).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] * $(heads) + head) * $(depth) + h[None, :], y)
    }
  }


theorem original_source : VeriTile.Bench.BugDetection.ben_online_softmax.Kernels.original=originalSource 16 64 128 := rfl

theorem candidate_source : VeriTile.Bench.BugDetection.ben_online_softmax.Kernels.candidate=candidateSource 16 64 128 := rfl

def candidateHead (heads seq depth : Nat) :=
  match (candidateSource heads seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def headInit (heads seq depth : Nat) := (candidateHead heads seq depth).take 6

def blockBody (heads seq depth : Nat) :=
  match (candidateHead heads seq depth)[6]? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def headFinish (heads seq depth : Nat) := (candidateHead heads seq depth).drop 7

theorem candidate_stages (heads seq depth : Nat) : (candidateSource heads seq depth).surfaceBody =
    (VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt.setupSource seq depth).surfaceBody ++
      [.forRangeDyn "head" (.constNat 0) (.constNat heads) (.constNat 1) (candidateHead heads seq depth)] := by
  rfl

theorem head_stages (heads seq depth : Nat) : candidateHead heads seq depth =
    headInit heads seq depth ++
      .forRangeDyn "block" (.constNat 0) (.constNat 4) (.constNat 1) (blockBody heads seq depth) ::
      headFinish heads seq depth := by rfl


end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
