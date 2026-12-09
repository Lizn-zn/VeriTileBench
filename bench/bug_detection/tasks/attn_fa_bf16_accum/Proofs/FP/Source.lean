import bench.bug_detection.tasks.attn_fa_bf16_accum.Kernels
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words

namespace VeriTile.Triton.FP.AttentionBF16Accum
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 7000000

def originalSource (seq depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  let probabilities_ptr : RegionName := "probabilities"
  triton {
    r = tl.arange($(seq))
    j = tl.arange($(seq))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(1)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(seq) + r[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(seq) + j[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
      q = q.to(tl.float32)
      k = k.to(tl.float32)
      s = tl.dot(q, k)
      s = s.to(tl.float32) * scale
      blocked = j[None, :] > r[:, None]
      s = s + tl.where(blocked, -inf, 0.0)
      s = s.to(tl.float32)
      s = s - tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s)
      p = e / tl.sum(e, axis=1, keep_dims=true)
      v = tl.load($(v_ptr) + j[:, None] * $(depth) + h[None, :], dtype=tl.bfloat16)
      v = v.to(tl.float32)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + r[:, None] * $(depth) + h[None, :], y)
    }
  }

def candidateSource (seq depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  let probabilities_ptr : RegionName := "probabilities"
  triton {
    r = tl.arange($(seq))
    j = tl.arange($(seq))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(1)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(seq) + r[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(seq) + j[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
      q = q.to(tl.float32)
      k = k.to(tl.float32)
      s = tl.dot(q, k)
      s = s.to(tl.float32) * scale
      blocked = j[None, :] > r[:, None]
      s = s + tl.where(blocked, -inf, 0.0)
      s = s.to(tl.float32)
      s = s - tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s)
      p = e / tl.sum(e, axis=1, keep_dims=true)
      p = p.to(tl.bfloat16)
      tl.store($(probabilities_ptr) + r[:, None] * $(seq) + j[None, :], p)
      acc = tl.zeros([$(seq), $(depth)], dtype=tl.bfloat16)
      for key in range($(seq)) {
        pv = tl.load($(v_ptr) + key * $(depth) + h[None, :], dtype=tl.bfloat16)
        prob = tl.load($(probabilities_ptr) + r[:, None] * $(seq) + key, dtype=tl.bfloat16)
        acc = (acc + prob * pv).to(tl.bfloat16)
      }
      y = acc
      tl.store($(out_ptr) + r[:, None] * $(depth) + h[None, :], y)
    }
  }


def source (candidate : Bool) (seq depth : Nat) :=
  if candidate then candidateSource seq depth else originalSource seq depth

theorem original_source :
    VeriTile.Bench.BugDetection.attn_fa_bf16_accum.Kernels.original=source Bool.false 16384 128 := rfl

theorem candidate_source :
    VeriTile.Bench.BugDetection.attn_fa_bf16_accum.Kernels.candidate=source Bool.true 16384 128 := rfl

def headBody (candidate : Bool) (seq depth : Nat) :=
  match (source candidate seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []

def scoresCode (seq depth : Nat) := (headBody Bool.false seq depth).take 13
def originalCode (seq depth : Nat) := (headBody Bool.false seq depth).drop 13
def candidateInit (seq depth : Nat) := ((headBody Bool.true seq depth).drop 13).take 3
def keyCode (seq depth : Nat) :=
  match (headBody Bool.true seq depth)[16]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []
def candidateFinish (seq depth : Nat) := (headBody Bool.true seq depth).drop 17

theorem source_code (candidate : Bool) (seq depth : Nat) :
    (source candidate seq depth).surfaceBody=(Generic.setupSource seq depth).surfaceBody ++
      [.forRangeDyn "head" (.constNat 0) (.constNat 1) (.constNat 1) (headBody candidate seq depth)] := by
  cases candidate <;> rfl

theorem original_code (seq depth : Nat) :
    headBody Bool.false seq depth=scoresCode seq depth ++ originalCode seq depth := rfl

theorem candidate_code (seq depth : Nat) :
    headBody Bool.true seq depth=scoresCode seq depth ++ (candidateInit seq depth ++
      .forRangeDyn "key" (.constNat 0) (.constNat seq) (.constNat 1) (keyCode seq depth) :: candidateFinish seq depth) := rfl

#axiomsClean original_source
#axiomsClean candidate_source
#axiomsClean source_code
#axiomsClean original_code
#axiomsClean candidate_code
end
end VeriTile.Triton.FP.AttentionBF16Accum
