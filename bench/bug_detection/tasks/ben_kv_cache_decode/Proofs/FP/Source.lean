import bench.bug_detection.tasks.ben_kv_cache_decode.Kernels
import VeriTile.Meta.StatementAudit
namespace VeriTile.Triton.FP.KVCacheDecode
open VeriTile Triton
noncomputable section
set_option maxRecDepth 29000
set_option maxHeartbeats 16000000

def originalTemplate (rows keys depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(keys))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(16)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(32) + r[:, None]) * $(128) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(32) + j[None, :]) * $(128) + h[:, None], dtype=tl.bfloat16)
      s = tl.dot(q, k)
      s = s.to(tl.bfloat16)
      s = s.to(tl.float32) * scale
      blocked = j[None, :] > r[:, None]
      s = s + tl.where(blocked, -inf, 0.0)
      s = s.to(tl.float32)
      s = s - tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s)
      p = e / tl.sum(e, axis=1, keep_dims=true)
      p = p.to(tl.bfloat16)
      v = tl.load($(v_ptr) + (kv * $(32) + j[:, None]) * $(128) + h[None, :], dtype=tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] * $(16) + head) * $(128) + h[None, :], y)
    }
  }

def candidateTemplate (row width depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(32))
    j = tl.arange($(32))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(16)) {
      j = tl.arange($(width))
      q = tl.load($(q_ptr) + (head * $(32) + $(row)) * $(128) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (head * $(32) + j[None, :]) * $(128) + h[:, None], dtype=tl.bfloat16)
      v = tl.load($(v_ptr) + (head * $(32) + j[:, None]) * $(128) + h[None, :], dtype=tl.bfloat16)
      s = tl.dot(q, k).to(tl.bfloat16).to(tl.float32) * scale
      m = tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s - m)
      p = (e / tl.sum(e, axis=1, keep_dims=true)).to(tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + ($(row) * $(16) + head) * $(128) + h[None, :], y)
    }
  }

def candidateFirstTemplate (depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(32))
    j = tl.arange($(32))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(16)) {
      j = tl.arange($(1))
      q = tl.load($(q_ptr) + (head * $(32) + $(0)) * $(128) + h[None, :], dtype=tl.bfloat16)
      k = tl.load($(k_ptr) + (head * $(32) + j[None, :]) * $(128) + h[:, None], dtype=tl.bfloat16)
      v = tl.load($(v_ptr) + (head * $(32) + j[:, None]) * $(128) + h[None, :], dtype=tl.bfloat16)
      s = tl.dot(q, k).to(tl.bfloat16).to(tl.float32) * scale
      m = tl.max(s, axis=1, keep_dims=true)
      e = tl.exp(s - m)
      p = (e / tl.sum(e, axis=1, keep_dims=true)).to(tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + ($(0) * $(16) + head) * $(128) + h[None, :], y)
    }
  }

def originalHead (rows keys depth : Nat) :=
  (originalTemplate rows keys depth).surfaceBody.take 4

def originalBody (rows keys depth : Nat) :=
  match ((originalTemplate rows keys depth).surfaceBody.drop 4).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def candidateHead (depth : Nat) :=
  (candidateTemplate 0 1 depth).surfaceBody.take 5

def candidateRow (row width depth : Nat) :=
  match ((candidateTemplate row width depth).surfaceBody.drop 5).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def candidateFirstRow (depth : Nat) :=
  match ((candidateFirstTemplate depth).surfaceBody.drop 5).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def candidateBody (depth : Nat) :=
  candidateFirstRow depth ++
    (List.range 31).flatMap (fun i=>candidateRow (i+1) (i+2) depth)


theorem original_source : VeriTile.Bench.BugDetection.ben_kv_cache_decode.Kernels.original.surfaceBody =
  originalHead 32 32 128 ++
    [.forRangeDyn "head" (.constNat 0) (.constNat 16) (.constNat 1) (originalBody 32 32 128)] := rfl

theorem candidate_source : VeriTile.Bench.BugDetection.ben_kv_cache_decode.Kernels.candidate.surfaceBody =
  candidateHead 128 ++
    [.forRangeDyn "head" (.constNat 0) (.constNat 16) (.constNat 1) (candidateBody 128)] := rfl

#axiomsClean original_source
#axiomsClean candidate_source
end
end VeriTile.Triton.FP.KVCacheDecode
