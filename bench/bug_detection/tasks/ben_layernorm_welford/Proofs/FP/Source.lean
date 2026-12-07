import bench.bug_detection.tasks.ben_layernorm_welford.Kernels
import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.LayerNormWelford
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 11000
set_option maxHeartbeats 4500000

def originalRows (rows : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let bias_ptr : RegionName := "bias"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(2048))
    x = tl.load($(x_ptr) + r[:, None] * $(2048) + j[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    f = x.to(tl.float32)
    mean = tl.sum(f, axis=1, keep_dims=true) / $(2048)
    f = f - mean
    sq = f * f
    ss = tl.sum(sq, axis=1, keep_dims=true)
    variance = ss / 2048.0
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    y = w * z
    bias = tl.load($(bias_ptr) + j, dtype=tl.float32)
    y = y + bias
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + j[None, :], y)
  }

theorem original_source : VeriTile.Bench.BugDetection.ben_layernorm_welford.Kernels.original=originalRows 16 := rfl

def candidateRows (rows : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let bias_ptr : RegionName := "bias"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    j = tl.arange($(2048))
    w = tl.load($(weight_ptr) + j, dtype=tl.float32)
    k = tl.arange($(256))
    v = tl.load($(x_ptr) + r[:, None] * $(2048) + k[None, :], dtype=tl.bfloat16)
    v = v.to(tl.float32)
    mean = tl.sum(v, axis=1, keep_dims=true) / $(256)
    dv = v - mean
    m2 = tl.sum(dv * dv, axis=1, keep_dims=true)
    count = $(256)
    for chunk in range($(1), $(8)) {
      v = tl.load($(x_ptr) + r[:, None] * $(2048) + chunk * $(256) + k[None, :], dtype=tl.bfloat16)
      v = v.to(tl.float32)
      mc = tl.sum(v, axis=1, keep_dims=true) / $(256)
      dc = v - mc
      m2c = tl.sum(dc * dc, axis=1, keep_dims=true)
      delta = mc - mean
      total = count + $(256)
      mean = mean + delta * (tl.toReal($(256)) / tl.toReal(total))
      m2 = m2 + m2c + delta * delta * (tl.toReal(count * $(256)) / tl.toReal(total))
      count = total
    }
    f = tl.load($(x_ptr) + r[:, None] * $(2048) + j[None, :], dtype=tl.bfloat16)
    f = f.to(tl.float32)
    f = f - mean
    variance = m2 / tl.toReal(count)
    variance = variance + 0.000001
    z = f * tl.rsqrt(variance)
    y = w * z
    bias = tl.load($(bias_ptr) + j, dtype=tl.float32)
    y = y + bias
    y = y.to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + j[None, :], y)
  }

theorem candidate_source : VeriTile.Bench.BugDetection.ben_layernorm_welford.Kernels.candidate=candidateRows 16 := rfl

def candidatePrefix (rows : Nat) := (candidateRows rows).surfaceBody.take 10

def candidateIteration (rows : Nat) :=
  match (candidateRows rows).surfaceBody[10]? with
  | some (.forRangeDyn _ _ _ _ body) => body
  | _ => []

def candidateSuffix (rows : Nat) := (candidateRows rows).surfaceBody.drop 11

theorem candidate_stages (rows : Nat) : (candidateRows rows).surfaceBody =
    candidatePrefix rows ++
      .forRangeDyn "chunk" (.constNat 1) (.constNat 8) (.constNat 1) (candidateIteration rows) ::
      candidateSuffix rows := by rfl


end
end VeriTile.Triton.FP.LayerNormWelford
