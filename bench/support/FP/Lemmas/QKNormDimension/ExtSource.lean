import bench.support.FP.Rounded.Model
import VeriTile.Triton.DSL
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 8000000

def originalSource (heads seq depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let qw_ptr : RegionName := "qw"
  let kw_ptr : RegionName := "kw"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(seq))
    j = tl.arange($(seq))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(heads)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(seq) + r[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      q = q.to(tl.float32)
      qw = tl.load($(qw_ptr) + h, dtype=tl.float32)
      qvar = tl.sum(q * q, axis=1, keep_dims=true) / $(depth)
      q = (q * tl.rsqrt(qvar + 0.000001) * qw).to(tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(seq) + j[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
      k = k.to(tl.float32)
      kw = tl.load($(kw_ptr) + h, dtype=tl.float32)
      kvar = tl.sum(k * k, axis=0, keep_dims=true) / $(depth)
      k = (k * tl.rsqrt(kvar + 0.000001) * kw[:, None]).to(tl.bfloat16)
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
      v = tl.load($(v_ptr) + (kv * $(seq) + j[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] * $(heads) + head) * $(depth) + h[None, :], y)
    }
  }

def candidateSource (heads seq depth : Nat) : ComputeKernel :=
  let q_ptr : RegionName := "q"
  let k_ptr : RegionName := "k"
  let v_ptr : RegionName := "v"
  let qw_ptr : RegionName := "qw"
  let kw_ptr : RegionName := "kw"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(seq))
    j = tl.arange($(seq))
    h = tl.arange($(depth))
    scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
    for head in range($(heads)) {
      kv = head // $(1)
      q = tl.load($(q_ptr) + (head * $(seq) + r[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      q = q.to(tl.float32)
      qw = tl.load($(qw_ptr) + h, dtype=tl.float32)
      allh = tl.arange($(heads*depth))
      allq = tl.load($(q_ptr) + ((allh[None, :] // $(depth)) * $(seq) + r[:, None]) * $(depth) + allh[None, :] % $(depth), dtype=tl.bfloat16)
      allq = allq.to(tl.float32)
      qvar = tl.sum(allq * allq, axis=1, keep_dims=true) / $((heads * depth : Nat))
      q = (q * tl.rsqrt(qvar + 0.000001) * qw).to(tl.bfloat16)
      k = tl.load($(k_ptr) + (kv * $(seq) + j[None, :]) * $(depth) + h[:, None], dtype=tl.bfloat16)
      k = k.to(tl.float32)
      kw = tl.load($(kw_ptr) + h, dtype=tl.float32)
      allk = tl.load($(k_ptr) + ((allh[:, None] // $(depth)) * $(seq) + j[None, :]) * $(depth) + allh[:, None] % $(depth), dtype=tl.bfloat16)
      allk = allk.to(tl.float32)
      kvar = tl.sum(allk * allk, axis=0, keep_dims=true) / $((heads * depth : Nat))
      k = (k * tl.rsqrt(kvar + 0.000001) * kw[:, None]).to(tl.bfloat16)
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
      v = tl.load($(v_ptr) + (kv * $(seq) + j[:, None]) * $(depth) + h[None, :], dtype=tl.bfloat16)
      y = tl.dot(p, v).to(tl.bfloat16)
      tl.store($(out_ptr) + (r[:, None] * $(heads) + head) * $(depth) + h[None, :], y)
    }
  }


def source (candidate : Bool) (heads seq depth : Nat) :=
  if candidate then candidateSource heads seq depth else originalSource heads seq depth

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

