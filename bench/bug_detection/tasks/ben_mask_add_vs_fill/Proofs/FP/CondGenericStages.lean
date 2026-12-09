import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Kernels
import bench.bug_detection.tasks.ben_mask_add_vs_fill.IO
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.OnCond
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-- The two matrix products of the kernel carry different precision tags:
`q·k` is untagged and `p·v` is tagged `fp32`. Under a general rounding the two
tags may give different products, so each has its own oracle. -/
structure DotOracle where
  score : {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n]
  mix : {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n]

/-- Each oracle agrees with the backend's product for the tag its `tl.dot` carries. -/
def DotSupport (M : Algebra Ext) (dot : DotOracle) : Prop :=
  (∀ {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped none .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot.score a b)) ∧
  (∀ {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped (some .fp32) .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot.mix a b))

def originalSource (heads seq depth : Nat) : ComputeKernel :=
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
      s = tl.dot(q, k)
      s = s.to(tl.bfloat16)
      s = s.to(tl.float32) * scale
      blocked = j[None, :] > r[:, None]
      s = tl.where(blocked, -inf, s)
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

def setupSource (seq depth : Nat) : ComputeKernel := triton {
  r = tl.arange($(seq))
  j = tl.arange($(seq))
  h = tl.arange($(depth))
  scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
}
def scale (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) : Ext :=
  rest.cast (some .fp32) .real .real
    (rest.binary (some .fp32) .real .pow (rest.literal (some .fp32) .real 128)
      (rest.literal (some .fp32) .real (-1/2)))
def setupExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (seq depth : Nat) (initial : State Ext) :
    {final : State Ext // run rest (setupSource seq depth).surfaceBody initial=some final} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [setupSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  rfl
#axiomsClean setupExecution
def originalBody (heads seq depth : Nat) := match (originalSource heads seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ code)=>code
  | _=>[]
def originalBodyExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (heads seq depth head : Nat) (positive : 0<seq) (initial : State Ext)
    (hr : initial.regs .nat [seq] "r"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [seq] "j"=some (fun i=>i.1.val))
    (hh : initial.regs .nat [depth] "h"=some (fun i=>i.1.val))
    (hs : initial.regs .real [] "scale"=some (fun _=>scale rest dot supported)) :
    {final : State Ext // run rest (originalBody heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [originalBody,originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,hr,hj,hh,hs,TileShape.axisDim,positive]
  rfl
#axiomsClean originalBodyExecution
def candidateBody (heads seq depth : Nat) := match (candidateSource heads seq depth).surfaceBody[4]? with
  | some (.forRangeDyn _ _ _ _ code)=>code
  | _=>[]
def candidateBodyExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (heads seq depth head : Nat) (positive : 0<seq) (initial : State Ext)
    (hr : initial.regs .nat [seq] "r"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [seq] "j"=some (fun i=>i.1.val))
    (hh : initial.regs .nat [depth] "h"=some (fun i=>i.1.val))
    (hs : initial.regs .real [] "scale"=some (fun _=>scale rest dot supported)) :
    {final : State Ext // run rest (candidateBody heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [candidateBody,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,hr,hj,hh,hs,TileShape.axisDim,positive]
  rfl
#axiomsClean candidateBodyExecution
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.OnCond
