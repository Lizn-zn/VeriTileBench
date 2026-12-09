import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.Model
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.BF16AttentionSoftmax.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.BF16AttentionSoftmax
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Triton.FP.FiniteMaskAttention
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

/-- The bf16 sum along an axis, as the nearest-rounding backend computes it. -/
def sumBF {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Ext .bf16 shape) : Values Ext .bf16 (TileShape.reduceShape shape ax keep) :=
  (VeriTile.Bench.RoundedExt.Single.back.reduceSumTyped none .bf16 ax keep a).getD fun _ => Ext.nan

/-- A backend together with the bf16 matrix product and bf16 sum it is known to compute. -/
structure Bundle where
  M : Algebra Ext
  dot : OnExt.DotOracle
  ok : OnExt.DotSupport M dot
  sum : ∀ (p : Option ComputeDType) {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Ext .bf16 shape), M.reduceSumTyped p .bf16 ax keep a = some (sumBF ax keep a)

abbrev Ready (rest : Bundle) (seq depth : Nat) (s : State Ext) :=
  OnExt.Ready rest.M rest.dot rest.ok seq depth s

abbrev setup (rest : Bundle) (seq depth : Nat) (s : State Ext) :=
  OnExt.setupExecution rest.M rest.dot rest.ok seq depth s

theorem setup_ready (rest : Bundle) (seq depth : Nat) (s : State Ext) :
    Ready rest seq depth (setup rest seq depth s).val :=
  OnExt.setup_ready rest.M rest.dot rest.ok seq depth s

def body (candidate : Bool) (heads seq depth : Nat) : List ComputeStmt :=
  if candidate then candidateBody heads seq depth else OnExt.originalBody heads seq depth

def candidateStage (rest : Bundle) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // run rest.M (candidateBody heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  have supported := rest.ok
  unfold OnExt.DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [candidateBody,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.r,ready.j,ready.h,
    ready.scale,TileShape.axisDim,positive,rest.sum]
  rfl

def runBody (rest : Bundle) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // run rest.M (body candidate heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  cases candidate
  · exact OnExt.originalBodyExecution rest.M rest.dot rest.ok
      heads seq depth head positive initial ready.r ready.j ready.h ready.scale
  · exact candidateStage rest heads seq depth head positive initial ready

theorem body_ready (rest : Bundle) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    Ready rest seq depth (runBody rest candidate heads seq depth head positive initial ready).val := by
  cases candidate
  · exact OnExt.body_ready rest.M rest.dot rest.ok Bool.false
      heads seq depth head positive initial ready
  · constructor <;> simp [runBody,candidateStage,State.scatter_regs,State.setReg,ready.r,ready.j,ready.h,ready.scale]

theorem source_split (candidate : Bool) (heads seq depth : Nat) :
    (source candidate heads seq depth).surfaceBody=(OnExt.setupSource seq depth).surfaceBody++
      [.forRangeDyn "head" (.constNat 0) (.constNat heads) (.constNat 1) (body candidate heads seq depth)] := by
  cases candidate <;> rfl

#axiomsClean candidateStage
#axiomsClean body_ready
#axiomsClean source_split
end
end VeriTile.Triton.FP.BF16AttentionSoftmax.Ported

