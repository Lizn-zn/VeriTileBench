import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.Source
import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.ExtModel
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages


import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.BiasAddmm.Model



namespace VeriTile.Triton.FP.ScaleInGemm.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

abbrev Ready (rest : Algebra Ext) (seq depth : Nat) (s : State Ext) :=
  OnExt.Ready (model rest) (dotOracle rest) (dot_support rest) seq depth s

abbrev setup (rest : Algebra Ext) (seq depth : Nat) (s : State Ext) :=
  OnExt.setupExecution (model rest) (dotOracle rest) (dot_support rest) seq depth s

theorem setup_ready (rest : Algebra Ext) (seq depth : Nat) (s : State Ext) :
    Ready rest seq depth (setup rest seq depth s).val :=
  OnExt.setup_ready (model rest) (dotOracle rest) (dot_support rest) seq depth s

def body (candidate : Bool) (heads seq depth : Nat) : List ComputeStmt :=
  if candidate then candidateBody heads seq depth else OnExt.originalBody heads seq depth

def candidateStage (rest : Algebra Ext) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // run (model rest) (candidateBody heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  have supported := dot_support rest
  unfold OnExt.DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [candidateBody,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.r,ready.j,ready.h,
    ready.scale,TileShape.axisDim,positive]
  rfl

def runBody (rest : Algebra Ext) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // run (model rest) (body candidate heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  cases candidate
  · exact OnExt.originalBodyExecution (model rest) (dotOracle rest) (dot_support rest)
      heads seq depth head positive initial ready.r ready.j ready.h ready.scale
  · exact candidateStage rest heads seq depth head positive initial ready

theorem body_ready (rest : Algebra Ext) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    Ready rest seq depth (runBody rest candidate heads seq depth head positive initial ready).val := by
  cases candidate
  · exact OnExt.body_ready (model rest) (dotOracle rest) (dot_support rest) Bool.false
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
end VeriTile.Triton.FP.ScaleInGemm.Rounded
