import bench.bug_detection.tasks.attn_query_pre_scalar.Proofs.FP.ExtGenericStages
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_query_pre_scalar.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

structure Ready (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (seq depth : Nat) (s : State Ext) : Prop where
  r : s.regs .nat [seq] "r"=some (fun i=>i.1.val)
  j : s.regs .nat [seq] "j"=some (fun i=>i.1.val)
  h : s.regs .nat [depth] "h"=some (fun i=>i.1.val)
  scale : s.regs .real [] "scale"=some (fun _=>OnExt.scale rest dot supported useCandidateScale)

theorem setup_ready (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (seq depth : Nat) (initial : State Ext) :
    Ready rest dot supported useCandidateScale seq depth (setupExecution rest dot supported useCandidateScale seq depth initial).val := by
  cases useCandidateScale <;> constructor <;> simp [setupExecution,State.setReg,scale,bop,ofFloat,toFloat]
  all_goals norm_num
#axiomsClean setup_ready

def source (useCandidateScale : Bool) (heads seq depth : Nat) : ComputeKernel :=
  if useCandidateScale then candidateSource heads seq depth else originalSource heads seq depth

def body (useCandidateScale : Bool) (heads seq depth : Nat) : List ComputeStmt :=
  if useCandidateScale then candidateBody heads seq depth else originalBody heads seq depth

def bodyExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported useCandidateScale seq depth initial) :
    {final : State Ext // run rest (body useCandidateScale heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  cases useCandidateScale
  · exact originalBodyExecution rest dot supported heads seq depth head positive initial ready.r ready.j ready.h ready.scale
  · exact candidateBodyExecution rest dot supported heads seq depth head positive initial ready.r ready.j ready.h ready.scale
#axiomsClean bodyExecution

theorem body_ready (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported useCandidateScale seq depth initial) :
    Ready rest dot supported useCandidateScale seq depth (bodyExecution rest dot supported useCandidateScale heads seq depth head positive initial ready).val := by
  cases useCandidateScale <;> constructor
  all_goals simp [bodyExecution,originalBodyExecution,candidateBodyExecution,State.scatter_regs,State.setReg,
    ready.r,ready.j,ready.h,ready.scale]
#axiomsClean body_ready

def loopExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (heads seq depth start count : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported useCandidateScale seq depth initial) :
    {final : State Ext // range rest "head" start (start+count) 1 (body useCandidateScale heads seq depth) initial=some final ∧
      Ready rest dot supported useCandidateScale seq depth final} := by
  induction count generalizing start initial with
  | zero => exact ⟨initial,by simp [range],ready⟩
  | succ count ih =>
    let next := bodyExecution rest dot supported useCandidateScale heads seq depth start positive initial ready
    have nextReady := body_ready rest dot supported useCandidateScale heads seq depth start positive initial ready
    let tail := ih (start+1) next.val nextReady
    refine ⟨tail.val,?_,tail.property.2⟩
    have active : start<start+(count+1) := by omega
    have sameStop : start+(count+1)=(start+1)+count := by omega
    rw [range.eq_1]
    simp only [show (1 : Nat)≠0 by decide,active,↓reduceIte,next.property,Option.bind_some]
    simpa only [sameStop] using tail.property.1
#axiomsClean loopExecution

theorem source_code (useCandidateScale : Bool) (heads seq depth : Nat) :
    (source useCandidateScale heads seq depth).surfaceBody=(setupSource useCandidateScale seq depth).surfaceBody++
      [.forRangeDyn "head" (.constNat 0) (.constNat heads) (.constNat 1) (body useCandidateScale heads seq depth)] := by
  cases useCandidateScale <;> rfl
#axiomsClean source_code

def execution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (useCandidateScale : Bool) (heads seq depth : Nat) (positive : 0<seq)
    (initial : State Ext) :
    {final : State Ext // run rest (source useCandidateScale heads seq depth).surfaceBody initial=some final} := by
  let start := setupExecution rest dot supported useCandidateScale seq depth initial
  let finish := loopExecution rest dot supported useCandidateScale heads seq depth 0 heads positive start.val (setup_ready rest dot supported useCandidateScale seq depth initial)
  refine ⟨finish.val,?_⟩
  rw [source_code,run_append]
  simp only [start.property,Option.bind_some]
  simpa [run,step,evalOp_unfold] using finish.property.1
#axiomsClean execution
end
end VeriTile.Bench.BugDetection.attn_query_pre_scalar.SourceGraph.OnExt
