import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.ExtGenericStages
import bench.support.FP.Rounded.Model
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (fill : Bool) (heads seq depth : Nat) : ComputeKernel :=
  if fill then candidateSource heads seq depth else originalSource heads seq depth

def body (fill : Bool) (heads seq depth : Nat) : List ComputeStmt :=
  if fill then candidateBody heads seq depth else originalBody heads seq depth

def bodyExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    {final : State Ext // run rest (body fill heads seq depth)
      (initial.setReg "head" .nat [] (fun _=>head))=some final} := by
  cases fill
  · exact originalBodyExecution rest dot supported heads seq depth head positive initial ready.r ready.j ready.h ready.scale
  · exact candidateBodyExecution rest dot supported heads seq depth head positive initial ready.r ready.j ready.h ready.scale
#axiomsClean bodyExecution

theorem body_ready (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    Ready rest dot supported seq depth (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val := by
  cases fill <;> constructor
  all_goals simp [bodyExecution,originalBodyExecution,candidateBodyExecution,State.scatter_regs,State.setReg,
    ready.r,ready.j,ready.h,ready.scale]
#axiomsClean body_ready

def loopExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth start count : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    {final : State Ext // range rest "head" start (start+count) 1 (body fill heads seq depth) initial=some final ∧
      Ready rest dot supported seq depth final} := by
  induction count generalizing start initial with
  | zero => exact ⟨initial,by simp [range],ready⟩
  | succ count ih =>
    let next := bodyExecution rest dot supported fill heads seq depth start positive initial ready
    have nextReady := body_ready rest dot supported fill heads seq depth start positive initial ready
    let tail := ih (start+1) next.val nextReady
    refine ⟨tail.val,?_,tail.property.2⟩
    have active : start<start+(count+1) := by omega
    have sameStop : start+(count+1)=(start+1)+count := by omega
    rw [range.eq_1]
    simp only [show (1 : Nat)≠0 by decide,active,↓reduceIte,next.property,Option.bind_some]
    simpa only [sameStop] using tail.property.1
#axiomsClean loopExecution

theorem source_code (fill : Bool) (heads seq depth : Nat) :
    (source fill heads seq depth).surfaceBody=(setupSource seq depth).surfaceBody++
      [.forRangeDyn "head" (.constNat 0) (.constNat heads) (.constNat 1) (body fill heads seq depth)] := by
  cases fill <;> rfl
#axiomsClean source_code

def execution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth : Nat) (positive : 0<seq)
    (initial : State Ext) :
    {final : State Ext // run rest (source fill heads seq depth).surfaceBody initial=some final} := by
  let start := setupExecution rest dot supported seq depth initial
  let finish := loopExecution rest dot supported fill heads seq depth 0 heads positive start.val (setup_ready rest dot supported seq depth initial)
  refine ⟨finish.val,?_⟩
  rw [source_code,run_append]
  simp only [start.property,Option.bind_some]
  simpa [run,step,evalOp_unfold] using finish.property.1
#axiomsClean execution
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt

