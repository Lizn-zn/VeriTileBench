import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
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
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.FiniteMaskAttention.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem body_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (seq head : Nat) (positive : 0<seq) (headBound : head<16) (bounds : RegionName → Nat)
    (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported seq 128 initial) :
    Safety.traceSafeList rest bounds (body fill 16 seq 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  cases fill
  · exact original_body_safe rest dot supported seq head positive headBound bounds hq hk hv ho initial ready
  · exact candidate_body_safe rest dot supported seq head positive headBound bounds hq hk hv ho initial ready

theorem loop_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest dot supported seq 128 initial) :
    Safety.rangeSafe rest bounds "head" 0 16 1 (body fill 16 seq 128) initial := by
  apply Safety.rangeSafe_of_invariant rest bounds "head" 16 1 (body fill 16 seq 128)
    (fun _ s=>Ready rest dot supported seq 128 s)
  · intro head bound s ready
    exact body_safe rest dot supported fill seq head positive bound bounds hq hk hv ho s ready
  · intro head bound s ready t ran
    have same : (bodyExecution rest dot supported fill 16 seq 128 head positive s ready).val=t :=
      Option.some.inj ((bodyExecution rest dot supported fill 16 seq 128 head positive s ready).property.symm.trans ran)
    rw [←same]
    exact body_ready rest dot supported fill 16 seq 128 head positive s ready
  · exact ready
#axiomsClean body_safe
#axiomsClean loop_safe

theorem source_safe (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) :
    Safety.traceSafeList rest bounds (source fill 16 seq 128).surfaceBody initial := by
  rw [source_code,Safety.traceSafeList_append]
  refine ⟨?_,?_⟩
  · simp [setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
    all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]
  · intro s ran
    have same : (setupExecution rest dot supported seq 128 initial).val=s :=
      Option.some.inj ((setupExecution rest dot supported seq 128 initial).property.symm.trans ran)
    rw [←same]
    have remaining:=loop_safe rest dot supported fill seq positive bounds hq hk hv ho
      (setupExecution rest dot supported seq 128 initial).val (setup_ready rest dot supported seq 128 initial)
    rw [Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using remaining
    · intro t ran
      simp [Safety.traceSafeList]
#axiomsClean source_safe
end
end VeriTile.Triton.FP.FiniteMaskAttention.OnExt

