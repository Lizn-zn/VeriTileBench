import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.support.FP.Rounded.Single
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
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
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
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.FiniteMaskAttention
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false

theorem candidate_body_safe (rest : Bundle) (seq head : Nat) (positive : 0<seq) (hhead : head<16)
    (bounds : RegionName → Nat) (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k")
    (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest seq 128 initial) :
    Safety.traceSafeList rest.M bounds (body Bool.true 16 seq 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  have supported := rest.ok
  unfold OnExt.DotSupport at supported
  simp [body,candidateBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,positive,integralFloorDiv,integralMod,Nat.div_one,
    rest.sum]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,rest.sum]
  exact ⟨fun i j=>(OnExt.block_bound head hhead i j).trans_le hq,
    fun i j=>(OnExt.block_bound (head/2) (by omega : head/2<8) j i).trans_le hk,
    fun i j=>(OnExt.block_bound (head/2) (by omega : head/2<8) i j).trans_le hv,
    fun i j=>(OnExt.out_bound head hhead i j).trans_le ho⟩

theorem body_safe (rest : Bundle) (candidate : Bool) (seq head : Nat) (positive : 0<seq)
    (hhead : head<16) (bounds : RegionName → Nat) (hq : 16*seq*128≤bounds "q")
    (hk : 8*seq*128≤bounds "k") (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest seq 128 initial) :
    Safety.traceSafeList rest.M bounds (body candidate 16 seq 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  cases candidate
  · exact OnExt.original_body_safe rest.M rest.dot rest.ok
      seq head positive hhead bounds hq hk hv ho initial ready
  · exact candidate_body_safe rest seq head positive hhead bounds hq hk hv ho initial ready

theorem loop_safe (rest : Bundle) (candidate : Bool) (seq : Nat) (positive : 0<seq)
    (bounds : RegionName → Nat) (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k")
    (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out")
    (initial : State Ext) (ready : Ready rest seq 128 initial) :
    Safety.rangeSafe rest.M bounds "head" 0 16 1 (body candidate 16 seq 128) initial := by
  inline_lets =>
    apply Safety.rangeSafe_of_invariant rest.M bounds "head" 16 1 (body candidate 16 seq 128)
      (fun _ s=>Ready rest seq 128 s)
    · intro head h s r
      exact body_safe rest candidate seq head positive h bounds hq hk hv ho s r
    · intro head h s r t ran
      let next := runBody rest candidate 16 seq 128 head positive s r
      have same : next.val=t := Option.some.inj (next.property.symm.trans ran)
      rw [←same]
      exact body_ready rest candidate 16 seq 128 head positive s r
    · exact ready

theorem source_safe (rest : Bundle) (candidate : Bool) (seq : Nat) (positive : 0<seq)
    (bounds : RegionName → Nat) (hq : 16*seq*128≤bounds "q") (hk : 8*seq*128≤bounds "k")
    (hv : 8*seq*128≤bounds "v") (ho : seq*16*128≤bounds "out") (initial : State Ext) :
    Safety.traceSafeList rest.M bounds (source candidate 16 seq 128).surfaceBody initial := by
  inline_lets =>
    rw [source_split,Safety.traceSafeList_append]
    refine ⟨?_,?_⟩
    · simp [OnExt.setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
        Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
        evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
      all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]
    · intro s ran
      let started := setup rest seq 128 initial
      have same : started.val=s := Option.some.inj (started.property.symm.trans ran)
      rw [←same,Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · have safe := loop_safe rest candidate seq positive bounds hq hk hv ho started.val (setup_ready rest seq 128 initial)
        simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro t ran
        simp [Safety.traceSafeList]

#axiomsClean candidate_body_safe
#axiomsClean loop_safe
#axiomsClean source_safe
end
end VeriTile.Triton.FP.BF16AttentionSoftmax.Ported

