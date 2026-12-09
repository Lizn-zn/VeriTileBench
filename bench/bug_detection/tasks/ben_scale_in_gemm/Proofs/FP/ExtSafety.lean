import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.ExtGraph
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericSafety
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.ScaleInGemm.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false

theorem candidate_body_safe (rest : Algebra Ext) (head : Nat) (hhead : head<16)
    (bounds : RegionName → Nat) (hq : 32768≤bounds "q") (hk : 32768≤bounds "k")
    (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest 16 128 initial) :
    Safety.traceSafeList (model rest) bounds (body Bool.true 16 16 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  have supported := dot_support rest
  unfold OnExt.DotSupport at supported
  simp [body,candidateBody,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,
    ready.r,ready.j,ready.h,ready.scale,TileShape.axisDim,integralFloorDiv,integralMod,Nat.div_one]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  refine ⟨?_,?_,?_,?_⟩
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "q"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+j.val)*128+i.val < bounds "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*16+i.val)*128+j.val < bounds "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (i.val*16+head)*128+j.val < bounds "out"
    have hi := i.isLt
    have hj := j.isLt
    omega

theorem body_safe (rest : Algebra Ext) (candidate : Bool) (head : Nat)
    (hhead : head<16) (bounds : RegionName → Nat) (hq : 32768≤bounds "q")
    (hk : 32768≤bounds "k") (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest 16 128 initial) :
    Safety.traceSafeList (model rest) bounds (body candidate 16 16 128)
      (initial.setReg "head" .nat [] (fun _=>head)) := by
  cases candidate
  · exact OnExt.original_body_safe (model rest) (dotOracle rest) (dot_support rest)
      head hhead bounds hq hk hv ho initial ready
  · exact candidate_body_safe rest head hhead bounds hq hk hv ho initial ready

theorem loop_safe (rest : Algebra Ext) (candidate : Bool) 
    (bounds : RegionName → Nat) (hq : 32768≤bounds "q") (hk : 32768≤bounds "k")
    (hv : 32768≤bounds "v") (ho : 32768≤bounds "out")
    (initial : State Ext) (ready : Ready rest 16 128 initial) :
    Safety.rangeSafe (model rest) bounds "head" 0 16 1 (body candidate 16 16 128) initial := by
  inline_lets =>
    apply Safety.rangeSafe_of_invariant (model rest) bounds "head" 16 1 (body candidate 16 16 128)
      (fun _ s=>Ready rest 16 128 s)
    · intro head h s r
      exact body_safe rest candidate head h bounds hq hk hv ho s r
    · intro head h s r t ran
      let next := runBody rest candidate 16 16 128 head (by decide) s r
      have same : next.val=t := Option.some.inj (next.property.symm.trans ran)
      rw [←same]
      exact body_ready rest candidate 16 16 128 head (by decide) s r
    · exact ready

theorem source_safe (rest : Algebra Ext) (candidate : Bool) 
    (bounds : RegionName → Nat) (hq : 32768≤bounds "q") (hk : 32768≤bounds "k")
    (hv : 32768≤bounds "v") (ho : 32768≤bounds "out") (initial : State Ext) :
    Safety.traceSafeList (model rest) bounds (source candidate 16 16 128).surfaceBody initial := by
  inline_lets =>
    rw [source_split,Safety.traceSafeList_append]
    refine ⟨?_,?_⟩
    · simp [OnExt.setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
        Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
        evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
      all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]
    · intro s ran
      let started := setup rest 16 128 initial
      have same : started.val=s := Option.some.inj (started.property.symm.trans ran)
      rw [←same,Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · have safe := loop_safe rest candidate bounds hq hk hv ho started.val (setup_ready rest 16 128 initial)
        simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro t ran
        simp [Safety.traceSafeList]

#axiomsClean candidate_body_safe
#axiomsClean loop_safe
#axiomsClean source_safe
end
end VeriTile.Triton.FP.ScaleInGemm.Rounded
