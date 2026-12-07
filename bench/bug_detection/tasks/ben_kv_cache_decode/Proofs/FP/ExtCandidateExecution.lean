import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.Source
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.PointwiseScratch
import VeriTile.Triton.Float.StructuralSafetyLoops
namespace VeriTile.Triton.FP.KVCacheDecode.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 18000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

def setupScale (M : Algebra Ext) : Ext :=
  M.cast (some .fp32) .real .real
    (M.binary (some .fp32) .real .pow (M.literal (some .fp32) .real 128)
      (M.literal (some .fp32) .real (-1/2)))

structure CandidateReady (M : Algebra Ext) (depth : Nat) (s : State Ext) : Prop where
  h : s.regs .nat [depth] "h"=some (fun i=>i.1.val)
  scale : s.regs .real [] "scale"=some (fun _=>setupScale M)

def candidateSetup (M : Algebra Ext) (depth : Nat) (s : State Ext) :
    {t : State Ext // run M (candidateHead depth) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateHead,candidateTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,Option.bind]
  rfl

theorem candidate_setup_ready (M : Algebra Ext) (depth : Nat) (s : State Ext) :
    CandidateReady M depth (candidateSetup M depth s).val := by
  constructor <;> simp [candidateSetup,State.setReg,setupScale,bop,ofFloat,toFloat]
  norm_num

theorem candidate_setup_safe (M : Algebra Ext) (depth : Nat) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M b (candidateHead depth) s := by
  simp [candidateHead,candidateTemplate,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

#axiomsClean candidate_setup_ready
#axiomsClean candidate_setup_safe

def firstExecution (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    {t : State Ext // run M (candidateFirstRow depth)
      s=some t} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [candidateFirstRow,candidateFirstTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.h,ready.scale,TileShape.axisDim,current]
  rfl

theorem first_ready (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    CandidateReady M depth (firstExecution M dot supported depth head s ready current).val := by
  constructor <;> simp [firstExecution,State.scatter_regs,State.setReg,ready.h,ready.scale]

theorem first_safe (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (depthFits : depth≤128) (headFits : head<16) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head))
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out") :
    Safety.traceSafeList M b (candidateFirstRow depth) s := by
  unfold DotSupport at supported
  simp [candidateFirstRow,candidateFirstTemplate,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.h,ready.scale,TileShape.axisDim,current]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  repeat' apply And.intro
  · intro i
    change (head*32+0)*128+i.val < b "q"
    have hi := i.isLt
    omega
  · intro i
    change head*32*128+i.val < b "k"
    have hi := i.isLt
    omega
  · intro i
    change head*32*128+i.val < b "v"
    have hi := i.isLt
    omega
  · intro i
    change head*128+i.val < b "out"
    have hi := i.isLt
    omega

theorem first_current (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (depth head : Nat) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    (firstExecution M dot supported depth head s ready current).val.regs .nat [] "head"=some (fun _=>head) := by
  simp [firstExecution,State.scatter_regs,State.setReg,current]

#axiomsClean first_ready
#axiomsClean first_safe
def rowExecution (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    {t : State Ext // run M (candidateRow row width depth)
      s=some t} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [candidateRow,candidateTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.h,ready.scale,TileShape.axisDim,current,positive]
  rfl

theorem row_ready (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    CandidateReady M depth (rowExecution M dot supported row width depth head positive s ready current).val := by
  constructor <;> simp [rowExecution,State.scatter_regs,State.setReg,ready.h,ready.scale]

theorem row_safe (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (depthFits : depth≤128) (headFits : head<16) (rowFits : row<32) (widthFits : width≤32) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head))
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out") :
    Safety.traceSafeList M b (candidateRow row width depth) s := by
  unfold DotSupport at supported
  simp [candidateRow,candidateTemplate,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,supported,ready.h,ready.scale,TileShape.axisDim,current,positive]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  repeat' apply And.intro
  · intro i
    change (head*32+row)*128+i.val < b "q"
    have hi := i.isLt
    omega
  · intro i j
    change (head*32+j.val)*128+i.val < b "k"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i j
    change (head*32+i.val)*128+j.val < b "v"
    have hi := i.isLt
    have hj := j.isLt
    omega
  · intro i
    change (row*16+head)*128+i.val < b "out"
    have hi := i.isLt
    omega

theorem row_current (M : Algebra Ext) (dot : DotOracle) (supported : DotSupport M dot)
    (row width depth head : Nat) (positive : 0<width) (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    (rowExecution M dot supported row width depth head positive s ready current).val.regs .nat [] "head"=some (fun _=>head) := by
  simp [rowExecution,State.scatter_regs,State.setReg,current]

#axiomsClean row_ready
#axiomsClean row_safe
end
end VeriTile.Triton.FP.KVCacheDecode.OnExt
