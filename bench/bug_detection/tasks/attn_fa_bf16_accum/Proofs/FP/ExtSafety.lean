import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.ExtStages
import bench.support.FP.Rounded.Model

namespace VeriTile.Triton.FP.AttentionBF16Accum.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Triton.FP.AttentionBF16Accum
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

theorem matrix_bound {row col rows cols : Nat} (r : row<rows) (c : col<cols) :
    row*cols+col<rows*cols := by
  calc
    row*cols+col < (row+1)*cols := by rw [Nat.add_mul,Nat.one_mul]; omega
    _ ≤ rows*cols := Nat.mul_le_mul_right cols r

theorem setup_safe (rest : Bundle) (seq : Nat) (bounds : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList rest.M bounds (OnExt.setupSource seq width).surfaceBody s := by
  simp [OnExt.setupSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeCompute,Safety.safeOp,Safety.safeExpr,Safety.safeAddress,Safety.safeMask,step,
    evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem front_safe (rest : Bundle) (seq : Nat) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k") (s : State Ext)
    (ready : Ready rest seq s) :
    Safety.traceSafeList rest.M bounds (frontCode seq) (s.setReg "head" .nat [] (fun _=>0)) := by
  simp [frontCode,scoresCode,headBody,source,originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.r,ready.j,ready.h,ready.scale,rest.ok32,integralFloorDiv]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hq
       | exact (matrix_bound hj hi).trans_le hq)
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hk
       | exact (matrix_bound hj hi).trans_le hk)
theorem probability_safe (rest : Bundle) (seq : Nat) (positive : 0<seq)
    (bounds : RegionName → Nat) (s : State Ext) (ready : ScoreRegisters rest seq s) :
    Safety.traceSafeList rest.M bounds (probabilityCode seq) s := by
  simp [probabilityCode,scoresCode,headBody,source,originalSource,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
    ready.logits,positive]
  all_goals simp [Safety.safeOp.eq_def,Safety.safeExpr,Safety.safeCompute,Safety.safeAddress,Safety.safeMask]

theorem scores_safe (rest : Bundle) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k")
    (s : State Ext) (ready : Ready rest seq s) :
    Safety.traceSafeList rest.M bounds (scoresCode seq width) (s.setReg "head" .nat [] (fun _=>0)) := by
  rw [score_split,Safety.traceSafeList_append]
  refine ⟨front_safe rest seq bounds hq hk s ready,?_⟩
  intro t ran
  have e : t=(frontStage rest seq s ready).val := Option.some.inj (ran.symm.trans (frontStage rest seq s ready).property)
  subst t
  exact probability_safe rest seq positive bounds _ (front_registers rest seq s ready)

theorem original_safe (rest : Bundle) (seq : Nat) (bounds : RegionName → Nat)
    (hv : seq*width≤bounds "v") (hy : seq*width≤bounds "out") (s : State Ext)
    (ready : ProbabilityRegisters rest seq s) :
    Safety.traceSafeList rest.M bounds (originalCode seq width) s := by
  simp [originalCode,headBody,source,originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.j,ready.setup.h,ready.probabilities,rest.ok32]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hv
       | exact (matrix_bound hj hi).trans_le hv)
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hy
       | exact (matrix_bound hj hi).trans_le hy)

theorem init_safe (rest : Bundle) (seq : Nat) (bounds : RegionName → Nat)
    (hp : seq*seq≤bounds "probabilities") (s : State Ext)
    (ready : ProbabilityRegisters rest seq s) :
    Safety.traceSafeList rest.M bounds (candidateInit seq width) s := by
  simp [candidateInit,headBody,source,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.j,ready.setup.h,ready.probabilities]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hp
       | exact (matrix_bound hj hi).trans_le hp)

theorem key_safe (rest : Bundle) (seq : Nat) (key : Nat) (inside : key<seq) (bounds : RegionName → Nat)
    (hv : seq*width≤bounds "v") (hp : seq*seq≤bounds "probabilities") (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    Safety.traceSafeList rest.M bounds (keyCode seq width) (s.setReg "key" .nat [] (fun _=>key)) := by
  simp [keyCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.h,ready.accumulator]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have hi := i.isLt
       first
       | exact (matrix_bound inside hi).trans_le hv
       | exact (matrix_bound hi inside).trans_le hp)

theorem finish_safe (rest : Bundle) (seq : Nat) (bounds : RegionName → Nat)
    (hy : seq*width≤bounds "out") (s : State Ext)
    (acc : Values Ext .bf16 [seq,width]) (ready : AccumulatorRegisters rest seq s acc) :
    Safety.traceSafeList rest.M bounds (candidateFinish seq width) s := by
  simp [candidateFinish,headBody,source,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.setup.r,ready.setup.h,ready.accumulator]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt
       first
       | exact (matrix_bound hi hj).trans_le hy
       | exact (matrix_bound hj hi).trans_le hy)

#axiomsClean scores_safe
#axiomsClean original_safe
#axiomsClean init_safe
#axiomsClean key_safe
#axiomsClean finish_safe
end
end VeriTile.Triton.FP.AttentionBF16Accum.Ported
