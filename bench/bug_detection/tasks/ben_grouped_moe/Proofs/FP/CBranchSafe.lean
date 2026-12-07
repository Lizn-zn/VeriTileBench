import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranchFacts
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared

/-! The width-16 branch stays in bounds. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (countGuard branchCode templateBranch branchTemplate)
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false

attribute [local irreducible] List.finRange TileShape.allIndices

theorem branch_load_safe (rest : Algebra Ext) (expert : Nat) (expertInside : expert<128)
    (bounds : RegionName → Nat) (ht : 16≤bounds "packed_token") (hw : 16≤bounds "packed_weight")
    (hx : 32768≤bounds "x") (hg : 167772160≤bounds "gate") (hu : 167772160≤bounds "up")
    (s : State Ext) (axes : Axes s) (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert))
    (tokens : ∀ i<16, s.mem "packed_token" i=Cell.mk .nat i) :
    Safety.traceSafeList (profile rest) bounds branchLoadCode s := by
  have row : ∀ i : Fin 16, (s.mem "packed_token" i.val).read .nat=i.val := fun i=>by
    rw [tokens i.val i.isLt, read_word]
  simp [branchLoadCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    axes.hidden,axes.intermediate,expertIndex,read_word,row]
  erw [Option.map_some]
  simp [Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    axes.hidden,axes.intermediate,expertIndex,read_word,row]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,axes.hidden,axes.intermediate,expertIndex,read_word,row]
  refine ⟨?_,?_,?_,?_,?_⟩
  · intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) ht
  · intro offsets same i b
    have e := Option.some.inj same
    rw [← e]
    have a := i.isLt
    exact Nat.lt_of_lt_of_le (by simp only; omega) hw
  · intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx
  · intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hg
  · intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hu

theorem branch_dots_safe (rest : Algebra Ext) (expert : Nat) (bounds : RegionName → Nat) (s : State Ext)
    (ready : BranchInputs s expert) :
    Safety.traceSafeList (profile rest) bounds branchDotsCode s := by
  simp [branchDotsCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,
    ready.input,ready.gate,ready.up,dot16_available]

theorem branch_pointwise_safe (M : Algebra Ext) (bounds : RegionName → Nat) (s : State Ext)
    (g u : Values Ext .bf16 [16,640])
    (gate : s.regs .bf16 [16,640] "g"=some g) (up : s.regs .bf16 [16,640] "u"=some u) :
    Safety.traceSafeList M bounds branchPointwiseCode s := by
  simp [branchPointwiseCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,gate,up]

theorem branch_down_safe (rest : Algebra Ext) (expert : Nat) (expertInside : expert<128)
    (bounds : RegionName → Nat) (hd : 167772160≤bounds "down") (s : State Ext)
    (ready : BranchActivated rest s expert) :
    Safety.traceSafeList (profile rest) bounds branchDownCode s := by
  simp [branchDownCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.hidden,ready.axes.intermediate,ready.expertIndex,ready.activation,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,ready.axes.intermediate,ready.expertIndex,
    ready.activation,dot16_available]
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hd)

theorem branch_write_safe (M : Algebra Ext) (bounds : RegionName → Nat) (hy : 32768≤bounds "out")
    (s : State Ext) (tile : Values Ext .bf16 [16,2048]) (weights : Values Ext .bf16 [16,1])
    (axisH : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (rows : s.regs .nat [16] "tokens"=some (fun i=>i.1.val))
    (hw : s.regs .bf16 [16,1] "weight"=some weights)
    (output : s.regs .bf16 [16,2048] "y"=some tile) :
    Safety.traceSafeList M bounds branchWriteCode s := by
  simp [branchWriteCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    axisH,rows,hw,output]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,axisH,rows,hw,output]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)

theorem tokens_linear (mem : RegionName → Nat → Cell Ext) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) :
    branchTokens mem=fun i=>i.1.val := by
  funext i
  simp only [branchTokens,tokens i.1.val i.1.isLt,read_word]

private alias seq_run_any := VeriTile.Triton.FP.MoETopKRenorm.OnExt.run_append_state

private theorem after_run {M : Algebra Ext} {code : List ComputeStmt} {s t u : State Ext}
    (ran : run M code s=some t) (other : run M code s=some u) : u=t :=
  Option.some.inj (other.symm.trans ran)

theorem branch_safe (rest : Algebra Ext) (expert : Nat) (expertInside : expert<128)
    (bounds : RegionName → Nat) (ht : 16≤bounds "packed_token") (hw : 16≤bounds "packed_weight")
    (hx : 32768≤bounds "x") (hg : 167772160≤bounds "gate") (hu : 167772160≤bounds "up")
    (hd : 167772160≤bounds "down") (hy : 32768≤bounds "out")
    (s : State Ext) (axes : Axes s) (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert))
    (tokens : ∀ i<16, s.mem "packed_token" i=Cell.mk .nat i) :
    Safety.traceSafeList (profile rest) bounds (branchCode 16) s := by
  rw [branch_split, Safety.traceSafeList_append]
  refine ⟨branch_load_safe rest expert expertInside bounds ht hw hx hg hu s axes expertIndex tokens,?_⟩
  intro loaded ran
  have := after_run (branchLoad rest expert s axes expertIndex).property ran
  subst this
  have ready := branch_loaded rest expert s axes expertIndex
  rw [Safety.traceSafeList_append]
  refine ⟨branch_dots_safe rest expert bounds _ ready,?_⟩
  intro dotted ran
  have := after_run (branchDots rest expert _ ready).property ran
  subst this
  rw [Safety.traceSafeList_append]
  refine ⟨branch_pointwise_safe (profile rest) bounds _ _ _ (branch_gates rest expert _ ready)
    (branch_ups rest expert _ ready),?_⟩
  intro activated ran
  have := after_run (activateBranch rest expert _ ready).property
    (seq_run_any (branchDots rest expert _ ready).property ran)
  subst this
  have active := branch_activated rest expert _ ready
  rw [Safety.traceSafeList_append]
  refine ⟨branch_down_safe rest expert expertInside bounds hd _ active,?_⟩
  intro down ran
  have := after_run (branchDown rest expert _ active).property ran
  subst this
  have memory : (activateBranch rest expert (branchLoad rest expert s axes expertIndex).val ready).val.mem=s.mem := rfl
  refine branch_write_safe (profile rest) bounds hy _ _ (branchWeights s.mem) ?_ ?_ ?_
    (branch_projected rest expert _ active)
  · simp [branchDown,State.setReg,active.axes.hidden]
  · have := active.tokens
    rw [memory, tokens_linear s.mem tokens] at this
    simpa [branchDown,State.setReg] using this
  · have := active.weights
    rw [memory] at this
    simpa [branchDown,State.setReg] using this

end
end VeriTile.Triton.FP.GroupedMoE.OnG
