import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CCases
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared

/-! The width-16 branch of the candidate on the sixteen tokens packed for one
expert. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (countGuard branchCode templateBranch branchTemplate)
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 5500
set_option linter.unusedVariables false

attribute [local irreducible] List.finRange TileShape.allIndices

def branchLoadCode := (branchCode 16).take 6
def branchDotsCode := ((branchCode 16).drop 6).take 2
def branchPointwiseCode := ((branchCode 16).drop 8).take 2
def branchDownCode := ((branchCode 16).drop 10).take 2
def branchWriteCode := (branchCode 16).drop 12

theorem branch_split : branchCode 16 =
    branchLoadCode++(branchDotsCode++(branchPointwiseCode++(branchDownCode++branchWriteCode))) := rfl

structure BranchReady (s : State Ext) (expert : Nat) (word : Ext) : Prop where
  axes : Axes s
  expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)
  tokenCells : ∀ i<16, s.mem "packed_token" i=Cell.mk .nat i
  weightCells : ∀ i<16, s.mem "packed_weight" i=Cell.mk .bf16 word

def branchTokens (mem : RegionName → Nat → Cell Ext) : Values Ext .nat [16] :=
  fun i=>(mem "packed_token" i.1.val).read .nat

def branchWeights (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,1] :=
  fun i=>(mem "packed_weight" i.1.val).read .bf16

def branchOffset (mem : RegionName → Nat → Cell Ext) (i : TileIndex [16,2048]) : Nat :=
  (mem "packed_token" i.1.val).read .nat*2048+i.2.1.val

def branchInput (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,2048] :=
  fun i=>(mem "x" (branchOffset mem i)).read .bf16

def branchActivation (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (expert : Nat) :
    Values Ext .bf16 [16,640] :=
  let x := branchInput mem
  let g := dotOutput rest x (gateInput mem "gate" expert)
  let u := dotOutput rest x (gateInput mem "up" expert)
  fun i=>activationValue rest (g i) (u i)

def branchValue (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (expert : Nat) :
    Values Ext .bf16 [16,2048] :=
  dotOutput rest (branchActivation rest mem expert) (downInput mem expert)

def branchOutput (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (expert : Nat) :
    Values Ext .bf16 [16,2048] :=
  let M := profile rest
  let y := branchValue rest mem expert
  fun i=>
    let w := branchWeights mem (i.1,0,PUnit.unit)
    let acc := (mem "out" (branchOffset mem i)).read .bf16
    let weighted := M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul w (y i))
    M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add acc weighted)

structure BranchInputs (s : State Ext) (expert : Nat) : Prop where
  axes : Axes s
  expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)
  tokens : s.regs .nat [16] "tokens"=some (branchTokens s.mem)
  weights : s.regs .bf16 [16,1] "weight"=some (branchWeights s.mem)
  input : s.regs .bf16 [16,2048] "xin"=some (branchInput s.mem)
  gate : s.regs .bf16 [2048,640] "wg"=some (gateInput s.mem "gate" expert)
  up : s.regs .bf16 [2048,640] "wu"=some (gateInput s.mem "up" expert)

structure BranchActivated (rest : Algebra Ext) (s : State Ext) (expert : Nat) : Prop where
  axes : Axes s
  expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)
  tokens : s.regs .nat [16] "tokens"=some (branchTokens s.mem)
  weights : s.regs .bf16 [16,1] "weight"=some (branchWeights s.mem)
  activation : s.regs .bf16 [16,640] "act"=some (branchActivation rest s.mem expert)

private alias seq_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.run_append_state


def branchLoad (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) :
    {t : State Ext // run (profile rest) branchLoadCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [branchLoadCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.hidden,ready.intermediate,expertIndex,read_word,store,State.scatter_regs]
  erw [Option.map_some]
  simp [Option.bind,State.setReg,evalOp_unfold,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ready.hidden,ready.intermediate,expertIndex]
  rfl

theorem branch_load_memory (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) :
    (branchLoad rest expert s ready expertIndex).val.mem=s.mem := rfl

theorem branch_loaded (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) :
    BranchInputs (branchLoad rest expert s ready expertIndex).val expert := by
  constructor
  · constructor <;> simp [branchLoad,State.setReg,ready.tokens,ready.hidden,
      ready.experts,ready.slots,ready.intermediate]
  · simp [branchLoad,State.setReg,expertIndex]
  · simp [branchLoad,State.setReg,branchTokens] <;> rfl
  · simp [branchLoad,State.setReg,branchWeights,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [branchLoad,State.setReg,branchInput,branchOffset,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [branchLoad,State.setReg,gateInput,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl
  · simp [branchLoad,State.setReg,gateInput,bop,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl

def branchDots (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    {t : State Ext // run (profile rest) branchDotsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [branchDotsCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.input,ready.gate,ready.up,dot16_available] <;> rfl

theorem branch_gates (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    (branchDots rest expert s ready).val.regs .bf16 [16,640] "g"=
      some (dotOutput rest (branchInput s.mem) (gateInput s.mem "gate" expert)) := by
  simp [branchDots,State.setReg]
  rfl

theorem branch_ups (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    (branchDots rest expert s ready).val.regs .bf16 [16,640] "u"=
      some (dotOutput rest (branchInput s.mem) (gateInput s.mem "up" expert)) := by
  simp [branchDots,State.setReg]
  rfl

def branchPointwise (M : Algebra Ext) (s : State Ext) (g u : Values Ext .bf16 [16,640])
    (hg : s.regs .bf16 [16,640] "g"=some g) (hu : s.regs .bf16 [16,640] "u"=some u) :
    {t : State Ext // run M branchPointwiseCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [branchPointwiseCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    hg,hu] <;> rfl

def activateBranch (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    {t : State Ext // run (profile rest) (branchDotsCode++branchPointwiseCode) s=some t} := by
  let dots := branchDots rest expert s ready
  let tail := branchPointwise (profile rest) dots.val _ _ (branch_gates rest expert s ready)
    (branch_ups rest expert s ready)
  exact ⟨tail.val,seq_run dots.property tail.property⟩

theorem activate_memory (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    (activateBranch rest expert s ready).val.mem=s.mem := rfl

theorem branch_activated (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchInputs s expert) :
    BranchActivated rest (activateBranch rest expert s ready).val expert := by
  constructor
  · constructor <;> simp [activateBranch,branchDots,branchPointwise,State.setReg,ready.axes.tokens,ready.axes.hidden,
      ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · simp [activateBranch,branchDots,branchPointwise,State.setReg,ready.expertIndex]
  · simp [activateBranch,branchDots,branchPointwise,State.setReg,ready.tokens]
  · simp [activateBranch,branchDots,branchPointwise,State.setReg,ready.weights]
  · simp [activateBranch,branchDots,branchPointwise,State.setReg,branchActivation,activationValue,siluValue,dotOutput,bop,
      ofFloat,toFloat,Function.comp_apply,Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl

def branchDown (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchActivated rest s expert) :
    {t : State Ext // run (profile rest) branchDownCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [branchDownCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    ready.axes.hidden,ready.axes.intermediate,ready.expertIndex,ready.activation,dot16_available] <;> rfl

theorem branch_projected (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchActivated rest s expert) :
    (branchDown rest expert s ready).val.regs .bf16 [16,2048] "y"=some (branchValue rest s.mem expert) := by
  simp [branchDown,State.setReg,branchValue,dotOutput,downInput,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl

def branchWrite (M : Algebra Ext) (s : State Ext) (tile : Values Ext .bf16 [16,2048])
    (tokens : Values Ext .nat [16]) (weights : Values Ext .bf16 [16,1])
    (axisH : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (rows : s.regs .nat [16] "tokens"=some tokens)
    (hw : s.regs .bf16 [16,1] "weight"=some weights)
    (output : s.regs .bf16 [16,2048] "y"=some tile) :
    {t : State Ext // run M branchWriteCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [branchWriteCode,branchCode,templateBranch,branchTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    axisH,rows,hw,output,store,State.scatter_regs] <;> rfl

end
end VeriTile.Triton.FP.GroupedMoE.OnG
