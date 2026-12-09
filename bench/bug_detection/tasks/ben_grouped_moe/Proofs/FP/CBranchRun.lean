import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranch
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared

/-! The width-16 branch as one run: its memory effect is one scatter into `out`. -/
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

private alias seq_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.run_append_state

def finishBranch (rest : Algebra Ext) (expert : Nat) (s : State Ext) (ready : BranchActivated rest s expert) :
    {t : State Ext // run (profile rest) (branchDownCode++branchWriteCode) s=some t} := by
  let mid := branchDown rest expert s ready
  have axisH : mid.val.regs .nat [2048] "h"=some (fun i=>i.1.val) := by
    simp [mid,branchDown,State.setReg,ready.axes.hidden]
  have rows : mid.val.regs .nat [16] "tokens"=some (branchTokens s.mem) := by
    simp [mid,branchDown,State.setReg,ready.tokens]
  have hw : mid.val.regs .bf16 [16,1] "weight"=some (branchWeights s.mem) := by
    simp [mid,branchDown,State.setReg,ready.weights]
  let last := branchWrite (profile rest) mid.val _ _ _ axisH rows hw (branch_projected rest expert s ready)
  exact ⟨last.val,seq_run mid.property last.property⟩

def runBranch (rest : Algebra Ext) (expert : Nat) (s : State Ext) (axes : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) :
    {t : State Ext // run (profile rest) (branchCode 16) s=some t} := by
  let first := branchLoad rest expert s axes expertIndex
  let mid := activateBranch rest expert first.val (branch_loaded rest expert s axes expertIndex)
  let last := finishBranch rest expert mid.val (branch_activated rest expert first.val _)
  refine ⟨last.val,?_⟩
  rw [branch_split]
  exact seq_run first.property (by rw [← List.append_assoc]; exact seq_run mid.property last.property)

def branchCell (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (expert : Nat)
    (i : TileIndex [16,2048]) : Cell Ext :=
  Cell.mk .bf16 (branchOutput rest mem expert i)

theorem branch_memory (rest : Algebra Ext) (expert : Nat) (s : State Ext) (axes : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) :
    (runBranch rest expert s axes expertIndex).val.mem=
      ((TileShape.allIndices [16,2048]).foldl
        (fun t i=>t.write "out" (branchOffset s.mem i) (branchCell rest s.mem expert i)) s).mem := by
  simp only [runBranch,finishBranch,branchWrite,branchDown,activateBranch,branchPointwise,branchDots,branchLoad]
  simp only [FP.SiluExpansion.scatter_memory]
  rfl

end
end VeriTile.Triton.FP.GroupedMoE.OnG
