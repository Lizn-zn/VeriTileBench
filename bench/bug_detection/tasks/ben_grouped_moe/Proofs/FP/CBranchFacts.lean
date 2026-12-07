import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CBranchRun

/-! What the width-16 branch leaves: `out[0]`, the untouched regions and the
registers outside the branch. -/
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


theorem offset_linear (mem : RegionName → Nat → Cell Ext) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) :
    branchOffset mem=fun i=>i.1.val*2048+i.2.1.val := by
  funext i
  simp only [branchOffset,tokens i.1.val i.1.isLt,read_word]

theorem linear_injective : Function.Injective (fun i : TileIndex [16,2048]=>i.1.val*2048+i.2.1.val) := by
  intro i j same
  have a := i.2.1.isLt
  have b := j.2.1.isLt
  have rows : i.1.val=j.1.val := by simp only at same; omega
  have cols : i.2.1.val=j.2.1.val := by simp only at same; omega
  exact Prod.ext (Fin.ext rows) (Prod.ext (Fin.ext cols) (Subsingleton.elim _ _))

theorem offset_injective (mem : RegionName → Nat → Cell Ext) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) :
    Function.Injective (branchOffset mem) := by
  rw [offset_linear mem tokens]
  exact linear_injective

theorem offset_zero (mem : RegionName → Nat → Cell Ext) (tokens : ∀ i<16, mem "packed_token" i=Cell.mk .nat i) :
    branchOffset mem (0,0,PUnit.unit)=0 := by
  rw [offset_linear mem tokens]
  rfl

theorem branch_cell (rest : Algebra Ext) (expert : Nat) (s : State Ext) (axes : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert))
    (tokens : ∀ i<16, s.mem "packed_token" i=Cell.mk .nat i) :
    (runBranch rest expert s axes expertIndex).val.mem "out" 0=
      Cell.mk .bf16 (branchOutput rest s.mem expert (0,0,PUnit.unit)) := by
  have whole : (runBranch rest expert s axes expertIndex).val.mem "out" (branchOffset s.mem (0,0,PUnit.unit))=
      ((TileShape.allIndices [16,2048]).foldl
        (fun t i=>t.write "out" (branchOffset s.mem i) (branchCell rest s.mem expert i)) s).mem "out"
          (branchOffset s.mem (0,0,PUnit.unit)) :=
    congrArg (fun m=>m "out" (branchOffset s.mem (0,0,PUnit.unit))) (branch_memory rest expert s axes expertIndex)
  have back := State.scatter_readback "out" (branchOffset s.mem) (branchCell rest s.mem expert) s
    (0,0,PUnit.unit) (offset_injective s.mem tokens)
  rw [back, offset_zero s.mem tokens] at whole
  exact whole

theorem branch_frame (rest : Algebra Ext) (expert : Nat) (s : State Ext) (axes : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) (r : RegionName) (o : Nat) (away : r≠"out") :
    (runBranch rest expert s axes expertIndex).val.mem r o=s.mem r o := by
  have whole : (runBranch rest expert s axes expertIndex).val.mem r o=
      ((TileShape.allIndices [16,2048]).foldl
        (fun t i=>t.write "out" (branchOffset s.mem i) (branchCell rest s.mem expert i)) s).mem r o :=
    congrArg (fun m=>m r o) (branch_memory rest expert s axes expertIndex)
  have untouched := State.scatter_frame "out" (branchOffset s.mem) (branchCell rest s.mem expert)
    (TileShape.allIndices [16,2048]) r o (Or.inl away) s
  rw [untouched] at whole
  exact whole

def branchRegisters : List RegName := ["rr","tokens","weight","xin","wg","wu","g","u","a","act","wd","y","out"]

theorem branch_registers (rest : Algebra Ext) (expert : Nat) (s : State Ext) (axes : Axes s)
    (expertIndex : s.regs .nat [] "expert"=some (fun _=>expert)) (d : TileDType) (sh : TileShape) (n : RegName)
    (outside : n∉branchRegisters) :
    (runBranch rest expert s axes expertIndex).val.regs d sh n=s.regs d sh n := by
  simp only [branchRegisters,List.mem_cons,List.not_mem_nil,not_or] at outside
  obtain ⟨h1,h2,h3,h4,h5,h6,h7,h8,h9,h10,h11,h12,h13,-⟩ := outside
  simp [runBranch,finishBranch,branchWrite,branchDown,activateBranch,branchPointwise,branchDots,branchLoad,
    State.setReg,State.scatter_regs,h1,h2,h3,h4,h5,h6,h7,h8,h9,h10,h11,h12,h13]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
