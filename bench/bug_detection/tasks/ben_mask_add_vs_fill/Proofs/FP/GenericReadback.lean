import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.GenericLoop
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.MaskFill.GenericReadback
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.Generic
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def headOffset (heads depth head : Nat) {seq : Nat} (i : TileIndex [seq,depth]) :=
  (i.1.val*heads+head)*depth+i.2.1.val

theorem headOffset_injective (heads seq depth head : Nat) (headsPositive : 0<heads) (depthPositive : 0<depth) :
    Function.Injective (@headOffset heads depth head seq) := by
  intro i j equal
  have hc : i.2.1=j.2.1 := by
    apply Fin.ext
    have modulus := congrArg (fun n=>n%depth) equal
    simpa [headOffset,Nat.add_mod,Nat.mul_mod,Nat.mod_eq_of_lt i.2.1.isLt,Nat.mod_eq_of_lt j.2.1.isLt] using modulus
  have hr : i.1=j.1 := by
    apply Fin.ext
    have ec : i.2.1.val=j.2.1.val := congrArg Fin.val hc
    simp only [headOffset,ec] at equal
    have product := Nat.add_right_cancel equal
    have group := Nat.mul_right_cancel depthPositive product
    have row := Nat.add_right_cancel group
    exact Nat.mul_right_cancel headsPositive row
  rcases i with ⟨ri,ci,taili⟩
  rcases j with ⟨rj,cj,tailj⟩
  cases taili
  cases tailj
  cases hr
  cases hc
  rfl
#axiomsClean headOffset_injective

theorem body_memory (rest : Algebra Carrier) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Carrier) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem=
      ((TileShape.allIndices [seq,depth]).foldl (fun s i=>s.write "out" (headOffset heads depth head i)
        (Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth head i))) initial).mem := by
  cases fill <;> simp only [bodyExecution,originalBodyExecution,candidateBodyExecution]
  all_goals rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  all_goals simp only [resultValues,probabilities,scores,dotValues,qValues,kValues,vValues,headOffset,
    integralFloorDiv,Nat.div_one,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex]
  all_goals simp only [bop,Function.comp_apply,id_eq,show (0.0 : ℝ)=0 by norm_num]
  all_goals rfl
#axiomsClean body_memory

end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.Generic

