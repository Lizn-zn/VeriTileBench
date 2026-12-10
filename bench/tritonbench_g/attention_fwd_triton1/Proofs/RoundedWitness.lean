import bench.tritonbench_g.attention_fwd_triton1.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
def witnessShape : Shape := ⟨1,1,1,16,by decide,⟨4,rfl⟩⟩
theorem legal_inputs (flag : Bool) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessShape flag).Inputs,
      IO.FP.admissible witnessShape flag vals ∧ StandardInputs (IO.FP.io witnessShape flag) vals ∧
      ∃ b s,(IO.FP.io witnessShape flag).InBounds b vals ∧ (IO.FP.io witnessShape flag).InputCells vals s := by
  let io := IO.FP.io witnessShape flag
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    {mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,
      undef:=fun d _ _=>defaultValue d}
  let b (r : RegionName) := if r∈io.buffers then 256 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,b,s,?_,?_⟩
  · intro i j active;change Fin 3 at i;fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 3 at i;fin_cases i
      all_goals have h:=j.1.isLt
      all_goals change j.1.val < 256
      all_goals change j.1.val < 16 at h
      all_goals omega
    · intro i j active;change Fin 2 at i;fin_cases i
      all_goals have h:=j.1.isLt
      all_goals change j.1.val < 256
      · change j.1.val < 16 at h;omega
      · exact h
    · intro k;exact k.elim0
  · intro i j active;change Fin 3 at i;fin_cases i <;> rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
