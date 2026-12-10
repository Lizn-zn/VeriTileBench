import bench.tritonbench_g.max_reduction.Proofs.RoundedComplete
namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt PublicIO
noncomputable section

theorem legal_inputs (stage : Stage) :
    ∃ r : Rounding, AdmitsTable r ∧
      ∃ vals : (IO.FP.io stage "x" "y" "index" 1 1 1 1 1 0 0).Inputs,
        IO.FP.admissible stage "x" "y" "index" 1 1 1 1 1 0 0 vals ∧
        StandardInputs (IO.FP.io stage "x" "y" "index" 1 1 1 1 1 0 0) vals ∧
        ∃ b s,(IO.FP.io stage "x" "y" "index" 1 1 1 1 1 0 0).InBounds b vals ∧
          (IO.FP.io stage "x" "y" "index" 1 1 1 1 1 0 0).InputCells vals s := by
  let io:=IO.FP.io stage "x" "y" "index" 1 1 1 1 1 0 0
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,(by change 0<1;decide),?_,b,s,?_,?_⟩
  · cases stage <;> intro k j act <;> change Fin 1 at k <;> fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · cases stage <;> intro k j act <;> change Fin 1 at k <;> fin_cases k
      · change TileIndex [1] at j
        have h:j.1.val=0:=by omega
        simp [b,io,IO.FP.io,windows,stageIO,stageStart,h]
      · change TileIndex [1] at j
        have h:j.1.val=0:=by omega
        simp [b,io,IO.FP.io,windows,stageIO,stageStart,h]
      · change TileIndex [1,1] at j
        have h:j.1.val=0:=by omega
        have h':j.2.1.val=0:=by omega
        simp [b,io,IO.FP.io,windows,dimensionIO,h,h']
    · cases stage
      · intro k j act;change Fin 1 at k;fin_cases k
        simp [b,io,IO.FP.io,windows,stageIO,stageOutput]
      · intro k j act;change Fin 1 at k;fin_cases k
        simp [b,io,IO.FP.io,windows,stageIO,stageOutput]
      · intro k j act;change Fin 2 at k;fin_cases k
        all_goals change TileIndex [1] at j
        all_goals have h:j.1.val=0:=by omega
        all_goals (simp [b,io,IO.FP.io,windows,dimensionIO,h]; try rfl)
    · cases stage <;> intro k <;> exact k.elim0
  · cases stage <;> intro k j act <;> change Fin 1 at k <;> fin_cases k <;> rfl

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
