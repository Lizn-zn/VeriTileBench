import bench.tritonbench_g.triton_linear_activation.Proofs.RoundedSafety
import bench.tritonbench_g.triton_linear_activation.Proofs.RoundedMemory
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelValues KernelContract
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000

specification equivalence (mode : Mode) (p : Parameters) (pid : Nat) (R : Rules) :
    original mode p pid ≡[R] candidate mode p pid := by
  apply RoundedKernelPair.of_equivalent R (p:=original mode p pid) (q:=candidate mode p pid) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let M:=model r plans
  let D:=dots r plans
  let a:=source mode p
  let z:=CandidateSource.source mode p
  let g:LaunchProgram:={pids:=fun _=>pid,setPids:=fun ax=>ax==0}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let i:=(g.on a M).initial s
  have init : i=(LinearIO.invocation M D mode p pid).initial s := rfl
  have backed : SourceSafety.AccessBounds p i bounds := by
    rw [init]
    exact LinearIO.access_bounds M D id id mode p pid vals bounds hb s adm.1
  have safe := actual_source_safe r plans mode p i bounds adm.1 backed
  obtain ⟨t,ran,mem⟩:=actual_executes r plans mode p i adm.1
  have frame : (IO.FP.io mode p pid).Frame vals s t := by
    apply LinearIO.frame M D id id mode p pid vals s t
    intro rg off ho hs
    rw [←init]
    rw [mem]
    exact actual_frame M mode p i _ rg off ho hs
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨(Pair.kernel_safe M bounds mode p i).mp safe,fun _ _=>trivial⟩,
    t,t,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ran
  · change (FP.Structural.exec M z i).bind some=some t
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ((Pair.kernel_run M mode p i).symm.trans ran)

private def sample : Parameters :=
  ⟨"C","ACT_INPUTS","A","B","bias",1,1,1,1,1,1,1,1,1,1,1,1,8,1,1,Bool.true,Bool.true,none⟩

theorem legal_inputs :
    let io:=IO.FP.io .fp32 sample 0
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible .fp32 sample 0 vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let io:=IO.FP.io .fp32 sample 0
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .fp32 (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,b,s,?_,?_⟩
  · exact ⟨by decide,⟨rfl,rfl,fun _=>rfl,fun _=>rfl,rfl,rfl,rfl,rfl⟩,by decide⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg hk=>if_neg hk,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k
      · change TileIndex [1,1] at j;have eq : j=(0,0,()) := Subsingleton.elim _ _;subst j;decide
      · change TileIndex [1,1] at j;have eq : j=(0,0,()) := Subsingleton.elim _ _;subst j;decide
      · change TileIndex [1] at j;have eq : j=(0,()) := Subsingleton.elim _ _;subst j;decide
    · intro k j act;change Fin 2 at k;fin_cases k <;>
        (change TileIndex [1,1] at j;have eq : j=(0,0,()) := Subsingleton.elim _ _;subst j;decide)
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
