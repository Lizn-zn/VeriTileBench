import bench.tritonbench_g.layer_norm_triton.FPEquiv
import bench.tritonbench_g.layer_norm_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import VeriTile.Triton.Float.InputBindingIO
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt SourceModel Interface
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

/-- Recover exactly the actual total typed sum callback, not a new sum plan. -/
def model (r : Rounding) (plans : Plans) : SourceModel.Model Ext where
  scalar:=RoundedKernelPair.backend r plans
  sumTyped:=fun p d {shape} ax keep v =>
    ((RoundedKernelPair.backend r plans).reduceSumTyped p d ax keep v).getD (fun _=>defaultValue d.toTileDType)

theorem engine_eq (r : Rounding) (plans : Plans) :
    SourceModel.engine (model r plans)=RoundedKernelPair.backend r plans := rfl

def prog (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

theorem forward_equivalence (stride N B row : Nat) (eps : ℝ) (R : Rules) :
    original (.forward stride N B row eps) ≡[R] candidate (.forward stride N B row eps) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.forward stride N B row eps)) (q:=candidate (.forward stride N B row eps)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let m:=model r plans
  let k:=TypedSource.forward "X" "Y" "W" "Bias" "Mean" "Rstd" stride N B eps
  let z:=SourceCandidate.forward stride N B eps
  let g:=prog row
  have lx : xs=[(k,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  have cells' : (Forward.io m stride N B row eps (fun _ _=>id)).InputCells vals s := cells
  obtain ⟨safe,csafe,u,v,ru,rv,same,fu,fv⟩ :=
    ForwardEquivalenceIO.equivalent m stride N B row eps (fun _ _=>id) adm.1 adm.2
      vals trivial bounds hb s cells'.toInputBinding
  change ScheduleSafe bounds [Interface.job m k row] s at safe
  change ScheduleSafe bounds [Interface.job m z row] s at csafe
  change runSchedule [Interface.job m k row] s=some u at ru
  change runSchedule [Interface.job m z row] s=some v at rv
  have j1 : Interface.job m k row=(g.invocation k r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  have j2 : Interface.job m z row=(g.invocation z r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  rw [j1] at safe ru
  rw [j2] at csafe rv
  refine ⟨safe,csafe,u,v,ru,rv,?_,fu,fv⟩
  intro o j act;change Fin 3 at o;fin_cases o <;> exact same _ _ act

theorem final_equivalence (M N BM BN pid : Nat) (R : Rules) :
    original (.final M N BM BN pid) ≡[R] candidate (.final M N BM BN pid) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.final M N BM BN pid)) (q:=candidate (.final M N BM BN pid)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let m:=model r plans
  let k:=TypedSource.finalBackwardKernel "DW" "DB" "FINAL_DW" "FINAL_DB" M N BM BN
  let z:=PairFinal.kernel M N BM BN
  let g:=prog pid
  have lx : xs=[(k,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  have cells' : (Final.io m M N BM BN pid (fun _ _=>id)).InputCells vals s := cells
  obtain ⟨safe,csafe,u,v,ru,rv,same,fu,fv⟩ :=
    BackwardPairIO.Final.equivalent m M N BM BN pid vals trivial bounds hb s cells'.toInputBinding
  change ScheduleSafe bounds [Interface.job m k pid] s at safe
  change ScheduleSafe bounds [Interface.job m z pid] s at csafe
  change runSchedule [Interface.job m k pid] s=some u at ru
  change runSchedule [Interface.job m z pid] s=some v at rv
  have j1 : Interface.job m k pid=(g.invocation k r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  have j2 : Interface.job m z pid=(g.invocation z r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  rw [j1] at safe ru
  rw [j2] at csafe rv
  refine ⟨safe,csafe,u,v,ru,rv,?_,fu,fv⟩
  intro o j act;change Fin 2 at o;fin_cases o <;> exact same _ _ act

theorem grouped_equivalence (stride M N G B group : Nat) (R : Rules) :
    original (.grouped stride M N G B group) ≡[R] candidate (.grouped stride M N G B group) := by
  apply RoundedKernelPair.of_equivalent R (p:=original (.grouped stride M N G B group)) (q:=candidate (.grouped stride M N G B group)) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let m:=model r plans
  let k:=TypedSource.groupedBackwardKernel "DX" "DY" "DW" "DB" "X" "W" "Mean" "Rstd" stride M N G B
  let z:=PairGrouped.kernel stride M N G B
  let g:=prog group
  have lx : xs=[(k,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  have cells' : (Interface.Grouped.io m stride M N G B group (fun _ _=>id)).toProgramIO.InputCells vals s := cells
  have hb' : (Interface.Grouped.io m stride M N G B group (fun _ _=>id)).InBounds bounds vals := by
    exact ⟨hb,hb.2.2.1⟩
  obtain ⟨safe,u,ru,values,fu⟩ :=
    GroupedIOResult.implements m stride M N G B group (fun _ _ => id)
      vals trivial bounds hb' s cells'.toInputBinding
  have csafe : ScheduleSafe bounds [Interface.job m z group] s := by
    rw [scheduleSafe_singleton]
    apply (PairGrouped.safe_iff m _ stride M N G B bounds).mpr
    simpa only [Interface.Grouped.io,Interface.Grouped.layout,scheduleSafe_singleton] using safe
  have rv : runSchedule [Interface.job m z group] s=some u := by
    have eq : runSchedule [Interface.job m z group] s =
        runSchedule [Interface.job m k group] s := by
      simp only [runSchedule_singleton,Invocation.run,Interface.job,Invocation.initial,k,z]
      exact PairGrouped.exact m _ stride M N G B
    exact eq.trans ru
  change ScheduleSafe bounds [Interface.job m k group] s at safe
  change ScheduleSafe bounds [Interface.job m z group] s at csafe
  change runSchedule [Interface.job m k group] s=some u at ru
  change runSchedule [Interface.job m z group] s=some u at rv
  have j1 : Interface.job m k group=(g.invocation k r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  have j2 : Interface.job m z group=(g.invocation z r plans) := by
    unfold Interface.job m; rw [engine_eq]; rfl
  rw [j1] at safe ru
  rw [j2] at csafe rv
  exact ⟨safe,csafe,u,u,ru,rv,fun _ _ _=>rfl,fu,fu⟩

specification equivalence (stage : Stage) (R : Rules) : original stage ≡[R] candidate stage := by
  cases stage
  · exact forward_equivalence _ _ _ _ _ R
  · exact grouped_equivalence _ _ _ _ _ _ R
  · exact final_equivalence _ _ _ _ _ R

theorem legal_inputs :
    let stage := Stage.forward 1 1 1 0 1
    let io := IO.FP.io stage
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible stage vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let stage := Stage.forward 1 1 1 0 1
  let io := IO.FP.io stage
  let vals : io.Inputs := fun k _=>defaultValue io.inputs[k].dtype
  let s : State Ext := {mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName) := if rg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,by exact ⟨by decide,by decide⟩,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 3 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        simp [io,stage,IO.FP.io,forwardIO,ofMemory,b,Interface.Forward.inputs,Interface.Forward.outputs] <;> omega
    · intro k j act;change Fin 3 at k;fin_cases k <;>
        simp [io,stage,IO.FP.io,forwardIO,ofMemory,b,Interface.Forward.inputs,Interface.Forward.outputs] <;> omega
    · intro k;exact k.elim0
  · intro k j act;change Fin 3 at k;fin_cases k <;> rfl

#axiomsClean legal_inputs
#axiomsClean engine_eq
#axiomsClean forward_equivalence
#axiomsClean grouped_equivalence
#axiomsClean final_equivalence
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.LayerNormTriton.RoundedFP
