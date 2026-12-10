import bench.tritonbench_g.triton_argmax.FPEquiv
import bench.tritonbench_g.triton_argmax.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def first (g : GlobalCall) := JITBinding.first g.binding g.config g.index64
def shifted (g : GlobalCall) := JITProgramPair.candidateFirst g.binding g.config g.index64
def second (g : GlobalCall) := JITBinding.second g.binding g.config

theorem same_first (g : GlobalCall) (A : Algebra Ext) (s : State Ext) :
    exec A (first g) s=exec A (shifted g) s ∧ ∀ b,TraceSafe A b (first g) s↔TraceSafe A b (shifted g) s := by
  exact ⟨JITPair.First.kernel_run A s _ _ _ _ _ _, fun b=>JITPair.First.kernel_safe A b _ _ _ _ _ _ s⟩

theorem no_strong_global_refutation (g : GlobalCall) :
    ¬ ((originalGlobal g).pair (candidateGlobal g)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let ps:=((List.range g.config.blocks).map (JITIO.firstLaunch Exact.back (first g) g.config.size 0)).map
    fun j=>programOf j j.arguments
  let qs:=[programOf (JITIO.secondLaunch Exact.back (second g) g.config.blocks)
    (JITIO.secondLaunch Exact.back (second g) g.config.blocks).arguments]
  have hxs' : Serialization [⟨first g,ps⟩,⟨second g,qs⟩] xs:=hxs
  obtain ⟨order,tail,perm,hs,eq⟩:=(serialization_cons_iff _ _ _).mp hxs'
  let ys:=order.map (fun j=>(shifted g,j))++tail
  have hy : Serialization ((candidateGlobal g).launches vals) ys := by
    have launches : (candidateGlobal g).launches vals = [⟨shifted g,ps⟩,⟨second g,qs⟩] := by
      simp [candidateGlobal,stages,KernelLaunch.ofInvocations,shifted,first,second,ps,qs,List.map_map,Function.comp_def,programOf,JITIO.firstLaunch,JITIO.secondLaunch,JITIO.atProgram,JITIO.unchanged]
    rw [launches]
    exact (serialization_cons_iff _ _ _).mpr ⟨order,tail,perm,hs,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_append,List.map_map,Function.comp_def,runSchedule_append]
    have h := (schedule_congruence (fun p:LaunchProgram=>p.on (first g) (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on (shifted g) (RoundedKernelPair.backend r plans))
      (fun p t=>(same_first g _ ((p.on (first g) (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun p t b=>(same_first g _ ((p.on (first g) (RoundedKernelPair.backend r plans)).initial t)).2 b) order s).1
    rw [h]
  rw [ar,br] at same
  cases same
  exact ne rfl

/-- Old proof requires a complete reduction tree for each stage.
The new admissibility does not impose complete tree fields, and the actual
source does not consult these fields. -/
def incompleteConfig : GlobalConfig where
  size:=2
  block:=2
  blocks:=1
  midBlock:=1
  firstTree:=fun _=>.leaf 0
  secondTree:=.leaf 0

theorem incomplete_tree : ¬ Nonempty (Native.GlobalPrograms incompleteConfig) := by
  rintro ⟨g⟩
  have h:=(g.first 0).numericComplete (⟨1,by decide⟩ : Fin incompleteConfig.block)
  rw [g.firstNumeric] at h
  simp [incompleteConfig,Reduction.Tree.leaves] at h
  have e:=congrArg Fin.val (List.mem_singleton.mp h)
  change (1 : Nat)=0 at e
  omega

theorem incomplete_config_geometry :
    0 < incompleteConfig.block ∧ 0 < incompleteConfig.midBlock ∧
      ∀ pid,pid < incompleteConfig.blocks → pid*incompleteConfig.block < incompleteConfig.size := by
  refine ⟨by decide,by decide,?_⟩
  intro pid h
  simp [incompleteConfig] at h ⊢
  omega

theorem legacy_load_identity (rest : Algebra Word) : (Typed.backend rest).fp32Load=id := rfl

#axiomsClean same_first
#axiomsClean no_strong_global_refutation
#axiomsClean incomplete_tree
#axiomsClean incomplete_config_geometry
#axiomsClean legacy_load_identity
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
