import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalPublic
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 7000000
set_option maxRecDepth 30000

/-- Legacy scalar callbacks are metadata in the public program; the actual
invocation uses the shared admitted RoundedExt interpreter, not these callbacks. -/
private def casts : Request.Casts := {
  floating := fun _ w=>BitVec.ofNat _ w.toNat
  integer := fun _=>⟨fun a b=>if ScalarBinding.gt32 a b then a else b,
    fun a b=>if ScalarBinding.gt32 b a then a else b,fun _=>0⟩ }
private def call : GlobalCall := {
  casts:=casts
  kind:=.integer .i8
  binding:=.integer .i8 ⟨by decide,by decide⟩
  config:=⟨1,1,1,1,fun _=>.leaf ⟨0,by decide⟩,.leaf ⟨0,by decide⟩⟩
  index64:=Bool.true }
private def vals : (globalIO call).Inputs := fun i => match i with
  | ⟨0,_⟩=>fun _=>Ext.fin 0
  | ⟨1,_⟩=>fun _=>(0:Int)
private def bounds (r : RegionName) : Nat := if r∈(globalIO call).buffers then 1 else 0
private def state : State Ext where
  mem := fun r _=>if r=BoundSource.X then .mk .real (.fin 0) else .mk .int 0
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_global_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible (.global call) vals ∧
    StandardInputs (globalIO call) vals ∧ (globalIO call).InBounds bounds vals ∧ (globalIO call).InputCells vals state ∧
    call.config.blocks=1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide,?_,?_⟩,?_,?_,?_,rfl⟩
  · intro pid hp; change pid<1 at hp; change pid*1<1; omega
  · intro j;rfl
  · intro i j active;change Fin 2 at i;fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 2 at i;fin_cases i
      all_goals change Fin 1×PUnit at j
      all_goals have eq : j=(0,()) := Subsingleton.elim _ _
      all_goals subst j;decide
    · intro i j active;change Fin 1 at i;fin_cases i
      change Fin 1×PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _
      subst j;decide
    · intro i j active;change Fin 2 at i;fin_cases i
      all_goals change Fin 1×PUnit at j
      all_goals have eq : j=(0,()) := Subsingleton.elim _ _
      all_goals subst j;decide
  · intro i j active;change Fin 2 at i;fin_cases i <;> rfl
#axiomsClean legal_global_inputs
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
