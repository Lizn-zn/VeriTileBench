import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedPublic
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
private def cfg : Config := ⟨.fp16,"Q","K","V","O",⟨"Seq"⟩,⟨"Blocks"⟩,⟨"Offsets"⟩,⟨"Counts"⟩,⟨"Columns"⟩,
  1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1⟩
private def caps : Fin (KernelIO.inputs cfg).length→Nat := fun _=>1
private def vs : (IO.FP.io cfg caps).Inputs := fun i =>
  match i with
  | ⟨0,_⟩=>fun _=>Ext.fin 0
  | ⟨1,_⟩=>fun _=>Ext.fin 0
  | ⟨2,_⟩=>fun _=>Ext.fin 0
  | ⟨3,_⟩=>fun _=>(1:Nat)
  | ⟨4,_⟩=>fun _=>(0:Nat)
  | ⟨5,_⟩=>fun _=>(0:Nat)
  | ⟨6,_⟩=>fun _=>(0:Nat)
  | ⟨7,_⟩=>fun _=>(0:Nat)
private def mem : State Ext where
  mem := fun r _ => if r="Q"∨r="K"∨r="V" then .mk .real (.fin 0) else if r="Seq" then .mk .nat 1 else .mk .nat 0
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d
private def capacity (r : RegionName) := if r∈(IO.FP.io cfg caps).buffers then 1 else 0

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible cfg caps vs ∧
    StandardInputs (IO.FP.io cfg caps) vs ∧ (IO.FP.io cfg caps).InBounds capacity vs ∧
    (IO.FP.io cfg caps).InputCells vs mem ∧ (programs (grid cfg)).length=1 ∧
    (IO.FP.io cfg caps).outputMask (0:Fin 1) vs (⟨0,by decide⟩,⟨0,by decide⟩,⟨0,by decide⟩,()) := by
  refine ⟨nearestExactSingle_admitsTable,⟨?_,?_,?_,?_,by decide,by decide⟩,?_,?_,?_,rfl,by change 0<1; decide⟩
  · intro i off h
    change Fin 8 at i
    fin_cases i
    all_goals change off<1
    all_goals try (change off∈[0] at h; simpa using h)
    all_goals try (change off∈[] at h; simp at h)
  · intro b hb
    have e : b=0:=by change b<1 at hb;omega
    subst b;decide
  · constructor
    intro r h
    change r∈(["Q","K","V","Seq","Blocks","Offsets","Counts","Columns"] : List RegionName) at h
    simp at h
    rcases h with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide
  · constructor <;> rfl
  · intro i j active
    change Fin 8 at i; fin_cases i
    all_goals first | exact ⟨0,rfl,by norm_num [standardBound]⟩ | trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active;change Fin 8 at i;fin_cases i
      all_goals change Fin 1×PUnit at j
      all_goals have eq : j=(0,()) := Subsingleton.elim _ _
      all_goals subst j;decide
    · intro i j active;change Fin 1 at i;fin_cases i
      change Fin 1×Fin 1×Fin 1×PUnit at j
      have eq : j=(0,0,0,()) := Subsingleton.elim _ _
      subst j;decide
    · intro i;exact i.elim0
  · intro i j active
    change Fin 8 at i;fin_cases i <;> rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
