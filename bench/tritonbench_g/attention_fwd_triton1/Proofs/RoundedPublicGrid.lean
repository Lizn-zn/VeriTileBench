import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedInvocation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001 SharedStep TermBody
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def heads (c : Shape) : List Nat := if SharedGrid.Empty c then [] else List.range c.heads

theorem serial (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (vals : (IO.FP.io c flag).Inputs) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization ((if which then candidate c scale flag ifcond else original c scale flag ifcond).launches vals) order) :
    ∃ work : List Nat, work.Perm (heads c) ∧ runs order r p=work.map (job r p which c scale flag ifcond) := by
  have he : (if which then candidate c scale flag ifcond else original c scale flag ifcond).launches vals=
      [⟨sourceFor which c scale flag ifcond,(heads c).map (prog c scale flag ifcond)⟩] := by
    cases which <;> simp [sourceFor,original,candidate,heads,KernelIO.schedule,Pair.schedule,Pair.invocation,prog,
      programOf,List.map_map,Function.comp_def]
    all_goals split <;> simp_all
    all_goals intros;rfl
  rw [he] at h
  obtain ⟨work,perm,hw⟩:=serialization_mapped (sourceFor which c scale flag ifcond) (heads c) (prog c scale flag ifcond)
    (fun j=>j.pids 0) (fun i=>by simp [prog,programOf,KernelIO.invocation]) order h
  refine ⟨work,perm,?_⟩
  rw [hw]
  simp only [runs_eq_runsOn,runsOn,List.map_map,Function.comp_def,job]
  rfl

theorem valid_head (c : Shape) (work : List Nat) (perm : work.Perm (heads c)) : ∀ i∈work,i<c.heads := by
  intro i hi
  have h:=perm.subset hi
  unfold heads at h
  split at h
  · contradiction
  · exact List.mem_range.mp h

theorem grid_run (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (work : List Nat) (valid : ∀ h∈work,h<c.heads) (before : State Ext) :
    ∃ t, runSchedule (work.map (job r p which c scale flag ifcond)) before=some t ∧ readSame before t ∧
      (∀ head∈work,∀ rg off,writes c flag head rg off→t.mem rg off=(target r p c scale flag ifcond before head).mem rg off) ∧
      (∀ rg off,(∀ head∈work,¬writes c flag head rg off)→t.mem rg off=before.mem rg off) := by
  apply schedule_writes _ (fun h=>h<c.heads) (readSame before) (writes c flag) (fun head rg off=>(target r p c scale flag ifcond before head).mem rg off)
  · intro a b ha hb rg off hw1 hw2
    rw [head_unique c flag a b rg off hw1 hw2]
  · intro i hi s hread
    exact local_post r p which c scale flag ifcond before s hread i
  · exact valid
  · intro rg h;rfl

theorem grid_safe (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (work : List Nat) (valid : ∀ h∈work,h<c.heads) (before : State Ext) (bounds : RegionName→Nat)
    (bounded : KernelIO.SourceSafety.Bounds c flag bounds) :
    ScheduleSafe bounds (work.map (job r p which c scale flag ifcond)) before := by
  induction work generalizing before with
  | nil=>trivial
  | cons h rest ih=>
    refine ⟨?_,fun t ran=>ih (fun i m=>valid i (by simp [m])) t⟩
    exact local_safe r p which c scale flag ifcond h (valid h (by simp)) before bounds bounded

theorem outside_writes (c : Shape) (flag : Bool) (vals : (IO.FP.io c flag).Inputs) (rg : RegionName) (off : Nat)
    (outside : (IO.FP.io c flag).Outside vals rg off) (head : Nat) (hh : head<c.heads) : ¬writes c flag head rg off := by
  rintro (⟨rfl,chunk,hc,i,j,active,rfl⟩|⟨rfl,rfl,chunk,hc,i,j,rfl⟩)
  · have h : mainAddress c head chunk i.val j.val<c.mainSize :=
      c.main_bound head (chunk*32+i.val) j.val hh active j.isLt
    exact (outside.1 (0:Fin 2) (⟨_,h⟩,()) trivial).elim (fun h=>h rfl) (fun h=>h rfl)
  · have h : historyAddress c head chunk i.val j.val<c.historySize :=
      c.history_bound head chunk i.val j.val hh hc i.isLt j.isLt
    exact (outside.1 (1:Fin 2) (⟨_,h⟩,()) rfl).elim (fun h=>h rfl) (fun h=>h rfl)

theorem complete (c : Shape) (scale : ℝ) (flag ifcond : Bool) (R : Rules) :
    original c scale flag ifcond ≡[R] candidate c scale flag ifcond := by
  apply RoundedKernelPair.of_equivalent R (p:=original c scale flag ifcond) (q:=candidate c scale flag ifcond) rfl
  intro r ok p vals adm std b hb s cells xs hx ys hy
  have bounded : KernelIO.SourceSafety.Bounds c flag b := by
    constructor
    · intro rg member off active
      simp only [List.mem_cons,List.not_mem_nil,or_false] at member
      rcases member with rfl|rfl|rfl|rfl
      · exact hb.2.1 (0:Fin 3) (⟨off,active⟩,()) trivial
      · exact hb.2.1 (1:Fin 3) (⟨off,active⟩,()) trivial
      · exact hb.2.1 (2:Fin 3) (⟨off,active⟩,()) trivial
      · exact hb.2.2.1 (0:Fin 2) (⟨off,active⟩,()) trivial
    · intro enabled off active
      exact hb.2.2.1 (1:Fin 2) (⟨off,active⟩,()) enabled
  obtain ⟨left,lp,ls⟩:=serial r p Bool.false c scale flag ifcond vals xs hx
  obtain ⟨right,rp,rs⟩:=serial r p Bool.true c scale flag ifcond vals ys hy
  obtain ⟨a,ar,_,av,af⟩:=grid_run r p Bool.false c scale flag ifcond left (valid_head c left lp) s
  obtain ⟨z,zr,_,zv,zf⟩:=grid_run r p Bool.true c scale flag ifcond right (valid_head c right rp) s
  have same : a.mem=z.mem := by
    funext rg off
    by_cases hit : ∃ head∈left,writes c flag head rg off
    · obtain ⟨head,hm,hw⟩:=hit
      rw [av head hm rg off hw,zv head (rp.mem_iff.mpr (lp.mem_iff.mp hm)) rg off hw]
    · rw [af rg off (fun i h hi=>hit ⟨i,h,hi⟩),zf rg off (fun i h hi=>hit ⟨i,lp.mem_iff.mpr (rp.mem_iff.mp h),hi⟩)]
  rw [ls,rs]
  refine ⟨grid_safe r p Bool.false c scale flag ifcond left (valid_head c left lp) s b bounded,
    grid_safe r p Bool.true c scale flag ifcond right (valid_head c right rp) s b bounded,a,z,ar,zr,?_,?_,?_⟩
  · intro o j active;unfold outputCell;rw [same]
  · intro rg off outside;apply af
    exact fun i hi=>outside_writes c flag vals rg off outside i (valid_head c left lp i hi)
  · intro rg off outside;apply zf
    exact fun i hi=>outside_writes c flag vals rg off outside i (valid_head c right rp i hi)
#axiomsClean complete
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
