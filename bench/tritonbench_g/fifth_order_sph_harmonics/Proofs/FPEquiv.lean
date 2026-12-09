import bench.tritonbench_g.fifth_order_sph_harmonics.FPEquiv
import bench.tritonbench_g.fifth_order_sph_harmonics.Proofs.LegacyFPEquiv
import bench.tritonbench_g.fifth_order_sph_harmonics.Proofs.IOSchedule
import bench.tritonbench_g.fifth_order_sph_harmonics.Proofs.IOSafety
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FifthOrderSphHarmonics.RoundedFP
open VeriTile Triton FP.Structural RoundedExt HarmonicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 48000
private def job (M : Algebra Ext) (d : Grid.Direction) (p : Parameters) (pid : Nat) : Invocation Ext where
  kernel := SourcePair.original d p
  backend := M
  pids := fun _=>pid
  setPids := fun ax=>ax == 0
private def cand (M : Algebra Ext) (d : Grid.Direction) (p : Parameters) (pid : Nat) : Invocation Ext :=
  {job M d p pid with kernel := SourcePair.candidate d p}
private def prog (d : Grid.Direction) (p : Parameters) (pid : Nat) : LaunchProgram := programOf (job Exact.back d p pid)
private theorem serialized (d : Grid.Direction) (p : Parameters) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (launches Exact.back d p)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (Grid.blocks p)) ∧ order=ids.map (fun i=>(k,prog d p i)) := by
  exact serialization_mapped k (List.range (Grid.blocks p)) (prog d p) (fun g=>g.pids 0)
    (fun i=>rfl) order (by cases d <;> simpa [KernelLaunch.ofJobs,launches,prog,job,List.map_map,SourcePair.original] using h)
private theorem safe (M : Algebra Ext) (d : Grid.Direction) (p : Parameters) (fit : p.columnOffset+11≤p.outputWidth)
    (vals : (IO.FP.io d p).Inputs) (bounds : RegionName → Nat) (hb : (IO.FP.io d p).InBounds bounds vals)
    (ids : List Nat) (s : State Ext) : ScheduleSafe bounds (ids.map (job M d p)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons pid ids ih =>
    refine ⟨?_,fun t _=>ih t⟩
    cases d with
    | forward =>
      apply KernelSafety.forward M p bounds _ fit
      · intro r hr c; exact hb.2.1 (0 : Fin 1) (⟨r,hr⟩,c,()) trivial
      · intro r hr c; exact hb.2.2.1 (0 : Fin 1) (⟨r,hr⟩,c,()) trivial
    | backward =>
      apply KernelSafety.backward M p bounds _ fit
      · intro r hr c; exact hb.2.1 (0 : Fin 3) (⟨r,hr⟩,c,()) trivial
      · intro r hr c; exact hb.2.1 (1 : Fin 3) (⟨r,hr⟩,c,()) trivial
      · intro r hr c; exact hb.2.1 (2 : Fin 3) (⟨r,hr⟩,c,()) trivial

specification equivalence (d : Grid.Direction) (p : Parameters) (R : Rules) : original d p ≡[R] candidate d p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original d p) (candidate d p) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized d p (SourcePair.original d p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized d p (SourcePair.candidate d p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (job M d p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job]
  have rs : runsOn (ys vals) M=r.map (cand M d p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job,cand]
  obtain ⟨a,ha,va,fa⟩ := Grid.order_correct M d p l (lp.nodup_iff.mpr List.nodup_range) initial dom.1
  obtain ⟨b,hb,vb,fb⟩ := Grid.order_correct M d p r (rp.nodup_iff.mpr List.nodup_range) initial dom.1
  have con := schedule_congruence (job M d p) (cand M d p)
    (fun pid s=>SourcePair.source_exec M d p _) (fun pid s bounds=>SourcePair.source_safe M d p _ bounds) r initial
  have runs (ids : List Nat) : runSchedule (ids.map (job M d p)) initial=Grid.execute M d p ids initial := by
    cases d
    · exact IOSchedule.order_run M .forward p ids initial
    · exact IOSchedule.order_run M .backward p ids initial
  have frame (t : State Ext) (ids : List Nat)
      (h : ∀ region index,(region≠Grid.output d ∨ ∀ r,r<p.rows → r/p.blockSize∈ids → ∀ c : Fin (Grid.channels d),index≠Grid.offset p d r c.val) → t.mem region index=initial.mem region index) : (IO.FP.io d p).Frame vals initial t := by
    intro region index outside
    apply h
    by_cases eq : region=Grid.output d
    · right
      intro row hr _ c same
      cases d
      · have no := outside.1 (0 : Fin 1) (⟨row,hr⟩,c,()) trivial
        exact no.elim (fun h=>h eq) (fun h=>h same)
      · have no := outside.1 (0 : Fin 1) (⟨row,hr⟩,c,()) trivial
        exact no.elim (fun h=>h eq) (fun h=>h same)
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l fa,frame b r fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact safe M d p dom.1 vals bounds bounded l initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (con.2 bounds).mp (safe M d p dom.1 vals bounds bounded r initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,runs]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,←con.1,runs]; exact hb
  · intro o j _
    cases d
    · change Fin 1 at o; fin_cases o
      change mapCell id (a.mem (Grid.output .forward) (Grid.offset p .forward j.1.val j.2.1.val)) = mapCell id (b.mem (Grid.output .forward) (Grid.offset p .forward j.1.val j.2.1.val))
      have owner := Grid.row_covered p j.1.val j.1.isLt
      rw [va _ j.1.isLt (lp.mem_iff.mpr (List.mem_range.mpr owner)) j.2.1,vb _ j.1.isLt (rp.mem_iff.mpr (List.mem_range.mpr owner)) j.2.1]
    · change Fin 1 at o; fin_cases o
      change mapCell id (a.mem (Grid.output .backward) (Grid.offset p .backward j.1.val j.2.1.val)) = mapCell id (b.mem (Grid.output .backward) (Grid.offset p .backward j.1.val j.2.1.val))
      have owner := Grid.row_covered p j.1.val j.1.isLt
      rw [va _ j.1.isLt (lp.mem_iff.mpr (List.mem_range.mpr owner)) j.2.1,vb _ j.1.isLt (rp.mem_iff.mpr (List.mem_range.mpr owner)) j.2.1]

private def witnessParameters : Parameters := ⟨1,1,by decide,11,0,11,1⟩
theorem legal_inputs (d : Grid.Direction) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io d witnessParameters).Inputs,
      IO.FP.admissible d witnessParameters vals ∧ StandardInputs (IO.FP.io d witnessParameters) vals ∧
      ∃ bounds s, (IO.FP.io d witnessParameters).InBounds bounds vals ∧ (IO.FP.io d witnessParameters).InputCells vals s := by
  classical
  let vals : (IO.FP.io d witnessParameters).Inputs := fun i _ => defaultValue (IO.FP.io d witnessParameters).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io d witnessParameters).buffers then 11 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,by change 0+11≤11; decide,?_,bounds,s,?_,?_⟩
  · intro i j _; cases d
    · change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
    · change Fin 3 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; cases d
      · change Fin 1 at i; fin_cases i; change Fin 1 × Fin 3 × PUnit at j
        have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*3+j.2.1.val<11; omega
      · change Fin 3 at i; fin_cases i
        · change Fin 1 × Fin 3 × PUnit at j
          have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*3+j.2.1.val<11; omega
        · change Fin 1 × Fin 11 × PUnit at j
          have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*11+(0+j.2.1.val)*1<11; omega
        · change Fin 1 × Fin 3 × PUnit at j
          have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*3+j.2.1.val<11; omega
    · intro i j _; cases d
      · change Fin 1 at i; fin_cases i; change Fin 1 × Fin 11 × PUnit at j
        have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*11+0+j.2.1.val<11; omega
      · change Fin 1 at i; fin_cases i; change Fin 1 × Fin 3 × PUnit at j
        have a := j.1.isLt; have b := j.2.1.isLt; change j.1.val*3+j.2.1.val<11; omega
    · intro i; cases d <;> exact i.elim0
  · intro i j _; cases d
    · change Fin 1 at i; fin_cases i; rfl
    · change Fin 3 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FifthOrderSphHarmonics.RoundedFP
