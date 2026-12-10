import bench.tritonbench_g.chunk_gla_simple.Proofs.RoundedConnection
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.LaunchPermutation

namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Host IOBindings
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 9000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

private def program (c : Shape) (q : FPGrid.Pid c) : LaunchProgram :=
  {pids:=q.toPids,numPids:=some (grid c).toNumPids}
private def inv (c : Shape) (k : ComputeKernel) (M : Algebra Ext) (q : FPGrid.Pid c) : Invocation Ext :=
  (program c q).on k M

private theorem serial (c : Shape) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization [launch k c] xs) :
    ∃ ids : List (FPGrid.Pid c),ids.Perm (FPGrid.programs c) ∧ xs=ids.map (fun q=>(k,program c q)) := by
  obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp hx
  change ps.Perm ((FPGrid.programs c).map (program c)) at perm
  have h : (fun x y => x.Perm (List.map (program c) y)) ps (FPGrid.programs c) := perm
  rw [← List.eq_map_comp_perm] at h
  obtain ⟨ids,he,hp⟩ := h
  refine ⟨ids,hp,?_⟩
  rw [eq,he,List.map_map]
  rfl

private theorem initial_eq (c : Shape) (k : ComputeKernel) (M : Algebra Ext) (q : FPGrid.Pid c) (s : State Ext) :
    (inv c k M q).initial s = FPGrid.launch c s q := rfl

private theorem schedule_run (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ)
    (ids : List (FPGrid.Pid c)) (s : State Ext) :
    runSchedule (ids.map (inv c (kernel c scale) (model r plans))) s =
      FPGrid.run (adapted r plans) c scale ids s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons q tail ih=>
    simp only [List.map_cons,runSchedule,Invocation.run,initial_eq,FPGrid.run]
    change (exec (model r plans) (kernel c scale) (FPGrid.launch c s q)).bind
      (runSchedule (tail.map (inv c (kernel c scale) (model r plans)))) = _
    rw [(source_congr r plans c scale (FPGrid.launch c s q)).1]
    cases h : exec (engine (adapted r plans)) (kernel c scale) (FPGrid.launch c s q) <;> simp [Option.bind,ih]

private theorem same (M : Algebra Ext) (c : Shape) (scale : ℝ) (ids : List (FPGrid.Pid c)) (s : State Ext) :
    runSchedule (ids.map (inv c (kernel c scale) M)) s =
      runSchedule (ids.map (inv c (rowReusedKernel c scale) M)) s ∧
    ∀ bounds,ScheduleSafe bounds (ids.map (inv c (kernel c scale) M)) s ↔
      ScheduleSafe bounds (ids.map (inv c (rowReusedKernel c scale) M)) s :=
  schedule_congruence (inv c (kernel c scale) M) (inv c (rowReusedKernel c scale) M)
    (fun q t=>(PairSource.execution_eq M c scale (FPGrid.launch c t q)).symm)
    (fun q t b=>(PairSource.safe_iff M c scale (FPGrid.launch c t q) b).symm) ids s

private theorem actual_position (c : Shape) (q : FPGrid.Pid c) (s : State Ext) :
    IONativeSafety.position (FPGrid.launch c s q)=launchIndex c q := by
  simp [IONativeSafety.position,FPGrid.launch,HostFP.atProgram,GridIndex.toPids,
    launchIndex,grid,Shape.grid,Grid.rank]

private theorem capacities (c : Shape) (xs : (IO.FP.io c).Inputs) (bounds : RegionName → Nat)
    (h : (IO.FP.io c).InBounds bounds xs) : ∀ r, capacity c r ≤ bounds r := by
  have hq : c.heads*c.T*c.K ≤ bounds "q" := extent_le (fun j => h.2.1 (0 : Fin 5) (j,()) trivial)
  have hk : c.heads*c.T*c.K ≤ bounds "k" := extent_le (fun j => h.2.1 (1 : Fin 5) (j,()) trivial)
  have hv : c.heads*c.T*c.V ≤ bounds "v" := extent_le (fun j => h.2.1 (2 : Fin 5) (j,()) trivial)
  have hh : c.heads*c.NT*c.K*c.V ≤ bounds "h" := extent_le (fun j => h.2.1 (3 : Fin 5) (j,()) trivial)
  have hg : c.heads*c.T ≤ bounds "g" := extent_le (fun j => h.2.1 (4 : Fin 5) (j,()) trivial)
  have ho : c.heads*c.T*c.V ≤ bounds "o" := by
    apply extent_le
    intro j
    have hl := h.2.2.1 (0 : Fin 1) (j.divNat.divNat,j.divNat.modNat,j.modNat,()) trivial
    change j.divNat.divNat.val*(c.T*c.V)+j.divNat.modNat.val*c.V+j.modNat.val < bounds "o" at hl
    simpa only [output_index] using hl
  intro r
  by_cases hqr : r="q"
  · subst r; simpa [capacity] using hq
  by_cases hkr : r="k"
  · subst r; simpa [capacity] using hk
  by_cases hvr : r="v"
  · subst r; simpa [capacity] using hv
  by_cases hhr : r="h"
  · subst r; simpa [capacity] using hh
  by_cases hgr : r="g"
  · subst r; simpa [capacity] using hg
  by_cases hor : r="o"
  · subst r; simpa [capacity] using ho
  simp [capacity,hqr,hkr,hvr,hhr,hgr,hor]

private theorem safe (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (ids : List (FPGrid.Pid c))
    (s : State Ext) (bounds : RegionName → Nat) (hb : ∀ reg, capacity c reg ≤ bounds reg) :
    ScheduleSafe bounds (ids.map (inv c (kernel c scale) (model r plans))) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons q tail ih=>
    refine ⟨?_,fun t _=>ih t⟩
    change TraceSafe (model r plans) bounds (kernel c scale) (FPGrid.launch c s q)
    apply ((source_congr r plans c scale (FPGrid.launch c s q)).2 bounds).mpr
    apply IONativeSafety.source_safe _ _ _ (dots r plans c)
    rw [actual_position]
    exact capacity_bounds c q bounds hb

private theorem frame (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ)
    (vals : (IO.FP.io c).Inputs) (s t : State Ext)
    (h : FPGrid.Result (adapted r plans) c scale (dots r plans c) s t) : (IO.FP.io c).Frame vals s t := by
  intro reg off outside
  apply h.2
  by_cases ho : reg="o"
  · subst reg
    right
    intro q i hi he
    have head : (FPGrid.launch c s q).pids 2 < c.heads := by
      have hp := congrArg VeriTile.Bench.TritonBenchG.ChunkGlaSimple.Math.Launch.head (actual_position c q s)
      change (FPGrid.launch c s q).pids 2 = (launchIndex c q).head at hp
      rw [hp]
      exact (launch_lt c q).2.2
    have hw := outside.1 (0 : Fin 1)
      (⟨(FPGrid.launch c s q).pids 2,head⟩,
       ⟨FPValue.row c (FPGrid.launch c s q) i.1,hi.1⟩,
       ⟨FPValue.column c (FPGrid.launch c s q) i.2.1,hi.2⟩,()) trivial
    change ("o" : RegionName)≠"o" ∨ off≠FPValue.oOffset c (FPGrid.launch c s q) i at hw
    exact hw.elim (fun h=>h rfl) (fun h=>h he)
  · exact Or.inl ho

/-- The Legacy full-grid result is applicable to the actual rounded model via
source congruence. Each side has its own arbitrary complete permutation. -/
theorem complete (c : Shape) (scale : ℝ) (R : Rules) : original c scale ≡[R] candidate c scale := by
  apply RoundedKernelPair.of_equivalent R (p:=original c scale) (q:=candidate c scale) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨a,ap,ae⟩:=serial c (kernel c scale) xs hxs
  obtain ⟨b,bp,be⟩:=serial c (rowReusedKernel c scale) ys hys
  have hb := capacities c vals bounds inb
  have ar : runs xs r plans = a.map (inv c (kernel c scale) (model r plans)) := by
    rw [runs_eq_runsOn,ae]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have br : runs ys r plans = b.map (inv c (rowReusedKernel c scale) (model r plans)) := by
    rw [runs_eq_runsOn,be]; simp [runsOn,List.map_map,Function.comp_def,inv]
  rw [ar,br]
  have asafe:=safe r plans c scale a s bounds hb
  have bsafe:=(same (model r plans) c scale b s).2 bounds |>.mp (safe r plans c scale b s bounds hb)
  obtain ⟨u,ur,ures⟩:=FPGrid.complete (adapted r plans) c scale (dots r plans c) a
    (ap.nodup_iff.mpr (FPGrid.programs_nodup c)) (fun q=>ap.symm.subset (FPGrid.mem_programs c q)) s
  obtain ⟨v,vr,vres⟩:=FPGrid.complete (adapted r plans) c scale (dots r plans c) b
    (bp.nodup_iff.mpr (FPGrid.programs_nodup c)) (fun q=>bp.symm.subset (FPGrid.mem_programs c q)) s
  refine ⟨asafe,bsafe,u,v,(schedule_run r plans c scale a s).trans ur,
    (same (model r plans) c scale b s).1.symm.trans ((schedule_run r plans c scale b s).trans vr),?_,
    frame r plans c scale vals s u ures,frame r plans c scale vals s v vres⟩
  intro o j active
  have ho : o=(0 : Fin 1) := Fin.eq_zero _
  subst o
  obtain ⟨head,t,z,⟨⟩⟩:=j
  change mapCell id (u.mem "o" (head.val*(c.T*c.V)+t.val*c.V+z.val))=
    mapCell id (v.mem "o" (head.val*(c.T*c.V)+t.val*c.V+z.val))
  rw [FPGrid.returned (adapted r plans) c adm scale (dots r plans c) s u ures head t z,
    FPGrid.returned (adapted r plans) c adm scale (dots r plans c) s v vres head t z]

#axiomsClean complete
end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
