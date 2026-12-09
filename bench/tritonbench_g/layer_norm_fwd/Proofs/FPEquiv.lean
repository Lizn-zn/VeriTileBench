import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedWitness
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedRowReads
import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedSafety
import bench.support.FP.Rounded.ScheduleWrites
namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
open TypedSource
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 18000
set_option linter.unusedSimpArgs false

private def kernel (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) : ComputeKernel :=
  if v then (Pair.indexCommuted f reg stride M N eps p).kernel else quoted f reg stride M N eps p
private def program (M : Nat) (i : Fin M) : LaunchProgram :=
  {pids:=fun ax=>if ax=0 then i.val else 0, numPids:=some fun ax=>if ax=0 then M else 1}
private def inv (rnd : Rounding) (plans : Plans) (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (i : Fin M) : Invocation Ext :=
  (program M i).on (kernel v f reg stride M N eps p) (model rnd plans)
private def start (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ)
    (rnd : Rounding) (plans : Plans) (i : Fin M) (s : State Ext) :=
  (inv rnd plans Bool.false f reg stride M N eps p i).initial s

private theorem serial (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization [launch (kernel v f reg stride M N eps p) M] xs) :
    ∃ ids : List (Fin M),ids.Perm (List.finRange M) ∧ xs=ids.map (fun i => (kernel v f reg stride M N eps p,program M i)) := by
  classical
  obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp h
  have invfun (a : LaunchProgram) : a ∈ ps → a.pids 0 < M := by
    intro ha
    have hp:=perm.subset ha
    change a ∈ (List.finRange M).map (program M) at hp
    obtain ⟨i,_,rfl⟩:=List.mem_map.mp hp
    exact i.isLt
  let identify (a : LaunchProgram) : Option (Fin M) :=
    if h : a.pids 0<M then some ⟨a.pids 0,h⟩ else none
  let ids := ps.filterMap identify
  have hperm : ids.Perm (List.finRange M) := by
    have h := perm.filterMap identify
    change ids.Perm (((List.finRange M).map (program M)).filterMap identify) at h
    rw [List.filterMap_map] at h
    have eq : identify ∘ program M = some := by
      funext i
      simp [identify,program,i.isLt]
    rw [eq,List.filterMap_some] at h
    exact h
  refine ⟨ids,hperm,?_⟩
  rw [eq]
  have l : ids.map (program M)=ps := by
    dsimp [ids]
    rw [List.map_filterMap]
    calc
      _ = ps.filterMap some := by
        apply List.filterMap_congr
        intro a ha
        have hp:=perm.subset ha
        change a ∈ (List.finRange M).map (program M) at hp
        obtain ⟨i,_,rfl⟩:=List.mem_map.mp hp
        simp [identify,program,i.isLt]
      _ = ps := List.filterMap_some
  calc
    ps.map (fun g=>(kernel v f reg stride M N eps p,g)) =
        (ids.map (program M)).map (fun g=>(kernel v f reg stride M N eps p,g)) := by rw [l]
    _ = ids.map (fun i=>(kernel v f reg stride M N eps p,program M i)) := by simp [List.map_map,Function.comp_def]

private theorem rows (rnd : Rounding) (plans : Plans) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (sep : Domain.ReadWriteSeparated f reg)
    (geo : NativeGeometry.Geometry f reg stride M N) (i : Fin M) (s : State Ext) :
    ∃ t,(inv rnd plans Bool.false f reg stride M N eps p i).run s=some t ∧
      ActualRowPost rnd plans f reg stride M N eps p (tile N) i.val s t := by
  let st:=start f reg stride M N eps p rnd plans i s
  obtain ⟨t,h,post⟩:=actual_row_post rnd plans f reg stride M N eps p (tile N) (tile_arange N) st
    sep geo (by exact i.isLt)
  exact ⟨t,h,post⟩

private theorem same_inv (rnd : Rounding) (plans : Plans) (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (i : Fin M) (s : State Ext) :
    (inv rnd plans v f reg stride M N eps p i).run s =
    (inv rnd plans Bool.false f reg stride M N eps p i).run s := by
  cases v
  · rfl
  · exact (Pair.execution (model rnd plans) f reg stride M N eps p _).symm

private theorem full_order (rnd : Rounding) (plans : Plans) (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (width : N≤tile N)
    (sep : Domain.ReadWriteSeparated f reg) (geo : NativeGeometry.Geometry f reg stride M N)
    (initial : State Ext) (base : Fin M→State Ext)
    (basePost : ∀ i,ActualRowPost rnd plans f reg stride M N eps p (tile N) i.val initial (base i))
    (ids : List (Fin M)) :
    ∃ final,runSchedule (ids.map (inv rnd plans v f reg stride M N eps p)) initial=some final ∧
      ReadsEqual f reg final initial ∧
      (∀ i∈ids,∀ r o,Contract.written f reg stride M N i.val r o→final.mem r o=(base i).mem r o) ∧
      (∀ r o,(∀ i∈ids,¬Contract.written f reg stride M N i.val r o)→final.mem r o=initial.mem r o) := by
  apply schedule_writes (job:=inv rnd plans v f reg stride M N eps p) (valid:=fun _=>True)
    (reads:=fun s=>ReadsEqual f reg s initial)
    (writes:=fun i=>Contract.written f reg stride M N i.val)
    (value:=fun i r o=>(base i).mem r o)
  · intro i j _ _ r o wi wj
    have h := NativeGeometry.written_row_unique f reg stride M N i.val j.val geo i.isLt j.isLt r o wi wj
    rw [show i=j from Fin.ext h]
  · intro i _ s read
    obtain ⟨t,ran,post⟩:=rows rnd plans f reg stride M N eps p sep geo i s
    refine ⟨t,(same_inv rnd plans v f reg stride M N eps p i s).trans ran,?_,?_,post.1⟩
    · intro r hr o
      exact ((post.1.readsEqual sep) r hr o).trans (read r hr o)
    · intro r o w
      exact row_write_eq rnd plans f reg stride M N eps p i.val (tile N) width s initial t (base i) read post (basePost i) r o w
  · intros; trivial
  · intro reg hr offset; rfl

private theorem row_safe (rnd : Rounding) (plans : Plans) (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (bounds : RegionBounds)
    (access : ∀ i : Fin M,FlatDomain.RowBounds f reg stride M N i.val bounds)
    (i : Fin M) (s : State Ext) : (inv rnd plans v f reg stride M N eps p i).Safe bounds s := by
  have hs : TraceSafe (model rnd plans) bounds (quoted f reg stride M N eps p) (start f reg stride M N eps p rnd plans i s) :=
    actual_safe rnd plans f reg stride M N eps p (tile N) (tile_arange N) _ bounds (access i)
  cases v
  · exact hs
  · exact Pair.trace_safe (model rnd plans) f reg stride M N eps p bounds _ hs

private theorem all_safe (rnd : Rounding) (plans : Plans) (v : Bool) (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (bounds : RegionBounds)
    (access : ∀ i : Fin M,FlatDomain.RowBounds f reg stride M N i.val bounds)
    (ids : List (Fin M)) (s : State Ext) :
    ScheduleSafe bounds (ids.map (inv rnd plans v f reg stride M N eps p)) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons i is ih=>
    exact ⟨row_safe rnd plans v f reg stride M N eps p bounds access i s,fun t _=>ih t⟩

private theorem public_frame (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (vals : (IO.FP.io f reg stride M N).Inputs) (s t : State Ext)
    (hframe : ∀ r o,(∀ i : Fin M,¬Contract.written f reg stride M N i.val r o)→t.mem r o=s.mem r o) :
    (IO.FP.io f reg stride M N).Frame vals s t := by
  intro region off outside
  apply hframe
  intro row hit
  obtain ⟨o,j,on,eq,address⟩:=RealInterface.written_output row region off hit
  have miss : region≠RealInterface.outputRegion reg o ∨ off≠RealInterface.outputAddress stride M N o j.val := by
    fin_cases o
    all_goals first
    | exact outside.1 (0 : Fin 7) (j,()) on
    | exact outside.1 (1 : Fin 7) (j,()) on
    | exact outside.1 (2 : Fin 7) (j,()) on
    | exact outside.1 (3 : Fin 7) (j,()) on
    | exact outside.1 (4 : Fin 7) (j,()) on
    | exact outside.1 (5 : Fin 7) (j,()) on
    | exact outside.1 (6 : Fin 7) (j,()) on
  exact miss.elim (fun h=>h eq) (fun h=>h address)

specification equivalence (f : Flags) (reg : Regions) (stride : Strides)
    (M N : Nat) (eps p : ℝ) (R : Rules) :
    original f reg stride M N eps p ≡[R] candidate f reg stride M N eps p := by
  apply RoundedKernelPair.of_equivalent R (p:=original f reg stride M N eps p) (q:=candidate f reg stride M N eps p) rfl
  intro rnd ok plans vals adm std bounds bounded initial cells xs hx ys hy
  obtain ⟨width,sep,geo⟩:=adm
  have width: N≤tile N := (widthCheck_iff N).mp width
  obtain ⟨l,lp,le⟩:=serial Bool.false f reg stride M N eps p xs hx
  obtain ⟨rr,rp,re⟩:=serial Bool.true f reg stride M N eps p ys hy
  have ls : runs xs rnd plans=l.map (inv rnd plans Bool.false f reg stride M N eps p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runs ys rnd plans=rr.map (inv rnd plans Bool.true f reg stride M N eps p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rowRun := fun i => rows rnd plans f reg stride M N eps p sep geo i initial
  choose base _ basePost using rowRun
  obtain ⟨a,ar,_,aw,af⟩:=full_order rnd plans Bool.false f reg stride M N eps p width sep geo initial base basePost l
  obtain ⟨b,br,_,bw,bf⟩:=full_order rnd plans Bool.true f reg stride M N eps p width sep geo initial base basePost rr
  have access (i : Fin M) : FlatDomain.RowBounds f reg stride M N i.val bounds :=
    NativeInterface.row_bounds (f:=f) (r:=reg) (stride:=stride) (M:=M) (N:=N) (eps:=eps) (p:=p)
      (model rnd plans) vals bounds bounded i
  have outside (ids : List (Fin M)) (perm : ids.Perm (List.finRange M)) (t : State Ext)
    (frame : ∀ r o,(∀ i∈ids,¬Contract.written f reg stride M N i.val r o)→t.mem r o=initial.mem r o) :
    (IO.FP.io f reg stride M N).Frame vals initial t :=
    public_frame f reg stride M N vals initial t (fun r o h=>frame r o (fun i _=>h i))
  refine ⟨?_,?_,a,b,?_,?_,?_,outside l lp a af,outside rr rp b bf⟩
  · rw [ls]; exact all_safe rnd plans Bool.false f reg stride M N eps p bounds access l initial
  · rw [rs]; exact all_safe rnd plans Bool.true f reg stride M N eps p bounds access rr initial
  · rw [ls]; exact ar
  · rw [rs]; exact br
  · intro o j active
    let region:RegionName:=(IO.FP.io f reg stride M N).outputs[o].buf
    let off:Nat:=(IO.FP.io f reg stride M N).write o vals j
    change mapCell id (a.mem region off)=mapCell id (b.mem region off)
    by_cases live : ∃ i : Fin M,Contract.written f reg stride M N i.val region off
    · obtain ⟨i,w⟩:=live
      have il : i∈l := lp.mem_iff.mpr (List.mem_finRange i)
      have ir : i∈rr := rp.mem_iff.mpr (List.mem_finRange i)
      rw [aw i il region off w,bw i ir region off w]
    · rw [af region off (fun i _ h=>live ⟨i,h⟩),bf region off (fun i _ h=>live ⟨i,h⟩)]

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
