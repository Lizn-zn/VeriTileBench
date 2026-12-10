import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.RoundedGridSafety
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP.Actual
open VeriTile Triton FP.Structural RoundedExt
open Execution (Program enter fWrites bWrites row_decode slot_decode fWrites_enter bWrites_enter programs_mem ForwardRegion BackwardRegion)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def program (id : Program) : LaunchProgram where
  pids:=fun ax=>if ax=0 then id.1 else id.2
  setPids:=fun ax=>decide (ax=0) || decide (ax=1)
private def invocation (M : Algebra Ext) (k : ComputeKernel) (id : Program) : Invocation Ext := (program id).on k M
private theorem enter_eq (M : Algebra Ext) (k : ComputeKernel) (id : Program) (s : State Ext) :
    (invocation M k id).initial s=enter s id := by
  unfold invocation LaunchProgram.on Invocation.initial program bindRegisters enter
  simp only [List.foldl_nil,Bool.false_eq_true,if_false,Option.getD_none]
  congr 1
  funext ax
  by_cases h0:ax=0 <;> by_cases h1:ax=1 <;> simp [h0,h1]

private def FRead (initial current : State Ext) : Prop :=
  ∀ r a, r="x" ∨ r="g" ∨ r="h0" → current.mem r a=initial.mem r a
private def BRead (initial current : State Ext) : Prop :=
  ∀ r a, r="do" ∨ r="g" ∨ r="o" ∨ r="h0" ∨ r="dht" → current.mem r a=initial.mem r a
private def loaded (M : Algebra Ext) (s : State Ext) (r : RegionName) (a : Nat) : Ext :=
  cast32 M (M.fp32Load (read s r a))
private def fVal (M : Algebra Ext) (s : State Ext) (U : Bool) (T D bh d : Nat) : Nat→Ext
  | 0=>if U then M.binary (some .fp32) .real .add (zero M) (cast32 M (read s "h0" (stateAddr bh D d))) else zero M
  | n+1=>M.binary (some .fp32) .real .add
      (M.binary (some .fp32) .real .mul (loaded M s "g" (rowAddr bh T D n d)) (fVal M s U T D bh d n))
      (loaded M s "x" (rowAddr bh T D n d))
private def fTarget (M : Algebra Ext) (s : State Ext) (U : Bool) (T D : Nat) (r : RegionName) (a : Nat) : Cell Ext :=
  .mk .real (cast32 M (if r="o" then fVal M s U T D (a/D/T) (a%D) ((a/D)%T+1) else fVal M s U T D (a/D) (a%D) T))
private def bCarry (M : Algebra Ext) (s : State Ext) (V : Bool) (T D bh d : Nat) : Nat→Ext
  | 0=>if V then loaded M s "dht" (stateAddr bh D d) else zero M
  | n+1=>M.binary (some .fp32) .real .mul
      (M.binary (some .fp32) .real .add (bCarry M s V T D bh d n) (loaded M s "do" (rowAddr bh T D (T-1-n) d)))
      (loaded M s "g" (rowAddr bh T D (T-1-n) d))
private def dxVal (M : Algebra Ext) (s : State Ext) (V : Bool) (T D bh d t : Nat) : Ext :=
  M.binary (some .fp32) .real .add (bCarry M s V T D bh d (T-1-t)) (loaded M s "do" (rowAddr bh T D t d))
private def prevVal (M : Algebra Ext) (s : State Ext) (U : Bool) (T D bh d t : Nat) : Ext :=
  if 0<t then loaded M s "o" (rowAddr bh T D (t-1) d) else if U then loaded M s "h0" (stateAddr bh D d) else zero M
private def bTarget (M : Algebra Ext) (s : State Ext) (U V : Bool) (T D : Nat) (r : RegionName) (a : Nat) : Cell Ext :=
  let bh:=a/D/T
  let d:=a%D
  let t:=(a/D)%T
  let x:=dxVal M s V T D bh d t
  .mk .real (cast32 M (if r="dx" then x else M.binary (some .fp32) .real .mul x (prevVal M s U T D bh d t)))

private theorem fw_values (M : Algebra Ext) (init cur : State Ext) (h : FRead init cur) (U : Bool) (T D BD : Nat)
    (id : Program) (j : TileIndex [BD]) (hj : id.1*BD+j.1.val<D) (n : Nat) :
    values M (enter cur id) U T D BD n j=fVal M init U T D id.2 (id.1*BD+j.1.val) n := by
  have hx (a : Nat) := h "x" a (by simp)
  have hg (a : Nat) := h "g" a (by simp)
  have hh (a : Nat) := h "h0" a (by simp)
  induction n with
  | zero=>simp [values,initial,fVal,raw,read,lane,slot,enter,stateAddr,hj,hh,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.stateOffset]
  | succ n ih=>
    rw [values,next,ih]
    simp [fVal,loaded,masked,raw,read,lane,row,enter,rowAddr,hj,hx,hg,ih,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.rowOffset]

private theorem bw_values (M : Algebra Ext) (init cur : State Ext) (h : BRead init cur) (V : Bool) (T D BD : Nat)
    (id : Program) (j : TileIndex [BD]) (hj : id.1*BD+j.1.val<D) (n : Nat) :
    reverseValues M (enter cur id) V T D BD n j=bCarry M init V T D id.2 (id.1*BD+j.1.val) n := by
  have hd (a : Nat) := h "do" a (by simp)
  have hg (a : Nat) := h "g" a (by simp)
  have hv (a : Nat) := h "dht" a (by simp)
  induction n with
  | zero=>simp [reverseValues,reverseInitial,bCarry,loaded,masked,raw,read,slot,lane,enter,stateAddr,hj,hv,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.stateOffset]
  | succ n ih=>
    rw [reverseValues,reverseNext,reverseDx,ih]
    simp [bCarry,loaded,masked,raw,read,row,lane,enter,rowAddr,hj,hd,hg,ih,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.rowOffset]
private theorem bw_dx (M : Algebra Ext) (init cur : State Ext) (h : BRead init cur) (V : Bool) (T D BD : Nat)
    (id : Program) (j : TileIndex [BD]) (hj : id.1*BD+j.1.val<D) (t : Nat) :
    reverseDx M (enter cur id) T D BD t (reverseValues M (enter cur id) V T D BD (T-1-t)) j=
      dxVal M init V T D id.2 (id.1*BD+j.1.val) t := by
  have hd (a : Nat) := h "do" a (by simp)
  rw [reverseDx,bw_values M init cur h V T D BD id j hj]
  simp [dxVal,loaded,masked,raw,read,row,lane,enter,rowAddr,hj,hd,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.rowOffset]
private theorem bw_dg (M : Algebra Ext) (init cur : State Ext) (h : BRead init cur) (U V : Bool) (T D BD : Nat)
    (id : Program) (j : TileIndex [BD]) (hj : id.1*BD+j.1.val<D) (t : Nat) :
    reverseDg M (enter cur id) U T D BD t (reverseValues M (enter cur id) V T D BD (T-1-t)) j=
      M.binary (some .fp32) .real .mul (dxVal M init V T D id.2 (id.1*BD+j.1.val) t)
        (prevVal M init U T D id.2 (id.1*BD+j.1.val) t) := by
  have ho (a : Nat) := h "o" a (by simp)
  have hh (a : Nat) := h "h0" a (by simp)
  rw [reverseDg,bw_dx M init cur h V T D BD id j hj]
  simp [reversePrevious,prevVal,loaded,masked,raw,read,row,slot,lane,enter,rowAddr,stateAddr,hj,ho,hh,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.channel,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.rowOffset,
      VeriTile.Bench.TritonBenchG.FusedRecurrentHgrn.FPStages.stateOffset]

private theorem f_local (M : Algebra Ext) (init cur : State Ext) (h : FRead init cur) (U S : Bool)
    (T D BD : Nat) (id : Program) :
    ∃ final,(invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S) id).run cur=some final ∧ FRead init final ∧
      (∀ r a,fWrites T D BD S id r a → final.mem r a=fTarget M init U T D r a) ∧
      (∀ r a,¬fWrites T D BD S id r a→final.mem r a=cur.mem r a) := by
  obtain ⟨final,ran,_,ho,hht,hf⟩:=forward_complete M (enter cur id) T D BD U S
  have frame : ∀ r a,¬fWrites T D BD S id r a→final.mem r a=cur.mem r a := by
    intro r a miss
    exact hf r a (by simpa only [show ForwardWrites (enter cur id) T D BD S r a↔fWrites T D BD S id r a from fWrites_enter cur id T D BD S r a] using miss)
  refine ⟨final,?_,?_,?_,frame⟩
  · unfold Invocation.run; rw [enter_eq]; exact ran
  · intro r a hr
    apply Eq.trans (frame r a _) (h r a hr)
    unfold fWrites
    rcases hr with rfl|rfl|rfl <;> simp
  · intro r a hw
    rcases hw with ⟨rfl,t,ht,j,hj,rfl⟩|⟨hs,rfl,j,hj,rfl⟩
    · have hv:=ho t ht (j,PUnit.unit) hj
      have dec:=row_decode id.2 T D t (id.1*BD+j.val) ht hj
      rw [fw_values M init cur h U T D BD id (j,PUnit.unit) hj] at hv
      change final.mem "o" (rowAddr id.2 T D t (id.1*BD+j.val)) = _ at hv
      simpa only [fTarget,if_pos rfl,dec.1,dec.2.1,dec.2.2] using hv
    · have hv:=hht hs (j,PUnit.unit) hj
      have dec:=slot_decode id.2 D (id.1*BD+j.val) hj
      rw [fw_values M init cur h U T D BD id (j,PUnit.unit) hj] at hv
      change final.mem "ht" (stateAddr id.2 D (id.1*BD+j.val)) = _ at hv
      simpa only [fTarget,if_neg (by decide : ("ht":RegionName)≠"o"),dec.1,dec.2] using hv


private theorem b_local (M : Algebra Ext) (init cur : State Ext) (h : BRead init cur) (U V : Bool)
    (T D BD : Nat) (id : Program) :
    ∃ final,(invocation M (fused_recurrent_hgrn_bwd_kernel T D BD U V) id).run cur=some final ∧ BRead init final ∧
      (∀ r a,bWrites T D BD id r a → final.mem r a=bTarget M init U V T D r a) ∧
      (∀ r a,¬bWrites T D BD id r a→final.mem r a=cur.mem r a) := by
  obtain ⟨final,ran,_,hx,hg,hf⟩:=backward_complete M (enter cur id) T D BD U V
  have frame : ∀ r a,¬bWrites T D BD id r a→final.mem r a=cur.mem r a := by
    intro r a miss
    exact hf r a (by simpa only [show BackwardWrites (enter cur id) T D BD r a↔bWrites T D BD id r a from bWrites_enter cur id T D BD r a] using miss)
  refine ⟨final,?_,?_,?_,frame⟩
  · unfold Invocation.run; rw [enter_eq]; exact ran
  · intro r a hr
    apply Eq.trans (frame r a _) (h r a hr)
    unfold bWrites
    rcases hr with rfl|rfl|rfl|rfl|rfl <;> simp
  · intro r a hw
    obtain ⟨hr,t,ht,j,hj,rfl⟩:=hw
    have dec:=row_decode id.2 T D t (id.1*BD+j.val) ht hj
    rcases hr with rfl|rfl
    · have hv:=hx t ht (j,PUnit.unit) hj
      rw [bw_dx M init cur h V T D BD id (j,PUnit.unit) hj] at hv
      change final.mem "dx" (rowAddr id.2 T D t (id.1*BD+j.val)) = _ at hv
      simpa only [bTarget,if_pos rfl,dec.1,dec.2.1,dec.2.2] using hv
    · have hv:=hg t ht (j,PUnit.unit) hj
      rw [bw_dg M init cur h U V T D BD id (j,PUnit.unit) hj] at hv
      change final.mem "dg" (rowAddr id.2 T D t (id.1*BD+j.val)) = _ at hv
      simpa only [bTarget,if_neg (by decide : ("dg":RegionName)≠"dx"),dec.1,dec.2.1,dec.2.2] using hv

private theorem serialized (BH D BDF BDB : Nat) (kf kb : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (h : Serialization (phases kf kb BH D BDF BDB) xs) :
    ∃ f b : List Program, f.Perm (IO.programs BH D BDF) ∧ b.Perm (IO.programs BH D BDB) ∧
      xs=f.map (fun id=>(kf,program id))++b.map (fun id=>(kb,program id)) := by
  have hs : Serialization [⟨kf,(IO.programs BH D BDF).map program⟩,⟨kb,(IO.programs BH D BDB).map program⟩] xs := by
    simp [phases,KernelLaunch.ofJobs,List.map_map,Function.comp_def,programOf,IO.invocation] at h
    exact h
  obtain ⟨fs,tail,pf,hb,eq⟩:=(serialization_cons_iff _ _ _).mp hs
  have hf : Serialization [⟨kf,(IO.programs BH D BDF).map program⟩] (fs.map (fun g=>(kf,g))) :=
    (serialization_launch _ _).mpr ⟨fs,pf,rfl⟩
  obtain ⟨f,fp,fe⟩:=serialization_mapped kf (IO.programs BH D BDF) program (fun g=>(g.pids 0,g.pids 1)) (fun _=>rfl) _ hf
  obtain ⟨b,bp,be⟩:=serialization_mapped kb (IO.programs BH D BDB) program (fun g=>(g.pids 0,g.pids 1)) (fun _=>rfl) _ hb
  exact ⟨f,b,fp,bp,eq.trans (congrArg₂ List.append fe be)⟩

private theorem f_order (M : Algebra Ext) (initial : State Ext) (U S : Bool) (BH T D BD : Nat)
    (ids : List Program) (perm : ids.Perm (IO.programs BH D BD)) :
    ∃ final,runSchedule (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S))) initial=some final ∧
      FRead initial final ∧
      (∀ id∈ids,∀ r a,fWrites T D BD S id r a→final.mem r a=fTarget M initial U T D r a) ∧
      (∀ r a,(∀ id∈ids,¬fWrites T D BD S id r a)→final.mem r a=initial.mem r a) := by
  exact schedule_writes (job:=invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S))
    (valid:=fun id=>id∈IO.programs BH D BD) (reads:=FRead initial) (writes:=fWrites T D BD S)
    (value:=fun _=>fTarget M initial U T D) (fun _ _ _ _ _ _ _ _=>rfl)
    (fun id _ cur h=>f_local M initial cur h U S T D BD id)
    ids (fun id hm=>perm.mem_iff.mp hm) initial (fun _ _ _=>rfl)

private theorem b_order (M : Algebra Ext) (initial start : State Ext) (hread : BRead initial start) (U V : Bool) (BH T D BD : Nat)
    (ids : List Program) (perm : ids.Perm (IO.programs BH D BD)) :
    ∃ final,runSchedule (ids.map (invocation M (fused_recurrent_hgrn_bwd_kernel T D BD U V))) start=some final ∧
      BRead initial final ∧
      (∀ id∈ids,∀ r a,bWrites T D BD id r a→final.mem r a=bTarget M initial U V T D r a) ∧
      (∀ r a,(∀ id∈ids,¬bWrites T D BD id r a)→final.mem r a=start.mem r a) := by
  exact schedule_writes (job:=invocation M (fused_recurrent_hgrn_bwd_kernel T D BD U V))
    (valid:=fun id=>id∈IO.programs BH D BD) (reads:=BRead initial) (writes:=bWrites T D BD)
    (value:=fun _=>bTarget M initial U V T D) (fun _ _ _ _ _ _ _ _=>rfl)
    (fun id _ cur h=>b_local M initial cur h U V T D BD id)
    ids (fun id hm=>perm.mem_iff.mp hm) start hread

private theorem f_same (M : Algebra Ext) (T D BD : Nat) (U S : Bool) (ids : List Program) (s : State Ext) :
    runSchedule (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S))) s=
      runSchedule (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel_candidateKernel T D BD U S))) s ∧
    ∀ bounds,ScheduleSafe bounds (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S))) s↔
      ScheduleSafe bounds (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel_candidateKernel T D BD U S))) s := by
  apply schedule_congruence
  · intro id t
    unfold Invocation.run
    rw [enter_eq,enter_eq]
    exact (Pair.forward_run M T D BD U S _).symm
  · intro id t bounds
    unfold Invocation.Safe
    rw [enter_eq,enter_eq]
    exact (Pair.forward_safe M T D BD U S bounds _).symm

private theorem f_schedule_safe (M : Algebra Ext) (BH T D BD : Nat) (U S V : Bool) (bounds : RegionName→Nat)
    (W : Windows bounds BH T D U S V) (ids : List Program) (valid : ∀ id∈ids,id∈IO.programs BH D BD) (s : State Ext) :
    ScheduleSafe bounds (ids.map (invocation M (fused_recurrent_hgrn_fwd_kernel T D BD U S))) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons id ids ih=>
    refine ⟨?_,?_⟩
    · unfold Invocation.Safe
      rw [enter_eq]
      exact forward_safe M (enter s id) BH T D BD U S V bounds W
        ((programs_mem BH D BD id).mp (valid id (by simp))).2
    · intro t _
      exact ih (fun q m=>valid q (by simp [m])) t
private theorem b_schedule_safe (M : Algebra Ext) (BH T D BD : Nat) (U S V : Bool) (bounds : RegionName→Nat)
    (W : Windows bounds BH T D U S V) (ids : List Program) (valid : ∀ id∈ids,id∈IO.programs BH D BD) (s : State Ext) :
    ScheduleSafe bounds (ids.map (invocation M (fused_recurrent_hgrn_bwd_kernel T D BD U V))) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons id ids ih=>
    refine ⟨?_,?_⟩
    · unfold Invocation.Safe
      rw [enter_eq]
      exact backward_safe M (enter s id) BH T D BD U S V bounds W
        ((programs_mem BH D BD id).mp (valid id (by simp))).2
    · intro t _
      exact ih (fun q m=>valid q (by simp [m])) t

private theorem f_region (BH T D BD : Nat) (S : Bool) (id : Program) (hid : id∈IO.programs BH D BD)
    (r : RegionName) (a : Nat) : fWrites T D BD S id r a→ForwardRegion BH T D S r a := by
  have hb:=((programs_mem BH D BD id).mp hid).2
  rintro (⟨hr,t,ht,j,hj,ha⟩|⟨hs,hr,j,hj,ha⟩)
  · exact Or.inl ⟨hr,ha ▸ row_bound BH T D id.2 t _ hb ht hj⟩
  · exact Or.inr ⟨hs,hr,ha ▸ state_bound BH D id.2 _ hb hj⟩
private theorem b_region (BH T D BD : Nat) (id : Program) (hid : id∈IO.programs BH D BD)
    (r : RegionName) (a : Nat) : bWrites T D BD id r a→BackwardRegion BH T D r a := by
  have hb:=((programs_mem BH D BD id).mp hid).2
  rintro ⟨hr,t,ht,j,hj,ha⟩
  exact ⟨hr,ha ▸ row_bound BH T D id.2 t _ hb ht hj⟩

/-- Every active forward output is written by a program in the full phase grid. -/
theorem f_covers (BH T D BD : Nat) (hBD : 0<BD) (S : Bool) (bh t d : Nat) (hb : bh<BH) (ht : t<T) (hd : d<D) :
    (∃ id∈IO.programs BH D BD,fWrites T D BD S id "o" (rowAddr bh T D t d)) ∧
    (S=Bool.true → ∃ id∈IO.programs BH D BD,fWrites T D BD S id "ht" (stateAddr bh D d)) := by
  obtain ⟨hblock,hlane,hsum⟩:=grid_owner D BD d hBD hd
  constructor
  · exact ⟨(d/BD,bh),(programs_mem BH D BD _).mpr ⟨hblock,hb⟩,
      Or.inl ⟨rfl,t,ht,⟨d%BD,hlane⟩,by simpa [hsum] using hd,by simp [hsum]⟩⟩
  · intro hs
    exact ⟨(d/BD,bh),(programs_mem BH D BD _).mpr ⟨hblock,hb⟩,
      Or.inr ⟨hs,rfl,⟨d%BD,hlane⟩,by simpa [hsum] using hd,by simp [hsum]⟩⟩
theorem b_covers (BH T D BD : Nat) (hBD : 0<BD) (bh t d : Nat) (hb : bh<BH) (ht : t<T) (hd : d<D)
    (r : RegionName) (hr : r="dx"∨r="dg") :
    ∃ id∈IO.programs BH D BD,bWrites T D BD id r (rowAddr bh T D t d) := by
  obtain ⟨hblock,hlane,hsum⟩:=grid_owner D BD d hBD hd
  exact ⟨(d/BD,bh),(programs_mem BH D BD _).mpr ⟨hblock,hb⟩,hr,t,ht,
    ⟨d%BD,hlane⟩,by simpa [hsum] using hd,by simp [hsum]⟩

theorem f_slot_covers (BH T D BD : Nat) (hBD : 0<BD) (bh d : Nat) (hb : bh<BH) (hd : d<D) :
    ∃ id∈IO.programs BH D BD,fWrites T D BD Bool.true id "ht" (stateAddr bh D d) := by
  obtain ⟨hblock,hlane,hsum⟩:=grid_owner D BD d hBD hd
  exact ⟨(d/BD,bh),(programs_mem BH D BD _).mpr ⟨hblock,hb⟩,
    Or.inr ⟨rfl,rfl,⟨d%BD,hlane⟩,by simpa [hsum] using hd,by simp [hsum]⟩⟩

private def dummy : Ops Ext := ⟨.fin 0,fun _ _=>.fin 0,fun _ _=>.fin 0⟩
open scoped VeriTile.Spec in
theorem complete (BH T D BDF BDB : Nat) (U S V : Bool) (R : Rules) :
    original BH T D BDF BDB U S V ≡[R] candidate BH T D BDF BDB U S V := by
  apply RoundedKernelPair.of_equivalent R (p:=original BH T D BDF BDB U S V) (q:=candidate BH T D BDF BDB U S V) rfl
  intro r ok plans vals adm std bounds bounded s cells xs hx ys hy
  let M:=FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
  let kf:=fused_recurrent_hgrn_fwd_kernel T D BDF U S
  let kc:=fused_recurrent_hgrn_fwd_kernel_candidateKernel T D BDF U S
  let kb:=fused_recurrent_hgrn_bwd_kernel T D BDB U V
  obtain ⟨lf,lb,lfp,lbp,le⟩:=serialized BH D BDF BDB kf kb xs hx
  obtain ⟨rf,rb,rfp,rbp,re⟩:=serialized BH D BDF BDB kc kb ys hy
  have ls : runs xs r plans=lf.map (invocation M kf)++lb.map (invocation M kb) := by
    rw [runs_eq_runsOn,le]
    simp [runsOn,List.map_map,Function.comp_def,invocation,M]
    rfl
  have rs : runs ys r plans=rf.map (invocation M kc)++rb.map (invocation M kb) := by
    rw [runs_eq_runsOn,re]
    simp [runsOn,List.map_map,Function.comp_def,invocation,M]
    rfl
  have oldWindows:=IOImplements.windows dummy id BH T D BDF BDB U S V vals bounds bounded
  have W : Windows bounds BH T D U S V := ⟨oldWindows.rows,oldWindows.h0,oldWindows.ht,oldWindows.dht⟩
  obtain ⟨fl,flr,_,flw,flf⟩:=f_order M s U S BH T D BDF lf lfp
  obtain ⟨fr,frr,_,frw,frf⟩:=f_order M s U S BH T D BDF rf rfp
  have memF : fr.mem=fl.mem := by
    funext reg off
    by_cases hit : ∃ id∈IO.programs BH D BDF,fWrites T D BDF S id reg off
    · obtain ⟨id,hm,hw⟩:=hit
      exact (frw id (rfp.mem_iff.mpr hm) reg off hw).trans (flw id (lfp.mem_iff.mpr hm) reg off hw).symm
    · exact (frf reg off (fun id hm hw=>hit ⟨id,rfp.mem_iff.mp hm,hw⟩)).trans
        (flf reg off (fun id hm hw=>hit ⟨id,lfp.mem_iff.mp hm,hw⟩)).symm
  obtain ⟨a,ar,_,aw,af⟩:=b_order M fl fl (fun _ _ _=>rfl) U V BH T D BDB lb lbp
  obtain ⟨b,br,_,bw,bf⟩:=b_order M fl fr (fun reg off _=>congrFun (congrFun memF reg) off) U V BH T D BDB rb rbp
  have memB : a.mem=b.mem := by
    funext reg off
    by_cases hit : ∃ id∈IO.programs BH D BDB,bWrites T D BDB id reg off
    · obtain ⟨id,hm,hw⟩:=hit
      exact (aw id (lbp.mem_iff.mpr hm) reg off hw).trans (bw id (rbp.mem_iff.mpr hm) reg off hw).symm
    · exact (af reg off (fun id hm hw=>hit ⟨id,lbp.mem_iff.mp hm,hw⟩)).trans
        ((congrFun (congrFun memF reg) off).symm.trans (bf reg off (fun id hm hw=>hit ⟨id,rbp.mem_iff.mp hm,hw⟩)).symm)
  have frame (forwardIds backwardIds : List Program) (pf : forwardIds.Perm (IO.programs BH D BDF)) (pb : backwardIds.Perm (IO.programs BH D BDB))
      (mid final : State Ext)
      (ff : ∀ reg off,(∀ id∈forwardIds,¬fWrites T D BDF S id reg off)→mid.mem reg off=s.mem reg off)
      (bf : ∀ reg off,(∀ id∈backwardIds,¬bWrites T D BDB id reg off)→final.mem reg off=mid.mem reg off) :
      (IO.FP.io BH T D BDF BDB U S V).Frame vals s final := by
    intro reg off outside
    have ns := IOImplements.outside_phases dummy id BH T D BDF BDB U S V vals reg off outside
    exact (bf reg off (fun id hm hw=>ns.2 (b_region BH T D BDB id (pb.mem_iff.mp hm) reg off hw))).trans
      (ff reg off (fun id hm hw=>ns.1 (f_region BH T D BDF S id (pf.mem_iff.mp hm) reg off hw)))
  have fsafeL := f_schedule_safe M BH T D BDF U S V bounds W lf (fun id h=>lfp.mem_iff.mp h) s
  have fsafeR := (f_same M T D BDF U S rf s).2 bounds |>.mp
    (f_schedule_safe M BH T D BDF U S V bounds W rf (fun id h=>rfp.mem_iff.mp h) s)
  have bsafeL (t : State Ext) := b_schedule_safe M BH T D BDB U S V bounds W lb (fun id h=>lbp.mem_iff.mp h) t
  have bsafeR (t : State Ext) := b_schedule_safe M BH T D BDB U S V bounds W rb (fun id h=>rbp.mem_iff.mp h) t
  refine ⟨?_,?_,a,b,?_,?_,?_,frame lf lb lfp lbp fl a flf af,frame rf rb rfp rbp fr b frf bf⟩
  · rw [ls]; exact (scheduleSafe_append _ _ _ _).mpr ⟨fsafeL,fun t _=>bsafeL t⟩
  · rw [rs]; exact (scheduleSafe_append _ _ _ _).mpr ⟨fsafeR,fun t _=>bsafeR t⟩
  · rw [ls,runSchedule_append,flr]; exact ar
  · rw [rs,runSchedule_append,←(f_same M T D BDF U S rf s).1,frr]; exact br
  · intro o j active
    unfold outputCell
    rw [memB]

#axiomsClean complete
#axiomsClean f_slot_covers
#axiomsClean serialized
#axiomsClean f_order
#axiomsClean b_order
#axiomsClean f_same
#axiomsClean f_schedule_safe
#axiomsClean b_schedule_safe
#axiomsClean f_covers
#axiomsClean b_covers
#axiomsClean fw_values
#axiomsClean bw_values
#axiomsClean f_local
#axiomsClean b_local
end
end VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP.Actual
