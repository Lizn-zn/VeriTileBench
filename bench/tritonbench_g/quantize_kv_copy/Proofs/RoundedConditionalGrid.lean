import bench.tritonbench_g.quantize_kv_copy.Proofs.RoundedReplay
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.ScheduleCongruence

/-! Full actual grouped-grid comparison under the explicitly stated conversion
domain. Uses legacy address geometry and readback, preserving both arbitrary
serializations independently. -/

namespace VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Kernel KernelGridResult
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def program (p : Parameters) (pid : Nat) : LaunchProgram :=
  programOf (PublicIO.invocation ops p pid)
private def inv (M : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  (program p pid).on (kernel p) M
private def cand (M : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  (program p pid).on (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads) M

private theorem serial (p : Parameters) (n : Nat) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs p n)] xs) :
    ∃ ls : List Nat,ls.Perm (List.range n) ∧ xs=ls.map (fun pid=>(k,program p pid)) := by
  apply serialization_mapped k (List.range n) (program p)
    (fun g=>g.pids 0*p.heads+g.pids 1)
  · intro pid
    change pid/p.heads*p.heads+pid%p.heads=pid
    simpa only [Nat.mul_comm,Nat.add_comm] using Nat.mod_add_div pid p.heads
  · simpa [KernelLaunch.ofInvocations,jobs,List.map_map,program] using h

private theorem inv_initial (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) :
    (inv M p pid).initial s = KernelGrid.atProgram p s pid :=
  PublicIO.initial_eq ops p pid s
private theorem cand_initial (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) :
    (cand M p pid).initial s = KernelGrid.atProgram p s pid :=
  inv_initial M p pid s

theorem same_schedule (r : Rounding) (plans : Plans) (p : Parameters) (ids : List Nat)
    (s : State Ext) :
    runSchedule (ids.map (inv (model r plans) p)) s =
      runSchedule (ids.map (cand (model r plans) p)) s := by
  induction ids generalizing s with
  | nil=>rfl
  | cons pid ids ih =>
    have eq : (inv (model r plans) p pid).run s = (cand (model r plans) p pid).run s := by
      rw [Invocation.run,Invocation.run,inv_initial,cand_initial]
      exact (same_execution r plans p (KernelGrid.atProgram p s pid)).symm
    simp only [List.map_cons,runSchedule,eq]
    cases h:(cand (model r plans) p pid).run s with
    | none=>rfl
    | some t=>exact ih t

theorem no_strong_refutation (p : Parameters) (n : Nat) (dest : Nat→Nat) :
    ¬ ((original p n dest).pair (candidate p n dest)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=h
  obtain ⟨ids,perm,le⟩:=serial p n (kernel p) xs hxs
  let ys := ids.map (fun pid=>(KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads,program p pid))
  have hy : Serialization ((candidate p n dest).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map (program p),?_,?_⟩
    · simpa [candidate,KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,program] using perm.map (program p)
    · simp [ys,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have eq : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,le]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact same_schedule r plans p ids s
  rw [ar,br] at eq
  cases eq
  exact ne rfl

private theorem written_code (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (row : Nat)
    (i : TileIndex [p.block,8]) (hi : i.1.val<p.groups) :
    (written r plans p s row).mem "O" (Kernel.codeOffset p row i.1.val i.2.1.val) =
      .mk .int ((convert (quotient r plans p s i)).getD 0) := by
  unfold written
  rw [State.masked_scatter_frame _ _ _ _ _ _ _ (Or.inl (by decide))]
  exact State.masked_scatter_readback _ _ _ _ _ i hi (Kernel.codeOffset_injective p row)

private theorem written_scale (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (row : Nat)
    (i : TileIndex [p.block]) (hi : i.1.val<p.groups) :
    (written r plans p s row).mem "S" (Kernel.scaleOffset p row i.1.val)=.mk .real (scale r plans p s i.1) :=
  State.masked_scatter_readback _ _ _ _ _ i hi (Kernel.scaleOffset_injective p row)

private theorem written_frame (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (row : Nat)
    (reg : RegionName) (o : Nat)
    (codes : reg≠"O" ∨ ∀ g c,g<p.groups → c<8 → o≠Kernel.codeOffset p row g c)
    (scales : reg≠"S" ∨ ∀ g,g<p.groups → o≠Kernel.scaleOffset p row g) :
    (written r plans p s row).mem reg o=s.mem reg o := by
  unfold written
  rw [State.masked_scatter_frame]
  · apply State.masked_scatter_frame
    rcases codes with hr | ho
    · exact Or.inl hr
    · exact Or.inr (fun i _ hi=>ho _ _ hi i.2.1.isLt)
  · rcases scales with hr | ho
    · exact Or.inl hr
    · exact Or.inr (fun i _ hi=>ho _ hi)

private theorem numerical_same (r : Rounding) (plans : Plans) (p : Parameters) (initial s : State Ext)
    (hs : SameInputs initial s) (pid : Nat) :
    quotient r plans p (KernelGrid.atProgram p s pid) =
      quotient r plans p (KernelGrid.atProgram p initial pid) ∧
    scale r plans p (KernelGrid.atProgram p s pid) =
      scale r plans p (KernelGrid.atProgram p initial pid) := by
  have hl : loaded r plans p (KernelGrid.atProgram p s pid) =
      loaded r plans p (KernelGrid.atProgram p initial pid) := by
    funext i
    simp [loaded, KernelGrid.atProgram,hs.1]
  constructor
  · funext i
    simp only [quotient,scale,maximum,hl]
  · funext i
    simp only [scale,maximum,hl]

def Writes (p : Parameters) (dest : Nat→Nat) (pid : Nat) (reg : RegionName) (o : Nat) : Prop :=
  (reg="O" ∧ ∃ g c,g<p.groups ∧ c<8 ∧ o=Kernel.codeOffset p (target p dest pid) g c) ∨
  (reg="S" ∧ ∃ g,g<p.groups ∧ o=Kernel.scaleOffset p (target p dest pid) g)

private def value (r : Rounding) (plans : Plans) (p : Parameters) (dest : Nat→Nat) (initial : State Ext)
    (pid : Nat) (reg : RegionName) (o : Nat) : Cell Ext :=
  (written r plans p (KernelGrid.atProgram p initial pid) (target p dest pid)).mem reg o

private theorem compatible (r : Rounding) (plans : Plans) (p : Parameters) (n : Nat) (dest : Nat→Nat)
    (unique : ∀ a b, a<n → b<n → target p dest a=target p dest b → a=b) (initial : State Ext) :
    ∀ i j, i<n → j<n → ∀ reg o, Writes p dest i reg o → Writes p dest j reg o →
      value r plans p dest initial i reg o = value r plans p dest initial j reg o := by
  intro i j hi hj reg o wi wj
  have eq : i=j := by
    rcases wi with ⟨ri,g,c,hg,hc,ho⟩ | ⟨ri,g,hg,ho⟩
    · rcases wj with ⟨rj,g',c',hg',hc',ho'⟩ | ⟨rj,g',hg',ho'⟩
      · exact unique i j hi hj (code_slot_injective p _ _ _ _ _ _ hg hg' hc hc' (ho.symm.trans ho'))
      · rw [ri] at rj; contradiction
    · rcases wj with ⟨rj,g',c',hg',hc',ho'⟩ | ⟨rj,g',hg',ho'⟩
      · rw [ri] at rj; contradiction
      · exact unique i j hi hj (scale_slot_injective p _ _ _ _ hg hg' (ho.symm.trans ho'))
  subst j
  rfl

private theorem local_run (r : Rounding) (plans : Plans) (p : Parameters) (n : Nat) (dest : Nat→Nat)
    (covers : p.groups≤p.block) (initial : State Ext)
    (metadata : ∀ pid, pid<n → (initial.mem "D" (pid/p.heads)).read .int=(dest pid:Int))
    (domain : ∀ pid, pid<n → Defined r plans p (KernelGrid.atProgram p initial pid))
    (pid : Nat) (hp : pid<n) (s : State Ext) (same : SameInputs initial s) :
    ∃ t, (inv (model r plans) p pid).run s=some t ∧ SameInputs initial t ∧
      (∀ reg o,Writes p dest pid reg o → t.mem reg o=value r plans p dest initial pid reg o) ∧
      (∀ reg o,¬Writes p dest pid reg o → t.mem reg o=s.mem reg o) := by
  let atS := KernelGrid.atProgram p s pid
  let atI := KernelGrid.atProgram p initial pid
  have hd : (atS.mem "D" (atS.pids 0)).read .int=(dest pid:Int) := by
    simpa [atS,KernelGrid.atProgram] using destination_read p initial s same pid (dest pid) (metadata pid hp)
  have hnum := numerical_same r plans p initial s same pid
  have valid : Defined r plans p atS := by
    unfold Defined
    change ∀ i,(convert (quotient r plans p (KernelGrid.atProgram p s pid) i)).isSome
    rw [hnum.1]
    exact domain pid hp
  obtain ⟨t,ran,hmem⟩ := source_result r plans p atS valid (dest pid) hd
  have hm : t.mem=(written r plans p atS (target p dest pid)).mem := by
    simpa [atS,KernelGrid.atProgram,target] using hmem
  have frame : ∀ reg o,¬Writes p dest pid reg o → t.mem reg o=s.mem reg o := by
    intro reg o miss
    rw [hm]
    apply written_frame
    · by_cases h : reg="O"
      · right; intro g c hg hc eq
        exact miss (.inl ⟨h,g,c,hg,hc,eq⟩)
      · exact .inl h
    · by_cases h : reg="S"
      · right; intro g hg eq
        exact miss (.inr ⟨h,g,hg,eq⟩)
      · exact .inl h
  refine ⟨t,?_,?_,?_,frame⟩
  · rw [Invocation.run,inv_initial]
    exact ran
  · constructor
    · intro i
      rw [frame "K" i (by simp [Writes])]
      exact same.1 i
    · intro i
      rw [frame "D" i (by simp [Writes])]
      exact same.2 i
  · intro reg o hit
    rw [hm]
    rcases hit with ⟨r0,g,c,hg,hc,rfl⟩ | ⟨r0,g,hg,rfl⟩
    · subst reg
      let i : TileIndex [p.block,8] := (⟨g,lt_of_lt_of_le hg covers⟩,⟨c,hc⟩,())
      have live : i.1.val<p.groups := hg
      change (written r plans p atS (target p dest pid)).mem "O"
          (Kernel.codeOffset p (target p dest pid) i.1.val i.2.1.val) =
        (written r plans p atI (target p dest pid)).mem "O" (Kernel.codeOffset p (target p dest pid) i.1.val i.2.1.val)
      rw [written_code _ _ _ _ _ i live,written_code _ _ _ _ _ i live]
      change Cell.mk .int ((convert (quotient r plans p (KernelGrid.atProgram p s pid) i)).getD 0) =
        Cell.mk .int ((convert (quotient r plans p (KernelGrid.atProgram p initial pid) i)).getD 0)
      rw [hnum.1]
    · subst reg
      let i : TileIndex [p.block] := (⟨g,lt_of_lt_of_le hg covers⟩,())
      have live : i.1.val<p.groups := hg
      change (written r plans p atS (target p dest pid)).mem "S" (Kernel.scaleOffset p (target p dest pid) i.1.val) =
        (written r plans p atI (target p dest pid)).mem "S" (Kernel.scaleOffset p (target p dest pid) i.1.val)
      rw [written_scale _ _ _ _ _ i live,written_scale _ _ _ _ _ i live]
      change Cell.mk .real (scale r plans p (KernelGrid.atProgram p s pid) i.1) =
        Cell.mk .real (scale r plans p (KernelGrid.atProgram p initial pid) i.1)
      rw [hnum.2]

private theorem schedule_safe_actual (r : Rounding) (plans : Plans) (p : Parameters) (n : Nat) (dest : Nat→Nat)
    (covers : p.groups≤p.block) (initial : State Ext)
    (metadata : ∀ pid, pid<n → (initial.mem "D" (pid/p.heads)).read .int=(dest pid:Int))
    (domain : ∀ pid, pid<n → Defined r plans p (KernelGrid.atProgram p initial pid))
    (vals : (IO.FP.io p n dest).Inputs) (bounds : RegionName→Nat)
    (hb : (IO.FP.io p n dest).InBounds bounds vals)
    (ids : List Nat) (valid : ∀ pid∈ids,pid<n) (s : State Ext) (same : SameInputs initial s) :
    ScheduleSafe bounds (ids.map (inv (model r plans) p)) s := by
  induction ids generalizing s with
  | nil=>trivial
  | cons pid ids ih=>
    have hp := valid pid (by simp)
    let atS := KernelGrid.atProgram p s pid
    have hd := destination_read p initial s same pid (dest pid) (metadata pid hp)
    have hnum := numerical_same r plans p initial s same pid
    have defd : Defined r plans p atS := by
      unfold Defined
      change ∀ i,(convert (quotient r plans p (KernelGrid.atProgram p s pid) i)).isSome
      rw [hnum.1]
      exact domain pid hp
    have pos : pid/p.heads*p.heads+pid%p.heads=pid := by
      simpa only [Nat.mul_comm,Nat.add_comm] using Nat.mod_add_div pid p.heads
    constructor
    · rw [Invocation.Safe,inv_initial]
      change TraceSafe (model r plans) bounds (kernel p) atS
      apply source_safe r plans p atS defd bounds (dest pid)
      · simpa [atS,KernelGrid.atProgram] using hd
      · exact hb.2.1 (1:Fin 2) (⟨pid,hp⟩,()) trivial
      · intro g c hg hc
        simpa [atS,KernelGrid.atProgram,pos] using hb.2.1 (0:Fin 2) (⟨pid,hp⟩,⟨g,hg⟩,⟨c,hc⟩,()) trivial
      · intro g c hg hc
        exact hb.2.2.1 (0:Fin 2) (⟨pid,hp⟩,⟨g,hg⟩,⟨c,hc⟩,()) trivial
      · intro g hg
        exact hb.2.2.1 (1:Fin 2) (⟨pid,hp⟩,⟨g,hg⟩,()) trivial
    · intro next rn
      obtain ⟨t,run,keep,_,_⟩ := local_run r plans p n dest covers initial metadata domain pid hp s same
      rw [run] at rn
      cases rn
      exact ih (fun q hq=>valid q (by simp [hq])) _ keep

def ConversionDomain (p : Parameters) (n : Nat) (dest : Nat→Nat) : Prop :=
  ∀ r, AdmitsTable r → ∀ plans vals, IO.FP.admissible p n dest vals →
    StandardInputs (IO.FP.io p n dest) vals →
    ∀ s, (IO.FP.io p n dest).InputCells vals s →
    ∀ pid, pid<n → Defined r plans p (KernelGrid.atProgram p s pid)

theorem equivalence_of_defined (p : Parameters) (n : Nat) (dest : Nat→Nat) (R : Rules)
    (domain : ConversionDomain p n dest) : original p n dest ≡[R] candidate p n dest := by
  apply RoundedKernelPair.of_equivalent R (p := original p n dest) (q := candidate p n dest) rfl
  intro r ok plans vals adm std bounds inside initial cells xs hxs ys hys
  have binding : (PublicIO.sourceIO ops p n dest).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have reads := PublicIO.input_reads ops p n dest vals adm.2.2 initial binding
  have metadata := reads.destination
  have defd := domain r ok plans vals adm std initial cells
  obtain ⟨l,lp,le⟩:=serial p n (kernel p) xs hxs
  obtain ⟨rr,rp,re⟩:=serial p n (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads) ys hys
  have ls : runs xs r plans=l.map (inv (model r plans) p) := by
    rw [runs_eq_runsOn,le]
    simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runs ys r plans=rr.map (cand (model r plans) p) := by
    rw [runs_eq_runsOn,re]
    simp [runsOn,List.map_map,Function.comp_def,cand]
  have valid (ids : List Nat) (perm : ids.Perm (List.range n)) : ∀ pid∈ids,pid<n :=
    fun pid hp=>List.mem_range.mp (perm.mem_iff.mp hp)
  have actual (ids : List Nat) (perm : ids.Perm (List.range n)) :=
    schedule_writes (inv (model r plans) p) (fun pid=>pid<n) (SameInputs initial)
      (Writes p dest) (value r plans p dest initial) (compatible r plans p n dest adm.2.1 initial)
      (local_run r plans p n dest adm.1 initial metadata defd) ids (valid ids perm)
      initial ⟨fun _=>rfl,fun _=>rfl⟩
  obtain ⟨a,ar,_,aw,af⟩:=actual l lp
  obtain ⟨b,br,_,bw,bf⟩:=actual rr rp
  have safe (ids : List Nat) (perm : ids.Perm (List.range n)) :=
    schedule_safe_actual r plans p n dest adm.1 initial metadata defd vals bounds inside ids (valid ids perm)
      initial ⟨fun _=>rfl,fun _=>rfl⟩
  have cg := schedule_congruence (inv (model r plans) p) (cand (model r plans) p)
    (fun pid s=>by
      rw [Invocation.run,Invocation.run,inv_initial,cand_initial]
      exact (same_execution r plans p _).symm)
    (fun pid s bnd=>by
      rw [Invocation.Safe,Invocation.Safe,inv_initial,cand_initial]
      exact (same_safety r plans p bnd _).symm) rr initial
  have frame (ids : List Nat) (perm : ids.Perm (List.range n)) (t : State Ext)
      (h : ∀ reg o,(∀ pid∈ids,¬Writes p dest pid reg o)→t.mem reg o=initial.mem reg o) :
      (IO.FP.io p n dest).Frame vals initial t := by
    intro reg o outside
    apply h
    intro pid member hit
    have hp := valid ids perm pid member
    rcases hit with ⟨eq,g,c,hg,hc,addr⟩ | ⟨eq,g,hg,addr⟩
    · exact (outside.1 (0:Fin 2) (⟨pid,hp⟩,⟨g,hg⟩,⟨c,hc⟩,()) trivial).resolve_left
        (not_not.mpr eq) addr
    · exact (outside.1 (1:Fin 2) (⟨pid,hp⟩,⟨g,hg⟩,()) trivial).resolve_left
        (not_not.mpr eq) addr
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lp a af,frame rr rp b bf⟩
  · rw [ls]; exact safe l lp
  · rw [rs]; exact (cg.2 bounds).mp (safe rr rp)
  · rw [ls]; exact ar
  · rw [rs,←cg.1]; exact br
  · intro out
    refine Fin.cases ?_ (Fin.cases ?_ (fun i=>i.elim0)) out
    · intro j active
      let o := Kernel.codeOffset p (target p dest j.1.val) j.2.1.val j.2.2.1.val
      have live : Writes p dest j.1.val "O" o := .inl ⟨rfl,_,_,j.2.1.isLt,j.2.2.1.isLt,rfl⟩
      change mapCell id (a.mem "O" o)=mapCell id (b.mem "O" o)
      rw [aw _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ _ live,
          bw _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ _ live]
    · intro j active
      let o := Kernel.scaleOffset p (target p dest j.1.val) j.2.1.val
      have live : Writes p dest j.1.val "S" o := .inr ⟨rfl,_,j.2.1.isLt,rfl⟩
      change mapCell id (a.mem "S" o)=mapCell id (b.mem "S" o)
      rw [aw _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ _ live,
          bw _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ _ live]

#axiomsClean local_run
#axiomsClean schedule_safe_actual
#axiomsClean equivalence_of_defined
#axiomsClean same_schedule
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
