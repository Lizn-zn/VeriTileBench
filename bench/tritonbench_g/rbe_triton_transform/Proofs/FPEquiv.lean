import bench.tritonbench_g.rbe_triton_transform.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RbeTritonTransform Runtime
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 32000

private theorem hit_unique (r : Request) (q q' : Runtime.Program) (o : Nat)
    (h : Hits r q o) (h' : Hits r q' o) : q=q' := by
  obtain ⟨i,im,ha,eq⟩ := h
  obtain ⟨i',im',ha',eq'⟩ := h'
  obtain ⟨hb,hr,hc⟩ := offset_injective r ha.2.1 ha.2.2 ha'.2.1 ha'.2.2 (eq.symm.trans eq')
  have pos : 0<parts r := by
    have cover := parts_cover r
    have hcol := ha.2.2
    omega
  have rd (q : Runtime.Program) (i : Lane) (im : Bool) :
      row r (location q i im)/2 = q.2/parts r := by
    change (q.2/parts r*2+i.1.val)/2 = _
    rw [Nat.add_comm,Nat.add_mul_div_right _ _ (by decide : 0<2),Nat.div_eq_of_lt i.1.isLt,Nat.zero_add]
  have cd (q : Runtime.Program) (i : Lane) (im : Bool) :
      column r (location q i im)/1024 = q.2%parts r := by
    change (q.2%parts r*1024+i.2.1.val*2+(if im then 1 else 0))/1024 = _
    have lane : i.2.1.val*2+(if im then 1 else 0)<1024 := by
      have hi := i.2.1.isLt
      cases im <;> simp <;> omega
    rw [Nat.add_assoc,Nat.add_comm,Nat.add_mul_div_right _ _ (by decide : 0<1024),Nat.div_eq_of_lt lane,Nat.zero_add]
  have dr := congrArg (fun n=>n/2) hr
  have dc := congrArg (fun n=>n/1024) hc
  dsimp only at dr dc
  rw [rd,rd] at dr
  rw [cd,cd] at dc
  apply Prod.ext (show q.1=q'.1 from hb)
  calc q.2 = q.2%parts r+parts r*(q.2/parts r) := (Nat.mod_add_div _ _).symm
       _ = q'.2%parts r+parts r*(q'.2/parts r) := by rw [dr,dc]
       _ = q'.2 := Nat.mod_add_div _ _

private def prog (q : Runtime.Program) : LaunchProgram :=
  programOf (job default q)
private theorem serialized (r : Request) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs k r)] order) :
    ∃ ids : List Runtime.Program, ids.Perm (Runtime.programs r) ∧ order=ids.map (fun i=>(k,prog i)) := by
  exact serialization_mapped k (Runtime.programs r) prog (fun p=>(p.pids 0,p.pids 1))
    (fun i=>by cases i; rfl) order (by
      simpa [KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,job,prog,programOf] using h)

private def actualJob (M : Algebra Ext) (r : Request) (X Y : RegionName) (q : Runtime.Program) : Invocation Ext :=
  (prog q).on (source (parameters r X Y)) M

private def writes (r : Request) (Y : RegionName) (q : Runtime.Program) (region : RegionName) (o : Nat) : Prop :=
  region=Y ∧ Hits r q o
private def cell (M : Algebra Ext) (r : Request) (X Y : RegionName) (initial : State Ext)
    (q : Runtime.Program) (_ : RegionName) (o : Nat) : Cell Ext := by
  classical
  exact if h : Hits r q o then
    let i := Classical.choose h
    let im := Classical.choose (Classical.choose_spec h)
    Cell.mk .fp32 (Source.value M (parameters r X Y) (setup initial q) im i)
    else Cell.mk .fp32 (.fin 0)

private theorem localRun (M : Algebra Ext) (r : Request) (X Y : RegionName) (different : X≠Y) (initial : State Ext)
    (q : Runtime.Program) (valid : q∈Runtime.programs r) (s : State Ext)
    (read : ∀ o,s.mem X o=initial.mem X o) :
    ∃ t, (actualJob M r X Y q).run s=some t ∧ (∀ o,t.mem X o=initial.mem X o) ∧
      (∀ reg o,writes r Y q reg o → t.mem reg o=cell M r X Y initial q reg o) ∧
      (∀ reg o,¬writes r Y q reg o → t.mem reg o=s.mem reg o) := by
  have hq : q.1<r.batches := (mem_programs r q).mp valid |>.1
  have initEq : (actualJob M r X Y q).initial s=setup s q := rfl
  obtain ⟨t,ran,mem⟩ := Actual.complete M (parameters r X Y) (setup s q)
  have frame (reg : RegionName) (o : Nat) (outside : ¬writes r Y q reg o) : t.mem reg o=s.mem reg o := by
    rw [mem]
    apply Source.written_frame
    by_cases same : reg=Y
    · right
      intro im i hi eq
      apply outside
      refine ⟨same,i,im,?_,?_⟩
      · refine ⟨hq,hi.1,?_⟩
        cases im <;> simpa [Source.active,column,Source.column,Source.row,setup,location,
          row,evenColumn,program,lane,imaginary,parameters,Source.parts,parts,Nat.add_comm] using hi.2
      · exact eq.trans (source_offset r X Y s (location q i im)).2
    · exact Or.inl same
  refine ⟨t,?_,fun o=>(frame X o (fun h=>different h.1)).trans (read o),?_,frame⟩
  · change exec M (source (parameters r X Y)) (setup s q)=some t
    exact ran
  · intro reg o hw
    obtain ⟨rEq,hit⟩ := hw
    subst reg
    unfold cell
    rw [dif_pos hit]
    let i := Classical.choose hit
    let im := Classical.choose (Classical.choose_spec hit)
    have h := Classical.choose_spec (Classical.choose_spec hit)
    have v := Source.written_readback M (parameters r X Y) (setup s q)
      (source_apart r X Y (setup s q)) im i (source_active r X Y s (location q i im) h.1)
    have off : Source.outputOffset (parameters r X Y) (setup s q) im i=o :=
      ((source_offset r X Y (setup s q) (location q i im)).2).trans h.2.symm
    rw [off] at v
    rw [mem]
    change (Source.written M (parameters r X Y) (setup s q)).mem Y o = _
    rw [v]
    change Cell.mk .fp32 (Source.value M (parameters r X Y) (setup s q) im i) =
      Cell.mk .fp32 (Source.value M (parameters r X Y) (setup initial q) im i)
    congr 1
    simp [Source.value,Source.component,Source.phase,Source.active,Source.inputOffset,Source.row,Source.column,setup,read]

private theorem run_grid (M : Algebra Ext) (r : Request) (X Y : RegionName) (different : X≠Y)
    (ids : List Runtime.Program) (perm : ids.Perm (Runtime.programs r)) (initial : State Ext) :
    ∃ t,runSchedule (ids.map (actualJob M r X Y)) initial=some t ∧
      (∀ q∈Runtime.programs r, ∀ reg o, writes r Y q reg o → t.mem reg o=cell M r X Y initial q reg o) ∧
      (∀ reg o,(∀ q∈Runtime.programs r,¬writes r Y q reg o) → t.mem reg o=initial.mem reg o) := by
  obtain ⟨t,ran,_,value,frame⟩ := schedule_writes (actualJob M r X Y)
    (fun q=>q∈Runtime.programs r) (fun s=>∀ o,s.mem X o=initial.mem X o)
    (writes r Y) (cell M r X Y initial)
    (fun q q' _ _ reg o w w'=> congrArg (fun id=>cell M r X Y initial id reg o) (hit_unique r q q' o w.2 w'.2))
    (localRun M r X Y different initial) ids (fun q h=>perm.mem_iff.mp h) initial (fun _=>rfl)
  exact ⟨t,ran,fun q h=>value q (perm.mem_iff.mpr h),fun reg o outside=>frame reg o (fun q h=>outside q (perm.mem_iff.mp h))⟩

private theorem grid_safe (M : Algebra Ext) (r : Request) (X Y : RegionName)
    (ids : List Runtime.Program) (valid : ∀ q∈ids,q.1<r.batches)
    (bounds : RegionName → Nat) (s : State Ext)
    (hin : ∀ i,i<r.size → i<bounds X) (hout : ∀ i,i<r.size → i<bounds Y) :
    ScheduleSafe bounds (ids.map (actualJob M r X Y)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons q qs ih =>
    refine ⟨?_,fun t _=>ih (fun p hp=>valid p (by simp [hp])) t⟩
    change TraceSafe M bounds (Selected.source (parameters r X Y)) (setup s q)
    apply AccessSafety.source
    · intro im i active
      have h : Source.row (parameters r X Y) (setup s q) i<r.rows ∧
          Source.column (parameters r X Y) (setup s q) i+(if im then 1 else 0)<r.columns := by
        cases im <;> simpa [Source.active,parameters,Nat.add_comm] using active
      have within := offset_lt r q.1 _ _ (valid q (by simp)) h.1 h.2
      apply hin
      convert within using 1 <;> simp [Source.inputOffset,parameters,setup,Request.offset] <;> ring
    · intro im i active
      have h : Source.row (parameters r X Y) (setup s q) i<r.rows ∧
          Source.column (parameters r X Y) (setup s q) i+(if im then 1 else 0)<r.columns := by
        cases im <;> simpa [Source.active,parameters,Nat.add_comm] using active
      have within := offset_lt r q.1 _ _ (valid q (by simp)) h.1 h.2
      apply hout
      convert within using 1 <;> simp [Source.outputOffset,parameters,setup,Request.offset] <;> ring

specification equivalence (r : Request) (X Y : RegionName) (R : Rules) : original r X Y ≡[R] candidate r X Y := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original r X Y) (candidate r X Y) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨l,lp,le⟩ := serialized r (source (parameters r X Y)) (xs vals) (hxs vals)
  obtain ⟨u,up,ue⟩ := serialized r (maskReuse (parameters r X Y)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (actualJob M r X Y) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,actualJob]
  have us : runsOn (ys vals) M=u.map (fun q=>(prog q).on (maskReuse (parameters r X Y)) M) := by
    rw [ue]; simp [runsOn,List.map_map,Function.comp_def]
  have safe (ids : List Runtime.Program) (perm : ids.Perm (Runtime.programs r)) :=
    grid_safe M r X Y ids (fun q h=>(mem_programs r q).mp (perm.mem_iff.mp h) |>.1) bounds initial
      (fun i hi=>inb.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial) (fun i hi=>inb.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial)
  have con := schedule_congruence (actualJob M r X Y) (fun q=>(prog q).on (maskReuse (parameters r X Y)) M)
    (fun q s=>(Pair.kernel_run M (parameters r X Y) ((actualJob M r X Y q).initial s)).symm)
    (fun q s b=>(Pair.kernel_safe M (parameters r X Y) b ((actualJob M r X Y q).initial s)).symm) u initial
  obtain ⟨a,ha,va,fa⟩ := run_grid M r X Y dom.1 l lp initial
  obtain ⟨b,hb,vb,fb⟩ := run_grid M r X Y dom.1 u up initial
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact safe l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [us]; exact (con.2 bounds).mp (safe u up)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [us]; exact con.1.symm.trans hb
  · intro o j active
    have oz : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    obtain ⟨bb,rr,cc,eq⟩ := IOCorrectness.coordinates_valid r j.1.val j.1.isLt
    obtain ⟨loc,hl,act,hb,hr,hc⟩ := coverage r _ _ _ bb rr cc
    let q : Runtime.Program := (batch loc,program loc)
    have mq : q∈Runtime.programs r := (mem_programs r q).mpr ((mem_schedule r loc).mp hl)
    have hit : Hits r q j.1.val := by
      refine ⟨lane loc,imaginary loc,?_,?_⟩
      · exact act
      · change j.1.val=r.offset (batch loc) (row r loc) (column r loc)
        rw [hb,hr,hc,eq]
    change mapCell id (a.mem Y j.1.val)=mapCell id (b.mem Y j.1.val)
    rw [va q mq Y _ ⟨rfl,hit⟩,vb q mq Y _ ⟨rfl,hit⟩]
  · intro reg o outside
    apply fa
    intro q mq h
    obtain ⟨eq,i,im,act,off⟩ := h
    have bound := offset_lt r _ _ _ act.1 act.2.1 act.2.2
    have miss := outside.1 (0 : Fin 1) (⟨o,by omega⟩,()) trivial
    exact (miss.resolve_left (by simpa using eq)) rfl
  · intro reg o outside
    apply fb
    intro q mq h
    obtain ⟨eq,i,im,act,off⟩ := h
    have bound := offset_lt r _ _ _ act.1 act.2.1 act.2.2
    have miss := outside.1 (0 : Fin 1) (⟨o,by omega⟩,()) trivial
    exact (miss.resolve_left (by simpa using eq)) rfl

private def witnessRequest : Request := ⟨1,1,1,0⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessRequest "X" "Y").Inputs,
      IO.FP.admissible witnessRequest "X" "Y" vals ∧ StandardInputs (IO.FP.io witnessRequest "X" "Y") vals ∧
      ∃ bounds s, (IO.FP.io witnessRequest "X" "Y").InBounds bounds vals ∧ (IO.FP.io witnessRequest "X" "Y").InputCells vals s := by
  let io := IO.FP.io witnessRequest "X" "Y"
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (reg : RegionName) := if reg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,(show ("X" : RegionName) ≠ "Y" by decide),?_,bounds,s,?_,?_⟩
  · intro i j active
    have hi : i=(0 : Fin 1) := Fin.eq_zero i
    subst i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun reg h=>if_neg h,?_,?_,?_⟩
    · intro i j active; have hi : i=(0 : Fin 1) := Fin.eq_zero i; subst i
      change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; have hi : i=(0 : Fin 1) := Fin.eq_zero i; subst i
      change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; have hi : i=(0 : Fin 1) := Fin.eq_zero i; subst i; rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP
