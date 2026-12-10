import bench.tritonbench_g.masked_select.FPEquiv
import bench.tritonbench_g.masked_select.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MaskedSelect.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MaskedSelect TypedCopy Whole StableSelection
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory masked_readback_active)
open scoped VeriTile.Spec
noncomputable section
open Classical
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private def loadedActual (rest : Algebra Ext) (p : Parameters) (s : State Ext)
    (i : TileIndex [p.width]) : Cell Ext :=
  .mk .real (rest.fp32Load ((s.mem p.input (inputOffset p s i)).read .real))

private def copiedActual (rest : Algebra Ext) (p : Parameters) (s : State Ext) : State Ext :=
  (TileShape.allIndices [p.width]).foldl (fun t i =>
    if TypedCopy.active p s i then t.write p.output (outputOffset p s i) (loadedActual rest p s i) else t) s

private def execActual (rest : Algebra Ext) (p : Parameters) (s : State Ext) :
    {t : State Ext // FP.Structural.exec rest (kernel p) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [kernel,Whole.kernel,TypedCopy.source,VeriTile.Bench.Repairs.MaskedSelect.masked_select_kernel,
    FP.Structural.exec,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,
    FP.Structural.evalOffsets,FP.Structural.store,FP.Structural.numeric,FP.Structural.bop,
    FP.Structural.natLt,ComputeDType.eraseDType,FP.Structural.ofFloat,FP.Structural.toFloat,Region.cast,Option.bind]
  all_goals rfl

private theorem execution_memory (rest : Algebra Ext) (p : Parameters) (s : State Ext) :
    (execActual rest p s).val.mem=(copiedActual rest p s).mem := by
  simp +contextual [execActual,copiedActual,State.masked_scatter_memory,loadedActual,
    TypedCopy.active,inputOffset,outputOffset,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,and_assoc,and_left_comm,and_comm]

private theorem typed_readback (rest : Algebra Ext) (p : Parameters)
    (s : State Ext) (i : TileIndex [p.width]) (hi : TypedCopy.active p s i)
    (hinj : ∀ a b,TypedCopy.active p s a → TypedCopy.active p s b → outputOffset p s a=outputOffset p s b → a=b)
    (value : Ext) (htyped : s.mem p.input (inputOffset p s i)=.mk .real value) :
    (execActual rest p s).val.mem p.output (outputOffset p s i)=.mk .real (rest.fp32Load value) := by
  rw [execution_memory]
  have read := State.masked_readback_active p.output (outputOffset p s) (loadedActual rest p s) (TypedCopy.active p s) s i hi hinj
  rw [loadedActual,htyped,Cell.read_same] at read
  exact read

private theorem frame (rest : Algebra Ext) (p : Parameters) (s : State Ext) (r : RegionName) (o : Nat)
    (hmiss : r ≠ p.output ∨ ∀ i : TileIndex [p.width], TypedCopy.active p s i → o≠outputOffset p s i) :
    (execActual rest p s).val.mem r o=s.mem r o := by
  rw [execution_memory]
  apply State.masked_scatter_frame
  exact hmiss.imp id (fun h i _ => h i)
private def actualStep (rest : Algebra Ext) (p : Parameters)
    (pid : Nat) (s : State Ext) : State Ext :=
  (execActual rest p (bindProgram p s pid)).val

private def actualGrid (rest : Algebra Ext) (p : Parameters) :
    List Nat → State Ext → State Ext
  | [], s => s
  | pid :: jobs, s => actualGrid rest p jobs (actualStep rest p pid s)

private def actualRunGrid (rest : Algebra Ext) (p : Parameters) : List Nat → State Ext → Option (State Ext)
  | [],s => some s
  | pid::jobs,s => do
    let next ← FP.Structural.exec rest (kernel p) (bindProgram p s pid)
    actualRunGrid rest p jobs next

private theorem actualRunGrid_value (rest : Algebra Ext) (p : Parameters)
    (jobs : List Nat) (s : State Ext) : actualRunGrid rest p jobs s = some (actualGrid rest p jobs s) := by
  induction jobs generalizing s with
  | nil => rfl
  | cons pid jobs ih =>
    unfold actualRunGrid
    rw [(execActual rest p (bindProgram p s pid)).property]
    exact ih _

private theorem actualStepReads (rest : Algebra Ext) (p : Parameters)
    (pid : Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (sep : Separate p) :
    Reads p (actualStep rest p pid s) input mask := by
  constructor
  · intro i hi
    rw [actualStep, frame rest p _ p.input i (Or.inl sep.1)]
    exact h.payload i hi
  · intro i hi
    rw [actualStep, frame rest p _ p.selection.cast i (Or.inl sep.2.1)]
    exact h.selection i hi
  · intro i hi
    rw [actualStep, frame rest p _ p.prefixSum.cast i (Or.inl sep.2.2)]
    exact h.cumulative i hi

private theorem actualStepSelected (rest : Algebra Ext) (p : Parameters)
    (pid : Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (hwidth : 0 < p.width)
    (i : Nat) (hi : i < p.size) (hm : mask i = Bool.true) :
    (actualStep rest p pid s).mem p.output (count mask i) =
      if i / p.width = pid then .mk .real (rest.fp32Load (input i)) else s.mem p.output (count mask i) := by
  have hr := reads_bind p s pid input mask h
  by_cases hp : i / p.width = pid
  · rw [if_pos hp]
    let lane : TileIndex [p.width] := (⟨i % p.width, Nat.mod_lt i hwidth⟩, PUnit.unit)
    have hoff : inputOffset p (bindProgram p s pid) lane = i := by
      simp only [inputOffset, bindProgram, ↓reduceIte, lane]
      rw [← hp, Nat.mul_comm, Nat.div_add_mod]
    have ha : TypedCopy.active p (bindProgram p s pid) lane := by
      rw [active_iff p _ input mask hr, hoff]
      exact ⟨hm, hi⟩
    have hout := offset_selected p _ input mask hr lane ha
    rw [hoff] at hout
    rw [actualStep, ← hout, typed_readback rest p _ lane ha
      (prefix_injective p _ input mask hr) (input i) (by simpa [hoff] using hr.payload i hi)]
  · rw [if_neg hp]
    apply frame rest p (bindProgram p s pid) p.output (count mask i)
    right
    intro lane ha heq
    have hl := (active_iff p _ input mask hr lane).mp ha
    rw [offset_selected p _ input mask hr lane ha] at heq
    have hid := selected_injective mask hm hl.1 heq
    have own := lane_owner p s pid hwidth lane
    rw [← hid] at own
    exact hp own

private theorem actualStepFrame (rest : Algebra Ext) (p : Parameters)
    (pid : Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (r : RegionName) (o : Nat)
    (outside : r ≠ p.output ∨ count mask p.size ≤ o) :
    (actualStep rest p pid s).mem r o = s.mem r o := by
  apply frame rest p (bindProgram p s pid) r o
  rcases outside with hr | ho
  · exact Or.inl hr
  · right
    intro lane ha
    have hreads := reads_bind p s pid input mask h
    have hi := (active_iff p _ input mask hreads lane).mp ha
    rw [offset_selected p _ input mask hreads lane ha]
    have := selected_strict mask hi.1 hi.2
    omega

private theorem actualGridReads (rest : Algebra Ext) (p : Parameters)
    (jobs : List Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (sep : Separate p) :
    Reads p (actualGrid rest p jobs s) input mask := by
  induction jobs generalizing s with
  | nil => exact h
  | cons pid jobs ih => exact ih _ (actualStepReads rest p pid s input mask h sep)

private theorem actualGridSelected (rest : Algebra Ext) (p : Parameters)
    (jobs : List Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (sep : Separate p) (hwidth : 0 < p.width)
    (i : Nat) (hi : i < p.size) (hm : mask i = Bool.true) :
    (actualGrid rest p jobs s).mem p.output (count mask i) =
      if i / p.width ∈ jobs then .mk .real (rest.fp32Load (input i)) else s.mem p.output (count mask i) := by
  induction jobs generalizing s with
  | nil => simp [actualGrid]
  | cons pid jobs ih =>
    rw [actualGrid, ih _ (actualStepReads rest p pid s input mask h sep)]
    rw [actualStepSelected rest p pid s input mask h hwidth i hi hm]
    by_cases ht : i / p.width ∈ jobs <;> by_cases hh : i / p.width = pid <;> simp [ht, hh]

private theorem actualGridFrame (rest : Algebra Ext) (p : Parameters)
    (jobs : List Nat) (s : State Ext) (input : Nat → Ext) (mask : Nat → Bool)
    (h : Reads p s input mask) (sep : Separate p) (r : RegionName) (o : Nat)
    (outside : r ≠ p.output ∨ count mask p.size ≤ o) :
    (actualGrid rest p jobs s).mem r o = s.mem r o := by
  induction jobs generalizing s with
  | nil => rfl
  | cons pid jobs ih =>
    rw [actualGrid, ih _ (actualStepReads rest p pid s input mask h sep)]
    exact actualStepFrame rest p pid s input mask h r o outside

private theorem source_safe (rest : Algebra Ext) (p : Parameters)
    (s : State Ext) (bounds : RegionName → Nat)
    (input : ∀ i, i < p.size → i < bounds p.input)
    (selection : ∀ i, i < p.size → i < bounds p.selection.cast)
    (cumulative : ∀ i, i < p.size → i < bounds p.prefixSum.cast)
    (output : ∀ j : TileIndex [p.width], TypedCopy.active p s j →
      outputOffset p s j < bounds p.output) :
    FP.Structural.TraceSafe rest bounds (kernel p) s := by
  simp [FP.Structural.TraceSafe, kernel, Whole.kernel, TypedCopy.source,
    VeriTile.Bench.Repairs.MaskedSelect.masked_select_kernel,
    ComputeKernel.surfaceBody, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold,
    Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
    Safety.maskActive_unfold, step, FP.Structural.evalExpr, evalComputeOp,
    evalOp_unfold, evalOffsets, evalDeltas, store, Option.bind,
    ComputeDType.eraseDType, numeric, numericLt, bop, natLt,
    ofFloat, toFloat, Region.cast, State.setReg]
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro j hj; exact input _ hj
  · intro j hj; exact selection _ hj
  · intro j hj; exact cumulative _ hj
  · intro j hs hn _
    simpa [outputOffset, inputOffset, hs] using output (j, PUnit.unit) ⟨hn, hs⟩


private def actualLaunch (A : Algebra Ext) (p : Parameters) (pid : Nat) : Invocation Ext :=
  {IO.launch A p pid with backend := A}
private theorem schedule_safe (rest : Algebra Ext) (p : Parameters)
    (jobs : List Nat) (input : Nat → Ext) (mask : Nat → Bool)
    (sep : KernelSeparate p) (bounds : RegionName → Nat)
    (hinput : ∀ i, i < p.size → i < bounds p.input)
    (hselection : ∀ i, i < p.size → i < bounds p.selection.cast)
    (hprefix : ∀ i, i < p.size → i < bounds p.prefixSum.cast)
    (houtput : ∀ i, i < count mask p.size → i < bounds p.output)
    (s : State Ext) (reads : KernelInputs p s input mask) :
    ScheduleSafe bounds (jobs.map (actualLaunch rest p)) s := by
  induction jobs generalizing s with
  | nil => trivial
  | cons pid jobs ih =>
    constructor
    · change FP.Structural.TraceSafe rest bounds (kernel p) (bindProgram p s pid)
      apply source_safe _ p _ bounds hinput hselection hprefix
      intro j active
      have pinned := reads_bind p s pid input mask reads
      rw [offset_selected p _ input mask pinned j active]
      have chosen := (active_iff p _ input mask pinned j).mp active
      exact houtput _ (selected_strict mask chosen.1 chosen.2)
    · intro after ran
      have actual : (actualLaunch rest p pid).run s = some (actualStep rest p pid s) :=
        (execActual rest p (bindProgram p s pid)).property
      rw [actual] at ran
      cases ran
      exact ih _ (actualStepReads _ p pid s input mask reads sep)


private theorem schedule_run (A : Algebra Ext) (p : Parameters) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (actualLaunch A p)) s=actualRunGrid A p ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons pid ids ih =>
    simp only [List.map_cons,runSchedule,actualRunGrid]
    change (FP.Structural.exec A (kernel p) (bindProgram p s pid)).bind _=_
    congr 1
    funext t
    exact ih t

private def prog (p : Parameters) (config : Config) (pid : Nat) : LaunchProgram := programOf (IO.launch Exact.back {p with width := config.width} pid)
private theorem serialized (p : Parameters) (config : Config) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations (kernel {p with width := config.width}) (IO.schedule Exact.back p config)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (grid p.size config.width)) ∧ order=ids.map (fun i=>(kernel {p with width := config.width},prog p config i)) := by
  exact serialization_mapped _ (List.range (grid p.size config.width)) (prog p config) (fun g=>g.pids 0)
    (fun i=>rfl) order (by simpa [KernelLaunch.ofInvocations,IO.schedule,prog,List.map_map] using h)

specification equivalence (p : Parameters) (left right : Config) (R : Rules) : original p left right ≡[R] candidate p left right := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original p left right) (candidate p left right) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized p left (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p right (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (actualLaunch A {p with width := left.width}) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,actualLaunch,IO.launch]
  have rs : runsOn (ys vals) A=r.map (actualLaunch A {p with width := right.width}) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,actualLaunch,IO.launch]
  obtain ⟨hl,hr,sep,prefixes⟩ := dom.1
  have reads := PublicIO.input_cells Exact.back p left vals prefixes initial cells
  have bio : (IO.selectionIO Exact.back p left).InBounds bounds vals := bounded
  have hs (config : Config) (ids : List Nat) :
      ScheduleSafe bounds (ids.map (actualLaunch A {p with width := config.width})) initial := by
    apply schedule_safe A {p with width := config.width} ids (IO.payload vals) (IO.mask vals) sep bounds
    · intro i hi; exact bio.2.1 (0 : Fin 3) (⟨i,hi⟩,()) trivial
    · intro i hi; exact bio.2.1 (1 : Fin 3) (⟨i,hi⟩,()) trivial
    · intro i hi; exact bio.2.1 (2 : Fin 3) (⟨i,hi⟩,()) trivial
    · intro i hi; exact bio.2.2.1 (0 : Fin 1) (⟨i,lt_of_lt_of_le hi (count_le (IO.mask vals) p.size)⟩,()) hi
    · exact ⟨reads.payload,reads.selection,reads.cumulative⟩
  let a := actualGrid A {p with width := left.width} l initial
  let b := actualGrid A {p with width := right.width} r initial
  have frame' (config : Config) (ids : List Nat) :
      (IO.FP.io p left right).Frame vals initial (actualGrid A {p with width := config.width} ids initial) := by
    apply PublicIO.frame_of_result Exact.back p left vals initial _ _
    exact actualGridFrame A {p with width := config.width} ids initial _ _ ⟨reads.payload,reads.selection,reads.cumulative⟩ sep
  have value (config : Config) (ids : List Nat) (chosen : config∈configs) (perm : ids.Perm (List.range (grid p.size config.width)))
      (i : Nat) (hi : i<p.size) (hm : IO.mask vals i=Bool.true) :
      (actualGrid A {p with width := config.width} ids initial).mem p.output (count (IO.mask vals) i)=.mk .real (A.fp32Load (IO.payload vals i)) := by
    have pos := config_width_pos config chosen
    rw [actualGridSelected A {p with width:=config.width} ids initial _ _ ⟨reads.payload,reads.selection,reads.cumulative⟩ sep pos i hi hm]
    exact if_pos (perm.mem_iff.mpr (List.mem_range.mpr (grid_covers p.size config.width i pos hi)))
  refine ⟨?_,?_,a,b,?_,?_,?_,frame' left l,frame' right r⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact hs left l
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact hs right r
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls,schedule_run]; exact actualRunGrid_value A _ l initial
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs,schedule_run]; exact actualRunGrid_value A _ r initial
  · intro o j active; change Fin 1 at o; fin_cases o
    change j.1.val<count (IO.mask vals) p.size at active
    obtain ⟨i,hi,hm,he⟩ := selected_surjective (IO.mask vals) active
    change mapCell id (a.mem p.output j.1.val)=mapCell id (b.mem p.output j.1.val)
    rw [←he]
    exact congrArg (mapCell id) ((value left l hl lp i hi hm).trans (value right r hr rp i hi hm).symm)


private def witnessP : Parameters := ⟨"I","O",⟨"S"⟩,⟨"P"⟩,1,256⟩
private def witnessC : Config := ⟨256,4⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessP witnessC witnessC).Inputs,
      IO.FP.admissible witnessP witnessC witnessC vals ∧ StandardInputs (IO.FP.io witnessP witnessC witnessC) vals ∧
      ∃ bounds s, (IO.FP.io witnessP witnessC witnessC).InBounds bounds vals ∧
        (IO.FP.io witnessP witnessC witnessC).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessP witnessC witnessC).Inputs := fun i _ => defaultValue (IO.FP.io witnessP witnessC witnessC).inputs[i].dtype
  let s : State Ext :=
    {mem := fun r _=>if r="S" then Cell.mk .bool Bool.false else if r="P" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
     regs := fun _ _ _=>none
     pids := fun _=>0
     numPids := fun _=>1
     undef := fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io witnessP witnessC witnessC).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,by decide,?_,?_⟩
    · simp [KernelSeparate,Whole.Separate,witnessP,Region.cast]
    · intro i
      change Fin 1 at i
      fin_cases i
      rfl
  · intro i j _; change Fin 3 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j active; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MaskedSelect.RoundedFP
