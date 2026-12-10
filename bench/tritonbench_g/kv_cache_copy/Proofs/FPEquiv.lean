import bench.tritonbench_g.kv_cache_copy.FPEquiv
import bench.tritonbench_g.kv_cache_copy.Proofs.KernelSafety
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source KernelFP
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
private theorem candidate_body_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (bounds : RegionName → Nat) (s t : State α) (q : Nat)
    (controls : Controls p s t) (frozen : Frozen s t)
    (inputs : ∀ key (i : TileIndex [p.width]), sourceOffset p s.pids key q i < bounds (inputRegion key))
    (outputs : ∀ key (i : TileIndex [p.width]), (targetInt p s key q i).toNat < bounds (outputRegion key)) :
    Safety.traceSafeList M bounds (body Bool.true p)
      (t.setReg "split_x" .nat [] (fun _ => q)) := by
  rcases controls with ⟨hs, hh, hb, hslot, hl⟩
  rcases frozen with ⟨hk, hv⟩
  simp (config := { maxSteps := 700000 }) [body, kernel, quotedOriginal, quotedCommuted, _copy_to_kvcache_seqlen1_kernel, _copy_to_kvcache_seqlen1_kernel_commutedKernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
    Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
    Safety.safeMask_unfold, Safety.addressSafe_unfold, Safety.maskActive_unfold,
    step, evalExpr, evalComputeOp, evalOp_unfold, store, numeric, bop,
    ComputeDType.eraseDType, Region.cast, Option.bind, State.setReg,
    hs, hh, hb, hslot, hl, hk, hv, Broadcast.leftIndex, Broadcast.rightIndex]
  refine ⟨?_, fun i => inputs Bool.false (i, ()),
    fun i => outputs Bool.true (i, ()), ?_⟩
  · intro i
    simpa [sourceOffset,inputRegion, Nat.add_comm (s.pids 0 * p.strideKt) (s.pids 1 * p.strideKh)] using inputs Bool.true (i, ())
  · intro i
    simpa [targetInt, outputRegion, Int.natCast_add, Int.natCast_mul] using outputs Bool.false (i, ())

/-- The complete candidate source, including every static split, is safe under
exactly its two metadata bounds and its K/V input/output windows. -/
private theorem candidate_trace {α : Type} [Inhabited α] (M : Algebra α) (p : Parameters)
    (bounds : RegionName → Nat) (s : State α)
    (length : s.pids 0 < bounds "lengths")
    (table : s.pids 0*p.strideBts+((position s).tdiv p.blockSize*p.strideBtb).toNat < bounds "table")
    (inputs : ∀ q, q < p.dims/p.width → ∀ key (i : TileIndex [p.width]),
      sourceOffset p s.pids key q i < bounds (inputRegion key))
    (outputs : ∀ q, q < p.dims/p.width → ∀ key (i : TileIndex [p.width]),
      (targetInt p s key q i).toNat < bounds (outputRegion key)) :
    FP.Structural.TraceSafe M bounds (commutedKernel p) s := by
  change Safety.traceSafeList M bounds (kernel Bool.true p).surfaceBody s
  rw [decomposition, Safety.traceSafeList_append]
  refine ⟨KernelSafety.prelude_safe M p bounds s length table, ?_⟩
  intro t executed
  have eq : t = preludeState p s := Option.some.inj (executed.symm.trans (prelude_run M p s))
  subst t
  rw [Safety.traceSafeList_cons]
  refine ⟨?_, by intros; exact Safety.traceSafeList_nil _ _ _⟩
  rw [Safety.stepSafe_unfold]
  let P : Nat → State α → Prop := fun _ t => Controls p s t ∧ Frozen s t
  apply Safety.loopSafe_of_invariant M bounds "split_x" (p.dims/p.width) (body Bool.true p) P
  · intro q hq t ht
    exact candidate_body_safe M p bounds s t q ht.1 ht.2 (inputs q hq) (outputs q hq)
  · intro q _ t ht u run
    have eq : u = finalStep M p s q t :=
      Option.some.inj (run.symm.trans (body_run M Bool.true p s t q ht.1 ht.2))
    subst u
    exact ⟨finalStep_controls M p s t q ht.1, finalStep_frozen M p s t q ht.2⟩
  · refine ⟨?_, ⟨rfl, rfl⟩⟩
    constructor <;> simp [preludeState]


specification equivalence (p : Source.Parameters) (seqPid headPid : Nat) (R : Rules) :
    original p seqPid headPid ≡[R] candidate p seqPid headPid := by
  apply RoundedKernelPair.of_one_program R.assumptions (original p seqPid headPid) (candidate p seqPid headPid) rfl rfl rfl
  intro M allowed vals dom bounds bounded initial cells
  have binding := ProgramIO.InputCells.toInputBinding cells
  let length : Int := vals (0 : Fin 4) ()
  let block : Int := vals (1 : Fin 4) ()
  let s : State Ext := { initial with pids := CopyIO.ids seqPid headPid }
  have hposition : position s = length - 1 := by
    unfold position
    change (initial.mem "lengths" seqPid).read .int - 1 = length - 1
    exact congrArg (fun x : Int => x - 1) (binding (0 : Fin 4) () trivial)
  have hblock : selectedBlock p s = block := by
    unfold selectedBlock
    rw [hposition]
    change (initial.mem "table" (CopyIO.tableAddress p seqPid length)).read .int = block
    exact binding (1 : Fin 4) () trivial
  have hsource (key : Bool) (q : Nat) (i : TileIndex [p.width]) :
      sourceOffset p s.pids key q i = CopyIO.inputAddress p seqPid headPid key q i := by
    cases key <;> simp [sourceOffset, CopyIO.inputAddress, s, CopyIO.ids]
  have htarget (key : Bool) (q : Nat) (i : TileIndex [p.width]) :
      (targetInt p s key q i).toNat = CopyIO.outputAddress p headPid length block key q i := by
    unfold targetInt
    rw [hposition, hblock]
    cases key <;> simp [CopyIO.outputAddress, s, CopyIO.ids]

  have safeArgs : s.pids 0 < bounds "lengths" ∧
      s.pids 0*p.strideBts+((position s).tdiv p.blockSize*p.strideBtb).toNat < bounds "table" ∧
      (∀ q, q < p.dims/p.width → ∀ key (i : TileIndex [p.width]), sourceOffset p s.pids key q i < bounds (inputRegion key)) ∧
      (∀ q, q < p.dims/p.width → ∀ key (i : TileIndex [p.width]), (targetInt p s key q i).toNat < bounds (outputRegion key)) := by
    refine ⟨?_,?_,?_,?_⟩
    · exact bounded.2.1 (0 : Fin 4) () trivial
    · rw [hposition]
      exact bounded.2.1 (1 : Fin 4) () trivial
    · intro q hq key i
      rw [hsource]
      cases key
      · exact bounded.2.1 (3 : Fin 4) (⟨q, hq⟩, i) trivial
      · exact bounded.2.1 (2 : Fin 4) (⟨q, hq⟩, i) trivial
    · intro q hq key i
      rw [htarget]
      cases key
      · exact bounded.2.2.1 (1 : Fin 2) (⟨q, hq⟩, i) trivial
      · exact bounded.2.2.1 (0 : Fin 2) (⟨q, hq⟩, i) trivial
  obtain ⟨lhs,rhs,lh,rh,_,same,frame⟩ := KernelNativeResults.kernel_results M p s
  have framed : (IO.FP.io p seqPid headPid).Frame vals initial lhs := by
    intro r o outside
    apply frame
    intro key q hq
    by_cases different : r ≠ outputRegion key
    · exact Or.inl different
    · right
      intro i
      rw [htarget]
      cases key
      · exact (outside.1 (1 : Fin 2) (⟨q, hq⟩, i) trivial).resolve_left different
      · exact (outside.1 (0 : Fin 2) (⟨q, hq⟩, i) trivial).resolve_left different
  refine ⟨?_,?_,lhs,rhs,?_,?_,?_,framed,?_⟩
  · change ScheduleSafe bounds [_] initial
    rw [scheduleSafe_singleton]
    exact KernelSafety.trace M p bounds s safeArgs.1 safeArgs.2.1 safeArgs.2.2.1 safeArgs.2.2.2
  · change ScheduleSafe bounds [_] initial
    rw [scheduleSafe_singleton]
    exact candidate_trace M p bounds s safeArgs.1 safeArgs.2.1 safeArgs.2.2.1 safeArgs.2.2.2
  · change runSchedule [_] initial = some lhs
    rw [runSchedule_singleton]; exact lh
  · change runSchedule [_] initial = some rhs
    rw [runSchedule_singleton]; exact rh
  · intro i j _
    change mapCell id (lhs.mem _ _) = mapCell id (rhs.mem _ _)
    rw [same]
  · unfold ProgramIO.Frame at framed ⊢
    simpa only [same] using framed

private def witnessParameters : Source.Parameters := ⟨1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters 0 0).Inputs,
      IO.FP.admissible witnessParameters 0 0 vals ∧ StandardInputs (IO.FP.io witnessParameters 0 0) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters 0 0).InBounds bounds vals ∧
        (IO.FP.io witnessParameters 0 0).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters 0 0).Inputs :=
    fun i => Fin.cases (fun _ => (1 : Int)) (Fin.cases (fun _ => (0 : Int))
      (Fin.cases (fun _ => Ext.fin 0) (Fin.cases (fun _ => Ext.fin 0) (fun i => i.elim0)))) i
  let s : State Ext :=
    { mem := fun r _ => if r = "lengths" then Cell.mk .int 1
        else if r = "table" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters 0 0).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro key u v hu hv i j eq
    have h1 : u=0 := by change u<1 at hu; omega
    have h2 : v=0 := by change v<1 at hv; omega
    subst u; subst v
    change Fin 1 × PUnit at i j
    refine ⟨rfl,Prod.ext ?_ (Subsingleton.elim _ _)⟩
    apply Fin.ext
    have hi := (show Fin 1 from i.1).isLt
    have hj := (show Fin 1 from j.1).isLt
    omega
  · intro i j _
    change Fin 4 at i
    fin_cases i
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 4 at i
      fin_cases i
      · change PUnit at j; cases j; decide
      · change PUnit at j; cases j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _
      change Fin 2 at i
      fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP
