import bench.support.FP.Lemmas.MaskFill.ExtGenericFrames
import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.ExtCandidateLoop

/-! Readback of one output cell of head 0 at any row, for the original
(masked, all rows at once) and for row 1 of the candidate (one row per block).
The row-0 versions are `execution_zero` and `candidate_trace`. -/
namespace VeriTile.Bench.BugDetection.ben_kv_cache_decode.RowOne
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
open VeriTile.Triton.FP.KVCacheDecode
open VeriTile.Triton.FP.KVCacheDecode.OnExt
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 18000000

/-! ### The original: every head writes its own offsets -/

theorem body_after_row (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (heads seq depth head : Nat) (positive : 0<seq) (headPositive : 0<head) (headBound : head<heads)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) (i : TileIndex [seq,depth]) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem "out"
        (headOffset heads depth 0 i) = initial.mem "out" (headOffset heads depth 0 i) := by
  apply body_frame rest dot supported fill heads seq depth head positive initial ready "out"
  right
  intro j equal
  obtain ⟨r, h, ⟨⟩⟩ := i
  obtain ⟨r', h', ⟨⟩⟩ := j
  simp only [headOffset] at equal
  have hh := h.isLt; have hh' := h'.isLt
  -- (r'*heads+head)*depth+h' = (r*heads)*depth+h with h,h' < depth forces equal row blocks
  have blocks : r'.val*heads+head = r.val*heads := by
    have e1 := Nat.div_add_mod' ((r'.val*heads+head)*depth+h'.val) depth
    have q1 : ((r'.val*heads+head)*depth+h'.val) / depth = r'.val*heads+head := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hh', Nat.zero_add]
    have q2 : ((r.val*heads+0)*depth+h.val) / depth = r.val*heads := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hh, Nat.zero_add,
        Nat.add_zero]
    rw [← q1, ← q2, equal]
  have m1 := congrArg (· % heads) blocks
  simp only [Nat.mul_comm _ heads, Nat.mul_add_mod, Nat.mul_mod_right, Nat.mod_eq_of_lt headBound] at m1
  omega

theorem loop_after_row (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (heads seq depth start count : Nat) (positive : 0<seq) (startPositive : 0<start)
    (bound : start+count ≤ heads)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) (i : TileIndex [seq,depth]) :
    (loopExecution rest dot supported fill heads seq depth start count positive initial ready).val.mem "out"
        (headOffset heads depth 0 i) = initial.mem "out" (headOffset heads depth 0 i) := by
  inline_lets =>
    induction count generalizing start initial with
    | zero => rfl
    | succ count ih =>
      let next := bodyExecution rest dot supported fill heads seq depth start positive initial ready
      have nextReady := body_ready rest dot supported fill heads seq depth start positive initial ready
      change (loopExecution rest dot supported fill heads seq depth (start+1) count positive next.val
        nextReady).val.mem "out" (headOffset heads depth 0 i) = initial.mem "out" (headOffset heads depth 0 i)
      exact (ih (start+1) (by omega) (by omega) next.val nextReady).trans
        (body_after_row rest dot supported fill heads seq depth start positive startPositive (by omega)
          initial ready i)

theorem body_row (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (heads seq depth : Nat) (positive : 0<seq) (headsPositive : 0<heads) (depthPositive : 0<depth)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) (i : TileIndex [seq,depth]) :
    (bodyExecution rest dot supported fill heads seq depth 0 positive initial ready).val.mem "out"
        (headOffset heads depth 0 i) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i) := by
  rw [body_memory]
  exact State.scatter_readback "out" (headOffset heads depth 0)
    (fun j => Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 j)) initial i
    (headOffset_injective heads seq depth 0 headsPositive depthPositive)

/-- The cell of head 0 at index `i` holds the original's result for `i`. -/
theorem execution_row (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (heads seq depth : Nat) (positive : 0<seq) (depthPositive : 0<depth) (initial : State Ext)
    (i : TileIndex [seq,depth]) :
    (execution rest dot supported fill (heads+1) seq depth positive initial).val.mem "out"
        (headOffset (heads+1) depth 0 i) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i) := by
  inline_lets =>
    let start := setupExecution rest dot supported seq depth initial
    have ready := setup_ready rest dot supported seq depth initial
    let next := bodyExecution rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    have nextReady := body_ready rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    change (loopExecution rest dot supported fill (heads+1) seq depth 1 heads positive next.val
      nextReady).val.mem "out" (headOffset (heads+1) depth 0 i) = _
    have tail := loop_after_row rest dot supported fill (heads+1) seq depth 1 heads positive (by omega)
      (by omega) next.val nextReady i
    have first := body_row rest dot supported fill (heads+1) seq depth positive (by omega) depthPositive
      start.val ready i
    exact tail.trans first

#axiomsClean execution_row

/-! ### The candidate: row 1 of head 0 is written once, by the second block -/

/-- Offset of row 1, head 0, column 0. -/
abbrev rowOneOffset : Nat := 2048

theorem rows_after (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth head : Nat) (width : depth≤128) (group : head<16) (b : RegionName→Nat)
    (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (rows : List Nat) (within : ∀ row∈rows, row<31) (avoid : ∀ row∈rows, head = 0 → 1 ≤ row)
    (s : State Ext) (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    ∃ t, Trace M b (candidateRows depth rows) s t ∧ CandidateReady M depth t ∧
      t.regs .nat [] "head"=some (fun _=>head) ∧ t.mem "out" rowOneOffset=s.mem "out" rowOneOffset := by
  inline_lets =>
    induction rows generalizing s with
    | nil =>
      exact ⟨s,⟨by simp [candidateRows,run],by simp [candidateRows]⟩,ready,current,rfl⟩
    | cons i rows ih =>
      have slot : i<31 := within i (by simp)
      have away : head = 0 → 1 ≤ i := avoid i (by simp)
      have rest (j : Nat) (mem : j∈rows) : j<31 := within j (by simp [mem])
      have restAvoid (j : Nat) (mem : j∈rows) : head = 0 → 1 ≤ j := avoid j (by simp [mem])
      let ran := rowExecution M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have safe := row_safe M dot supp (i+1) (i+2) depth head (by omega)
        width group (by omega) (by omega) s ready current b hq hk hv ho
      have tr : Trace M b (candidateRow (i+1) (i+2) depth) s ran.val := ⟨ran.property,safe⟩
      have active := row_ready M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have aligned := row_current M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have first : ran.val.mem "out" rowOneOffset=s.mem "out" rowOneOffset := by
        apply row_frame M dot supp (i+1) (i+2) depth head (by omega) s ready current
        right
        intro j h
        obtain ⟨_, c, ⟨⟩⟩ := j
        have := c.isLt
        simp only [writeOffset, rowOneOffset] at h
        rcases Nat.eq_zero_or_pos head with h0 | hpos
        · have := away h0; subst h0; omega
        · omega
      obtain ⟨t,tail,readyT,currentT,frame⟩ := ih rest restAvoid ran.val active aligned
      refine ⟨t,?_,readyT,currentT,frame.trans first⟩
      exact tr.concat tail

theorem head_exec (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth head : Nat) (depthPositive : 0<depth) (width : depth≤128) (group : head<16)
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (s : State Ext) (ready : CandidateReady M depth s) :
    ∃ t, Trace M b (candidateBody depth) (s.setReg "head" .nat [] (fun _=>head)) t ∧
      CandidateReady M depth t ∧
      (0<head → t.mem "out" rowOneOffset=s.mem "out" rowOneOffset) ∧
      (head=0 → ∃ mid : State Ext, (∀ r : RegionName, r ≠ "out" → mid.mem r = s.mem r) ∧
        t.mem "out" rowOneOffset=
          Cell.mk .bf16 (decodeResult M dot mid.mem 1 2 depth 0 (0,⟨0,depthPositive⟩,PUnit.unit))) := by
  inline_lets =>
    let active := s.setReg "head" .nat [] (fun _=>head)
    have init : CandidateReady M depth active := by
      constructor <;> simp [active,State.setReg,ready.h,ready.scale]
    have current : active.regs .nat [] "head"=some (fun _=>head) := by simp [active,State.setReg]
    let first := firstExecution M dot supp depth head active init current
    have firstTrace : Trace M b (candidateFirstRow depth) active first.val :=
      ⟨first.property,first_safe M dot supp depth head width group active init current b hq hk hv ho⟩
    have preserved := first_ready M dot supp depth head active init current
    have aligned := first_current M dot supp depth head active init current
    have firstOut : first.val.mem "out" rowOneOffset = active.mem "out" rowOneOffset := by
      apply first_frame M dot supp depth head active init current "out" rowOneOffset (Or.inr ?_)
      intro j h
      obtain ⟨_, c, ⟨⟩⟩ := j
      have := c.isLt
      simp only [writeOffset, rowOneOffset] at h
      omega
    have firstOther : ∀ r : RegionName, r ≠ "out" → first.val.mem r = s.mem r := by
      intro r hr; funext i
      exact first_frame M dot supp depth head active init current r i (Or.inl hr)
    rcases Nat.eq_zero_or_pos head with h0 | hpos
    · subst h0
      -- row 1 is the first row of the list; its block writes the cell
      let second := rowExecution M dot supp 1 2 depth 0 (by omega) first.val preserved aligned
      have secondTrace : Trace M b (candidateRow 1 2 depth) first.val second.val :=
        ⟨second.property, row_safe M dot supp 1 2 depth 0 (by omega) width group (by omega) (by omega)
          first.val preserved aligned b hq hk hv ho⟩
      have secondReady := row_ready M dot supp 1 2 depth 0 (by omega) first.val preserved aligned
      have secondCurrent := row_current M dot supp 1 2 depth 0 (by omega) first.val preserved aligned
      have written : second.val.mem "out" rowOneOffset =
          Cell.mk .bf16 (decodeResult M dot first.val.mem 1 2 depth 0 (0,⟨0,depthPositive⟩,PUnit.unit)) := by
        rw [row_memory]
        have h := State.scatter_readback "out" (writeOffset 1 depth 0)
          (fun i=>Cell.mk .bf16 (decodeResult M dot first.val.mem 1 2 depth 0 i)) first.val
          ((0 : Fin 1),(⟨0,depthPositive⟩ : Fin depth),PUnit.unit)
          (write_offset_injective 1 depth 0)
        simpa [writeOffset] using h
      obtain ⟨t,tail,readyT,_,frame⟩ := rows_after M dot supp depth 0 width group b hq hk hv ho
        ((List.range 31).drop 1) (fun j h => by
          have := List.mem_range.mp (List.mem_of_mem_drop h); omega)
        (fun j h _ => by
          rcases List.mem_iff_getElem.mp h with ⟨n, hn, rfl⟩
          simp)
        second.val secondReady secondCurrent
      have split : candidateRows depth (List.range 31) =
          candidateRow 1 2 depth ++ candidateRows depth ((List.range 31).drop 1) := by
        simp [candidateRows, List.range_succ_eq_map]
      refine ⟨t, ?_, readyT, fun h => absurd h (lt_irrefl 0), fun _ => ⟨first.val, firstOther, frame.trans written⟩⟩
      have whole : Trace M b (candidateRows depth (List.range 31)) first.val t := by
        rw [split]; exact secondTrace.concat tail
      exact firstTrace.concat whole
    · obtain ⟨t,tail,readyT,_,frame⟩ := rows_after M dot supp depth head width group b hq hk hv ho
        (List.range 31) (fun _ h=>List.mem_range.mp h) (fun _ _ h => absurd h (by omega))
        first.val preserved aligned
      refine ⟨t,firstTrace.concat tail,readyT,fun _ => frame.trans (firstOut.trans ?_),
        fun h => absurd h (by omega)⟩
      simp [active, State.setReg]

theorem tail_after (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth : Nat) (positive : 0<depth) (width : depth≤128)
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (head : Nat) (inside : head≤16) (after : 0<head) (s : State Ext) (ready : CandidateReady M depth s) :
    ∃ t, range M "head" head 16 1 (candidateBody depth) s=some t ∧
      Safety.rangeSafe M b "head" head 16 1 (candidateBody depth) s ∧
      t.mem "out" rowOneOffset=s.mem "out" rowOneOffset := by
  by_cases h : head<16
  · obtain ⟨next,step,ok,frame,_⟩ := head_exec M dot supp depth head positive width h b hq hk hv ho s ready
    obtain ⟨t,tail,safe,frameT⟩ :=
      tail_after M dot supp depth positive width b hq hk hv ho (head+1) (by omega) (by omega) next ok
    refine ⟨t,?_,?_,frameT.trans (frame after)⟩
    · rw [range.eq_1]
      simp [h,step.ran,tail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,h,if_true,step.ran]
      exact ⟨step.safe,safe⟩
  · have last : head=16 := by omega
    subst head
    refine ⟨s,?_,?_,rfl⟩
    · rw [range.eq_1]; simp
    · rw [Safety.rangeSafe.eq_1]; simp
termination_by 16-head
decreasing_by omega

/-- The candidate's row-1 cell of head 0, read from a state that agrees with
the initial one outside `out`. -/
theorem candidate_row_one (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth : Nat) (positive : 0<depth) (width : depth≤128) (b : RegionName→Nat)
    (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (s : State Ext) :
    ∃ t, Trace M b (candidateHead depth ++
      [.forRangeDyn "head" (.constNat 0) (.constNat 16) (.constNat 1) (candidateBody depth)]) s t ∧
      ∃ mid : State Ext, (∀ r : RegionName, r ≠ "out" → mid.mem r = s.mem r) ∧
        t.mem "out" rowOneOffset=
          Cell.mk .bf16 (decodeResult M dot mid.mem 1 2 depth 0 (0,⟨0,positive⟩,PUnit.unit)) := by
  inline_lets =>
    let prologue := candidateSetup M depth s
    have trace : Trace M b (candidateHead depth) s prologue.val :=
      ⟨prologue.property,candidate_setup_safe M depth b s⟩
    have ready := candidate_setup_ready M depth s
    have prologueMem : ∀ r : RegionName, r ≠ "out" → prologue.val.mem r = s.mem r := fun _ _ => rfl
    obtain ⟨next,first,active,_,read⟩ :=
      head_exec M dot supp depth 0 positive width (by decide) b hq hk hv ho prologue.val ready
    obtain ⟨t,done,safe,frame⟩ :=
      tail_after M dot supp depth positive width b hq hk hv ho 1 (by decide) (by decide) next active
    have runs : range M "head" 0 16 1 (candidateBody depth) prologue.val=some t := by
      rw [range.eq_1]
      simp [first.ran,done]
    have guarded : Safety.rangeSafe M b "head" 0 16 1 (candidateBody depth) prologue.val := by
      rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,show 0<16 by decide,if_true,first.ran,Nat.zero_add]
      exact ⟨first.safe,safe⟩
    obtain ⟨mid, midMem, cell⟩ := read rfl
    refine ⟨t,trace.concat (Trace.rangeStmt runs guarded),mid, ?_, frame.trans cell⟩
    intro r hr
    rw [midMem r hr]
    exact prologueMem r hr

#axiomsClean candidate_row_one
end
end VeriTile.Bench.BugDetection.ben_kv_cache_decode.RowOne
