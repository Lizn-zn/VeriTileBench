import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.CondLanes
import bench.bug_detection.tasks.ben_mask_add_vs_fill.FPEquiv
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

/-! `ben_mask_add_vs_fill` under the rule table, whose row `MMA-ADD-ZERO`
(`MmaAddZero`) keeps padded tensor-core sums finite: the loop over heads,
frames, and the public statement. The lane-by-lane argument is in
`CondLanes`. -/
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondEquivalent
open VeriTile.Bench.Lemmas.MaskFill
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.OnCond
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

/-! ### The loop over heads -/

theorem offset_bound (head : Nat) (hh : head < 16) (i : TileIndex [16,128]) :
    headOffset 16 128 head i < 32768 := by
  obtain ⟨a, b, ⟨⟩⟩ := i
  have := a.isLt; have := b.isLt
  simp only [headOffset]
  nlinarith

theorem body_keeps (rest : Algebra Ext) (dot : DotOracle) (sup : DotSupport rest dot) (fill : Bool)
    (head : Nat) (hh : head < 16) (s : State Ext) (ready : Ready rest dot sup 16 128 s)
    (q : RegionName) (off : Nat) (outside : q ≠ "out" ∨ 32768 ≤ off) :
    (bodyExecution rest dot sup fill 16 16 128 head (by decide) s ready).val.mem q off = s.mem q off := by
  apply body_frame
  rcases outside with h | h
  · exact Or.inl h
  · right; intro i e; have := offset_bound head hh i; omega

theorem loop_keeps (rest : Algebra Ext) (dot : DotOracle) (sup : DotSupport rest dot) (fill : Bool)
    (start count : Nat) (hb : start + count ≤ 16) (s : State Ext) (ready : Ready rest dot sup 16 128 s)
    (q : RegionName) (off : Nat) (outside : q ≠ "out" ∨ 32768 ≤ off) :
    (loopExecution rest dot sup fill 16 16 128 start count (by decide) s ready).val.mem q off = s.mem q off := by
  inline_lets =>
    induction count generalizing start s with
    | zero => rfl
    | succ count ih =>
      let next := bodyExecution rest dot sup fill 16 16 128 start (by decide) s ready
      have nextReady := body_ready rest dot sup fill 16 16 128 start (by decide) s ready
      change (loopExecution rest dot sup fill 16 16 128 (start+1) count (by decide) next.val nextReady).val.mem q off = s.mem q off
      exact (ih (start+1) (by omega) next.val nextReady).trans
        (body_keeps rest dot sup fill start (by omega) s ready q off outside)

theorem good_of_keep {m m' : RegionName → Nat → Cell Ext} (good : Good m)
    (hq : ∀ n, m' "q" n = m "q" n) (hk : ∀ n, m' "k" n = m "k" n) : Good m' := by
  intro n hn
  rw [hq, hk]
  exact good n hn

theorem loop_eq (r : Rounding) (plans : Plans) (hm : MmaAddZero r) (start count : Nat)
    (hb : start + count ≤ 16) (s1 s2 : State Ext)
    (ready1 : Ready (A r plans) (oracle r plans) (supported r plans) 16 128 s1)
    (ready2 : Ready (A r plans) (oracle r plans) (supported r plans) 16 128 s2)
    (hmem : s1.mem = s2.mem) (good : Good s1.mem) :
    (loopExecution (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 start count
        (by decide) s1 ready1).val.mem =
      (loopExecution (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 start count
        (by decide) s2 ready2).val.mem := by
  inline_lets =>
    induction count generalizing start s1 s2 with
    | zero => exact hmem
    | succ count ih =>
      let next1 := bodyExecution (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 start
        (by decide) s1 ready1
      let next2 := bodyExecution (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 start
        (by decide) s2 ready2
      have r1 := body_ready (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 start
        (by decide) s1 ready1
      have r2 := body_ready (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 start
        (by decide) s2 ready2
      have same : next1.val.mem = next2.val.mem := by
        simp only [next1, next2]
        rw [body_memory, body_memory, FP.SiluExpansion.scatter_memory, FP.SiluExpansion.scatter_memory,
          result_eq r plans hm s1.mem good start (by omega), hmem]
      have good1 : Good next1.val.mem :=
        good_of_keep good
          (fun n => body_keeps _ _ _ _ start (by omega) s1 ready1 "q" n (Or.inl (by decide)))
          (fun n => body_keeps _ _ _ _ start (by omega) s1 ready1 "k" n (Or.inl (by decide)))
      change (loopExecution (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 (start+1) count
          (by decide) next1.val r1).val.mem =
        (loopExecution (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 (start+1) count
          (by decide) next2.val r2).val.mem
      exact ih (start+1) (by omega) next1.val next2.val r1 r2 same good1

theorem setup_mem (rest : Algebra Ext) (dot : DotOracle) (sup : DotSupport rest dot) (s : State Ext) :
    (setupExecution rest dot sup 16 128 s).val.mem = s.mem := by
  simp [setupExecution, State.setReg]

theorem execution_eq (r : Rounding) (plans : Plans) (hm : MmaAddZero r) (s : State Ext) (good : Good s.mem) :
    (execution (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 (by decide) s).val.mem =
      (execution (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 (by decide) s).val.mem :=
  loop_eq r plans hm 0 16 (by omega)
    (setupExecution (A r plans) (oracle r plans) (supported r plans) 16 128 s).val
    (setupExecution (A r plans) (oracle r plans) (supported r plans) 16 128 s).val
    (setup_ready (A r plans) (oracle r plans) (supported r plans) 16 128 s)
    (setup_ready (A r plans) (oracle r plans) (supported r plans) 16 128 s) rfl
    (by rw [setup_mem]; exact good)

theorem execution_keeps (rest : Algebra Ext) (dot : DotOracle) (sup : DotSupport rest dot) (fill : Bool)
    (s : State Ext) (q : RegionName) (off : Nat) (outside : q ≠ "out" ∨ 32768 ≤ off) :
    (execution rest dot sup fill 16 16 128 (by decide) s).val.mem q off = s.mem q off :=
  (loop_keeps rest dot sup fill 0 16 (by omega) (setupExecution rest dot sup 16 128 s).val
    (setup_ready rest dot sup 16 128 s) q off outside).trans (by rw [setup_mem])

/-! ### The public statement under the condition -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original.surfaceBody = (source Bool.false 16 16 128).surfaceBody := rfl
theorem candidate_source : Kernels.candidate.surfaceBody = (source Bool.true 16 16 128).surfaceBody := rfl

alias bound_of_lanes := VeriTile.Bench.Lemmas.IndexBounds.count_le_of_lanes

theorem bounds_from_io {vals : (IO.FP.io Ext).Inputs} {bounds : RegionName → Nat}
    (h : (IO.FP.io Ext).InBounds bounds vals) :
    32768 ≤ bounds "q" ∧ 32768 ≤ bounds "k" ∧ 32768 ≤ bounds "v" ∧ 32768 ≤ bounds "out" := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · apply bound_of_lanes; intro i
    have h0 : TileShape.linearIndex [16*16*128] (i, PUnit.unit) < bounds "q" := h.2.1 (0 : Fin 3) (i, PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h0
  · apply bound_of_lanes; intro i
    have h0 : TileShape.linearIndex [16*16*128] (i, PUnit.unit) < bounds "k" := h.2.1 (1 : Fin 3) (i, PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h0
  · apply bound_of_lanes; intro i
    have h0 : TileShape.linearIndex [16*16*128] (i, PUnit.unit) < bounds "v" := h.2.1 (2 : Fin 3) (i, PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h0
  · apply bound_of_lanes; intro i
    have h0 : TileShape.linearIndex [16*16*128] (i, PUnit.unit) < bounds "out" := h.2.2.1 (0 : Fin 1) (i, PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h0

theorem good_from_io {vals : (IO.FP.io Ext).Inputs} {s : State Ext}
    (std : StandardInputs (IO.FP.io Ext) vals) (cells : (IO.FP.io Ext).InputCells vals s) :
    Good s.mem := by
  intro n hn
  have lin : TileShape.linearIndex [16*16*128] ((⟨n, hn⟩ : Fin (16*16*128)), PUnit.unit) = n := by
    simp [TileShape.linearIndex, TileShape.product]
  have cq : s.mem "q" (TileShape.linearIndex [16*16*128] ((⟨n, hn⟩ : Fin (16*16*128)), PUnit.unit)) =
      Cell.mk .bf16 (mapValue id .bf16 (vals (0 : Fin 3) (⟨n, hn⟩, PUnit.unit))) :=
    cells (0 : Fin 3) (⟨n, hn⟩, PUnit.unit) trivial
  have ck : s.mem "k" (TileShape.linearIndex [16*16*128] ((⟨n, hn⟩ : Fin (16*16*128)), PUnit.unit)) =
      Cell.mk .bf16 (mapValue id .bf16 (vals (1 : Fin 3) (⟨n, hn⟩, PUnit.unit))) :=
    cells (1 : Fin 3) (⟨n, hn⟩, PUnit.unit) trivial
  have sq : Bounded (vals (0 : Fin 3) (⟨n, hn⟩, PUnit.unit)) := std (0 : Fin 3) (⟨n, hn⟩, PUnit.unit) trivial
  have sk : Bounded (vals (1 : Fin 3) (⟨n, hn⟩, PUnit.unit)) := std (1 : Fin 3) (⟨n, hn⟩, PUnit.unit) trivial
  rw [lin] at cq ck
  obtain ⟨a, ea, ba⟩ := sq
  obtain ⟨b, eb, bb⟩ := sk
  have std15 : (standardBound : ℝ) = 2 ^ 15 := by norm_num [standardBound]
  rw [std15] at ba bb
  refine ⟨⟨a, ?_, ba⟩, ⟨b, ?_, bb⟩⟩
  · rw [cq, ea]; rfl
  · rw [ck, eb]; rfl

theorem lanes_outside {vals : (IO.FP.io Ext).Inputs} {q : RegionName} {off : Nat}
    (outside : (IO.FP.io Ext).Outside vals q off) : q ≠ "out" ∨ 32768 ≤ off := by
  by_cases inside : off < 32768
  · have lane : q ≠ "out" ∨ off ≠ TileShape.linearIndex [16*16*128] ((⟨off, inside⟩ : Fin (16*16*128)), PUnit.unit) :=
      outside.1 (0 : Fin 1) (⟨off, inside⟩, PUnit.unit) trivial
    rcases lane with h | h
    · exact Or.inl h
    · exact absurd (by simp [TileShape.linearIndex, TileShape.product]) h
  · right; omega

theorem run_pair (r : Rounding) (plans : Plans) (hm : MmaAddZero r) (seed : State Ext) (good : Good seed.mem) :
    ∃ l rr, run (A r plans) (source Bool.false 16 16 128).surfaceBody seed = some l ∧
      run (A r plans) (source Bool.true 16 16 128).surfaceBody seed = some rr ∧ l.mem = rr.mem ∧
      (∀ (q : RegionName) (off : Nat), (q ≠ "out" ∨ 32768 ≤ off) →
        l.mem q off = seed.mem q off ∧ rr.mem q off = seed.mem q off) :=
  ⟨_, _, (execution (A r plans) (oracle r plans) (supported r plans) Bool.false 16 16 128 (by decide) seed).property,
    (execution (A r plans) (oracle r plans) (supported r plans) Bool.true 16 16 128 (by decide) seed).property,
    (execution_eq r plans hm seed good).symm,
    fun q off o => ⟨execution_keeps _ _ _ _ seed q off o, execution_keeps _ _ _ _ seed q off o⟩⟩

/-- The pair is equivalent under every rounding that admits the rule table. -/
theorem equivalent : pair.Equivalent := by
  refine pair.equivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  intro r ok plans vals _ std bounds bounded s cells
  obtain ⟨hq, hk, hv, ho⟩ := bounds_from_io bounded
  let seed := (job Kernels.original r plans).initial s
  have seedR : (job Kernels.candidate r plans).initial s = seed := rfl
  have seedMem : seed.mem = s.mem := Invocation.initial_mem _ s
  have good : Good seed.mem := by rw [seedMem]; exact good_from_io std cells
  obtain ⟨left, right, runL, runR, memory, frames⟩ := run_pair r plans ok.2.2 seed good
  refine ⟨?_, ?_, left, right, ?_, ?_, ?_, ?_, ?_⟩
  · rw [scheduleSafe_singleton]
    simpa [pair, job, Invocation.Safe, TraceSafe, original_source] using
      source_safe (A r plans) (oracle r plans) (supported r plans) Bool.false bounds hq hk hv ho seed
  · rw [scheduleSafe_singleton, Invocation.Safe, seedR]
    simpa [pair, job, TraceSafe, candidate_source] using
      source_safe (A r plans) (oracle r plans) (supported r plans) Bool.true bounds hq hk hv ho seed
  · rw [runSchedule_singleton]
    simpa [pair, job, Invocation.run, FP.Structural.exec, original_source] using runL
  · rw [runSchedule_singleton, Invocation.run, seedR]
    simpa [pair, job, FP.Structural.exec, candidate_source] using runR
  · intro o j _
    let address := (IO.FP.io Ext).write o vals j
    let region := ((IO.FP.io Ext).outputs[o]).buf
    exact congrArg (mapCell id) (congrFun (congrFun memory region) address)
  · intro q off exterior
    exact (frames q off (lanes_outside exterior)).1.trans (congrFun (congrFun seedMem q) off)
  · intro q off exterior
    exact (frames q off (lanes_outside exterior)).2.trans (congrFun (congrFun seedMem q) off)

#axiomsClean equivalent
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondEquivalent
