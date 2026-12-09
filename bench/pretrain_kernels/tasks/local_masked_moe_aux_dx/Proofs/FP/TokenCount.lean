import bench.pretrain_kernels.tasks.local_masked_moe_aux_dx.Proofs.FP.StageSources
import bench.support.FP.Lemmas.MTPBoundary.Range
import bench.support.FP.Lemmas.GradNorm.Model
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_aux_dx.TokenCount

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open StageSources
open VeriTile.Bench.Lemmas.GradNorm.SourceGraph (singleton_scatter_zero)

noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

structure Names where
  source : RegionName
  destination : RegionName
  row : RegName
  count : RegName
  lane : RegName
  row_count : row ≠ count
  lane_row : lane ≠ row
  lane_count : lane ≠ count

def setup (names : Names) : List ComputeStmt :=
  [.assign .nat [1] names.row (.alg (.arange 1)),
   .assign .int [1] names.count (.alg (.full [1] (.constInt 0)))]

def body (names : Names) : List ComputeStmt :=
  [.assign .int [1] names.count (.alg
    (.add .int Broadcast.scalarR (.ref .int [1] names.count)
      (.load .int (.region (Region.cast names.source) (.ref .nat [] names.lane)) .none)))]

def publish (names : Names) : List ComputeStmt :=
  [.assign .int [1] names.count (.alg (.ref .int [1] names.count)),
   .store .int [1] (.region (Region.cast names.destination) (.ref .nat [1] names.row))
     (.alg (.ref .int [1] names.count)) .none]

def loop (names : Names) : ComputeStmt :=
  .forRangeDyn names.lane (.constNat 0) (.constNat 16) (.constNat 1) (body names)

def code (names : Names) : List ComputeStmt :=
  setup names ++ ([loop names] ++ publish names)

def total {α : Type} [Inhabited α] (names : Names) (initial : State α) (stop : Nat) : Int :=
  (List.range stop).foldl
    (fun count lane => count + (initial.mem names.source lane).read .int) 0

theorem total_succ {α : Type} [Inhabited α] (names : Names) (initial : State α) (lane : Nat) :
    total names initial (lane + 1) =
      total names initial lane + (initial.mem names.source lane).read .int := by
  simp [total, List.range_succ, List.foldl_append]

structure Invariant {α : Type} [Inhabited α] (names : Names)
    (initial : State α) (lane : Nat) (state : State α) : Prop where
  row : state.regs .nat [1] names.row = some (fun i => i.1.val)
  count : state.regs .int [1] names.count = some (fun i => total names initial lane)
  memory : state.mem = initial.mem

def initialized {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    {t : State α // run M (setup names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [setup, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, Option.bind]
  rfl

theorem setup_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (s : State α) : Safety.traceSafeList M bounds (setup names) s := by
  simp [setup, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind]

theorem setup_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    Invariant names s 0 (initialized names M s).val := by
  constructor <;> simp [initialized, State.setReg, names.row_count, Ne.symm names.row_count, total]

def iteration {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s initial : State α)
    (lane : Nat) (ready : Invariant names initial lane s) :
    {t : State α // run M (body names) (s.setReg names.lane .nat [] (fun _ => lane)) = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [body, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, ready.row, ready.count,
    names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count]
  rfl

theorem iteration_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 16 ≤ bounds names.source) (s initial : State α)
    (lane : Nat) (inside : lane < 16) (ready : Invariant names initial lane s) :
    Safety.traceSafeList M bounds (body names) (s.setReg names.lane .nat [] (fun _ => lane)) := by
  simp [body, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, ready.row, ready.count, names.lane_row, Ne.symm names.lane_row,
    names.lane_count, Ne.symm names.lane_count]
  exact inside.trans_le lower

theorem iteration_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (s initial : State α) (lane : Nat) (ready : Invariant names initial lane s) :
    Invariant names initial (lane + 1) (iteration names M s initial lane ready).val := by
  constructor
  · simp [iteration, State.setReg, ready.row, names.lane_row, Ne.symm names.lane_row,
      names.row_count, Ne.symm names.row_count]
  · simp only [iteration, State.setReg, ready.memory, total_succ, bop,
      Broadcast.leftIndex, Broadcast.rightIndex, if_pos rfl, dite_true]
    try rfl
  · simpa [iteration, State.setReg] using ready.memory

def published {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (initial s : State α)
    (ready : Invariant names initial 16 s) :
    {t : State α // run M (publish names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [publish, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind,
    ready.row, ready.count, names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  rfl

theorem publish_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 1 ≤ bounds names.destination) (initial s : State α)
    (ready : Invariant names initial 16 s) :
    Safety.traceSafeList M bounds (publish names) s := by
  simp [publish, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, ready.row, ready.count,
    names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  exact lower

theorem publish_readback {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 16 s) (row : Fin 1) :
    (published names M initial s ready).val.mem names.destination row.val =
      Cell.mk .int (total names initial 16) := by
  simp only [published]
  rw [singleton_scatter_zero]
  exact dense_at 1 names.destination _ _ row.val row.isLt

theorem publish_frame {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 16 s)
    (r : RegionName) (off : Nat) (outside : r ≠ names.destination ∨ 1 ≤ off) :
    (published names M initial s ready).val.mem r off = initial.mem r off := by
  rw [← ready.memory]
  simp only [published]
  rw [singleton_scatter_zero]
  exact dense_frame 1 names.destination _ _ r off outside

theorem execute {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (input : 16 ≤ bounds names.source)
    (output : 1 ≤ bounds names.destination) (s : State α) :
    ∃ t,
      run M (code names) s = some t ∧
      Safety.traceSafeList M bounds (code names) s ∧
      (∀ row : Fin 1, t.mem names.destination row.val = Cell.mk .int (total names s 16)) ∧
      (∀ r off, r ≠ names.destination ∨ 1 ≤ off → t.mem r off = s.mem r off) := by
  inline_lets =>
    let start := initialized names M s
    have each (lane : Nat) (current : State α) (within : lane < 16)
        (ready : Invariant names s lane current) :
        ∃ next, run M (body names) (current.setReg names.lane .nat [] (fun _ => lane)) = some next ∧
          Safety.traceSafeList M bounds (body names) (current.setReg names.lane .nat [] (fun _ => lane)) ∧
          Invariant names s (lane + 1) next ∧ next.mem = current.mem := by
      let next := iteration names M current s lane ready
      have stable := iteration_invariant names M current s lane ready
      exact ⟨next.val, next.property, iteration_safe names M bounds input current s lane within ready,
        stable, stable.memory.trans ready.memory.symm⟩
    obtain ⟨middle, loopRun, loopSafe, middleReady, _⟩ :=
      FP.MTPBoundary.run_range M bounds names.lane (body names) 16 (Invariant names s) each 0
        (by decide) start.val (setup_invariant names M s)
    let final := published names M s middle middleReady
    have loopSuccess : run M [loop names] start.val = some middle := by
      simpa [loop, run, step, evalOp_unfold] using loopRun
    have loopSafety : Safety.traceSafeList M bounds [loop names] start.val := by
      simp [loop, Safety.traceSafeList, Safety.stepSafe, Safety.safeOp.eq_def,
        evalOp_unfold, step, run, loopRun, loopSafe]
    refine ⟨final.val, ?_, ?_, publish_readback names M s middle middleReady,
      publish_frame names M s middle middleReady⟩
    · rw [code, run_append, start.property]
      change run M ([loop names] ++ publish names) start.val = some final.val
      rw [run_append, loopSuccess]
      exact final.property
    · rw [code, Safety.traceSafeList_append]
      refine ⟨setup_safe names M bounds s, ?_⟩
      intro inputState inputRun
      have inputSame : inputState = start.val := Option.some.inj (inputRun.symm.trans start.property)
      subst inputState
      rw [Safety.traceSafeList_append]
      refine ⟨loopSafety, ?_⟩
      intro result resultRun
      have same : result = middle := Option.some.inj (resultRun.symm.trans loopSuccess)
      subst result
      exact publish_safe names M bounds output s middle middleReady

theorem total_congr {α : Type} [Inhabited α] (left right : Names) (s t : State α)
    (reads : ∀ lane < 16, (s.mem left.source lane).read .int = (t.mem right.source lane).read .int)
    (stop : Nat) (inside : stop ≤ 16) :
    total left s stop = total right t stop := by
  induction stop with
  | zero => rfl
  | succ lane ih =>
    rw [total_succ, total_succ, ih (by omega), reads lane (by omega)]

def originalNames : Names :=
  ⟨"vsum_2", "vsum_3", "r18_z", "r18_value", "r18_lane", by decide, by decide, by decide⟩

def candidateNames : Names :=
  ⟨"candidate_vsum_2", "candidate_vsum_3", "r18_z", "r18_value", "r18_lane",
    by decide, by decide, by decide⟩

def duplicateNames : Names :=
  ⟨"candidate_vsum_2", "candidate_vsum_4", "r21_z", "r21_value", "r21_lane",
    by decide, by decide, by decide⟩

theorem original_count_source : originalStages[18]! = code originalNames := rfl
theorem candidate_count_source : candidateStages[18]! = code candidateNames := rfl
theorem duplicate_count_source : candidateStages[21]! = code duplicateNames := rfl

#axiomsClean execute
#axiomsClean total_congr
#axiomsClean original_count_source
#axiomsClean candidate_count_source
#axiomsClean duplicate_count_source

end
end VeriTile.Bench.PretrainKernels.local_masked_moe_aux_dx.TokenCount
