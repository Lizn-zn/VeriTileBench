import bench.pretrain_kernels.tasks.local_masked_moe_global_aux_dx.Proofs.FP.StageSources
import bench.support.FP.Lemmas.MTPBoundary.Range
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.Scatter

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip

noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

structure Names where
  sortedIndices : RegionName
  zeros : RegionName
  destination : RegionName
  row : RegName
  count : RegName
  lane : RegName
  row_count : row ≠ count
  lane_row : lane ≠ row
  lane_count : lane ≠ count

def rowStart (names : Names) : Op .nat [512] :=
  .mul .nat .scalarR
    (.mod .nat .scalarR (.div .nat .scalarR (.ref .nat [512] names.row) (.constNat 16))
      (.constNat 32))
    (.constNat 16)

def column (names : Names) : Op .nat [512] :=
  .mod .nat .scalarR (.ref .nat [512] names.row) (.constNat 16)

def setup (names : Names) : List ComputeStmt :=
  [.assign .nat [512] names.row (.alg (.arange 512)),
   .assign .int [512] names.count (.alg
     (.load .int (.region (Region.cast names.zeros)
       (.add .nat (.consSame .nil) (rowStart names) (column names))) .none))]

def body (names : Names) : List ComputeStmt :=
  let address := .add .nat .scalarR (rowStart names)
    (.mod .nat .nil (.ref .nat [] names.lane) (.constNat 16))
  let loaded : Op .int [512] :=
    .load .int (.region (Region.cast names.sortedIndices) address) .none
  [.assign .int [512] names.count (.alg
    (.where (.eq .int (.consSame .nil) loaded (.castNatToInt (column names)))
      (.broadcast (.full [] (.constInt 1)) [512]) (.ref .int [512] names.count)))]

def publish (names : Names) : List ComputeStmt :=
  [.assign .int [512] names.count (.alg (.ref .int [512] names.count)),
   .store .int [512] (.region (Region.cast names.destination) (.ref .nat [512] names.row))
     (.alg (.ref .int [512] names.count)) .none]

def loop (names : Names) : ComputeStmt :=
  .forRangeDyn names.lane (.constNat 0) (.constNat 2) (.constNat 1) (body names)

def code (names : Names) : List ComputeStmt := setup names ++ ([loop names] ++ publish names)

theorem code_parts (names : Names) : code names = setup names ++ ([loop names] ++ publish names) := rfl

def address (row lane : Nat) : Nat :=
  row / 16 % 32 * 16 + lane % 16

def total {α : Type} [Inhabited α] (names : Names) (initial : State α) (row stop : Nat) : Int :=
  (List.range stop).foldl
    (fun chosen lane =>
      if (initial.mem names.sortedIndices (address row lane)).read .int = (row % 16 : Nat) then 1
      else chosen)
    ((initial.mem names.zeros (address row row)).read .int)

theorem total_succ {α : Type} [Inhabited α] (names : Names) (initial : State α) (row lane : Nat) :
    total names initial row (lane + 1) =
      if (initial.mem names.sortedIndices (address row lane)).read .int = (row % 16 : Nat) then 1
      else total names initial row lane := by
  simp [total, List.range_succ, List.foldl_append]

theorem chosen_by_two {α : Type} [Inhabited α] (names : Names) (initial : State α)
    (row : Nat) (first second : Int)
    (seed : initial.mem names.zeros (address row row) = Cell.mk .int 0)
    (firstIndex : initial.mem names.sortedIndices (address row 0) = Cell.mk .int first)
    (secondIndex : initial.mem names.sortedIndices (address row 1) = Cell.mk .int second) :
    total names initial row 2 =
      if first = (row % 16 : Nat) ∨ second = (row % 16 : Nat) then 1 else 0 := by
  rw [show (2 : Nat) = (1 : Nat) + 1 from rfl, total_succ]
  rw [show (1 : Nat) = (0 : Nat) + 1 from rfl, total_succ]
  simp only [total, List.range_zero, List.foldl_nil, seed, firstIndex, secondIndex, Cell.read_same]
  split_ifs <;> simp_all

structure Invariant {α : Type} [Inhabited α] (names : Names)
    (initial : State α) (lane : Nat) (state : State α) : Prop where
  row : state.regs .nat [512] names.row = some (fun i => i.1.val)
  count : state.regs .int [512] names.count = some (fun i => total names initial i.1.val lane)
  memory : state.mem = initial.mem

def initialized {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    {t : State α // run M (setup names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [setup, rowStart, column, Region.cast, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv, integralMod, bop,
    Broadcast.leftIndex, Broadcast.rightIndex]
  rfl

theorem setup_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (capacity : 512 ≤ bounds names.zeros) (s : State α) :
    Safety.traceSafeList M bounds (setup names) s := by
  simp [setup, rowStart, column, Region.cast, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr,
    Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv,
    integralMod, bop, Broadcast.leftIndex, Broadcast.rightIndex]
  intro i
  apply Nat.lt_of_lt_of_le _ capacity
  omega

theorem setup_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    Invariant names s 0 (initialized names M s).val := by
  constructor <;> simp [initialized, State.setReg, names.row_count, Ne.symm names.row_count, total, address]

def iteration {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s initial : State α)
    (lane : Nat) (ready : Invariant names initial lane s) :
    {t : State α // run M (body names) (s.setReg names.lane .nat [] (fun _ => lane)) = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [body, rowStart, column, Region.cast, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, numericEq, integralFloorDiv, integralMod, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, ready.row, ready.count,
    names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count]
  rfl

theorem iteration_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 512 ≤ bounds names.sortedIndices) (s initial : State α)
    (lane : Nat) (inside : lane < 2) (ready : Invariant names initial lane s) :
    Safety.traceSafeList M bounds (body names) (s.setReg names.lane .nat [] (fun _ => lane)) := by
  simp [body, rowStart, column, Region.cast, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, numericEq, integralFloorDiv, integralMod, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, ready.row, ready.count, names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count]
  intro i
  have fit := i.isLt
  change address i.val lane < bounds names.sortedIndices
  unfold address
  omega

theorem iteration_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (s initial : State α) (lane : Nat) (ready : Invariant names initial lane s) :
    Invariant names initial (lane + 1) (iteration names M s initial lane ready).val := by
  constructor
  · simp [iteration, State.setReg, ready.row, names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count]
  · simp only [iteration, State.setReg, ready.memory, total_succ, bop,
      address, integralFloorDiv, integralMod, names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count,
      Broadcast.leftIndex, Broadcast.rightIndex, if_pos rfl, dite_true]
    try rfl
  · simpa [iteration, State.setReg] using ready.memory

def published {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (initial s : State α)
    (ready : Invariant names initial 2 s) :
    {t : State α // run M (publish names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [publish, Region.cast, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind,
    ready.row, ready.count, names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  rfl

theorem publish_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 512 ≤ bounds names.destination) (initial s : State α)
    (ready : Invariant names initial 2 s) :
    Safety.traceSafeList M bounds (publish names) s := by
  simp [publish, Region.cast, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, ready.row, ready.count,
    names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  intro i
  exact i.isLt.trans_le lower

theorem publish_readback {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 2 s) (row : Fin 512) :
    (published names M initial s ready).val.mem names.destination row.val =
      Cell.mk .int (total names initial row.val 2) := by
  simp only [published]
  exact dense_at 512 names.destination _ _ row.val row.isLt

theorem publish_frame {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 2 s)
    (r : RegionName) (off : Nat) (outside : r ≠ names.destination ∨ 512 ≤ off) :
    (published names M initial s ready).val.mem r off = initial.mem r off := by
  rw [← ready.memory]
  simp only [published]
  exact dense_frame 512 names.destination _ _ r off outside

theorem execute {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (zeros : 512 ≤ bounds names.zeros) (input : 512 ≤ bounds names.sortedIndices)
    (output : 512 ≤ bounds names.destination) (s : State α) :
    ∃ t,
      run M (code names) s = some t ∧
      Safety.traceSafeList M bounds (code names) s ∧
      (∀ row : Fin 512, t.mem names.destination row.val = Cell.mk .int (total names s row.val 2)) ∧
      (∀ r off, r ≠ names.destination ∨ 512 ≤ off → t.mem r off = s.mem r off) := by
  inline_lets =>
    let start := initialized names M s
    have each (lane : Nat) (current : State α) (within : lane < 2)
        (ready : Invariant names s lane current) :
        ∃ next, run M (body names) (current.setReg names.lane .nat [] (fun _ => lane)) = some next ∧
          Safety.traceSafeList M bounds (body names) (current.setReg names.lane .nat [] (fun _ => lane)) ∧
          Invariant names s (lane + 1) next ∧ next.mem = current.mem := by
      let next := iteration names M current s lane ready
      have stable := iteration_invariant names M current s lane ready
      exact ⟨next.val, next.property, iteration_safe names M bounds input current s lane within ready,
        stable, stable.memory.trans ready.memory.symm⟩
    obtain ⟨middle, loopRun, loopSafe, middleReady, _⟩ :=
      VeriTile.Triton.FP.MTPBoundary.run_range M bounds names.lane (body names) 2 (Invariant names s) each 0
        (by decide) start.val (setup_invariant names M s)
    let final := published names M s middle middleReady
    have loopSuccess : run M [loop names] start.val = some middle := by
      simpa [loop, run, step, evalOp_unfold] using loopRun
    have loopSafety : Safety.traceSafeList M bounds [loop names] start.val := by
      simp [loop, Safety.traceSafeList, Safety.stepSafe, Safety.safeOp.eq_def,
        evalOp_unfold, step, run, loopRun, loopSafe]
    refine ⟨final.val, ?_, ?_, publish_readback names M s middle middleReady,
      publish_frame names M s middle middleReady⟩
    · rw [code_parts, run_append, start.property]
      change run M ([loop names] ++ publish names) start.val = some final.val
      rw [run_append, loopSuccess]
      exact final.property
    · rw [code_parts, Safety.traceSafeList_append]
      refine ⟨setup_safe names M bounds zeros s, ?_⟩
      intro inputState inputRun
      have inputSame : inputState = start.val := Option.some.inj (inputRun.symm.trans start.property)
      subst inputState
      rw [Safety.traceSafeList_append]
      refine ⟨loopSafety, ?_⟩
      intro result resultRun
      have same : result = middle := Option.some.inj (resultRun.symm.trans loopSuccess)
      subst result
      exact publish_safe names M bounds output s middle middleReady

def originalFirst : Names :=
  ⟨"vsort_index", "vto_copy_1", "vscatter", "r14_z", "r14_value", "r14_lane",
    by decide, by decide, by decide⟩

theorem originalFirst_source : StageSources.originalStages[14]! = code originalFirst := rfl

def candidateFirst : Names :=
  ⟨"candidate_vsort_index", "candidate_vto_copy_1", "candidate_vscatter", "r14_z", "r14_value", "r14_lane",
    by decide, by decide, by decide⟩

theorem candidateFirst_source : StageSources.candidateStages[14]! = code candidateFirst := rfl

def originalSecond : Names :=
  ⟨"vsort_1_index", "vto_copy_4", "vscatter_1", "r29_z", "r29_value", "r29_lane",
    by decide, by decide, by decide⟩

theorem originalSecond_source : StageSources.originalStages[29]! = code originalSecond := rfl

def candidateSecond : Names :=
  ⟨"candidate_vsort_1_index", "candidate_vto_copy_4", "candidate_vscatter_1", "r29_z", "r29_value", "r29_lane",
    by decide, by decide, by decide⟩

theorem candidateSecond_source : StageSources.candidateStages[29]! = code candidateSecond := rfl

#axiomsClean code_parts
#axiomsClean chosen_by_two
#axiomsClean execute
#axiomsClean originalFirst_source
#axiomsClean candidateFirst_source
#axiomsClean originalSecond_source
#axiomsClean candidateSecond_source

end
end VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.Scatter
