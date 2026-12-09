import bench.pretrain_kernels.tasks.local_masked_moe_global_aux_dx.Proofs.FP.StageSources
import bench.support.FP.Lemmas.MTPBoundary.Range
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.ExpertCount

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip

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
  [.assign .nat [16] names.row (.alg (.arange 16)),
   .assign .int [16] names.count (.alg (.full [16] (.constInt 0)))]

def access (names : Names) : MemAccess .bool [16] :=
  .region (Region.cast names.source)
    (.add .nat .scalarL (.mul .nat .nil (.ref .nat [] names.lane) (.constNat 16))
      (.ref .nat [16] names.row))

def body (names : Names) : List ComputeStmt :=
  [.assign .int [16] names.count (.alg
    (.add .int (.consSame .nil) (.ref .int [16] names.count)
      (.where (.load .bool (access names) .none)
        (.broadcast (.full [] (.constInt 1)) [16])
        (.broadcast (.full [] (.constInt 0)) [16]))))]

def publish (names : Names) : List ComputeStmt :=
  [.assign .int [16] names.count (.alg (.ref .int [16] names.count)),
   .store .int [16] (.region (Region.cast names.destination) (.ref .nat [16] names.row))
     (.alg (.ref .int [16] names.count)) .none]

def loop (names : Names) : ComputeStmt :=
  .forRangeDyn names.lane (.constNat 0) (.constNat 32) (.constNat 1) (body names)

def code (names : Names) : List ComputeStmt :=
  setup names ++ ([loop names] ++ publish names)

theorem code_parts (names : Names) : code names = setup names ++ ([loop names] ++ publish names) := rfl

def address (row lane : Nat) : Nat :=
  lane * 16 + row

def total {α : Type} [Inhabited α] (names : Names) (initial : State α) (row stop : Nat) : Int :=
  (List.range stop).foldl
    (fun count lane => count + (if (initial.mem names.source (address row lane)).read .bool then (1 : Int) else 0)) 0

theorem total_succ {α : Type} [Inhabited α] (names : Names) (initial : State α) (row lane : Nat) :
    total names initial row (lane + 1) =
      total names initial row lane + (if (initial.mem names.source (address row lane)).read .bool then (1 : Int) else 0) := by
  simp [total, List.range_succ, List.foldl_append]

structure Invariant {α : Type} [Inhabited α] (names : Names)
    (initial : State α) (lane : Nat) (state : State α) : Prop where
  row : state.regs .nat [16] names.row = some (fun i => i.1.val)
  count : state.regs .int [16] names.count = some (fun i => total names initial i.1.val lane)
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
  simp [body, access, Region.cast, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv, integralMod, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, ready.row, ready.count,
    names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count]
  rfl

theorem iteration_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 512 ≤ bounds names.source) (s initial : State α)
    (lane : Nat) (inside : lane < 32) (ready : Invariant names initial lane s) :
    Safety.traceSafeList M bounds (body names) (s.setReg names.lane .nat [] (fun _ => lane)) := by
  simp [body, access, Region.cast, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv, integralMod, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, ready.row, ready.count, names.lane_row, Ne.symm names.lane_row, names.lane_count, Ne.symm names.lane_count, names.row_count, Ne.symm names.row_count]
  intro i
  have fit := i.isLt
  change address i.val lane < bounds names.source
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
    (ready : Invariant names initial 32 s) :
    {t : State α // run M (publish names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [publish, Region.cast, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind,
    ready.row, ready.count, names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  rfl

theorem publish_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 16 ≤ bounds names.destination) (initial s : State α)
    (ready : Invariant names initial 32 s) :
    Safety.traceSafeList M bounds (publish names) s := by
  simp [publish, Region.cast, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, ready.row, ready.count,
    names.row_count, Ne.symm names.row_count, store, State.scatter_regs]
  intro i
  exact i.isLt.trans_le lower

theorem publish_readback {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 32 s) (row : Fin 16) :
    (published names M initial s ready).val.mem names.destination row.val =
      Cell.mk .int (total names initial row.val 32) := by
  simp only [published]
  exact dense_at 16 names.destination _ _ row.val row.isLt

theorem publish_frame {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 32 s)
    (r : RegionName) (off : Nat) (outside : r ≠ names.destination ∨ 16 ≤ off) :
    (published names M initial s ready).val.mem r off = initial.mem r off := by
  rw [← ready.memory]
  simp only [published]
  exact dense_frame 16 names.destination _ _ r off outside

theorem execute {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (input : 512 ≤ bounds names.source)
    (output : 16 ≤ bounds names.destination) (s : State α) :
    ∃ t,
      run M (code names) s = some t ∧
      Safety.traceSafeList M bounds (code names) s ∧
      (∀ row : Fin 16, t.mem names.destination row.val = Cell.mk .int (total names s row.val 32)) ∧
      (∀ r off, r ≠ names.destination ∨ 16 ≤ off → t.mem r off = s.mem r off) := by
  inline_lets =>
    let start := initialized names M s
    have each (lane : Nat) (current : State α) (within : lane < 32)
        (ready : Invariant names s lane current) :
        ∃ next, run M (body names) (current.setReg names.lane .nat [] (fun _ => lane)) = some next ∧
          Safety.traceSafeList M bounds (body names) (current.setReg names.lane .nat [] (fun _ => lane)) ∧
          Invariant names s (lane + 1) next ∧ next.mem = current.mem := by
      let next := iteration names M current s lane ready
      have stable := iteration_invariant names M current s lane ready
      exact ⟨next.val, next.property, iteration_safe names M bounds input current s lane within ready,
        stable, stable.memory.trans ready.memory.symm⟩
    obtain ⟨middle, loopRun, loopSafe, middleReady, _⟩ :=
      VeriTile.Triton.FP.MTPBoundary.run_range M bounds names.lane (body names) 32 (Invariant names s) each 0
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

def originalFirst : Names :=
  ⟨"vbitwise_and", "vsum_2", "r18_z", "r18_value", "r18_lane", by decide, by decide, by decide⟩

theorem originalFirst_source : StageSources.originalStages[18]! = code originalFirst := rfl

def candidateFirst : Names :=
  ⟨"candidate_vmul", "candidate_vsum_2", "r18_z", "r18_value", "r18_lane", by decide, by decide, by decide⟩

theorem candidateFirst_source : StageSources.candidateStages[18]! = code candidateFirst := rfl

def originalSecond : Names :=
  ⟨"vbitwise_and_1", "vsum_8", "r34_z", "r34_value", "r34_lane", by decide, by decide, by decide⟩

theorem originalSecond_source : StageSources.originalStages[34]! = code originalSecond := rfl

def candidateSecond : Names :=
  ⟨"candidate_vmul_7", "candidate_vsum_8", "r34_z", "r34_value", "r34_lane", by decide, by decide, by decide⟩

theorem candidateSecond_source : StageSources.candidateStages[34]! = code candidateSecond := rfl

theorem total_congr {α : Type} [Inhabited α] (left right : Names) (s t : State α)
    (row stop : Nat) (rowFit : row < 16) (stopFit : stop ≤ 32)
    (cells : ∀ i, i < 512 → s.mem left.source i = t.mem right.source i) :
    total left s row stop = total right t row stop := by
  induction stop with
  | zero => rfl
  | succ lane ih =>
    rw [total_succ, total_succ, ih (by omega)]
    have fits : address row lane < 512 := by unfold address; omega
    rw [cells _ fits]

/-- The count reads the mask at the column rounded down to its row stride. -/
theorem total_for_mask {α : Type} [Inhabited α] (names : Names) (s : State α) (mask : Nat → Nat → Bool)
    (expert : Nat) (fits : expert < 16)
    (cells : ∀ row < 32, s.mem names.source (address expert row) = Cell.mk .bool (mask row expert))
    (stop : Nat) (within : stop ≤ 32) :
    total names s expert stop = ((List.range stop).countP (fun row => mask row expert) : Int) := by
  induction stop with
  | zero => rfl
  | succ lane ih =>
    rw [total_succ, ih (by omega), cells lane (by omega), Cell.read_same]
    rw [List.range_succ, List.countP_append]
    by_cases active : mask lane expert = Bool.true <;> simp [active]

#axiomsClean total_for_mask
#axiomsClean total_congr
#axiomsClean code_parts
#axiomsClean execute
#axiomsClean originalFirst_source
#axiomsClean candidateFirst_source
#axiomsClean originalSecond_source
#axiomsClean candidateSecond_source

end
end VeriTile.Bench.PretrainKernels.local_masked_moe_global_aux_dx.ExpertCount
