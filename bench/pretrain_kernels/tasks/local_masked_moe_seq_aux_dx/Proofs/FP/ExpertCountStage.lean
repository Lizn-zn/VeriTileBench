import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.OriginalSource
import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.CandidateSource
import bench.support.FP.Lemmas.MTPBoundary.Range
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.ExpertCount

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip

noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

structure Names where
  source : RegionName
  destination : RegionName

def Names.row (_ : Names) : RegName := "r17_z"
def Names.count (_ : Names) : RegName := "r17_value"
def Names.lane (_ : Names) : RegName := "r17_lane"

def source (names : Names) : ComputeKernel :=
  let input := names.source
  let output := names.destination
  triton {
    r17_z = tl.arange($(64))
    r17_value = tl.full([$(64)], $(0), dtype=tl.int64)
    for r17_lane in range($(8)) {
      r17_value = r17_value + tl.where(tl.load($(input) + ((((r17_z / $(16)) % $(4)) * $(128)) + (r17_lane * $(16)) + (r17_z % $(16))), dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r17_value = tl.broadcast_to(r17_value, [$(64)])
    tl.store($(output) + r17_z, r17_value)
  }

def code (names : Names) : List ComputeStmt := (source names).surfaceBody
def setup (names : Names) := (code names).take 2
def body (names : Names) : List ComputeStmt :=
  match ((code names).drop 2).head? with
  | some (.forRangeDyn _ _ _ _ statements) => statements
  | _ => []
def publish (names : Names) := (code names).drop 3
def loop (names : Names) : ComputeStmt :=
  .forRangeDyn names.lane (.constNat 0) (.constNat 8) (.constNat 1) (body names)

theorem code_parts (names : Names) : code names = setup names ++ ([loop names] ++ publish names) := rfl

def address (row lane : Nat) : Nat :=
  row / 16 % 4 * 128 + lane * 16 + row % 16

def total {α : Type} [Inhabited α] (names : Names) (initial : State α) (row stop : Nat) : Int :=
  (List.range stop).foldl
    (fun count lane => count + (if (initial.mem names.source (address row lane)).read .bool then (1 : Int) else 0)) 0

theorem total_succ {α : Type} [Inhabited α] (names : Names) (initial : State α) (row lane : Nat) :
    total names initial row (lane + 1) =
      total names initial row lane + (if (initial.mem names.source (address row lane)).read .bool then (1 : Int) else 0) := by
  simp [total, List.range_succ, List.foldl_append]

structure Invariant {α : Type} [Inhabited α] (names : Names)
    (initial : State α) (lane : Nat) (state : State α) : Prop where
  row : state.regs .nat [64] names.row = some (fun i => i.1.val)
  count : state.regs .int [64] names.count = some (fun i => total names initial i.1.val lane)
  memory : state.mem = initial.mem

theorem Invariant.row_reg {α : Type} [Inhabited α] {names : Names}
    {initial s : State α} {lane : Nat} (ready : Invariant names initial lane s) :
    s.regs .nat [64] "r17_z" = some (fun i => i.1.val) := ready.row

theorem Invariant.count_reg {α : Type} [Inhabited α] {names : Names}
    {initial s : State α} {lane : Nat} (ready : Invariant names initial lane s) :
    s.regs .int [64] "r17_value" = some (fun i => total names initial i.1.val lane) := ready.count

def initialized {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    {t : State α // run M (setup names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [setup, code, source, ComputeKernel.surfaceBody, run, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, Option.bind]
  rfl

theorem setup_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (s : State α) : Safety.traceSafeList M bounds (setup names) s := by
  simp [setup, code, source, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind]

theorem setup_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s : State α) :
    Invariant names s 0 (initialized names M s).val := by
  constructor <;> simp [initialized, State.setReg, Names.row, Names.count, total]

def iteration {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (s initial : State α)
    (lane : Nat) (ready : Invariant names initial lane s) :
    {t : State α // run M (body names) (s.setReg names.lane .nat [] (fun _ => lane)) = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [body, code, source, ComputeKernel.surfaceBody, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv, integralMod, bop,
    Broadcast.leftIndex, Broadcast.rightIndex, ready.row_reg, ready.count_reg,
    Names.lane, Names.row, Names.count]
  rfl

theorem iteration_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 512 ≤ bounds names.source) (s initial : State α)
    (lane : Nat) (inside : lane < 8) (ready : Invariant names initial lane s) :
    Safety.traceSafeList M bounds (body names) (s.setReg names.lane .nat [] (fun _ => lane)) := by
  simp [body, code, source, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, numeric, integralFloorDiv, integralMod, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, ready.row_reg, ready.count_reg, Names.lane, Names.row, Names.count]
  intro i
  have fit := i.isLt
  change address i.val lane < bounds names.source
  unfold address
  omega

theorem iteration_invariant {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (s initial : State α) (lane : Nat) (ready : Invariant names initial lane s) :
    Invariant names initial (lane + 1) (iteration names M s initial lane ready).val := by
  constructor
  · simp [iteration, State.setReg, ready.row_reg, Names.lane, Names.row, Names.count]
  · simp only [iteration, State.setReg, ready.memory, total_succ, bop,
      address, integralFloorDiv, integralMod, Names.lane, Names.row, Names.count,
      Broadcast.leftIndex, Broadcast.rightIndex, if_pos rfl, dite_true]
    try rfl
  · simpa [iteration, State.setReg] using ready.memory

def published {α : Type} [Inhabited α] (names : Names) (M : Algebra α) (initial s : State α)
    (ready : Invariant names initial 8 s) :
    {t : State α // run M (publish names) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [publish, code, source, ComputeKernel.surfaceBody, run, step, evalExpr, evalOp_unfold, State.setReg, Option.bind,
    ready.row_reg, ready.count_reg, Names.row, Names.count, store, State.scatter_regs]
  rfl

theorem publish_safe {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (lower : 64 ≤ bounds names.destination) (initial s : State α)
    (ready : Invariant names initial 8 s) :
    Safety.traceSafeList M bounds (publish names) s := by
  simp [publish, code, source, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeOp.eq_def,
    Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive, run, step,
    evalExpr, evalOp_unfold, State.setReg, Option.bind, ready.row_reg, ready.count_reg,
    Names.row, Names.count, store, State.scatter_regs]
  intro i
  exact i.isLt.trans_le lower

theorem publish_readback {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 8 s) (row : Fin 64) :
    (published names M initial s ready).val.mem names.destination row.val =
      Cell.mk .int (total names initial row.val 8) := by
  simp only [published]
  exact dense_at 64 names.destination _ _ row.val row.isLt

theorem publish_frame {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (initial s : State α) (ready : Invariant names initial 8 s)
    (r : RegionName) (off : Nat) (outside : r ≠ names.destination ∨ 64 ≤ off) :
    (published names M initial s ready).val.mem r off = initial.mem r off := by
  rw [← ready.memory]
  simp only [published]
  exact dense_frame 64 names.destination _ _ r off outside

theorem execute {α : Type} [Inhabited α] (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (input : 512 ≤ bounds names.source)
    (output : 64 ≤ bounds names.destination) (s : State α) :
    ∃ t,
      run M (code names) s = some t ∧
      Safety.traceSafeList M bounds (code names) s ∧
      (∀ row : Fin 64, t.mem names.destination row.val = Cell.mk .int (total names s row.val 8)) ∧
      (∀ r off, r ≠ names.destination ∨ 64 ≤ off → t.mem r off = s.mem r off) := by
  inline_lets =>
    let start := initialized names M s
    have each (lane : Nat) (current : State α) (within : lane < 8)
        (ready : Invariant names s lane current) :
        ∃ next, run M (body names) (current.setReg names.lane .nat [] (fun _ => lane)) = some next ∧
          Safety.traceSafeList M bounds (body names) (current.setReg names.lane .nat [] (fun _ => lane)) ∧
          Invariant names s (lane + 1) next ∧ next.mem = current.mem := by
      let next := iteration names M current s lane ready
      have stable := iteration_invariant names M current s lane ready
      exact ⟨next.val, next.property, iteration_safe names M bounds input current s lane within ready,
        stable, stable.memory.trans ready.memory.symm⟩
    obtain ⟨middle, loopRun, loopSafe, middleReady, _⟩ :=
      MTPBoundary.run_range M bounds names.lane (body names) 8 (Invariant names s) each 0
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

def originalNames : Names := ⟨"vbitwise_and", "vsum_2"⟩
def candidateNames : Names := ⟨"candidate_vmul", "candidate_vsum_2"⟩

theorem original_expert_count_source : VeriTile.Triton.FP.MaskedSeqAuxBackward.original17.surfaceBody = code originalNames := rfl
theorem candidate_expert_count_source : VeriTile.Triton.FP.MaskedSeqAuxBackward.candidate17.surfaceBody = code candidateNames := rfl

#axiomsClean code_parts
#axiomsClean execute
#axiomsClean original_expert_count_source
#axiomsClean candidate_expert_count_source

end
end VeriTile.Triton.FP.MaskedSeqAuxBackward.ExpertCount
