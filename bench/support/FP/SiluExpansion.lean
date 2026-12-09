import bench.support.FP.DenseRoundtrip
import VeriTile.Triton.Float.ExecutionProfile
import bench.support.FP.KernelReplay

/-! SiLU expansion retains the actual BF16 loads, FP computation and final
BF16 cast. An extra temporary register changes neither output nor memory.
No identity or approximation of sigmoid is used. -/
namespace VeriTile.Triton.FP.SiluExpansion
open Structural DenseRoundtrip
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def originalSource (X Y : RegionName) (m k : Nat) : ComputeKernel :=
  let x_ptr := X
  let out_ptr := Y
  triton {
    r = tl.arange($(m))
    j = tl.arange($(k))
    x = tl.load($(x_ptr) + r[:, None] * $(k) + j[None, :], dtype=tl.bfloat16)
    y = silu(x)
    tl.store($(out_ptr) + r[:, None] * $(k) + j[None, :], y.to(tl.bfloat16))
  }

def candidateSource (X Y : RegionName) (m k : Nat) : ComputeKernel :=
  let x_ptr := X
  let out_ptr := Y
  triton {
    r = tl.arange($(m))
    j = tl.arange($(k))
    x = tl.load($(x_ptr) + r[:, None] * $(k) + j[None, :], dtype=tl.bfloat16)
    sigmoid = tl.sigmoid(x)
    y = x * sigmoid
    tl.store($(out_ptr) + r[:, None] * $(k) + j[None, :], y.to(tl.bfloat16))
  }

def leftExecution {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) :
    {t : State α // Structural.exec M (originalSource X Y m k) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs]
  rfl

def rightExecution {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) :
    {t : State α // Structural.exec M (candidateSource X Y m k) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs]
  rfl

/-- Projection erases register differences without erasing any memory writes. -/
theorem scatter_memory {α ι : Type} (xs : List ι) (region : RegionName)
    (offset : ι → Nat) (value : ι → Cell α) (s : State α) :
    (xs.foldl (fun t i => t.write region (offset i) (value i)) s).mem =
      xs.foldl (fun mem i => fun r o =>
        if r = region ∧ o = offset i then value i else mem r o) s.mem := by
  simpa only [ite_true] using
    State.masked_scatter_memory xs (fun _ => True) region offset value s

theorem same_memory {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) :
    (leftExecution (M.withDefaultPrecision .fp32) X Y m k s).val.mem =
      (rightExecution (M.withDefaultPrecision .fp32) X Y m k s).val.mem := by
  simp only [leftExecution, rightExecution]
  rw [scatter_memory, scatter_memory]
  rfl

theorem address_lt (m k : Nat) (i : TileIndex [m,k]) :
    i.1.val * k + i.2.1.val < m*k := by
  have h := Nat.mul_le_mul_right k (Nat.succ_le_of_lt i.1.isLt)
  have hj := i.2.1.isLt
  nlinarith

theorem left_frame {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) (q : RegionName) (off : Nat)
    (outside : q ≠ Y ∨ m*k ≤ off) :
    (leftExecution M X Y m k s).val.mem q off = s.mem q off := by
  simp only [leftExecution]
  apply State.scatter_frame
  rcases outside with h | h
  · exact Or.inl h
  · exact Or.inr (fun i _ => by have := address_lt m k i; omega)

theorem left_safe {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (bounds : RegionName → Nat)
    (hx : m*k ≤ bounds X) (hy : m*k ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (originalSource X Y m k).surfaceBody s := by
  simp [originalSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | (intro i j; first
    | exact Nat.lt_of_lt_of_le (address_lt m k (i,j,PUnit.unit)) hx
    | exact Nat.lt_of_lt_of_le (address_lt m k (i,j,PUnit.unit)) hy)

theorem right_frame {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) (q : RegionName) (off : Nat)
    (outside : q ≠ Y ∨ m*k ≤ off) :
    (rightExecution M X Y m k s).val.mem q off = s.mem q off := by
  simp only [rightExecution]
  apply State.scatter_frame
  rcases outside with h | h
  · exact Or.inl h
  · exact Or.inr (fun i _ => by have := address_lt m k i; omega)

theorem right_safe {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (bounds : RegionName → Nat)
    (hx : m*k ≤ bounds X) (hy : m*k ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (candidateSource X Y m k).surfaceBody s := by
  simp [candidateSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | (intro i j; first
    | exact Nat.lt_of_lt_of_le (address_lt m k (i,j,PUnit.unit)) hx
    | exact Nat.lt_of_lt_of_le (address_lt m k (i,j,PUnit.unit)) hy)

def io (α : Type) (m k : Nat) (X Y : RegionName) : ProgramIO α α where
  inputs := [⟨.bf16,[m*k],X⟩]
  outputs := [⟨.bf16,[m*k],Y⟩]
  scratch := []
  buffers := [X,Y]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline {α : Type} (M : Algebra α) (m k : Nat) (X Y : RegionName) (candidate : Bool)
    (allowed : (io α m k X Y).Inputs → Prop) :
    ProgramIO.Implementation (io α m k X Y) allowed .exactCells where
  schedule := fun _ =>
    [{kernel := if candidate then candidateSource X Y m k else originalSource X Y m k,
      backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Full original/candidate IO equivalence for an arbitrary shared primitive
model with FP32 default computation, with no numerical law and no restriction on the allowed input set. -/
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (m k : Nat) (X Y : RegionName)
    (allowed : (io α m k X Y).Inputs → Prop) :
    (pipeline (M.withDefaultPrecision .fp32) m k X Y Bool.false allowed).Equivalent
      (pipeline (M.withDefaultPrecision .fp32) m k X Y Bool.true allowed) := by
  inline_lets =>
    intro vals _ bounds bounded initial _
    change (io α m k X Y).InBounds bounds vals at bounded
    have hx : m*k ≤ bounds X := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [m*k] (i,PUnit.unit) < bounds X := bounded.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hy : m*k ≤ bounds Y := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [m*k] (i,PUnit.unit) < bounds Y := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    let engine := M.withDefaultPrecision .fp32
    let job : Invocation α := {kernel := originalSource X Y m k, backend := engine, pids := fun _ => 0}
    let seed := job.initial initial
    let left := leftExecution engine X Y m k seed
    let right := rightExecution engine X Y m k seed
    refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact left_safe engine X Y m k bounds hx hy seed
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact right_safe engine X Y m k bounds hx hy seed
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using left.property
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using right.property
    · intro o j _
      have ho : o = (0 : Fin 1) := Fin.eq_zero o
      subst o
      change mapCell id (left.val.mem Y (TileShape.linearIndex [m*k] j)) =
        mapCell id (right.val.mem Y (TileShape.linearIndex [m*k] j))
      exact congrArg (fun mem => mapCell id (mem Y (TileShape.linearIndex [m*k] j)))
        (same_memory M X Y m k seed)
    · intro q offset outside
      change (io α m k X Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := m*k) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [m*k] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (left_frame engine X Y m k seed q offset oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
    · intro q offset outside
      change (io α m k X Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := m*k) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [m*k] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (right_frame engine X Y m k seed q offset oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean equivalent
end
end VeriTile.Triton.FP.SiluExpansion
