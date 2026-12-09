import bench.support.FP.DenseRoundtrip
import VeriTile.Triton.Float.ExecutionProfile
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion

/-! Task-local copy of `bench.support.FP.SiluExpansion` for this task's kernels.

Both kernels widen `x` to fp32 explicitly before `tl.sigmoid`, because Triton
rejects `tl.sigmoid` on a bf16 tile and has no `silu`. The shared library keeps
the older pair, which other tasks still use. As there, the extra registers change
neither output nor memory, and no identity or approximation of sigmoid is used. -/
namespace VeriTile.Bench.BugDetection.ben_silu_x_sigmoid.Expansion
open VeriTile Triton FP FP.Structural FP.DenseRoundtrip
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
    xf = x.to(tl.float32)
    y = xf * tl.sigmoid(xf)
    tl.store($(out_ptr) + r[:, None] * $(k) + j[None, :], y.to(tl.bfloat16))
  }

def candidateSource (X Y : RegionName) (m k : Nat) : ComputeKernel :=
  let x_ptr := X
  let out_ptr := Y
  triton {
    r = tl.arange($(m))
    j = tl.arange($(k))
    x = tl.load($(x_ptr) + r[:, None] * $(k) + j[None, :], dtype=tl.bfloat16)
    xf = x.to(tl.float32)
    sigmoid = tl.sigmoid(xf)
    y = xf * sigmoid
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

alias scatter_memory := VeriTile.Triton.FP.SiluExpansion.scatter_memory

theorem same_memory {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) :
    (leftExecution (M.withDefaultPrecision .fp32) X Y m k s).val.mem =
      (rightExecution (M.withDefaultPrecision .fp32) X Y m k s).val.mem := by
  simp only [leftExecution, rightExecution]
  rw [scatter_memory, scatter_memory]

/-- The two sources lower to the same tagged operations, so the stored memory
agrees for every primitive model, not only one with an fp32 default. -/
theorem same_memory_any {α : Type} [Inhabited α] (M : Algebra α)
    (X Y : RegionName) (m k : Nat) (s : State α) :
    (leftExecution M X Y m k s).val.mem = (rightExecution M X Y m k s).val.mem := by
  simp only [leftExecution, rightExecution]
  rw [scatter_memory, scatter_memory]

alias address_lt := VeriTile.Triton.FP.SiluExpansion.address_lt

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

open scoped VeriTile.Spec
end
end VeriTile.Bench.BugDetection.ben_silu_x_sigmoid.Expansion
