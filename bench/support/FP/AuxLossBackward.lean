import bench.support.FP.DenseRoundtrip
import bench.support.FP.KernelReplay

/-! A software storage interpretation and a full scratch-fusion proof for the
auxiliary-loss backward family. Arithmetic primitives remain opaque, with the
same two multiplications in the same order in both programs. Only FP32 loads
and same-format FP32 casts preserve the already represented value. This is a
chosen primitive interpretation, not a numerical assumption about a kernel. -/
namespace VeriTile.Triton.FP
open Structural
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

namespace Software
/-- Bit-preserving FP32 storage. The `.real` tag is the DSL's FP32 storage
carrier. All arithmetic, literals, mixed-format casts and optional operations
are retained from `rest`; no associativity or cast across formats is imposed. -/
def fp32Storage {α : Type} (rest : Algebra α) : Algebra α :=
  { rest with
    fp32Load := id
    cast := fun p src dst x => if src = .real ∧ dst = .real then x else rest.cast p src dst x }

@[simp] theorem fp32Storage_load {α : Type} (rest : Algebra α) (x : α) :
    (fp32Storage rest).fp32Load x = x := rfl

@[simp] theorem fp32Storage_cast {α : Type} (rest : Algebra α)
    (p : Option ComputeDType) (x : α) :
    (fp32Storage rest).cast p .real .real x = x := by simp [fp32Storage]
end Software

namespace AuxLossBackward
open DenseRoundtrip

theorem singleton_scatter {α : Type} (r : RegionName) (v : TileIndex [1] → Cell α) (s : State α) :
    ((TileShape.allIndices [1]).foldl (fun t i => t.write r 0 (v i)) s) = s.write r 0 (v (0,PUnit.unit)) := by rfl

def originalSource (X S A B Y : RegionName) (cols n : Nat) (c : ℝ) : ComputeKernel :=
  let input0_ptr := X
  let input1_ptr := S
  let vmul_2_ptr := A
  let vmul_3_ptr := B
  let out_ptr := Y
  triton {
    r0_z = tl.arange($(1))
    r0_value = (tl.load($(input1_ptr) + $(0), dtype=tl.float32) * $((c : ℝ)))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(1)])
    tl.store($(vmul_2_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(cols))
    r1_value = (tl.load($(vmul_2_ptr) + $(0), dtype=tl.float32) * tl.load($(input0_ptr) + r1_z, dtype=tl.float32))
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(cols)])
    tl.store($(vmul_3_ptr) + r1_z, r1_value)
    z = tl.arange($(n))
    value = tl.load($(vmul_3_ptr) + (z % $(cols)), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def candidateSource (X S C Y : RegionName) (rows cols n : Nat) (c : ℝ) : ComputeKernel :=
  let input0_ptr := X
  let input1_ptr := S
  let candidate_vaux_backward_ptr := C
  let out_ptr := Y
  triton {
    r0_z = tl.arange($(n))
    r0_value = ((tl.load($(input1_ptr) + $(0), dtype=tl.float32) * $((c : ℝ))) * tl.load($(input0_ptr) + (r0_z % $(cols)), dtype=tl.float32))
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(candidate_vaux_backward_ptr) + r0_z, r0_value)
    z = tl.arange($(n))
    value = tl.load($(candidate_vaux_backward_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.float32)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def leftExecution {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B Y : RegionName) (cols n : Nat) (c : ℝ) (s : State α) :
    {t : State α // Structural.exec M (originalSource X S A B Y cols n c) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs]
  rfl

def rightExecution {α : Type} [Inhabited α] (M : Algebra α)
    (X S C Y : RegionName) (rows cols n : Nat) (c : ℝ) (s : State α) :
    {t : State α // Structural.exec M (candidateSource X S C Y rows cols n c) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs]
  rfl

def Normalized (rows cols n : Nat) : Prop :=
  ∀ i : Fin n, ((i.val / cols) % rows) * cols + i.val % cols = i.val

theorem same_output {α : Type} [Inhabited α] (rest : Algebra α)
    (X S A B C Y : RegionName) (rows cols n : Nat) (c : ℝ)
    (positive : 0 < cols) (normalized : Normalized rows cols n) (separate : X ≠ A)
    (s : State α) (i : Fin n) :
    (leftExecution (Software.fp32Storage rest) X S A B Y cols n c s).val.mem Y i.val =
      (rightExecution (Software.fp32Storage rest) X S C Y rows cols n c s).val.mem Y i.val := by
  simp only [leftExecution, rightExecution]
  rw [dense_read, dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Software.fp32Storage_load]
  rw [dense_read cols B _ _ ⟨i.val % cols, Nat.mod_lt _ positive⟩]
  rw [dense_read n C _ _ i]
  simp only [Cell.read_same, Software.fp32Storage_cast, Software.fp32Storage_load,
    ofFloat, toFloat, integralMod]
  rw [singleton_scatter]
  simp only [State.write_same, Cell.read_same, Software.fp32Storage_load, Software.fp32Storage_cast]
  rw [State.write_other _ _ _ _ _ _ (Or.inl separate)]
  rfl

theorem left_frame {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B Y : RegionName) (cols n : Nat) (c : ℝ) (s : State α) (q : RegionName) (off : Nat)
    (a : q ≠ A ∨ 1 ≤ off) (b : q ≠ B ∨ cols ≤ off) (y : q ≠ Y ∨ n ≤ off) :
    (leftExecution M X S A B Y cols n c s).val.mem q off = s.mem q off := by
  simp only [leftExecution]
  rw [dense_frame n _ _ _ q off y, dense_frame cols _ _ _ q off b, singleton_scatter]
  exact State.write_other _ _ _ _ _ _ (a.imp_right (fun h => by omega))

theorem right_frame {α : Type} [Inhabited α] (M : Algebra α)
    (X S C Y : RegionName) (rows cols n : Nat) (c : ℝ) (s : State α) (q : RegionName) (off : Nat)
    (hc : q ≠ C ∨ n ≤ off) (y : q ≠ Y ∨ n ≤ off) :
    (rightExecution M X S C Y rows cols n c s).val.mem q off = s.mem q off := by
  simp only [rightExecution]
  rw [dense_frame n _ _ _ q off y, dense_frame n _ _ _ q off hc]

theorem left_safe {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B Y : RegionName) (cols n : Nat) (c : ℝ) (positive : 0 < cols)
    (bounds : RegionName → Nat) (hx : cols ≤ bounds X) (hs : 1 ≤ bounds S)
    (ha : 1 ≤ bounds A) (hb : cols ≤ bounds B) (hy : n ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (originalSource X S A B Y cols n c).surfaceBody s := by
  simp [originalSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hs | exact ha | (intro i; first
    | exact Nat.lt_of_lt_of_le i.isLt hx
    | exact Nat.lt_of_lt_of_le i.isLt ha
    | exact Nat.lt_of_lt_of_le i.isLt hb
    | exact Nat.lt_of_lt_of_le i.isLt hy
    | exact Nat.lt_of_lt_of_le (Nat.mod_lt _ positive) hb)

theorem right_safe {α : Type} [Inhabited α] (M : Algebra α)
    (X S C Y : RegionName) (rows cols n : Nat) (c : ℝ) (positive : 0 < cols)
    (normalized : Normalized rows cols n) (bounds : RegionName → Nat)
    (hx : cols ≤ bounds X) (hs : 1 ≤ bounds S) (hc : n ≤ bounds C) (hy : n ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (candidateSource X S C Y rows cols n c).surfaceBody s := by
  dsimp [Normalized] at normalized
  simp [candidateSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod, normalized]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | exact hs | (intro i; first
    | exact Nat.lt_of_lt_of_le (Nat.mod_lt _ positive) hx
    | exact Nat.lt_of_lt_of_le i.isLt hc
    | exact Nat.lt_of_lt_of_le i.isLt hy)

/-- The existing two-input, three-scratch layout, without optional Real data. -/
def io (α : Type) (rows cols n : Nat) (X S A B C Y : RegionName) : ProgramIO α α where
  inputs := [⟨.real,[cols],X⟩, ⟨.real,[1],S⟩]
  outputs := [⟨.real,[n],Y⟩]
  scratch := [⟨.real,[1],A⟩, ⟨.real,[cols],B⟩, ⟨.real,[n],C⟩]
  buffers := [X,S,Y,A,B,C]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline {α : Type} (M : Algebra α) (rows cols n : Nat) (c : ℝ)
    (X S A B C Y : RegionName) (candidate : Bool)
    (allowed : (io α rows cols n X S A B C Y).Inputs → Prop) :
    ProgramIO.Implementation (io α rows cols n X S A B C Y) allowed .exactCells where
  schedule := fun _ => [{kernel := if candidate then candidateSource X S C Y rows cols n c
            else originalSource X S A B Y cols n c, backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Full IO equivalence for the two unchanged operation trees. Storage reads
and same-format casts are interpreted by `Software.fp32Storage`; multiplication
is neither reassociated nor replaced by a whole-kernel hypothesis. -/
theorem equivalent {α : Type} [Inhabited α] (rest : Algebra α)
    (rows cols n : Nat) (c : ℝ) (positive : 0 < cols) (normalized : Normalized rows cols n)
    (X S A B C Y : RegionName) (separate : X ≠ A)
    (allowed : (io α rows cols n X S A B C Y).Inputs → Prop) :
    (pipeline (Software.fp32Storage rest) rows cols n c X S A B C Y Bool.false allowed).Equivalent
      (pipeline (Software.fp32Storage rest) rows cols n c X S A B C Y Bool.true allowed) := by
  inline_lets =>
    intro vals _ bounds bounded initial _
    change (io α rows cols n X S A B C Y).InBounds bounds vals at bounded
    have hx : cols ≤ bounds X := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [cols] (i,PUnit.unit) < bounds X := bounded.2.1 (0 : Fin 2) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hs : 1 ≤ bounds S := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [1] (i,PUnit.unit) < bounds S := bounded.2.1 (1 : Fin 2) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ha : 1 ≤ bounds A := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [1] (i,PUnit.unit) < bounds A := bounded.2.2.2 (0 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hb : cols ≤ bounds B := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [cols] (i,PUnit.unit) < bounds B := bounded.2.2.2 (1 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hc : n ≤ bounds C := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds C := bounded.2.2.2 (2 : Fin 3) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hy : n ≤ bounds Y := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds Y := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    let M := Software.fp32Storage rest
    let job : Invocation α := {kernel := originalSource X S A B Y cols n c, backend := M, pids := fun _ => 0}
    let seed := job.initial initial
    let left := leftExecution M X S A B Y cols n c seed
    let right := rightExecution M X S C Y rows cols n c seed
    refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact left_safe M X S A B Y cols n c positive bounds hx hs ha hb hy seed
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact right_safe M X S C Y rows cols n c positive normalized bounds hx hs hc hy seed
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using left.property
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton, Invocation.run] using right.property
    · intro o j _
      have ho : o = (0 : Fin 1) := Fin.eq_zero o
      subst o
      change mapCell id (left.val.mem Y (TileShape.linearIndex [n] j)) =
        mapCell id (right.val.mem Y (TileShape.linearIndex [n] j))
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
        congrArg (mapCell id) (same_output rest X S A B C Y rows cols n c positive normalized separate seed j.1)
    · intro q offset outside
      change (io α rows cols n X S A B C Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oA := outside_of_lanes (n := 1) q A offset fun i => by
        have h : q ≠ A ∨ offset ≠ TileShape.linearIndex [1] (i,PUnit.unit) := outside.2 (0 : Fin 3) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oB := outside_of_lanes (n := cols) q B offset fun i => by
        have h : q ≠ B ∨ offset ≠ TileShape.linearIndex [cols] (i,PUnit.unit) := outside.2 (1 : Fin 3) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (left_frame M X S A B Y cols n c seed q offset oA oB oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
    · intro q offset outside
      change (io α rows cols n X S A B C Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oC := outside_of_lanes (n := n) q C offset fun i => by
        have h : q ≠ C ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (2 : Fin 3) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (right_frame M X S C Y rows cols n c seed q offset oC oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean equivalent
end AuxLossBackward
end
end VeriTile.Triton.FP
