import bench.support.FP.AuxLossBackward
import bench.support.FP.KernelReplay

/-! Full dense BF16/FP32 row scaling through three private scratch windows.
All casts and FP32-load primitives remain opaque and in source order. -/
namespace VeriTile.Triton.FP.DenseScale
open Structural DenseRoundtrip
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

def source (X S A B C Y : RegionName) (rows cols n : Nat) : ComputeKernel :=
  let input0_ptr := X
  let input1_ptr := S
  let vto_copy_ptr := A
  let vmul_ptr := B
  let vto_copy_1_ptr := C
  let out_ptr := Y
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(cols)) % $(rows)) * $(cols)) + (r0_z % $(cols))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vto_copy_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(n))
    r1_value = (tl.load($(vto_copy_ptr) + ((((r1_z / $(cols)) % $(rows)) * $(cols)) + (r1_z % $(cols))), dtype=tl.float32) * tl.load($(input1_ptr) + ((r1_z / $(cols)) % $(rows)), dtype=tl.float32))
    r1_value = r1_value.to(tl.float32)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vmul_ptr) + r1_z, r1_value)
    r2_z = tl.arange($(n))
    r2_value = tl.load($(vmul_ptr) + ((((r2_z / $(cols)) % $(rows)) * $(cols)) + (r2_z % $(cols))), dtype=tl.float32)
    r2_value = r2_value.to(tl.bfloat16)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r2_z, r2_value)
    z = tl.arange($(n))
    value = tl.load($(vto_copy_1_ptr) + ((((z / $(cols)) % $(rows)) * $(cols)) + (z % $(cols))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def execution {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B C Y : RegionName) (rows cols n : Nat) (s : State α) :
    {t : State α // Structural.exec M (source X S A B C Y rows cols n) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [source, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind,
    State.scatter_regs]
  rfl

theorem same_output {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B C A' B' C' Y : RegionName) (rows cols n : Nat)
    (normalized : AuxLossBackward.Normalized rows cols n) (sep : S ≠ A) (sep' : S ≠ A')
    (s : State α) (i : Fin n) :
    (execution M X S A B C Y rows cols n s).val.mem Y i.val =
      (execution M X S A' B' C' Y rows cols n s).val.mem Y i.val := by
  dsimp [AuxLossBackward.Normalized] at normalized
  simp only [execution]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_frame n A _ _ S _ (Or.inl sep)]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, normalized i, Cell.read_same]
  rw [dense_frame n A' _ _ S _ (Or.inl sep')]

theorem frame {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B C Y : RegionName) (rows cols n : Nat) (s : State α) (q : RegionName) (off : Nat)
    (ha : q ≠ A ∨ n ≤ off) (hb : q ≠ B ∨ n ≤ off)
    (hc : q ≠ C ∨ n ≤ off) (hy : q ≠ Y ∨ n ≤ off) :
    (execution M X S A B C Y rows cols n s).val.mem q off = s.mem q off := by
  simp only [execution]
  rw [dense_frame n _ _ _ q off hy, dense_frame n _ _ _ q off hc,
    dense_frame n _ _ _ q off hb, dense_frame n _ _ _ q off ha]

theorem safe {α : Type} [Inhabited α] (M : Algebra α)
    (X S A B C Y : RegionName) (rows cols n : Nat) (positive : 0 < rows)
    (normalized : AuxLossBackward.Normalized rows cols n) (bounds : RegionName → Nat)
    (hx : n ≤ bounds X) (hs : rows ≤ bounds S) (ha : n ≤ bounds A)
    (hb : n ≤ bounds B) (hc : n ≤ bounds C) (hy : n ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (source X S A B C Y rows cols n).surfaceBody s := by
  dsimp [AuxLossBackward.Normalized] at normalized
  simp [source, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, integralMod, normalized]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | (intro i; first
    | exact Nat.lt_of_lt_of_le i.isLt hx
    | exact Nat.lt_of_lt_of_le i.isLt ha
    | exact Nat.lt_of_lt_of_le i.isLt hb
    | exact Nat.lt_of_lt_of_le i.isLt hc
    | exact Nat.lt_of_lt_of_le i.isLt hy
    | exact Nat.lt_of_lt_of_le (Nat.mod_lt _ positive) hs)

def io (α : Type) (reversed : Bool) (rows n : Nat) (X S A B C A' B' C' Y : RegionName) : ProgramIO α α where
  inputs := if reversed then [⟨.real,[rows],S⟩, ⟨.bf16,[n],X⟩] else [⟨.bf16,[n],X⟩, ⟨.real,[rows],S⟩]
  outputs := [⟨.bf16,[n],Y⟩]
  scratch := [⟨.real,[n],A⟩, ⟨.real,[n],B⟩, ⟨.bf16,[n],C⟩,
    ⟨.real,[n],A'⟩, ⟨.real,[n],B'⟩, ⟨.bf16,[n],C'⟩]
  buffers := (if reversed then [S,X] else [X,S]) ++ [Y,A,B,C,A',B',C']
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline {α : Type} (M : Algebra α) (reversed : Bool) (rows cols n : Nat)
    (X S A B C A' B' C' Y : RegionName) (candidate : Bool)
    (allowed : (io α reversed rows n X S A B C A' B' C' Y).Inputs → Prop) :
    ProgramIO.Implementation (io α reversed rows n X S A B C A' B' C' Y) allowed .exactCells where
  schedule := fun _ =>
    [{kernel := source X S (if candidate then A' else A) (if candidate then B' else B)
        (if candidate then C' else C) Y rows cols n, backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Changing only the three private scratch names preserves complete FP IO. -/
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (reversed : Bool)
    (rows cols n : Nat) (positive : 0 < rows) (normalized : AuxLossBackward.Normalized rows cols n)
    (X S A B C A' B' C' Y : RegionName) (sep : S ≠ A) (sep' : S ≠ A')
    (allowed : (io α reversed rows n X S A B C A' B' C' Y).Inputs → Prop) :
    (pipeline M reversed rows cols n X S A B C A' B' C' Y Bool.false allowed).Equivalent
      (pipeline M reversed rows cols n X S A B C A' B' C' Y Bool.true allowed) := by
  inline_lets =>
    intro vals _ bounds bounded initial _
    change (io α reversed rows n X S A B C A' B' C' Y).InBounds bounds vals at bounded
    have hx : n ≤ bounds X := by
      cases reversed
      · exact bound_of_lanes fun i => by
          have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds X := bounded.2.1 (0 : Fin 2) (i,PUnit.unit) trivial
          simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      · exact bound_of_lanes fun i => by
          have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds X := bounded.2.1 (1 : Fin 2) (i,PUnit.unit) trivial
          simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hs : rows ≤ bounds S := by
      cases reversed
      · exact bound_of_lanes fun i => by
          have h : TileShape.linearIndex [rows] (i,PUnit.unit) < bounds S := bounded.2.1 (1 : Fin 2) (i,PUnit.unit) trivial
          simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      · exact bound_of_lanes fun i => by
          have h : TileShape.linearIndex [rows] (i,PUnit.unit) < bounds S := bounded.2.1 (0 : Fin 2) (i,PUnit.unit) trivial
          simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ha : n ≤ bounds A := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds A := bounded.2.2.2 (0 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hb : n ≤ bounds B := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds B := bounded.2.2.2 (1 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hc : n ≤ bounds C := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds C := bounded.2.2.2 (2 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ha' : n ≤ bounds A' := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds A' := bounded.2.2.2 (3 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hb' : n ≤ bounds B' := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds B' := bounded.2.2.2 (4 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hc' : n ≤ bounds C' := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds C' := bounded.2.2.2 (5 : Fin 6) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hy : n ≤ bounds Y := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds Y := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    let job : Invocation α := {kernel := source X S A B C Y rows cols n, backend := M, pids := fun _ => 0}
    let seed := job.initial initial
    let left := execution M X S A B C Y rows cols n seed
    let right := execution M X S A' B' C' Y rows cols n seed
    refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact safe M X S A B C Y rows cols n positive normalized bounds hx hs ha hb hc hy seed
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton, Invocation.Safe, TraceSafe]
      exact safe M X S A' B' C' Y rows cols n positive normalized bounds hx hs ha' hb' hc' hy seed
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
        congrArg (mapCell id) (same_output M X S A B C A' B' C' Y rows cols n normalized sep sep' seed j.1)
    · intro q offset outside
      change (io α reversed rows n X S A B C A' B' C' Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oA := outside_of_lanes (n := n) q A offset fun i => by
        have h : q ≠ A ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (0 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oB := outside_of_lanes (n := n) q B offset fun i => by
        have h : q ≠ B ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (1 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oC := outside_of_lanes (n := n) q C offset fun i => by
        have h : q ≠ C ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (2 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (frame M X S A B C Y rows cols n seed q offset oA oB oC oY).trans
        (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
    · intro q offset outside
      change (io α reversed rows n X S A B C A' B' C' Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oA' := outside_of_lanes (n := n) q A' offset fun i => by
        have h : q ≠ A' ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (3 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oB' := outside_of_lanes (n := n) q B' offset fun i => by
        have h : q ≠ B' ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (4 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oC' := outside_of_lanes (n := n) q C' offset fun i => by
        have h : q ≠ C' ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (5 : Fin 6) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (frame M X S A' B' C' Y rows cols n seed q offset oA' oB' oC' oY).trans
        (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

#axiomsClean equivalent
end
end VeriTile.Triton.FP.DenseScale
