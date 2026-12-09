import VeriTile.Meta.StatementAudit
import VeriTile.Triton.DSL
import VeriTile.Triton.Float.ProgramEquivalenceSyntax
import VeriTile.Triton.Float.MaskedScatter
import Mathlib.Tactic
import bench.support.FP.KernelReplay
namespace VeriTile.Triton.FP.DenseRoundtrip
open Structural
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-- A row-major address expression carried by the source, not a replacement runner. -/
structure Layout where
  block0 : Nat
  count0 : Nat
  block1 : Nat
  count1 : Nat
  block2 : Nat
  count2 : Nat
  tail : Nat

def Layout.index (l : Layout) (i : Nat) : Nat :=
  ((i / l.block0) % l.count0) * l.block0 + ((i / l.block1) % l.count1) * l.block1 +
    ((i / l.block2) % l.count2) * l.block2 + i % l.tail

def Normalized (n : Nat) (l : Layout) : Prop := ∀ i : Fin n, l.index i.val = i.val

/-- BF16 load, explicit FP32 cast, FP32 scratch load, explicit BF16 cast,
and BF16 scratch load/store. No cast or fp32-load identity is assumed. -/
def source (X A B Y : RegionName) (n : Nat) (l : Layout) : ComputeKernel :=
  let input0_ptr : RegionName := X
  let out_ptr : RegionName := Y
  let vto_copy_3_ptr : RegionName := A
  let vto_copy_4_ptr : RegionName := B
  triton {
    r0_z = tl.arange($(n))
    r0_value = tl.load($(input0_ptr) + ((((r0_z / $(l.block0)) % $(l.count0)) * $(l.block0)) + (((r0_z / $(l.block1)) % $(l.count1)) * $(l.block1)) + (((r0_z / $(l.block2)) % $(l.count2)) * $(l.block2)) + (r0_z % $(l.tail))), dtype=tl.bfloat16)
    r0_value = r0_value.to(tl.float32)
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(vto_copy_3_ptr) + r0_z, r0_value)
    r1_z = tl.arange($(n))
    r1_value = tl.load($(vto_copy_3_ptr) + ((((r1_z / $(l.block0)) % $(l.count0)) * $(l.block0)) + (((r1_z / $(l.block1)) % $(l.count1)) * $(l.block1)) + (((r1_z / $(l.block2)) % $(l.count2)) * $(l.block2)) + (r1_z % $(l.tail))), dtype=tl.float32)
    r1_value = r1_value.to(tl.bfloat16)
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vto_copy_4_ptr) + r1_z, r1_value)
    z = tl.arange($(n))
    value = tl.load($(vto_copy_4_ptr) + ((((z / $(l.block0)) % $(l.count0)) * $(l.block0)) + (((z / $(l.block1)) % $(l.count1)) * $(l.block1)) + (((z / $(l.block2)) % $(l.count2)) * $(l.block2)) + (z % $(l.tail))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

def execution {α : Type} [Inhabited α] (M : Algebra α)
    (X A B Y : RegionName) (n : Nat) (l : Layout) (s : State α) :
    {t : State α // Structural.exec M (source X A B Y n l) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [source, ComputeKernel.surfaceBody, Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs]
  rfl

theorem linear_injective (n : Nat) : Function.Injective (fun i : TileIndex [n] => i.1.val) := by
  intro a b h
  apply Prod.ext
  · exact Fin.ext h
  · exact Subsingleton.elim _ _

@[simp] theorem dense_read {α : Type} (n : Nat) (r : RegionName)
    (values : TileIndex [n] → Cell α) (s : State α) (i : Fin n) :
    ((TileShape.allIndices [n]).foldl (fun t j => t.write r j.1.val (values j)) s).mem r i.val =
      values (i,PUnit.unit) := by
  exact State.scatter_readback r (fun j : TileIndex [n] => j.1.val) values s (i,PUnit.unit) (linear_injective n)

theorem index_eq (n : Nat) (l : Layout) (normalized : Normalized n l) (i : Fin n) :
    ((i.val / l.block0) % l.count0) * l.block0 + ((i.val / l.block1) % l.count1) * l.block1 +
      ((i.val / l.block2) % l.count2) * l.block2 + i.val % l.tail = i.val := normalized i

theorem same_output {α : Type} [Inhabited α] (M : Algebra α)
    (X A B A' B' Y : RegionName) (n : Nat) (l : Layout) (normalized : Normalized n l) (s : State α) (i : Fin n) :
    (execution M X A B Y n l s).val.mem Y i.val =
      (execution M X A' B' Y n l s).val.mem Y i.val := by
  simp only [execution]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, index_eq n l normalized]
  rw [dense_read]
  simp only [Cell.read_same]
  rw [dense_read]
  simp only [Cell.read_same]
  rw [dense_read]
  simp only [ofFloat, toFloat, integralMod, index_eq n l normalized]
  rw [dense_read]
  simp only [Cell.read_same]
  rw [dense_read]
  rfl


theorem dense_frame {α : Type} (n : Nat) (r : RegionName)
    (values : TileIndex [n] → Cell α) (s : State α) (q : RegionName) (o : Nat)
    (miss : q ≠ r ∨ n ≤ o) :
    ((TileShape.allIndices [n]).foldl (fun t j => t.write r j.1.val (values j)) s).mem q o = s.mem q o := by
  apply State.scatter_frame
  rcases miss with h | h
  · exact Or.inl h
  · exact Or.inr (fun i _ => by have := i.1.isLt; omega)

theorem frame {α : Type} [Inhabited α] (M : Algebra α)
    (X A B Y : RegionName) (n : Nat) (l : Layout) (s : State α) (q : RegionName) (o : Nat)
    (a : q ≠ A ∨ n ≤ o) (b : q ≠ B ∨ n ≤ o) (y : q ≠ Y ∨ n ≤ o) :
    (execution M X A B Y n l s).val.mem q o = s.mem q o := by
  simp only [execution]
  rw [dense_frame n _ _ _ q o y]
  rw [dense_frame n _ _ _ q o b]
  rw [dense_frame n _ _ _ q o a]

theorem safe {α : Type} [Inhabited α] (M : Algebra α)
    (X A B Y : RegionName) (n : Nat) (l : Layout) (normalized : Normalized n l)
    (bounds : RegionName → Nat) (hX : n ≤ bounds X) (hA : n ≤ bounds A)
    (hB : n ≤ bounds B) (hY : n ≤ bounds Y) (s : State α) :
    Safety.traceSafeList M bounds (source X A B Y n l).surfaceBody s := by
  simp [source, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp,
    evalOp_unfold, State.setReg, numeric, bop, store, Region.cast,
    ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex,
    Option.bind, State.scatter_regs, integralMod, index_eq n l normalized]
  simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first | exact True.intro | (intro i; first
    | exact Nat.lt_of_lt_of_le i.isLt hX
    | exact Nat.lt_of_lt_of_le i.isLt hA
    | exact Nat.lt_of_lt_of_le i.isLt hB
    | exact Nat.lt_of_lt_of_le i.isLt hY)


/-- Recover a dense window bound from its finite lane bounds. -/
theorem bound_of_lanes {n bound : Nat} (h : ∀ i : Fin n, i.val < bound) : n ≤ bound := by
  by_contra bad
  have hn : bound < n := by omega
  exact (Nat.lt_irrefl bound) (h ⟨bound, hn⟩)

/-- Exterior framing covers only the declared finite window, never a whole region. -/
theorem outside_of_lanes {n : Nat} (q r : RegionName) (offset : Nat)
    (h : ∀ i : Fin n, q ≠ r ∨ offset ≠ i.val) : q ≠ r ∨ n ≤ offset := by
  by_cases same : q = r
  · right
    by_contra bad
    have hn : offset < n := by omega
    exact ((h ⟨offset, hn⟩).resolve_left (not_not.mpr same)) rfl
  · exact Or.inl same

/-- Public memory windows used by both source invocations. -/
def io (α : Type) (n : Nat) (X A B A' B' Y : RegionName) : ProgramIO α α where
  inputs := [⟨.bf16, [n], X⟩]
  outputs := [⟨.bf16, [n], Y⟩]
  scratch := [⟨.real, [n], A⟩, ⟨.bf16, [n], B⟩, ⟨.real, [n], A'⟩, ⟨.bf16, [n], B'⟩]
  buffers := [X,Y,A,B,A',B']
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def pipeline {α : Type} (M : Algebra α) (n : Nat) (l : Layout)
    (X A B A' B' Y : RegionName) (candidate : Bool)
    (allowed : (io α n X A B A' B' Y).Inputs → Prop) :
    ProgramIO.Implementation (io α n X A B A' B' Y) allowed .exactCells where
  schedule := fun _ =>
    [{kernel := source X (if candidate then A' else A) (if candidate then B' else B) Y n l,
      backend := M, pids := fun _ => 0}]
  observe := fun _ _ => id

open scoped VeriTile.Spec
/-- Scratch renaming preserves safe successful execution, every output cell
and both exact exterior frames. The input domain is arbitrary. -/
theorem equivalent {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (l : Layout)
    (normalized : Normalized n l) (X A B A' B' Y : RegionName)
    (allowed : (io α n X A B A' B' Y).Inputs → Prop) :
    (pipeline M n l X A B A' B' Y Bool.false allowed).Equivalent
      (pipeline M n l X A B A' B' Y Bool.true allowed) := by
  inline_lets =>
    intro vals _ bounds bounded initial _
    change (io α n X A B A' B' Y).InBounds bounds vals at bounded
    have hx : n ≤ bounds X := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds X := bounded.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ha : n ≤ bounds A := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds A := bounded.2.2.2 (0 : Fin 4) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hb : n ≤ bounds B := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds B := bounded.2.2.2 (1 : Fin 4) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have ha' : n ≤ bounds A' := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds A' := bounded.2.2.2 (2 : Fin 4) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hb' : n ≤ bounds B' := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds B' := bounded.2.2.2 (3 : Fin 4) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    have hy : n ≤ bounds Y := bound_of_lanes fun i => by
      have h : TileShape.linearIndex [n] (i,PUnit.unit) < bounds Y := bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
    let job : Invocation α := {kernel := source X A B Y n l, backend := M, pids := fun _ => 0}
    let seed := job.initial initial
    let left := execution M X A B Y n l seed
    let right := execution M X A' B' Y n l seed
    refine ⟨?_, ?_, left.val, right.val, ?_, ?_, ?_, ?_, ?_⟩
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton,
        Invocation.Safe, TraceSafe]
      exact safe M X A B Y n l normalized bounds hx ha hb hy seed
    · simp [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, scheduleSafe_singleton,
        Invocation.Safe, TraceSafe]
      exact safe M X A' B' Y n l normalized bounds hx ha' hb' hy seed
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton,
        Invocation.run] using left.property
    · simpa [pipeline, ProgramIO.Implementation.toProgramIO,
        ProgramIO.Implementation.toVariant, ProgramIO.Implementation.relativeVariant, ProgramIO.Variant.toProgramIO, runSchedule_singleton,
        Invocation.run] using right.property
    · intro o j _
      have ho : o = (0 : Fin 1) := Fin.eq_zero o
      subst o
      change mapCell id (left.val.mem Y (TileShape.linearIndex [n] j)) =
        mapCell id (right.val.mem Y (TileShape.linearIndex [n] j))
      simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
        congrArg (mapCell id) (same_output M X A B A' B' Y n l normalized seed j.1)
    · intro q offset outside
      change (io α n X A B A' B' Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oA := outside_of_lanes (n := n) q A offset fun i => by
        have h : q ≠ A ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (0 : Fin 4) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oB := outside_of_lanes (n := n) q B offset fun i => by
        have h : q ≠ B ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (1 : Fin 4) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (frame M X A B Y n l seed q offset oA oB oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)
    · intro q offset outside
      change (io α n X A B A' B' Y).Outside vals q offset at outside
      have oY := outside_of_lanes (n := n) q Y offset fun i => by
        have h : q ≠ Y ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oA := outside_of_lanes (n := n) q A' offset fun i => by
        have h : q ≠ A' ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (2 : Fin 4) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      have oB := outside_of_lanes (n := n) q B' offset fun i => by
        have h : q ≠ B' ∨ offset ≠ TileShape.linearIndex [n] (i,PUnit.unit) := outside.2 (3 : Fin 4) (i,PUnit.unit) trivial
        simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
      exact (frame M X A' B' Y n l seed q offset oA oB oY).trans (congrFun (congrFun (Invocation.initial_mem job initial) q) offset)

end
end VeriTile.Triton.FP.DenseRoundtrip
