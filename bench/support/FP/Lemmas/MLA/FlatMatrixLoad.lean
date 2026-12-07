import bench.support.FP.Lemmas.MLA.MappedOffset
namespace VeriTile.Bench.Lemmas.MLA.FlatMatrixLoad

open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MLA
open VeriTile.Triton.FP.FA4NativeNorm.AddressPlan (Offset)

noncomputable section

structure Layout where
  row : RegName
  lane : RegName
  result : RegName
  source : Region .bf16
  position : Offset

private def grid (p : Layout) (rows lanes : Nat) : Op .nat [rows, lanes] :=
  .add .nat (.consR (.consL .nil))
    (.mul .nat .scalarR (.expandDim ⟨1, by simp⟩ (.ref .nat [rows] p.row)) (.constNat lanes))
    (.expandDim ⟨0, by simp⟩ (.ref .nat [lanes] p.lane))

private def indices {rows lanes : Nat} (i : TileIndex [rows, lanes]) : Nat :=
  i.1.val * lanes + i.2.1.val

private theorem grid_value {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (rows lanes : Nat) (s : State α)
    (a : s.regs .nat [rows] p.row = some (fun i => i.1.val))
    (b : s.regs .nat [lanes] p.lane = some (fun i => i.1.val)) :
    evalOp M none (grid p rows lanes) s = some (@indices rows lanes) := by
  simp [grid, evalOp_unfold, a, b, numeric, bop, Broadcast.leftIndex, Broadcast.rightIndex,
    TileShape.dropInsertedIndex, Option.bind, indices] <;> rfl

private theorem grid_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (rows lanes : Nat) (s : State α) (b : RegionName → Nat) :
    Safety.safeOp M none b s (grid p rows lanes) := by
  simp [grid, Safety.safeOp.eq_def]

def instruction (p : Layout) (rows lanes : Nat) : ComputeStmt :=
  .assign .bf16 [rows, lanes] p.result (.alg (MappedOffset.load p.source (grid p rows lanes) p.position))

def words {α : Type} [Inhabited α] (p : Layout) (rows lanes : Nat) (s : State α) :
    Values α .bf16 [rows, lanes] :=
  fun i => (s.mem (Region.cast p.source) (p.position.evaluate (indices i))).read .bf16

theorem read_cell {α : Type} [Inhabited α] (p : Layout) (rows lanes : Nat) (s : State α)
    (row : Fin rows) (lane : Fin lanes) :
    words p rows lanes s (row, lane, PUnit.unit) =
      (s.mem (Region.cast p.source) (p.position.evaluate (row.val * lanes + lane.val))).read .bf16 := rfl

theorem read {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (rows lanes : Nat) (s : State α)
    (a : s.regs .nat [rows] p.row = some (fun i => i.1.val))
    (b : s.regs .nat [lanes] p.lane = some (fun i => i.1.val)) :
    step M (instruction p rows lanes) s = some (s.setReg p.result .bf16 [rows, lanes] (words p rows lanes s)) := by
  simp only [instruction, step, evalExpr, MappedOffset.load_eval M none s p.source (grid p rows lanes) _
    (grid_value M p rows lanes s a b) p.position, Option.bind_some] <;> rfl

theorem safe {α : Type} [Inhabited α] (M : Algebra α) (p : Layout)
    (rows lanes : Nat) (s : State α) (bounds : RegionName → Nat)
    (a : s.regs .nat [rows] p.row = some (fun i => i.1.val))
    (b : s.regs .nat [lanes] p.lane = some (fun i => i.1.val))
    (cap : ∀ index : Nat, p.position.evaluate index < bounds (Region.cast p.source)) :
    Safety.stepSafe M bounds (instruction p rows lanes) s := by
  simp only [instruction, Safety.stepSafe, Safety.safeExpr]
  exact MappedOffset.load_safe M none s bounds p.source (grid p rows lanes) _
    (grid_value M p rows lanes s a b) (grid_safe M p rows lanes s bounds) p.position
    (fun i => cap (indices i))

#axiomsClean read
#axiomsClean safe
end
end VeriTile.Bench.Lemmas.MLA.FlatMatrixLoad
