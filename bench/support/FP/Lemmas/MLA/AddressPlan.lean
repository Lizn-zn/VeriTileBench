import bench.support.FP.Lemmas.MLA.MemoryPairs
namespace VeriTile.Triton.FP.FA4NativeNorm.AddressPlan

open VeriTile Triton FP.Structural

noncomputable section
set_option maxHeartbeats 1800000

inductive Offset where
  | lane
  | plus (a b : Offset)
  | times (a : Offset) (n : Nat)
  | quotient (a : Offset) (n : Nat)
  | remainder (a : Offset) (n : Nat)

def Offset.evaluate : Offset → Nat → Nat
  | .lane, i => i
  | .plus a b, i => a.evaluate i + b.evaluate i
  | .times a n, i => a.evaluate i * n
  | .quotient a n, i => a.evaluate i / n
  | .remainder a n, i => a.evaluate i % n

def Offset.address (rows : Nat) (register : RegName) : Offset → Op .nat [rows]
  | .lane => .ref .nat [rows] register
  | .plus a b => .add .nat (.consSame .nil) (a.address rows register) (b.address rows register)
  | .times a n => .mul .nat .scalarR (a.address rows register) (.constNat n)
  | .quotient a n => .div .nat .scalarR (a.address rows register) (.constNat n)
  | .remainder a n => .tritonMod .nat .scalarR (a.address rows register) (.constNat n)

theorem address_eval {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (register : RegName) (s : State α) (values : Values α .nat [rows])
    (ready : s.regs .nat [rows] register = some values) (coordinate : Offset) :
    FP.Structural.evalOp M p (coordinate.address rows register) s = some (fun i => coordinate.evaluate (values i)) := by
  induction coordinate with
  | lane =>
    rw [Offset.address, evalOp_unfold]
    exact ready
  | plus a b evalA evalB =>
    rw [Offset.address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.address rows register) s
      let bv ← FP.Structural.evalOp M p (b.address rows register) s
      pure (bop (numeric M p .add .nat) (.consSame .nil) av bv)) = _
    rw [evalA, evalB]
    rfl
  | times a n evalA =>
    rw [Offset.address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.address rows register) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (numeric M p .mul .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat n) s = some (fun _ => n) by
      rw [evalOp_unfold]]
    rfl
  | quotient a n evalA =>
    rw [Offset.address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.address rows register) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (numeric M p .div .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat n) s = some (fun _ => n) by
      rw [evalOp_unfold]]
    rfl
  | remainder a n evalA =>
    rw [Offset.address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (a.address rows register) s
      let bv ← FP.Structural.evalOp M p (.constNat n) s
      pure (bop (integralMod .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat n) s = some (fun _ => n) by
      rw [evalOp_unfold]]
    rfl

theorem address_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (register : RegName) (s : State α) (bounds : RegionName → Nat) (coordinate : Offset) :
    Safety.safeOp M p bounds s (coordinate.address rows register) := by
  induction coordinate with
  | lane => rw [Offset.address,Safety.safeOp.eq_def]; trivial
  | plus _ _ a b => rw [Offset.address,Safety.safeOp.eq_def]; exact ⟨a,b⟩
  | times _ _ a => rw [Offset.address,Safety.safeOp.eq_def]; exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩
  | quotient _ _ a => rw [Offset.address,Safety.safeOp.eq_def]; exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩
  | remainder _ _ a => rw [Offset.address,Safety.safeOp.eq_def]; exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩

def load (rows : Nat) (register : RegName) {d : TileDType}
    (region : Region d) (coordinate : Offset) : Op d [rows] :=
  .load d (.region region (coordinate.address rows register)) .none

theorem load_eval {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (register : RegName) (s : State α) (values : Values α .nat [rows])
    (ready : s.regs .nat [rows] register = some values) {d : TileDType}
    (region : Region d) (coordinate : Offset) :
    FP.Structural.evalOp M p (load rows register region coordinate) s =
      some (fun i => (s.mem (Region.cast region) (coordinate.evaluate (values i))).read d) := by
  rw [load, evalOp_unfold]
  change (do
    let addresses : TileIndex [rows] → RegionName × Nat ← (FP.Structural.evalOp M p (coordinate.address rows register) s).map
      (fun (offsets : Values α .nat [rows]) (i : TileIndex [rows]) => (Region.cast region, offsets i))
    pure (fun (i : TileIndex [rows]) => (s.mem (addresses i).1 (addresses i).2).read d)) = _
  rw [address_eval M p rows register s values ready coordinate]
  rfl

theorem load_safe {α : Type} [Inhabited α] (M : Algebra α) (p : Option ComputeDType)
    (rows : Nat) (register : RegName) (s : State α) (values : Values α .nat [rows])
    (ready : s.regs .nat [rows] register = some values) {d : TileDType}
    (region : Region d) (coordinate : Offset) (bounds : RegionName → Nat)
    (bounded : ∀ i, coordinate.evaluate (values i) < bounds (Region.cast region)) :
    Safety.safeOp M p bounds s (load rows register region coordinate) := by
  rw [load, Safety.safeOp.eq_def]
  refine ⟨address_safe M p rows register s bounds coordinate, trivial, ?_⟩
  rw [Safety.addressSafe, address_eval M p rows register s values ready coordinate]
  intro offsets result i _
  cases result
  exact bounded i

/-- Offsets in a layout with two pages of 4096 rows. -/
def rowMajor (span cross : Nat) : Offset :=
  .plus (.plus (.times (.remainder (.quotient .lane span) 2) span)
    (.times (.remainder (.quotient .lane cross) 4096) cross))
    (.remainder .lane cross)

def headPermuted (span cross heads : Nat) : Offset :=
  let flat := rowMajor span cross
  .plus (.plus (.plus (.times (.remainder (.quotient .lane span) 2) span)
    (.times (.remainder (.quotient .lane cross) 4096) cross))
    (.times (.remainder (.quotient flat 2048) heads) 2048))
    (.remainder flat 2048)

theorem rowMajor4_eval (i : Nat) :
    (rowMajor 33554432 8192).evaluate i = i % 67108864 := by
  change i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 + i % 8192 = _
  omega

private theorem headOffset4 (i : Nat) :
    i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 +
      (i % 67108864 / 2048 % 4) * 2048 + i % 67108864 % 2048 = i % 67108864 := by
  omega

theorem headPermuted4_eval (i : Nat) :
    (headPermuted 33554432 8192 4).evaluate i = i % 67108864 := by
  change i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 +
    ((i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 + i % 8192) / 2048 % 4) * 2048 +
    (i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 + i % 8192) % 2048 = _
  have flat := rowMajor4_eval i
  change i / 33554432 % 2 * 33554432 + i / 8192 % 4096 * 8192 + i % 8192 = _ at flat
  rw [flat]
  exact headOffset4 i

#axiomsClean rowMajor4_eval
#axiomsClean headPermuted4_eval

theorem rowMajor8_eval (i : Nat) :
    (rowMajor 67108864 16384).evaluate i = i % 134217728 := by
  change i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 + i % 16384 = _
  omega

private theorem headOffset8 (i : Nat) :
    i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 +
      (i % 134217728 / 2048 % 8) * 2048 + i % 134217728 % 2048 = i % 134217728 := by
  omega

theorem headPermuted8_eval (i : Nat) :
    (headPermuted 67108864 16384 8).evaluate i = i % 134217728 := by
  change i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 +
    ((i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 + i % 16384) / 2048 % 8) * 2048 +
    (i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 + i % 16384) % 2048 = _
  have flat := rowMajor8_eval i
  change i / 67108864 % 2 * 67108864 + i / 16384 % 4096 * 16384 + i % 16384 = _ at flat
  rw [flat]
  exact headOffset8 i

#axiomsClean rowMajor8_eval
#axiomsClean headPermuted8_eval

#axiomsClean address_eval
#axiomsClean address_safe
#axiomsClean load_eval
#axiomsClean load_safe

end
end VeriTile.Triton.FP.FA4NativeNorm.AddressPlan
