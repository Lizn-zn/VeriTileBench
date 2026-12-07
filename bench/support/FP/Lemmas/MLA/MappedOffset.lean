import bench.support.FP.Lemmas.MLA.AddressPlan
import VeriTile.Triton.Core.Integer

namespace VeriTile.Bench.Lemmas.MLA.MappedOffset

open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.FA4NativeNorm.AddressPlan (Offset)
open VeriTile.Triton.IntegerExpr (sameShape same_left same_right)

noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 4500000

def address {n : Nat} {tail : TileShape} (base : Op .nat (n :: tail)) :
    Offset → Op .nat (n :: tail)
  | .lane => base
  | .plus a b => .add .nat (sameShape _) (address base a) (address base b)
  | .times a k => .mul .nat .scalarR (address base a) (.constNat k)
  | .quotient a k => .div .nat .scalarR (address base a) (.constNat k)
  | .remainder a k => .tritonMod .nat .scalarR (address base a) (.constNat k)

theorem evaluate {α : Type} [Inhabited α] {n : Nat} {tail : TileShape}
    (M : Algebra α) (p : Option ComputeDType) (s : State α) (base : Op .nat (n :: tail))
    (values : Values α .nat (n :: tail))
    (baseValue : FP.Structural.evalOp M p base s = some values) (position : Offset) :
    FP.Structural.evalOp M p (address base position) s = some (fun i => position.evaluate (values i)) := by
  induction position with
  | lane => exact baseValue
  | plus a b evalA evalB =>
    rw [address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (address base a) s
      let bv ← FP.Structural.evalOp M p (address base b) s
      pure (bop (numeric M p .add .nat) (sameShape _) av bv)) = _
    rw [evalA, evalB]
    exact congrArg some (funext (fun i => by
      change a.evaluate (values ((sameShape (n :: tail)).leftIndex i)) +
        b.evaluate (values ((sameShape (n :: tail)).rightIndex i)) =
          (Offset.plus a b).evaluate (values i)
      rw [same_left, same_right]
      try rfl))
  | times a k evalA =>
    rw [address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (address base a) s
      let bv ← FP.Structural.evalOp M p (.constNat k) s
      pure (bop (numeric M p .mul .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat k) s = some (fun _ => k) by
      rw [evalOp_unfold]]
    rfl
  | quotient a k evalA =>
    rw [address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (address base a) s
      let bv ← FP.Structural.evalOp M p (.constNat k) s
      pure (bop (numeric M p .div .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat k) s = some (fun _ => k) by
      rw [evalOp_unfold]]
    rfl
  | remainder a k evalA =>
    rw [address, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M p (address base a) s
      let bv ← FP.Structural.evalOp M p (.constNat k) s
      pure (bop (integralMod .nat) .scalarR av bv)) = _
    rw [evalA, show FP.Structural.evalOp M p (.constNat k) s = some (fun _ => k) by
      rw [evalOp_unfold]]
    rfl

theorem address_safe {α : Type} [Inhabited α] {n : Nat} {tail : TileShape}
    (M : Algebra α) (p : Option ComputeDType) (s : State α) (bounds : RegionName → Nat)
    (base : Op .nat (n :: tail)) (baseSafe : Safety.safeOp M p bounds s base) (position : Offset) :
    Safety.safeOp M p bounds s (address base position) := by
  induction position with
  | lane => exact baseSafe
  | plus _ _ a b => rw [address, Safety.safeOp.eq_def]; exact ⟨a, b⟩
  | times _ _ a =>
    rw [address, Safety.safeOp.eq_def]
    exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩
  | quotient _ _ a =>
    rw [address, Safety.safeOp.eq_def]
    exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩
  | remainder _ _ a =>
    rw [address, Safety.safeOp.eq_def]
    exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩

def load {n : Nat} {tail : TileShape} {d : TileDType} (region : Region d)
    (base : Op .nat (n :: tail)) (position : Offset) : Op d (n :: tail) :=
  .load d (.region region (address base position)) .none

theorem load_eval {α : Type} [Inhabited α] {n : Nat} {tail : TileShape} {d : TileDType}
    (M : Algebra α) (p : Option ComputeDType) (s : State α) (region : Region d)
    (base : Op .nat (n :: tail)) (values : Values α .nat (n :: tail))
    (baseValue : FP.Structural.evalOp M p base s = some values) (position : Offset) :
    FP.Structural.evalOp M p (load region base position) s =
      some (fun i => (s.mem (Region.cast region) (position.evaluate (values i))).read d) := by
  rw [load, evalOp_unfold]
  change (do
    let addresses : TileIndex (n :: tail) → RegionName × Nat ←
      (FP.Structural.evalOp M p (address base position) s).map
        (fun (offsets : Values α .nat (n :: tail)) i => (Region.cast region, offsets i))
    pure (fun (i : TileIndex (n :: tail)) => (s.mem (addresses i).1 (addresses i).2).read d)) = _
  rw [evaluate M p s base values baseValue position]
  rfl

theorem load_safe {α : Type} [Inhabited α] {n : Nat} {tail : TileShape} {d : TileDType}
    (M : Algebra α) (p : Option ComputeDType) (s : State α) (bounds : RegionName → Nat)
    (region : Region d) (base : Op .nat (n :: tail)) (values : Values α .nat (n :: tail))
    (baseValue : FP.Structural.evalOp M p base s = some values)
    (baseSafe : Safety.safeOp M p bounds s base) (position : Offset)
    (bounded : ∀ i, position.evaluate (values i) < bounds (Region.cast region)) :
    Safety.safeOp M p bounds s (load region base position) := by
  rw [load, Safety.safeOp.eq_def]
  refine ⟨address_safe M p s bounds base baseSafe position, trivial, ?_⟩
  rw [Safety.addressSafe, evaluate M p s base values baseValue position]
  intro offsets result i _
  cases result
  exact bounded i

#axiomsClean load_eval
#axiomsClean load_safe
end
end VeriTile.Bench.Lemmas.MLA.MappedOffset
