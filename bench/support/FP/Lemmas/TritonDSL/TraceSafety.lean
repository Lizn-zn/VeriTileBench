import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Memory.FlattenR

/-! Trace safety, flattening and rounding-model facts for the Triton DSL. -/
namespace VeriTile.Bench.Lemmas.TritonDSL

open VeriTile.Triton in
open scoped BigOperators in
theorem uop_exp2_cell {M N : Nat} (h : Fin M → Fin N → ℝ) (x : Tile .real [M, N])
    (r : Fin M) (jL : Fin N) (hx : x.data (r, jL, PUnit.unit) = some (h r jL)) :
    (Tile.uop WithBot.realExp2 x).data (r, jL, PUnit.unit) = some (pow2 (h r jL)) := by
  show WithBot.realExp2 (x.data (r, jL, PUnit.unit)) = _
  rw [hx]; simp [WithBot.realExp2, pow2, mul_comm]

open VeriTile.Triton in
set_option maxHeartbeats 2000000 in
theorem traceSafeListR_append_iff (bounds : RegionBounds) (before after : List Stmt) (s : BlockState) :
    Stmt.TraceSafeListR .triv bounds (before ++ after) s ↔
      Stmt.TraceSafeListR .triv bounds before s ∧
        ∀ t, stepStmts before s = some t → Stmt.TraceSafeListR .triv bounds after t := by
  induction before generalizing s with
  | nil => simp [Stmt.TraceSafeListR, stepStmts]
  | cons head tail ih =>
    simp only [List.cons_append, Stmt.TraceSafeListR, stepStmtR_triv, stepStmts]
    cases he : stepStmt head s with
    | none => simp
    | some t => simp only [Option.bind_some, ih, and_assoc]

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
set_option linter.unusedVariables false in
theorem stepStmts_assigns_mem :
    ∀ (l : List Stmt),
      (∀ stmt ∈ l, ∃ dt sh nm, ∃ e : Op dt sh, stmt = Stmt.assign dt sh nm e) →
      ∀ {s s' : BlockState}, stepStmts l s = some s' → s'.mem = s.mem
  | [], _, s, s', h => by
      rw [stepStmts.nil] at h
      obtain rfl := Option.some.inj h
      rfl
  | stmt :: rest, hall, s, s', h => by
      obtain ⟨dt, sh, nm, e, rfl⟩ := hall _ List.mem_cons_self
      cases hv : evalOp e s with
      | none => simp [stepStmts, stepStmt, hv] at h
      | some v =>
          rw [stepStmts.cons_some (stepStmt_assign_eq_some hv)] at h
          rw [stepStmts_assigns_mem rest
            (fun st' hst' => hall st' (List.mem_cons_of_mem _ hst')) h]
          rfl

open VeriTile.Triton in
set_option linter.unusedSimpArgs false in
theorem safeAt_ref (bounds : RegionBounds) (s : BlockState)
    (dtype : TileDType) (shape : TileShape) (name : RegName) :
    Op.SafeAt bounds s (Op.ref dtype shape name) := by
  rw [Op.SafeAt]
  trivial

open VeriTile.Triton in
set_option maxHeartbeats 2000000 in
theorem traceSafeListR_context_congr (bounds : RegionBounds) (before left right after : List Stmt)
    (hs : ∀ s, Stmt.TraceSafeListR .triv bounds left s ↔ Stmt.TraceSafeListR .triv bounds right s)
    (he : ∀ s, stepStmts left s = stepStmts right s) (s : BlockState) :
    Stmt.TraceSafeListR .triv bounds (before ++ left ++ after) s ↔
      Stmt.TraceSafeListR .triv bounds (before ++ right ++ after) s := by
  simp only [List.append_assoc, traceSafeListR_append_iff, hs, he]

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
set_option linter.unusedVariables false in
theorem writeMemTypedR_real_eq (R : RoundingModel) (s : BlockState)
    (region : RegionName) (offset : Nat) (v : TileCarrier TileDType.real) :
    s.writeMemTypedR R .real region offset v
      = s.writeMemAsR R .real region offset v := by
  show s.writeMemTyped .real region offset v = _
  simp only [BlockState.writeMemTyped, BlockState.writeMemAs, BlockState.writeMemAsR,
    RoundingModel.storeValue_real]

open VeriTile.Triton in
theorem safeAt_reduceMax {shape : TileShape} (bounds : RegionBounds)
    (s : BlockState) (ax : Fin shape.length) (keepDims : Bool)
    (e : Op .real shape) (h : Op.SafeAt bounds s e) :
    Op.SafeAt bounds s (Op.reduceMax ax keepDims e) := by
  rw [Op.SafeAt]
  exact h

open VeriTile.Triton in
set_option maxHeartbeats 5000000 in
set_option linter.unusedSimpArgs false in
set_option maxHeartbeats 4000000 in
set_option linter.unusedVariables false in
theorem cast_real_real (R : RoundingModel) :
    R.cast .real .real = FloatDType.cast .real .real := by
  funext v
  simp [RoundingModel.cast, FloatDType.cast]

open VeriTile.Triton in
theorem flattenOk_ref (dtype : TileDType) (shape : TileShape)
    (name : RegName) : (Op.ref dtype shape name).FlattenOk := by
  rw [Op.FlattenOk]
  trivial

open VeriTile.Triton in
theorem flattenOk_reduceMax {shape : TileShape}
    (ax : Fin shape.length) (keepDims : Bool) (e : Op .real shape)
    (h : e.FlattenOk) : (Op.reduceMax ax keepDims e).FlattenOk := by
  rw [Op.FlattenOk]
  exact h

open VeriTile.Triton in
theorem eraseDType_toAlgKernel (k : ComputeKernel)
    (h : k.toAlgorithm? = .ok k.toAlgKernel) :
    k.eraseDType.toAlgKernel = k.toAlgKernel.eraseDType := by
  simp only [ComputeKernel.eraseDType, h, ComputeKernel.toAlgKernel_fromKernelBody]

open VeriTile.Triton in
set_option maxHeartbeats 1800000 in
set_option maxRecDepth 16000 in
set_option linter.unusedSimpArgs false in
theorem flattenStmts_append (alloc : FlatAlloc) (xs ys : List Stmt) :
    alloc.flattenStmts (xs ++ ys) = alloc.flattenStmts xs ++ alloc.flattenStmts ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp only [List.cons_append, FlatAlloc.flattenStmts, ih]

end VeriTile.Bench.Lemmas.TritonDSL
