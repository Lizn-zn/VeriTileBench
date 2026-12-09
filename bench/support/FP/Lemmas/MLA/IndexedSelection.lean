import bench.support.FP.Lemmas.MLA.MappedOffset
namespace VeriTile.Bench.Lemmas.MLA.IndexedSelection

open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.FA4NativeNorm.AddressPlan (Offset)
open VeriTile.Triton.FP.StableTopKScratch (Trace)

noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 22000
set_option maxHeartbeats 1500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

inductive Index where
  | lane
  | add (a b : Index)
  | sub (a : Index) (n : Nat)
  | map (a : Index) (plan : Offset)

def Index.offset (i : Nat) : Index → Nat
  | .lane => i
  | .add a b => a.offset i + b.offset i
  | .sub a n => a.offset i - n
  | .map a plan => plan.evaluate (a.offset i)

def Index.ast (reg : RegName) (rows : Nat) : Index → Op .nat [rows]
  | .lane => .ref .nat [rows] reg
  | .add a b => .add .nat (.consSame .nil) (a.ast reg rows) (b.ast reg rows)
  | .sub a n => .sub .nat .scalarR (a.ast reg rows) (.constNat n)
  | .map a plan => MappedOffset.address (a.ast reg rows) plan

private theorem eval_index (M : Algebra α) (reg : RegName) (rows : Nat) (s : State α)
    (ready : s.regs .nat [rows] reg = some (fun i => i.1.val)) (expr : Index) :
    FP.Structural.evalOp M none (expr.ast reg rows) s = some (fun i => expr.offset i.1.val) := by
  induction expr with
  | lane => rw [Index.ast, evalOp_unfold]; exact ready
  | add a b ea eb =>
    rw [Index.ast, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M none (a.ast reg rows) s
      let bv ← FP.Structural.evalOp M none (b.ast reg rows) s
      pure (bop (numeric M none .add .nat) (.consSame .nil) av bv)) = _
    rw [ea, eb]
    rfl
  | sub a n ea =>
    rw [Index.ast, evalOp_unfold]
    change (do
      let av ← FP.Structural.evalOp M none (a.ast reg rows) s
      let nv ← FP.Structural.evalOp M none (.constNat n) s
      pure (bop (numeric M none .sub .nat) .scalarR av nv)) = _
    rw [ea, show FP.Structural.evalOp M none (.constNat n) s = some (fun _ => n) by
      rw [evalOp_unfold]]
    rfl
  | map a plan ea =>
    exact MappedOffset.evaluate M none s (a.ast reg rows) _ ea plan

private theorem safe_index (M : Algebra α) (reg : RegName) (rows : Nat) (s : State α)
    (b : RegionName → Nat) (expr : Index) :
    Safety.safeOp M none b s (expr.ast reg rows) := by
  induction expr with
  | lane => rw [Index.ast, Safety.safeOp.eq_def]; trivial
  | add _ _ a c => rw [Index.ast, Safety.safeOp.eq_def]; exact ⟨a, c⟩
  | sub _ _ a =>
    rw [Index.ast, Safety.safeOp.eq_def]
    exact ⟨a, by rw [Safety.safeOp.eq_def]; change True; trivial⟩
  | map _ plan a => exact MappedOffset.address_safe M none s b _ a plan


structure Plan where
  register : RegName
  result : RegName
  test : Index
  threshold : Nat
  leftSource : Region .bf16
  leftIndex : Index
  rightSource : Region .bf16
  rightIndex : Index

private def flag (plan : Plan) (rows : Nat) : Op .bool [rows] :=
  .lt .nat .scalarR (plan.test.ast plan.register rows) (.constNat plan.threshold)

private def left (plan : Plan) (rows : Nat) : Op .bf16 [rows] :=
  MappedOffset.load plan.leftSource (plan.leftIndex.ast plan.register rows) .lane

private def right (plan : Plan) (rows : Nat) : Op .bf16 [rows] :=
  MappedOffset.load plan.rightSource (plan.rightIndex.ast plan.register rows) .lane

def Plan.instruction (plan : Plan) (rows : Nat) : ComputeStmt :=
  .assign .bf16 [rows] plan.result (.alg (.where (flag plan rows) (left plan rows) (right plan rows)))

def Plan.words (plan : Plan) (rows : Nat) (s : State α) : Values α .bf16 [rows] :=
  fun i => if plan.test.offset i.1.val < plan.threshold then
    (s.mem (Region.cast plan.leftSource) (plan.leftIndex.offset i.1.val)).read .bf16
  else (s.mem (Region.cast plan.rightSource) (plan.rightIndex.offset i.1.val)).read .bf16

private theorem eval_flag (M : Algebra α) (plan : Plan) (rows : Nat) (s : State α)
    (ready : s.regs .nat [rows] plan.register = some (fun i => i.1.val)) :
    FP.Structural.evalOp M none (flag plan rows) s =
      some (fun i => decide (plan.test.offset i.1.val < plan.threshold)) := by
  rw [flag, evalOp_unfold]
  change (do
    let compare ← numericLt M none .nat
    let a ← FP.Structural.evalOp M none (plan.test.ast plan.register rows) s
    let n ← FP.Structural.evalOp M none (.constNat plan.threshold) s
    pure (bop compare .scalarR a n)) = _
  rw [eval_index M plan.register rows s ready plan.test,
    show FP.Structural.evalOp M none (.constNat plan.threshold) s = some (fun _ => plan.threshold) by
      rw [evalOp_unfold]]
  rfl

private theorem eval_words (M : Algebra α) (plan : Plan) (rows : Nat) (s : State α)
    (ready : s.regs .nat [rows] plan.register = some (fun i => i.1.val)) :
    FP.Structural.evalOp M none (.where (flag plan rows) (left plan rows) (right plan rows)) s =
      some (plan.words rows s) := by
  rw [evalOp_unfold]
  change (do
    let select ← FP.Structural.evalOp M none (flag plan rows) s
    let a ← FP.Structural.evalOp M none (left plan rows) s
    let b ← FP.Structural.evalOp M none (right plan rows) s
    pure (fun i => if select i then a i else b i)) = _
  rw [eval_flag M plan rows s ready, left, right,
    MappedOffset.load_eval M none s plan.leftSource _ _ (eval_index M plan.register rows s ready plan.leftIndex) .lane,
    MappedOffset.load_eval M none s plan.rightSource _ _ (eval_index M plan.register rows s ready plan.rightIndex) .lane]
  exact congrArg some (funext (fun i => by
    change (if decide (plan.test.offset i.1.val < plan.threshold) = Bool.true then
      (s.mem (Region.cast plan.leftSource) (plan.leftIndex.offset i.1.val)).read .bf16
      else (s.mem (Region.cast plan.rightSource) (plan.rightIndex.offset i.1.val)).read .bf16) =
        plan.words rows s i
    simp only [decide_eq_true_eq, Plan.words]))

theorem Plan.read (M : Algebra α) (plan : Plan) (rows : Nat) (s : State α)
    (ready : s.regs .nat [rows] plan.register = some (fun i => i.1.val)) :
    step M (plan.instruction rows) s = some (s.setReg plan.result .bf16 [rows] (plan.words rows s)) := by
  simp only [Plan.instruction, step, evalExpr, eval_words M plan rows s ready, Option.bind_some]
  try rfl

theorem Plan.safe (M : Algebra α) (plan : Plan) (rows : Nat) (s : State α) (bounds : RegionName → Nat)
    (ready : s.regs .nat [rows] plan.register = some (fun i => i.1.val))
    (firstFits : ∀ i, plan.leftIndex.offset i < bounds (Region.cast plan.leftSource))
    (secondFits : ∀ i, plan.rightIndex.offset i < bounds (Region.cast plan.rightSource)) :
    Safety.stepSafe M bounds (plan.instruction rows) s := by
  simp only [Plan.instruction, Safety.stepSafe, Safety.safeExpr]
  rw [Safety.safeOp.eq_def]
  refine ⟨?_, ?_, ?_⟩
  · rw [flag, Safety.safeOp.eq_def]
    exact ⟨safe_index M plan.register rows s bounds plan.test, by rw [Safety.safeOp.eq_def]; trivial⟩
  · exact MappedOffset.load_safe M none s bounds plan.leftSource _ _
      (eval_index M plan.register rows s ready plan.leftIndex)
      (safe_index M plan.register rows s bounds plan.leftIndex) .lane (fun i => firstFits i.1.val)
  · exact MappedOffset.load_safe M none s bounds plan.rightSource _ _
      (eval_index M plan.register rows s ready plan.rightIndex)
      (safe_index M plan.register rows s bounds plan.rightIndex) .lane (fun i => secondFits i.1.val)

#axiomsClean Plan.read
#axiomsClean Plan.safe
end
end VeriTile.Bench.Lemmas.MLA.IndexedSelection
