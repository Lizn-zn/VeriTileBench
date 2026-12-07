import Lean

/-!
# Proof-term shaping for fast kernel replay

An independent kernel replay re-checks every proof term from scratch. Two habits that are free for the
elaborator are very expensive there, because the kernel ignores `irreducible` and reduces projections
of `let`-bound values eagerly:

* `let b := run …` followed by `b.val`: the kernel compares `b.val` with the `(run …).val` that library
  lemmas state by *evaluating* `run …`. Substituting the `let` makes both sides syntactically equal.

`inline_lets => tacs` runs `tacs` and then substitutes every dependent `let` in the resulting proof term.
The statement being proved is untouched, and the kernel still checks the rewritten term in full.
-/

namespace VeriTile.Bench.KernelReplay

open Lean Elab Tactic Meta

/-- Substitute the value of every dependent `let x := v; b`. `have`s (non-dependent) are left alone. -/
partial def inlineLets (e : Expr) : Expr :=
  e.replace fun
    | .letE _ _ v b nondep => if nondep then none else some (inlineLets (b.instantiate1 v))
    | _ => none

/-- `inline_lets => tacs` proves the goal with `tacs`, then substitutes the dependent `let`s of the
proof term so that an independent kernel replay does not have to unfold them. -/
elab "inline_lets" " => " seq:tacticSeq : tactic => do
  let goal ← getMainGoal
  goal.withContext do
    let aux ← mkFreshExprSyntheticOpaqueMVar (← goal.getType) (← goal.getTag)
    let rest ← Tactic.run aux.mvarId! (evalTactic seq)
    unless rest.isEmpty do Term.reportUnsolvedGoals rest
    goal.assign (inlineLets (← instantiateMVars aux))
    replaceMainGoal []

end VeriTile.Bench.KernelReplay
