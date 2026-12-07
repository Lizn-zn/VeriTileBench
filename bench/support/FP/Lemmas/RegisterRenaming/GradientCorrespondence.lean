import bench.support.FP.Lemmas.RegisterRenaming.RegisterRenaming
namespace VeriTile.Triton.FP.Structural.RegisterRenaming

open VeriTile Triton FP.Structural

theorem maximum (names : Renaming) {shape : TileShape}
    (dimension : Fin shape.length) (keepDims : Bool)
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.reduceMax dimension keepDims a) (.reduceMax dimension keepDims b) := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, inside.safety]

theorem exponential (names : Renaming) {shape : TileShape}
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.exp a) (.exp b) := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, inside.safety]

theorem logarithm (names : Renaming) {shape : TileShape}
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.log a) (.log b) := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, inside.safety]

private theorem conjunction (names : Renaming) {a b out : TileShape}
    (broadcast : Broadcast a b out) {x x' : Op .bool a} {y y' : Op .bool b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.boolAnd broadcast x y) (.boolAnd broadcast x' y') := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem floating_negation (names : Renaming) (dtype : FloatDType)
    {shape : TileShape} {a b : Op dtype.toTileDType shape}
    (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.negFloat dtype a) (.negFloat dtype b) := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, inside.safety]

private theorem equality_test (names : Renaming) {a b out : TileShape}
    {dtype : TileDType} (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.eq kind broadcast x y) (.eq kind broadcast x' y') := by
  constructor
  · intro α _ M precision state
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision limit state
    simp only [Safety.safeOp, left.safety, right.safety]

open Lean Meta Elab Tactic

/-- Rules for exact renaming of the arithmetic and masks in the attention gradient. -/
private def gradientRule : Name → Name → Option Name
  | ``ProgramCorrespondence, ``List.cons => some ``ProgramCorrespondence.cons
  | ``StatementCorrespondence, ``ComputeStmt.assign => some ``assignment_between
  | ``OpCorrespondence, ``Op.reduceMax => some ``maximum
  | ``OpCorrespondence, ``Op.exp => some ``exponential
  | ``OpCorrespondence, ``Op.log => some ``logarithm
  | ``OpCorrespondence, ``Op.add => some ``addition
  | ``OpCorrespondence, ``Op.div => some ``division
  | ``OpCorrespondence, ``Op.sub => some ``subtraction
  | ``OpCorrespondence, ``Op.castFloat => some ``RegisterRenaming.cast
  | ``OpCorrespondence, ``Op.withPrecision => some ``precision_scope
  | ``OpCorrespondence, ``Op.boolAnd => some ``conjunction
  | ``OpCorrespondence, ``Op.negFloat => some ``floating_negation
  | ``OpCorrespondence, ``Op.eq => some ``equality_test
  | ``OpCorrespondence, ``Op.ref => some ``reference_between
  | ``OpCorrespondence, ``Op.arange => some ``RegisterRenaming.range
  | ``OpCorrespondence, ``Op.const => some ``real_constant
  | ``OpCorrespondence, ``Op.constNat => some ``natural_constant
  | ``OpCorrespondence, ``Op.constInt => some ``integer_constant
  | ``OpCorrespondence, ``Op.constFloat => some ``floating_constant
  | ``OpCorrespondence, ``Op.negInf => some ``negative_infinity
  | ``OpCorrespondence, ``Op.castNatToInt => some ``signed_cast
  | ``OpCorrespondence, ``Op.constBool => some ``boolean_constant
  | ``OpCorrespondence, ``Op.mul => some ``multiplication
  | ``OpCorrespondence, ``Op.full => some ``full_tile
  | ``OpCorrespondence, ``Op.pow => some ``power
  | ``OpCorrespondence, ``Op.rsqrt => some ``inverse_sqrt
  | ``OpCorrespondence, ``Op.reduceSum => some ``sum_axis
  | ``OpCorrespondence, ``Op.reduceSumTyped => some ``sum_axis_typed
  | ``OpCorrespondence, ``Op.mod => some ``remainder
  | ``OpCorrespondence, ``Op.gt => some ``greater
  | ``OpCorrespondence, ``Op.ge => some ``greater_or_equal
  | ``OpCorrespondence, ``Op.lt => some ``strict_less
  | ``OpCorrespondence, ``Op.where => some ``select
  | ``OpCorrespondence, ``Op.broadcast => some ``scalar_broadcast
  | ``OpCorrespondence, ``Op.load => some ``load_between
  | ``OpCorrespondence, ``Op.expandDim => some ``expand_axis
  | ``OpCorrespondence, ``Op.dot => some ``untyped_dot
  | ``OpCorrespondence, ``Op.dotTyped => some ``typed_dot
  | ``ProgramCorrespondence, ``List.nil => some ``ProgramCorrespondence.empty
  | _, _ => none

private partial def proveGradientCorrespondence (goal : MVarId) : TacticM Unit :=
  goal.withContext do
    let (predicate, args) := (← instantiateMVars (← goal.getType)).getAppFnArgs
    let offset := if predicate == ``OpCorrespondence then 3 else 1
    if predicate == ``Eq then
      goal.refl
    else
      let some term := args[offset]? | throwError "Expected a gradient correspondence"
      let expr ← whnf term
      let ctor := expr.getAppFn.constName
      let rule ←
        if ctor == ``ComputeStmt.assign then do
          let rhs := expr.getAppArgs[3]!
          if rhs.getAppFn.constName == ``ComputeExpr.compute then do
            let computed := rhs.getAppArgs.back!
            if computed.getAppFn.constName == ``ComputeOp.alg then
              let fields := computed.getAppArgs
              let thm ← mkConstWithFreshMVarLevels ``compute_assignment
              pure (some (mkAppN thm #[args[0]!, fields[fields.size - 2]!, expr.getAppArgs[1]!]))
            else
              pure none
          else
            some <$> mkConstWithFreshMVarLevels ``assignment_between
        else
          (gradientRule predicate ctor).mapM fun name => liftMetaM (mkConstWithFreshMVarLevels name)
      match rule with
      | some certificate =>
        for subgoal in ← goal.apply certificate do
          unless ← subgoal.isAssigned do
            proveGradientCorrespondence subgoal
      | none =>
        let saved ← getGoals
        setGoals [goal]
        evalTactic (← `(tactic| prove_register_correspondence))
        setGoals saved

elab "prove_gradient_correspondence" : tactic => do
  proveGradientCorrespondence (← getMainGoal)
  replaceMainGoal []

#axiomsClean maximum
#axiomsClean exponential
#axiomsClean logarithm
#axiomsClean conjunction
#axiomsClean floating_negation
#axiomsClean equality_test

end VeriTile.Triton.FP.Structural.RegisterRenaming
