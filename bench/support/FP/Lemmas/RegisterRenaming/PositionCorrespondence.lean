import bench.support.FP.Lemmas.RegisterRenaming.GradientCorrespondence
namespace VeriTile.Triton.FP.Structural.RegisterRenaming

open VeriTile Triton FP.Structural

private theorem position_as_real (names : Renaming) {shape : TileShape}
    {x y : Op .nat shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.natToReal x) (.natToReal y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

private theorem position_as_nat (names : Renaming) {shape : TileShape}
    {x y : Op .int shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.castIntToNat x) (.castIntToNat y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

private theorem position_sine (names : Renaming) {shape : TileShape}
    {x y : Op .real shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.sin x) (.sin y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

private theorem position_cosine (names : Renaming) {shape : TileShape}
    {x y : Op .real shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.cos x) (.cos y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

private theorem mask_not (names : Renaming) {shape : TileShape}
    {x y : Op .bool shape} (inside : OpCorrespondence names x y) :
    OpCorrespondence names (.boolNot x) (.boolNot y) := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, inside.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, inside.safety]

private theorem position_le (names : Renaming) {a b shape : TileShape}
    {dt : TileDType} (kind : ComparableDType dt) (broadcast : Broadcast a b shape)
    {x x' : Op dt a} {y y' : Op dt b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.le kind broadcast x y) (.le kind broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem position_ne (names : Renaming) {a b shape : TileShape}
    {dt : TileDType} (kind : ComparableDType dt) (broadcast : Broadcast a b shape)
    {x x' : Op dt a} {y y' : Op dt b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.ne kind broadcast x y) (.ne kind broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem position_eq (names : Renaming) {a b shape : TileShape}
    {dt : TileDType} (kind : ComparableDType dt) (broadcast : Broadcast a b shape)
    {x x' : Op dt a} {y y' : Op dt b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.eq kind broadcast x y) (.eq kind broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem mask_and (names : Renaming) {a b shape : TileShape}
    (broadcast : Broadcast a b shape)
    {x x' : Op .bool a} {y y' : Op .bool b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.boolAnd broadcast x y) (.boolAnd broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem mask_or (names : Renaming) {a b shape : TileShape}
    (broadcast : Broadcast a b shape)
    {x x' : Op .bool a} {y y' : Op .bool b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.boolOr broadcast x y) (.boolOr broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

private theorem position_floor_div (names : Renaming) {a b shape : TileShape}
    {dt : TileDType} (kind : IntegralDType dt) (broadcast : Broadcast a b shape)
    {x x' : Op dt a} {y y' : Op dt b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.floorDiv kind broadcast x y) (.floorDiv kind broadcast x' y') := by
  constructor
  · intro α _ M precision s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M precision bounds s
    simp only [Safety.safeOp, left.safety, right.safety]

open Lean Meta Elab Tactic

private def positionRule : Name → Option Name
  | ``List.cons => some ``ProgramCorrespondence.cons
  | ``ComputeStmt.assign => some ``assignment_between
  | ``ComputeStmt.store => some ``store_between
  | ``ComputeStmt.forRangeDyn => some ``dynamic_range
  | ``Op.natToReal => some ``position_as_real
  | ``Op.castIntToNat => some ``position_as_nat
  | ``Op.sin => some ``position_sine
  | ``Op.cos => some ``position_cosine
  | ``Op.boolNot => some ``mask_not
  | ``Op.le => some ``position_le
  | ``Op.ne => some ``position_ne
  | ``Op.eq => some ``position_eq
  | ``Op.boolAnd => some ``mask_and
  | ``Op.boolOr => some ``mask_or
  | ``Op.castFloat => some ``RegisterRenaming.cast
  | ``Op.withPrecision => some ``precision_scope
  | ``Op.add => some ``addition
  | ``Op.sub => some ``subtraction
  | ``Op.mul => some ``multiplication
  | ``Op.div => some ``division
  | ``Op.floorDiv => some ``position_floor_div
  | ``Op.where => some ``select
  | ``Op.lt => some ``strict_less
  | ``Op.gt => some ``greater
  | ``Op.ge => some ``greater_or_equal
  | ``Op.mod => some ``remainder
  | ``Op.load => some ``load_between
  | ``Op.expandDim => some ``expand_axis
  | ``Op.broadcast => some ``scalar_broadcast
  | ``Op.castNatToInt => some ``signed_cast
  | ``Op.full => some ``full_tile
  | _ => none

private partial def provePositionCorrespondence (goal : MVarId) : TacticM Unit :=
  goal.withContext do
    let (predicate, args) := (← instantiateMVars (← goal.getType)).getAppFnArgs
    if predicate == ``Eq then
      goal.refl
    else
      let position := if predicate == ``OpCorrespondence then 3 else 1
      let some term := args[position]? | throwError "Expected positional correspondence"
      let expression ← whnf term
      let ctor := expression.getAppFn.constName
      let proof ←
        if (ctor == ``ComputeStmt.assign || ctor == ``ComputeStmt.store) &&
            (expression.getAppArgs[3]!).getAppFn.constName == ``ComputeExpr.compute then do
          let computed := (expression.getAppArgs[3]!).getAppArgs.back!
          let actual := computed.getAppArgs
          if computed.getAppFn.constName == ``ComputeOp.load then
            pure (some (mkAppN (← mkConstWithFreshMVarLevels ``compute_fp32_load)
              #[args[0]!, expression.getAppArgs[1]!]))
          else
            let rule := if ctor == ``ComputeStmt.assign then ``compute_assignment else ``compute_store
            pure (some (mkAppN (← mkConstWithFreshMVarLevels rule)
              #[args[0]!, actual[actual.size - 2]!, expression.getAppArgs[1]!]))
        else
          (positionRule ctor).mapM fun name => liftMetaM (mkConstWithFreshMVarLevels name)
      match proof with
      | some binding =>
        for child in ← goal.apply binding do
          unless ← child.isAssigned do
            provePositionCorrespondence child
      | none =>
        let saved ← getGoals
        setGoals [goal]
        evalTactic (← `(tactic| prove_gradient_correspondence))
        setGoals saved

/-- Check renaming through the signed position calculations and boolean masks. -/
elab "prove_position_correspondence" : tactic => do
  provePositionCorrespondence (← getMainGoal)
  replaceMainGoal []

#axiomsClean position_as_real
#axiomsClean position_as_nat
#axiomsClean position_sine
#axiomsClean position_cosine
#axiomsClean mask_not
#axiomsClean position_le
#axiomsClean position_ne
#axiomsClean position_eq
#axiomsClean mask_and
#axiomsClean mask_or
#axiomsClean position_floor_div

end VeriTile.Triton.FP.Structural.RegisterRenaming
