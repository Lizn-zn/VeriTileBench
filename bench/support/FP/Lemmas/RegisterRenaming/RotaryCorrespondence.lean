import bench.support.FP.Lemmas.RegisterRenaming.GradientCorrespondence
namespace VeriTile.Triton.FP.Structural.RegisterRenaming

open VeriTile Triton FP.Structural

private theorem natural_to_real (names : Renaming) {shape : TileShape}
    {a b : Op .nat shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.natToReal a) (.natToReal b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

private theorem index_to_natural (names : Renaming) {shape : TileShape}
    {a b : Op .int shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.castIntToNat a) (.castIntToNat b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

private theorem floor_division (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : IntegralDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.floorDiv kind broadcast x y) (.floorDiv kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

private theorem cosine (names : Renaming) {shape : TileShape}
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.cos a) (.cos b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

private theorem sine (names : Renaming) {shape : TileShape}
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.sin a) (.sin b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

private theorem inequality_test (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.ne kind broadcast x y) (.ne kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, left.safety M p limits s, right.safety M p limits s]

private theorem at_most (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.le kind broadcast x y) (.le kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, left.safety M p limits s, right.safety M p limits s]

open Lean Meta Elab Tactic

private def rotaryRule : Name → Option Name
  | ``List.cons => some ``ProgramCorrespondence.cons
  | ``List.nil => some ``ProgramCorrespondence.empty
  | ``ComputeStmt.assign => some ``assignment_between
  | ``ComputeStmt.forRangeDyn => some ``dynamic_range
  | ``ComputeStmt.store => some ``store_between
  | ``Op.add => some ``addition
  | ``Op.sub => some ``subtraction
  | ``Op.mul => some ``multiplication
  | ``Op.div => some ``division
  | ``Op.floorDiv => some ``floor_division
  | ``Op.mod => some ``remainder
  | ``Op.pow => some ``power
  | ``Op.sin => some ``sine
  | ``Op.cos => some ``cosine
  | ``Op.natToReal => some ``natural_to_real
  | ``Op.castNatToInt => some ``signed_cast
  | ``Op.castIntToNat => some ``index_to_natural
  | ``Op.castFloat => some ``RegisterRenaming.cast
  | ``Op.withPrecision => some ``precision_scope
  | ``Op.ne => some ``inequality_test
  | ``Op.le => some ``at_most
  | ``Op.lt => some ``strict_less
  | ``Op.where => some ``select
  | ``Op.broadcast => some ``scalar_broadcast
  | ``Op.load => some ``load_between
  | _ => none

private partial def proveRotaryCorrespondence (goal : MVarId) : TacticM Unit :=
  goal.withContext do
    let (predicate, args) := (← instantiateMVars (← goal.getType)).getAppFnArgs
    if predicate == ``Eq then
      goal.refl
    else
      let source ← whnf args[(if predicate == ``OpCorrespondence then 3 else 1)]!
      let ctor := source.getAppFn.constName
      let rule ←
        if ctor == ``ComputeStmt.assign || ctor == ``ComputeStmt.store then do
          let rhs := source.getAppArgs[3]!
          if rhs.getAppFn.constName == ``ComputeExpr.compute then do
            let op := rhs.getAppArgs.back!
            let fields := op.getAppArgs
            let name := if op.getAppFn.constName == ``ComputeOp.load then ``compute_fp32_load
              else if ctor == ``ComputeStmt.store then ``compute_store else ``compute_assignment
            let certificate ← mkConstWithFreshMVarLevels name
            let descriptor := if name == ``compute_fp32_load then source.getAppArgs[1]!
              else fields[fields.size - 2]!
            pure (some (mkAppN certificate (if name == ``compute_fp32_load then #[args[0]!, descriptor]
              else #[args[0]!, descriptor, source.getAppArgs[1]!])))
          else
            (rotaryRule ctor).mapM fun name => liftMetaM (mkConstWithFreshMVarLevels name)
        else
          (rotaryRule ctor).mapM fun name => liftMetaM (mkConstWithFreshMVarLevels name)
      match rule with
      | some certificate =>
        for subgoal in ← goal.apply certificate do
          unless ← subgoal.isAssigned do
            proveRotaryCorrespondence subgoal
      | none =>
        let saved ← getGoals
        setGoals [goal]
        evalTactic (← `(tactic| prove_gradient_correspondence))
        setGoals saved

elab "prove_rotary_correspondence" : tactic => do
  proveRotaryCorrespondence (← getMainGoal)
  replaceMainGoal []

#axiomsClean natural_to_real
#axiomsClean index_to_natural
#axiomsClean floor_division
#axiomsClean inequality_test
#axiomsClean at_most
#axiomsClean cosine
#axiomsClean sine

end VeriTile.Triton.FP.Structural.RegisterRenaming

