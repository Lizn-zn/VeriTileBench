import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit
import Mathlib.Logic.Equiv.Basic
import Lean

namespace VeriTile.Triton.FP.Structural.RegisterRenaming

open VeriTile Triton

noncomputable section

variable {α : Type}

/-- Register and region names are independent, preserving values and coordinates. -/
structure Renaming where
  registers : RegName ≃ RegName
  regions : RegionName ≃ RegionName

def Renaming.symm (names : Renaming) : Renaming :=
  ⟨names.registers.symm,names.regions.symm⟩

def Renaming.registerOnly (registers : RegName ≃ RegName) : Renaming :=
  ⟨registers,Equiv.refl _⟩

def sourceBounds (names : Renaming) (limits : RegionName → Nat) : RegionName → Nat :=
  fun region => limits (names.regions region)

def renameRegion (names : Renaming) {dtype : TileDType} (r : Region dtype) : Region dtype :=
  Region.cast (names.regions (Region.cast r))

theorem rename_region_key (names : Renaming) {dtype : TileDType} (r : Region dtype) :
    (Region.cast (renameRegion names r) : RegionName) = names.regions (Region.cast r) := by
  simp only [renameRegion,Region.cast_cast,Region.cast_id]

private theorem inverse_name_eq {β : Type} (names : β ≃ β) (before after : β) :
    (names.symm after = before) ↔ after = names before := by
  constructor
  · intro eq
    exact (names.apply_symm_apply after).symm.trans (congrArg names eq)
  · intro eq
    rw [eq, names.symm_apply_apply]

/-- Apply the checked bijections to the register file and memory. -/
def relabel (names : Renaming) (s : State α) : State α :=
  { s with
    regs := fun dtype shape name => s.regs dtype shape (names.registers.symm name)
    mem := fun name offset => s.mem (names.regions.symm name) offset
    undef := fun dtype name offset => s.undef dtype (names.regions.symm name) offset }

@[simp] theorem relabel_mem (names : Renaming) (s : State α)
    (region : RegionName) (offset : Nat) :
    (relabel names s).mem (names.regions region) offset = s.mem region offset := by
  simp only [relabel, Equiv.symm_apply_apply]

@[simp] theorem relabel_undef (names : Renaming) (s : State α) (dtype : TileDType)
    (region : RegionName) (offset : Nat) :
    (relabel names s).undef dtype (names.regions region) offset = s.undef dtype region offset := by
  simp only [relabel, Equiv.symm_apply_apply]

@[simp] theorem relabel_ref (names : Renaming) (s : State α)
    (dtype : TileDType) (shape : TileShape) (name : RegName) :
    (relabel names s).regs dtype shape (names.registers name) = s.regs dtype shape name := by
  simp only [relabel, Equiv.symm_apply_apply]

theorem relabel_set_reg (names : Renaming) (s : State α)
    (name : RegName) (dtype : TileDType) (shape : TileShape) (v : Values α dtype shape) :
    relabel names (s.setReg name dtype shape v) =
      (relabel names s).setReg (names.registers name) dtype shape v := by
  cases s with
  | mk mem regs pids numPids undef =>
    simp only [relabel, State.setReg]
    congr
    funext d sh n
    simp only [inverse_name_eq names.registers]

structure OpCorrespondence (names : Renaming) {dtype : TileDType}
    {shape : TileShape} (source renamed : Op dtype shape) : Prop where
  evaluation : ∀ {α : Type} [Inhabited α] (M : Algebra α) (precision : Option ComputeDType) (s : State α),
    evalOp M precision renamed (relabel names s) = evalOp M precision source s
  safety : ∀ {α : Type} [Inhabited α] (M : Algebra α) (precision : Option ComputeDType)
      (limit : RegionName → Nat) (s : State α),
    Safety.safeOp M precision limit (relabel names s) renamed ↔ Safety.safeOp M precision (sourceBounds names limit) s source

theorem reference (names : Renaming) (dtype : TileDType) (shape : TileShape)
    (name : RegName) :
    OpCorrespondence names (.ref dtype shape name) (.ref dtype shape (names.registers name)) := by
  constructor
  · intro α _ M p s
    simpa only [evalOp_unfold] using relabel_ref names s dtype shape name
  · intro α _ M p limit s
    simp only [Safety.safeOp.eq_def]

theorem addition (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : NumericDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.add kind broadcast x y) (.add kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem subtraction (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : NumericDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.sub kind broadcast x y) (.sub kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem multiplication (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : NumericDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.mul kind broadcast x y) (.mul kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem division (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : NumericDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.div kind broadcast x y) (.div kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem remainder (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : IntegralDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.mod kind broadcast x y) (.mod kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem cast (names : Renaming) (src dst : FloatDType) {shape : TileShape}
    {a b : Op src.toTileDType shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.castFloat src dst a) (.castFloat src dst b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    conv_lhs => rw [Safety.safeOp.eq_def]
    conv_rhs => rw [Safety.safeOp.eq_def]
    exact inside.safety M p limits s

theorem region_load (names : Renaming) (dtype : TileDType) (r : Region dtype)
    {shape : TileShape} {i j : Op .nat shape} (offset : OpCorrespondence names i j)
    (padding : PaddingOption) :
    OpCorrespondence names (.load dtype (.region r i) .none padding)
      (.load dtype (.region (renameRegion names r) j) .none padding) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, offset.evaluation]
    cases evalOp M p i s with
    | none => rfl
    | some offsets => simp [Option.bind, rename_region_key, relabel_mem, relabel_undef]
  · intro α _ M p limits s
    conv_lhs => rw [Safety.safeOp.eq_def]
    conv_rhs => rw [Safety.safeOp.eq_def]
    dsimp only
    simp only [Safety.addressSafe, Safety.maskActive, offset.evaluation, offset.safety, rename_region_key, sourceBounds]

structure StatementCorrespondence (names : Renaming)
    (source renamed : ComputeStmt) : Prop where
  execution : ∀ {α : Type} [Inhabited α] (M : Algebra α) (s : State α),
    step M renamed (relabel names s) = (step M source s).map (relabel names)
  safety : ∀ {α : Type} [Inhabited α] (M : Algebra α) (limits : RegionName → Nat) (s : State α),
    Safety.stepSafe M limits renamed (relabel names s) ↔ Safety.stepSafe M (sourceBounds names limits) source s

private theorem relabel_write (names : Renaming) (s : State α) (r : RegionName)
    (offset : Nat) (word : Cell α) :
    relabel names (s.write r offset word) = (relabel names s).write (names.regions r) offset word := by
  cases s with
  | mk mem regs pids numPids undef =>
    simp only [relabel, State.write, inverse_name_eq names.regions]

private theorem relabel_writes {ι : Type} (names : Renaming)
    (s : State α) (r : RegionName) (offsets : ι → Nat) (words : ι → Cell α) (lanes : List ι) :
    relabel names (lanes.foldl (fun t i => t.write r (offsets i) (words i)) s) =
      lanes.foldl (fun t i => t.write (names.regions r) (offsets i) (words i)) (relabel names s) := by
  induction lanes generalizing s with
  | nil => rfl
  | cons i rest ih =>
    simp only [List.foldl_cons, ← relabel_write names s r (offsets i) (words i)]
    exact ih (s.write r (offsets i) (words i))

theorem natural_constant (names : Renaming) (n : Nat) :
    OpCorrespondence names (.constNat n) (.constNat n) := by
  constructor <;> intros <;> simp only [evalOp, Safety.safeOp]

theorem real_constant (names : Renaming) (x : ℝ) :
    OpCorrespondence names (.const x) (.const x) := by
  constructor <;> intros <;> simp only [evalOp, Safety.safeOp]

theorem precision_scope (names : Renaming) (dtype : FloatDType)
    (precision : IndexComputePrecision) {shape : TileShape}
    {a b : Op dtype.toTileDType shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.withPrecision dtype precision a) (.withPrecision dtype precision b) := by
  constructor
  · intro α _ M p s
    conv_lhs => rw [evalOp_unfold]
    conv_rhs => rw [evalOp_unfold]
    exact inside.evaluation M (some (match precision with | .fp32 => .fp32 | .fp64 => .fp64)) s
  · intro α _ M p limit s
    conv_lhs => rw [Safety.safeOp.eq_def]
    conv_rhs => rw [Safety.safeOp.eq_def]
    exact inside.safety M (some (match precision with | .fp32 => .fp32 | .fp64 => .fp64)) limit s

theorem boolean_constant (names : Renaming) (b : Bool) :
    OpCorrespondence names (.constBool b) (.constBool b) := by
  constructor <;> intros <;> simp only [evalOp, Safety.safeOp]

theorem range (names : Renaming) (rows : Nat) :
    OpCorrespondence names (.arange rows) (.arange rows) := by
  constructor <;> intros <;> simp only [evalOp, Safety.safeOp]

theorem scalar_broadcast (names : Renaming) (shape : TileShape) {dtype : TileDType}
    {left right : Op dtype []} (inner : OpCorrespondence names left right) :
    OpCorrespondence names (.broadcast left shape) (.broadcast right shape) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inner.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inner.safety]

theorem strict_less (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.lt kind broadcast x y) (.lt kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limit s
    simp only [Safety.safeOp, left.safety M p limit s, right.safety M p limit s]

theorem greater_or_equal (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.ge kind broadcast x y) (.ge kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, left.safety, right.safety]

theorem select (names : Renaming) {shape : TileShape} {dtype : TileDType}
    {c c' : Op .bool shape} {x x' y y' : Op dtype shape}
    (test : OpCorrespondence names c c') (yes : OpCorrespondence names x x')
    (no : OpCorrespondence names y y') :
    OpCorrespondence names (.where c x y) (.where c' x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, test.evaluation, yes.evaluation, no.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, test.safety, yes.safety, no.safety]

theorem expression_assignment (names : Renaming) (dtype : AlgDType) (shape : TileShape)
    (name : RegName) {source renamed : Op dtype shape}
    (correspond : OpCorrespondence names source renamed) :
    StatementCorrespondence names (.assign dtype shape name (.alg source))
      (.assign dtype shape (names.registers name) (.alg renamed)) := by
  constructor
  · intro α _ M s
    simp only [step, evalExpr, correspond.evaluation]
    cases evalOp M none source s with
    | none => rfl
    | some v => exact congrArg some (relabel_set_reg names s name dtype shape v).symm
  · intro α _ M limit s
    simpa only [Safety.stepSafe, Safety.safeExpr] using correspond.safety M none limit s

theorem expression_store (names : Renaming) (dtype : AlgDType) (shape : TileShape)
    (r : Region dtype) {offset renamedOffset : Op .nat shape} {value renamedValue : Op dtype shape}
    (addresses : OpCorrespondence names offset renamedOffset)
    (words : OpCorrespondence names value renamedValue) :
    StatementCorrespondence names
      (.store dtype shape (.region r offset) (.alg value) .none)
      (.store dtype shape (.region (renameRegion names r) renamedOffset) (.alg renamedValue) .none) := by
  constructor
  · intro α _ M s
    simp only [step, evalExpr, store, addresses.evaluation, words.evaluation, rename_region_key]
    cases evalOp M none value s with
    | none => rfl
    | some cells =>
      cases evalOp M none offset s with
      | none => rfl
      | some offs =>
        exact congrArg some (relabel_writes names s (Region.cast r) offs
          (fun i => Cell.mk dtype (cells i)) (TileShape.allIndices shape)).symm
  · intro α _ M limits s
    simp only [Safety.stepSafe, Safety.safeExpr, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, addresses.evaluation, addresses.safety, words.safety, rename_region_key, sourceBounds]

@[simp] theorem relabel_inverse (names : Renaming) (s : State α) :
    relabel names (relabel names.symm s) = s := by
  cases s
  simp only [relabel, Renaming.symm, Equiv.symm_symm, Equiv.apply_symm_apply]

theorem relabel_frame {names : Renaming} {initial done : State α}
    {writes : List RegionName}
    (frame : ∀ r i, r ∉ writes → done.mem r i = (relabel names.symm initial).mem r i) :
    ∀ r i, r ∉ writes.map names.regions → (relabel names done).mem r i = initial.mem r i := by
  intro r i away
  have old : names.regions.symm r ∉ writes := fun known =>
    away (List.mem_map.mpr ⟨names.regions.symm r, known, names.regions.apply_symm_apply r⟩)
  calc
    (relabel names done).mem r i = (relabel names (relabel names.symm initial)).mem r i :=
      frame (names.regions.symm r) i old
    _ = initial.mem r i := by rw [relabel_inverse]

#axiomsClean relabel_frame

#axiomsClean expression_assignment
#axiomsClean expression_store

/-- A pointwise witness that the statement order and operands are preserved. -/
inductive ProgramCorrespondence (names : Renaming) : List ComputeStmt → List ComputeStmt → Prop
  | empty : ProgramCorrespondence names [] []
  | cons {a b : ComputeStmt} {left right : List ComputeStmt} :
      StatementCorrespondence names a b →
      ProgramCorrespondence names left right →
      ProgramCorrespondence names (a :: left) (b :: right)

theorem ProgramCorrespondence.execution {names : Renaming}
    {left right : List ComputeStmt} (same : ProgramCorrespondence names left right)
    {α : Type} [Inhabited α] (M : Algebra α) (s : State α) :
    run M right (relabel names s) = (run M left s).map (relabel names) := by
  induction same generalizing s with
  | empty => simp only [run.eq_def, Option.map_some]
  | @cons a b lhs rhs head tail ih =>
    simp only [run, head.execution]
    cases step M a s with
    | none => rfl
    | some next => exact ih next

theorem ProgramCorrespondence.safety {names : Renaming}
    {left right : List ComputeStmt} (same : ProgramCorrespondence names left right)
    {α : Type} [Inhabited α] (M : Algebra α) (limits : RegionName → Nat) (s : State α) :
    Safety.traceSafeList M limits right (relabel names s) ↔ Safety.traceSafeList M (sourceBounds names limits) left s := by
  induction same generalizing s with
  | empty => simp only [Safety.traceSafeList.eq_def]
  | @cons a b lhs rhs head tail ih =>
    simp only [Safety.traceSafeList, head.execution, head.safety]
    cases step M a s with
    | none => rfl
    | some next => exact and_congr_right' (ih next)

theorem ProgramCorrespondence.transfer {names : Renaming}
    {left right : List ComputeStmt} (same : ProgramCorrespondence names left right)
    {α : Type} [Inhabited α] (M : Algebra α) (limits : RegionName → Nat)
    (s t : State α) (ran : run M left (relabel names.symm s) = some t)
    (safe : Safety.traceSafeList M (sourceBounds names limits) left (relabel names.symm s)) :
    run M right s = some (relabel names t) ∧ Safety.traceSafeList M limits right s := by
  constructor
  · simpa only [relabel_inverse,ran,Option.map_some] using same.execution M (relabel names.symm s)
  · exact (relabel_inverse names s) ▸ ((same.safety M limits (relabel names.symm s)).mpr safe)

#axiomsClean ProgramCorrespondence.transfer
#axiomsClean ProgramCorrespondence.execution
#axiomsClean ProgramCorrespondence.safety
#axiomsClean addition
#axiomsClean multiplication
#axiomsClean division
#axiomsClean remainder
#axiomsClean cast
#axiomsClean region_load
#axiomsClean reference
#axiomsClean relabel_set_reg


theorem expand_axis (names : Renaming) {dtype : TileDType} {shape : TileShape}
    (dimension : Fin (shape.length + 1)) {a b : Op dtype shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.expandDim dimension a) (.expandDim dimension b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

theorem untyped_dot (names : Renaming) {batch : TileShape} {m k n : Nat}
    {a a' : Op .real (batch ++ [m, k])}
    {b b' : Op .real (batch ++ [k, n])}
    (options : DotOptions) (x : OpCorrespondence names a a') (y : OpCorrespondence names b b') :
    OpCorrespondence names (.dot a b options) (.dot a' b' options) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, x.evaluation, y.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, x.safety, y.safety]

theorem typed_dot (names : Renaming) (left right out : FloatDType)
    {batch : TileShape} {m k n : Nat}
    {a a' : Op left.toTileDType (batch ++ [m,k])}
    {b b' : Op right.toTileDType (batch ++ [k,n])}
    (options : DotOptions) (x : OpCorrespondence names a a') (y : OpCorrespondence names b b') :
    OpCorrespondence names (.dotTyped left right out a b options) (.dotTyped left right out a' b' options) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, x.evaluation, y.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, x.safety, y.safety]

theorem reference_between (names : Renaming) (dtype : TileDType) (shape : TileShape)
    (before after : RegName) (matched : names.registers before = after) :
    OpCorrespondence names (.ref dtype shape before) (.ref dtype shape after) := by
  rw [← matched]
  exact reference names dtype shape before

theorem assignment_between (names : Renaming) (dtype : AlgDType) (shape : TileShape)
    (before after : RegName) (matched : names.registers before = after)
    {source renamed : Op dtype shape} (correspond : OpCorrespondence names source renamed) :
    StatementCorrespondence names (.assign dtype shape before (.alg source))
      (.assign dtype shape after (.alg renamed)) := by
  rw [← matched]
  exact expression_assignment names dtype shape before correspond

theorem load_between (names : Renaming) (dtype : TileDType) (r q : Region dtype)
    (matched : renameRegion names r = q) {shape : TileShape} {i j : Op .nat shape}
    (offset : OpCorrespondence names i j) (padding : PaddingOption) :
    OpCorrespondence names (.load dtype (.region r i) .none padding)
      (.load dtype (.region q j) .none padding) := by
  rw [← matched]
  exact region_load names dtype r offset padding

theorem store_between (names : Renaming) (dtype : AlgDType) (shape : TileShape)
    (r q : Region dtype) (matched : renameRegion names r = q)
    {offset renamedOffset : Op .nat shape} {value renamedValue : Op dtype shape}
    (addresses : OpCorrespondence names offset renamedOffset)
    (words : OpCorrespondence names value renamedValue) :
    StatementCorrespondence names
      (.store dtype shape (.region r offset) (.alg value) .none)
      (.store dtype shape (.region q renamedOffset) (.alg renamedValue) .none) := by
  rw [← matched]
  exact expression_store names dtype shape r addresses words

private theorem range_execution {names : Renaming} {left right : List ComputeStmt}
    (same : ProgramCorrespondence names left right) {α : Type} [Inhabited α]
    (M : Algebra α) (index : RegName) (start stop stride : Nat) (s : State α) :
    Structural.range M (names.registers index) start stop stride right (relabel names s) =
      (Structural.range M index start stop stride left s).map (relabel names) := by
  conv_lhs => rw [Structural.range.eq_def]
  conv_rhs =>
    arg 2
    rw [Structural.range.eq_def]
  by_cases zero : stride = 0
  · simp only [if_pos zero, Option.map_some]
  · by_cases inside : start < stop
    · simp only [if_neg zero, if_pos inside, ← relabel_set_reg, same.execution]
      cases run M left (s.setReg index .nat [] (fun _ => start)) with
      | none => rfl
      | some t => exact range_execution same M index (start + stride) stop stride t
    · simp only [if_neg zero, if_neg inside, Option.map_some]
termination_by stop - start
decreasing_by omega

private theorem range_safety {names : Renaming} {left right : List ComputeStmt}
    (same : ProgramCorrespondence names left right) {α : Type} [Inhabited α]
    (M : Algebra α) (limits : RegionName → Nat) (index : RegName)
    (start stop stride : Nat) (s : State α) :
    Safety.rangeSafe M limits (names.registers index) start stop stride right (relabel names s) ↔
      Safety.rangeSafe M (sourceBounds names limits) index start stop stride left s := by
  conv_lhs => rw [Safety.rangeSafe.eq_def]
  conv_rhs => rw [Safety.rangeSafe.eq_def]
  by_cases zero : stride = 0
  · simp only [if_pos zero]
  · by_cases inside : start < stop
    · simp only [if_neg zero, if_pos inside, ← relabel_set_reg, same.safety, same.execution]
      cases run M left (s.setReg index .nat [] (fun _ => start)) with
      | none => rfl
      | some t => exact and_congr_right' (range_safety same M limits index (start + stride) stop stride t)
    · simp only [if_neg zero, if_neg inside]
termination_by stop - start
decreasing_by omega

theorem dynamic_range (names : Renaming) (sourceIndex targetIndex : RegName)
    (indexBinding : names.registers sourceIndex = targetIndex)
    {a a' b b' d d' : Op .nat []}
    (start : OpCorrespondence names a a') (stop : OpCorrespondence names b b')
    (stride : OpCorrespondence names d d') {left right : List ComputeStmt}
    (body : ProgramCorrespondence names left right) :
    StatementCorrespondence names (.forRangeDyn sourceIndex a b d left)
      (.forRangeDyn targetIndex a' b' d' right) := by
  rw [← indexBinding]
  constructor
  · intro α _ M s
    simp only [step, start.evaluation, stop.evaluation, stride.evaluation]
    cases evalOp M none a s <;> cases evalOp M none b s <;> cases evalOp M none d s <;> try rfl
    exact range_execution body M sourceIndex _ _ _ s
  · intro α _ M limits s
    simp only [Safety.stepSafe, start.evaluation, stop.evaluation, stride.evaluation,
      start.safety, stop.safety, stride.safety]
    cases evalOp M none a s <;> cases evalOp M none b s <;> cases evalOp M none d s <;> try rfl
    exact and_congr_right' (and_congr_right' (and_congr_right'
      (range_safety body M limits sourceIndex _ _ _ s)))

#axiomsClean dynamic_range


theorem compute_assignment (names : Renaming) (precision : ComputeDType) (shape : TileShape)
    (before after : RegName) (matched : names.registers before = after)
    {source renamed : Op precision.eraseDType shape}
    (correspond : OpCorrespondence names source renamed) :
    StatementCorrespondence names
      (.assign precision.eraseDType shape before (.compute (.alg precision source)))
      (.assign precision.eraseDType shape after (.compute (.alg precision renamed))) := by
  rw [← matched]
  constructor
  · intro α _ M s
    simp only [step, evalExpr, evalComputeOp, correspond.evaluation]
    cases evalOp M (some precision) source s with
    | none => rfl
    | some v => exact congrArg some (relabel_set_reg names s before precision.eraseDType shape v).symm
  · intro α _ M limits s
    simpa only [Safety.stepSafe, Safety.safeExpr, Safety.safeCompute] using
      correspond.safety M (some precision) limits s

theorem compute_store (names : Renaming) (precision : ComputeDType) (shape : TileShape)
    (r q : Region precision.eraseDType) (matched : renameRegion names r = q)
    {offset renamedOffset : Op .nat shape} {value renamedValue : Op precision.eraseDType shape}
    (addresses : OpCorrespondence names offset renamedOffset)
    (words : OpCorrespondence names value renamedValue) :
    StatementCorrespondence names
      (.store precision.eraseDType shape (.region r offset) (.compute (.alg precision value)) .none)
      (.store precision.eraseDType shape (.region q renamedOffset) (.compute (.alg precision renamedValue)) .none) := by
  rw [← matched]
  constructor
  · intro α _ M s
    simp only [step, evalExpr, evalComputeOp, store, addresses.evaluation, words.evaluation,
      rename_region_key]
    cases evalOp M (some precision) value s with
    | none => rfl
    | some cells =>
      cases evalOp M none offset s with
      | none => rfl
      | some offs =>
        exact congrArg some (relabel_writes names s (Region.cast r) offs
          (fun i => Cell.mk precision.eraseDType (cells i)) (TileShape.allIndices shape)).symm
  · intro α _ M limits s
    simp only [Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, addresses.evaluation, addresses.safety, words.safety,
      rename_region_key, sourceBounds]

theorem evaluated_assignment (names : Renaming) {dtype : ComputeDType} {shape : TileShape}
    (reg : RegName) {source target : ComputeOp dtype shape}
    (evaluation : ∀ {α : Type} [Inhabited α] (M : Algebra α) (s : State α),
      evalComputeOp M target (relabel names s) = evalComputeOp M source s)
    (safe : ∀ {α : Type} [Inhabited α] (M : Algebra α) (limits : RegionName → Nat) (s : State α),
      Safety.safeCompute M limits (relabel names s) target ↔
      Safety.safeCompute M (sourceBounds names limits) s source) :
    StatementCorrespondence names
      (.assign dtype.eraseDType shape reg (.compute source))
      (.assign dtype.eraseDType shape (names.registers reg) (.compute target)) := by
  constructor
  · intro α _ M s
    simp only [step, evalExpr, evaluation]
    cases evalComputeOp M source s with
    | none => rfl
    | some v => exact congrArg some (relabel_set_reg names s reg dtype.eraseDType shape v).symm
  · intro α _ M limits s
    simpa only [Safety.stepSafe, Safety.safeExpr] using safe M limits s

theorem compute_fp32_load (names : Renaming) (shape : TileShape)
    (before after : RegName) (regName : names.registers before = after)
    (source destination : RegionName) (regionName : renameRegion names source = destination)
    {i j : Op .nat shape} (offsets : OpCorrespondence names i j) (padding : PaddingOption) :
    StatementCorrespondence names
      (.assign .real shape before (.compute (.load .fp32 (.region source i) .none padding)))
      (.assign .real shape after (.compute (.load .fp32 (.region destination j) .none padding))) := by
  subst after
  subst destination
  have loaded := region_load names .real source offsets padding
  refine evaluated_assignment (dtype := .fp32) names before ?_ ?_
  · intro α _ M s
    exact congrArg
      (fun data : Option (Values α .real shape) =>
        data.bind (fun values => some (fun lane => M.fp32Load (values lane))))
      (loaded.evaluation M (some .fp32) s)
  · intro α _ M limits s
    exact loaded.safety M (some .fp32) limits s

#axiomsClean compute_fp32_load


theorem integer_constant (names : Renaming) (value : Int) :
    OpCorrespondence names (.constInt value) (.constInt value) :=
  ⟨fun _ _ _ => rfl, fun _ _ _ _ => by simp only [Safety.safeOp]⟩

theorem floating_constant (names : Renaming) (dtype : FloatDType) (value : ℝ) :
    OpCorrespondence names (.constFloat dtype value) (.constFloat dtype value) :=
  ⟨fun _ _ _ => rfl, fun _ _ _ _ => by simp only [Safety.safeOp]⟩

theorem negative_infinity (names : Renaming) :
    OpCorrespondence names .negInf .negInf :=
  ⟨fun _ _ _ => rfl, fun _ _ _ _ => by simp only [Safety.safeOp]⟩

theorem signed_cast (names : Renaming) {shape : TileShape}
    {source target : Op .nat shape} (operands : OpCorrespondence names source target) :
    OpCorrespondence names (.castNatToInt source) (.castNatToInt target) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, operands.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, operands.safety]

theorem greater (names : Renaming) {a b out : TileShape} {dtype : TileDType}
    (kind : ComparableDType dtype) (broadcast : Broadcast a b out)
    {x x' : Op dtype a} {y y' : Op dtype b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.gt kind broadcast x y) (.gt kind broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, left.safety, right.safety]

theorem full_tile (names : Renaming) (shape : TileShape) {dtype : TileDType}
    {a b : Op dtype []} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.full shape a) (.full shape b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

theorem power (names : Renaming) {a b out : TileShape} (broadcast : Broadcast a b out)
    {x x' : Op .real a} {y y' : Op .real b}
    (left : OpCorrespondence names x x') (right : OpCorrespondence names y y') :
    OpCorrespondence names (.pow broadcast x y) (.pow broadcast x' y') := by
  constructor
  · intro α _ M p s
    simp only [evalOp, left.evaluation, right.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, left.safety, right.safety]

theorem inverse_sqrt (names : Renaming) {shape : TileShape}
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.rsqrt a) (.rsqrt b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

theorem sum_axis (names : Renaming) {shape : TileShape}
    (dimension : Fin shape.length) (keepDims : Bool)
    {a b : Op .real shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names (.reduceSum dimension keepDims a) (.reduceSum dimension keepDims b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

theorem sum_axis_typed (names : Renaming) {shape : TileShape}
    (dtype : FloatDType) (dimension : Fin shape.length) (keepDims : Bool)
    {a b : Op dtype.toTileDType shape} (inside : OpCorrespondence names a b) :
    OpCorrespondence names
      (.reduceSumTyped dtype dimension keepDims a) (.reduceSumTyped dtype dimension keepDims b) := by
  constructor
  · intro α _ M p s
    simp only [evalOp, inside.evaluation]
  · intro α _ M p limits s
    simp only [Safety.safeOp, inside.safety]

#axiomsClean compute_assignment
#axiomsClean sum_axis_typed

end

open Lean Meta Elab Tactic

private def expressionRule : Name → Option Name
  | ``Op.ref => some ``reference_between
  | ``Op.arange => some ``RegisterRenaming.range
  | ``Op.const => some ``real_constant
  | ``Op.constNat => some ``natural_constant
  | ``Op.constInt => some ``integer_constant
  | ``Op.constFloat => some ``floating_constant
  | ``Op.negInf => some ``negative_infinity
  | ``Op.castNatToInt => some ``signed_cast
  | ``Op.constBool => some ``boolean_constant
  | ``Op.add => some ``addition
  | ``Op.sub => some ``subtraction
  | ``Op.mul => some ``multiplication
  | ``Op.div => some ``division
  | ``Op.full => some ``full_tile
  | ``Op.pow => some ``power
  | ``Op.rsqrt => some ``inverse_sqrt
  | ``Op.reduceSum => some ``sum_axis
  | ``Op.reduceSumTyped => some ``sum_axis_typed
  | ``Op.mod => some ``remainder
  | ``Op.gt => some ``greater
  | ``Op.ge => some ``greater_or_equal
  | ``Op.lt => some ``strict_less
  | ``Op.where => some ``select
  | ``Op.broadcast => some ``scalar_broadcast
  | ``Op.load => some ``load_between
  | ``Op.expandDim => some ``expand_axis
  | ``Op.castFloat => some ``cast
  | ``Op.withPrecision => some ``precision_scope
  | ``Op.dot => some ``untyped_dot
  | ``Op.dotTyped => some ``typed_dot
  | _ => none

private def programRule : Name → Name → Option Name
  | ``ProgramCorrespondence, ``List.nil => some ``ProgramCorrespondence.empty
  | ``ProgramCorrespondence, ``List.cons => some ``ProgramCorrespondence.cons
  | ``StatementCorrespondence, ``ComputeStmt.assign => some ``assignment_between
  | ``StatementCorrespondence, ``ComputeStmt.store => some ``store_between
  | ``StatementCorrespondence, ``ComputeStmt.forRangeDyn => some ``dynamic_range
  | ``OpCorrespondence, constructor => expressionRule constructor
  | _, _ => none

private partial def proveCorrespondence (goal : MVarId) : MetaM Unit := goal.withContext do
  let target ← instantiateMVars (← goal.getType)
  let (pred,args) := target.getAppFnArgs
  if pred == ``Eq then
    goal.refl
  else
    let offset := if pred == ``OpCorrespondence then 3 else 1
    let some term := args[offset]? | throwError "Expected a register correspondence"
    let expression ← whnf term
    let ctor := expression.getAppFn.constName
    let certificate ←
      if ctor == ``ComputeStmt.assign && (expression.getAppArgs[3]!).getAppFn.constName == ``ComputeExpr.compute then do
        let computed := (expression.getAppArgs[3]!).getAppArgs.back!
        let concrete := computed.getAppArgs
        if computed.getAppFn.constName == ``ComputeOp.load then
          pure <| mkAppN (← mkConstWithFreshMVarLevels ``compute_fp32_load)
            #[args[0]!,expression.getAppArgs[1]!]
        else
          let precision := concrete[concrete.size - 2]!
          pure <| mkAppN (← mkConstWithFreshMVarLevels ``compute_assignment)
            #[args[0]!,precision,expression.getAppArgs[1]!]
      else if ctor == ``ComputeStmt.store &&
          (expression.getAppArgs[3]!).getAppFn.constName == ``ComputeExpr.compute then do
        let computed := (expression.getAppArgs[3]!).getAppArgs.back!
        unless computed.getAppFn.constName == ``ComputeOp.alg do
          throwError "Unsupported computation in a store correspondence: {computed.getAppFn.constName}"
        let concrete := computed.getAppArgs
        let precision := concrete[concrete.size - 2]!
        pure <| mkAppN (← mkConstWithFreshMVarLevels ``compute_store)
          #[args[0]!,precision,expression.getAppArgs[1]!]
      else do
        let some rule := programRule pred ctor | throwError "Unsupported register correspondence for {ctor}"
        mkConstWithFreshMVarLevels rule
    let rest ← goal.apply certificate
    for subgoal in rest do
      unless ← subgoal.isAssigned do
        proveCorrespondence subgoal

elab "prove_register_correspondence" : tactic => do
  let goal ← getMainGoal
  liftMetaM <| proveCorrespondence goal
  replaceMainGoal []

#axiomsClean expand_axis
#axiomsClean untyped_dot
#axiomsClean typed_dot
#axiomsClean compute_store

end VeriTile.Triton.FP.Structural.RegisterRenaming
