import VeriTile.Triton.Float.StructuralSafety
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 5800000

/-- A certificate that a source address uses only total natural arithmetic
and explicitly bound launch registers. It is indexed by the original AST. -/
inductive IndexLayout : {shape : TileShape} → Op .nat shape → Type
  | literal (n : Nat) : IndexLayout (.constNat n)
  | reference (shape : TileShape) (name : RegName) : IndexLayout (.ref .nat shape name)
  | add (bc : Broadcast a b out) {x : Op .nat a} {y : Op .nat b} :
      IndexLayout x → IndexLayout y → IndexLayout (.add .nat bc x y)
  | mul (bc : Broadcast a b out) {x : Op .nat a} {y : Op .nat b} :
      IndexLayout x → IndexLayout y → IndexLayout (.mul .nat bc x y)
  | div (bc : Broadcast a b out) {x : Op .nat a} {y : Op .nat b} :
      IndexLayout x → IndexLayout y → IndexLayout (.floorDiv .nat bc x y)
  | divide (bc : Broadcast a b out) {x : Op .nat a} {y : Op .nat b} :
      IndexLayout x → IndexLayout y → IndexLayout (.div .nat bc x y)
  | mod (bc : Broadcast a b out) {x : Op .nat a} {y : Op .nat b} :
      IndexLayout x → IndexLayout y → IndexLayout (.mod .nat bc x y)
  | expand {shape : TileShape} (axis : Fin (shape.length+1)) {op : Op .nat shape} :
      IndexLayout op → IndexLayout (.expandDim axis op)

abbrev IndexRegisters := (shape : TileShape) → RegName → TileIndex shape → Nat

def IndexLayout.values (regs : IndexRegisters) :
    {shape : TileShape} → {op : Op .nat shape} → IndexLayout op → TileIndex shape → Nat
  | _,_,.literal n => fun _=>n
  | _,_,.reference sh n => regs sh n
  | _,_,.add bc a b => bop Nat.add bc (a.values regs) (b.values regs)
  | _,_,.mul bc a b => bop Nat.mul bc (a.values regs) (b.values regs)
  | _,_,.div bc a b => bop Nat.div bc (a.values regs) (b.values regs)
  | _,_,.divide bc a b => bop Nat.div bc (a.values regs) (b.values regs)
  | _,_,.mod bc a b => bop Nat.mod bc (a.values regs) (b.values regs)
  | _,_,.expand (shape:=shape) ax a => fun i=>a.values regs (TileShape.dropInsertedIndex shape ax 1 i)

def IndexLayout.Bound {α : Type} (s : State α) (regs : IndexRegisters) :
    {shape : TileShape} → {op : Op .nat shape} → IndexLayout op → Prop
  | _,_,.literal _ => True
  | _,_,.reference sh n => s.regs .nat sh n=some (regs sh n)
  | _,_,.add _ a b | _,_,.mul _ a b | _,_,.div _ a b | _,_,.divide _ a b | _,_,.mod _ a b =>
      a.Bound s regs ∧ b.Bound s regs
  | _,_,.expand _ a => a.Bound s regs

theorem IndexLayout.eval {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (s : State α) (regs : IndexRegisters)
    {shape : TileShape} {op : Op .nat shape} (layout : IndexLayout op)
    (bound : layout.Bound s regs) :
    evalOp M p op s=some (layout.values regs) := by
  induction layout with
  | literal n => rw [evalOp_unfold]; rfl
  | reference sh n =>
    rw [evalOp_unfold]; exact bound
  | @add sa sb so bc x y a b ia ib =>
    rw [evalOp_unfold]
    change (do
      let left ← evalOp M p x s
      let right ← evalOp M p y s
      pure (bop Nat.add bc left right)) = _
    rw [ia bound.1,ib bound.2]
    rfl
  | @mul sa sb so bc x y a b ia ib =>
    rw [evalOp_unfold]
    change (do
      let left ← evalOp M p x s
      let right ← evalOp M p y s
      pure (bop Nat.mul bc left right)) = _
    rw [ia bound.1,ib bound.2]
    rfl
  | @div sa sb so bc x y a b ia ib =>
    rw [evalOp_unfold]
    change (do
      let left ← evalOp M p x s
      let right ← evalOp M p y s
      pure (bop Nat.div bc left right)) = _
    rw [ia bound.1,ib bound.2]
    rfl
  | @divide sa sb so bc x y a b ia ib =>
    rw [evalOp_unfold]
    change (do
      let left ← evalOp M p x s
      let right ← evalOp M p y s
      pure (bop Nat.div bc left right)) = _
    rw [ia bound.1,ib bound.2]
    rfl
  | @mod sa sb so bc x y a b ia ib =>
    rw [evalOp_unfold]
    change (do
      let left ← evalOp M p x s
      let right ← evalOp M p y s
      pure (bop Nat.mod bc left right)) = _
    rw [ia bound.1,ib bound.2]
    rfl
  | @expand sh ax op a ih =>
    rw [evalOp_unfold]
    change (do
      let values ← evalOp M p op s
      pure (fun i=>values (TileShape.dropInsertedIndex sh ax 1 i))) = _
    rw [ih bound]
    rfl

theorem IndexLayout.safe {α : Type} [Inhabited α] (M : Algebra α)
    (p : Option ComputeDType) (access : RegionName→Nat) (s : State α)
    {shape : TileShape} {op : Op .nat shape} (layout : IndexLayout op) :
    Safety.safeOp M p access s op := by
  induction layout with
  | literal n => rw [Safety.safeOp.eq_def]; trivial
  | reference sh n => rw [Safety.safeOp.eq_def]; trivial
  | add bc a b ia ib => rw [Safety.safeOp.eq_def]; exact ⟨ia,ib⟩
  | mul bc a b ia ib => rw [Safety.safeOp.eq_def]; exact ⟨ia,ib⟩
  | div bc a b ia ib => rw [Safety.safeOp.eq_def]; exact ⟨ia,ib⟩
  | divide bc a b ia ib => rw [Safety.safeOp.eq_def]; exact ⟨ia,ib⟩
  | mod bc a b ia ib => rw [Safety.safeOp.eq_def]; exact ⟨ia,ib⟩
  | expand ax a ih => rw [Safety.safeOp.eq_def]; exact ih

theorem bf16_load_eval {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (regs : IndexRegisters) (r : Region .bf16)
    {shape : TileShape} {op : Op .nat shape} (layout : IndexLayout op)
    (bound : layout.Bound s regs) :
    evalExpr M (.alg (.load .bf16 (.region r op) .none .zero)) s=
      some (fun i=>(s.mem (Region.cast r) (layout.values regs i)).read .bf16) := by
  have index := layout.eval M none s regs bound
  rw [evalExpr,evalOp_unfold]
  dsimp only
  rw [index]
  rfl

theorem bf16_load_safe {α : Type} [Inhabited α] (M : Algebra α) (s : State α) (b : RegionName→Nat)
    (regs : IndexRegisters) (r : Region .bf16)
    {shape : TileShape} {op : Op .nat shape} (layout : IndexLayout op)
    (bound : layout.Bound s regs)
    (inside : ∀ i, layout.values regs i < b (Region.cast r)) :
    Safety.safeExpr M b s (.alg (.load .bf16 (.region r op) .none .zero)) := by
  have index := layout.eval M none s regs bound
  rw [Safety.safeExpr,Safety.safeOp.eq_def]
  simp only [Safety.addressSafe,Safety.maskActive,index]
  refine ⟨layout.safe M none b s,True.intro,?_⟩
  intro offsets eq i _
  have same := Option.some.inj eq
  subst offsets
  exact inside i

#axiomsClean IndexLayout.eval
#axiomsClean IndexLayout.safe
#axiomsClean bf16_load_eval
#axiomsClean bf16_load_safe
end
end VeriTile.Triton.FP.BaddbmmMask
