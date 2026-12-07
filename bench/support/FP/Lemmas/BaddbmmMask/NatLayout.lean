import bench.support.FP.Lemmas.BaddbmmMask.IndexLayout
namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 6300000

inductive NatLayout : TileShape → Type
  | literal (n : Nat) : NatLayout []
  | reference (shape : TileShape) (name : RegName) : NatLayout shape
  | add (bc : Broadcast a b out) : NatLayout a → NatLayout b → NatLayout out
  | mul (bc : Broadcast a b out) : NatLayout a → NatLayout b → NatLayout out
  | floorDiv (bc : Broadcast a b out) : NatLayout a → NatLayout b → NatLayout out
  | divide (bc : Broadcast a b out) : NatLayout a → NatLayout b → NatLayout out
  | mod (bc : Broadcast a b out) : NatLayout a → NatLayout b → NatLayout out
  | expand (axis : Fin (shape.length+1)) : NatLayout shape → NatLayout (TileShape.insertAxis shape axis 1)

def NatLayout.source : NatLayout shape → Op .nat shape
  | .literal n => .constNat n
  | .reference sh n => .ref .nat sh n
  | .add b a c => .add .nat b a.source c.source
  | .mul b a c => .mul .nat b a.source c.source
  | .floorDiv b a c => .floorDiv .nat b a.source c.source
  | .divide b a c => .div .nat b a.source c.source
  | .mod b a c => .mod .nat b a.source c.source
  | .expand ax a => .expandDim ax a.source

def NatLayout.certificate (code : NatLayout shape) : IndexLayout code.source :=
  match code with
  | .literal n => .literal n
  | .reference sh n => .reference sh n
  | .add b a c => .add b a.certificate c.certificate
  | .mul b a c => .mul b a.certificate c.certificate
  | .floorDiv b a c => .div b a.certificate c.certificate
  | .divide b a c => .divide b a.certificate c.certificate
  | .mod b a c => .mod b a.certificate c.certificate
  | .expand ax a => .expand ax a.certificate

def NatLayout.values (regs : IndexRegisters) : NatLayout shape → TileIndex shape → Nat
  | .literal n => fun _=>n
  | .reference sh n => regs sh n
  | .add bc a b => bop Nat.add bc (a.values regs) (b.values regs)
  | .mul bc a b => bop Nat.mul bc (a.values regs) (b.values regs)
  | .floorDiv bc a b | .divide bc a b => bop Nat.div bc (a.values regs) (b.values regs)
  | .mod bc a b => bop Nat.mod bc (a.values regs) (b.values regs)
  | .expand (shape := shape) ax a => fun i=>a.values regs (TileShape.dropInsertedIndex shape ax 1 i)

def NatLayout.Bound {α : Type} (s : State α) (regs : IndexRegisters) : NatLayout shape → Prop
  | .literal _ => True
  | .reference sh name => s.regs .nat sh name=some (regs sh name)
  | .add _ a b | .mul _ a b | .floorDiv _ a b | .divide _ a b | .mod _ a b =>
      a.Bound s regs ∧ b.Bound s regs
  | .expand _ a => a.Bound s regs

theorem NatLayout.values_certificate (regs : IndexRegisters) (layout : NatLayout shape) :
    layout.certificate.values regs=layout.values regs := by
  induction layout <;> simp only [NatLayout.certificate,IndexLayout.values,NatLayout.values, *]

theorem NatLayout.bound_certificate {α : Type} (s : State α) (regs : IndexRegisters) (layout : NatLayout shape) :
    layout.certificate.Bound s regs ↔ layout.Bound s regs := by
  induction layout <;> simp only [NatLayout.certificate,IndexLayout.Bound,NatLayout.Bound, *]

theorem NatLayout.load_bf16 {α : Type} [Inhabited α] (M : Algebra α) (s : State α)
    (regs : IndexRegisters) (r : Region .bf16) (layout : NatLayout shape) (h : layout.Bound s regs) :
    evalExpr M (.alg (.load .bf16 (.region r layout.source) .none .zero)) s =
      some (fun i=>(s.mem (Region.cast r) (layout.values regs i)).read .bf16) := by
  have vb := (layout.bound_certificate s regs).mpr h
  simpa only [layout.values_certificate regs] using bf16_load_eval M s regs r layout.certificate vb

theorem NatLayout.safe_bf16 {α : Type} [Inhabited α] (M : Algebra α) (s : State α) (b : RegionName→Nat)
    (regs : IndexRegisters) (r : Region .bf16) (layout : NatLayout shape)
    (h : layout.Bound s regs) (inside : ∀ i, layout.values regs i < b (Region.cast r)) :
    Safety.safeExpr M b s (.alg (.load .bf16 (.region r layout.source) .none .zero)) := by
  have vb := (layout.bound_certificate s regs).mpr h
  apply bf16_load_safe M s b regs r layout.certificate vb
  simpa only [layout.values_certificate regs] using inside

#axiomsClean NatLayout.load_bf16
#axiomsClean NatLayout.safe_bf16
end
end VeriTile.Triton.FP.BaddbmmMask
