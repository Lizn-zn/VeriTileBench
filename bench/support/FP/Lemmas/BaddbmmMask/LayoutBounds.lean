import bench.support.FP.Lemmas.BaddbmmMask.NatLayout
import Lean.Elab.Term

namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 15000
set_option maxHeartbeats 6300000

structure NatInterval where
  lo : Nat
  hi : Nat

def NatInterval.Contains (x : NatInterval) (v : Nat) : Prop :=
  x.lo≤v ∧ v≤x.hi

abbrev IndexBounds := TileShape → RegName → NatInterval

def NatInterval.add (a b : NatInterval) : NatInterval := ⟨a.lo+b.lo,a.hi+b.hi⟩
def NatInterval.mul (a b : NatInterval) : NatInterval := ⟨a.lo*b.lo,a.hi*b.hi⟩
def NatInterval.divide (a b : NatInterval) : NatInterval :=
  ⟨0,if b.lo=0 then a.hi else a.hi/b.lo⟩
def NatInterval.mod (a b : NatInterval) : NatInterval :=
  ⟨0,if b.lo=0 then a.hi else b.hi-1⟩

theorem NatInterval.add_contains {x y : NatInterval} {a b : Nat}
    (ha : x.Contains a) (hb : y.Contains b) : (x.add y).Contains (a+b) :=
  ⟨Nat.add_le_add ha.1 hb.1,Nat.add_le_add ha.2 hb.2⟩

theorem NatInterval.mul_contains {x y : NatInterval} {a b : Nat}
    (ha : x.Contains a) (hb : y.Contains b) : (x.mul y).Contains (a*b) :=
  ⟨Nat.mul_le_mul ha.1 hb.1,Nat.mul_le_mul ha.2 hb.2⟩

theorem NatInterval.div_contains {x y : NatInterval} {a b : Nat}
    (ha : x.Contains a) (hb : y.Contains b) : (x.divide y).Contains (a/b) := by
  refine ⟨Nat.zero_le _,?_⟩
  change a/b≤if y.lo=0 then x.hi else x.hi/y.lo
  by_cases h : y.lo=0
  · simp only [h,if_true]
    exact (Nat.div_le_self a b).trans ha.2
  · simp only [h,if_false]
    exact (Nat.div_le_div_right ha.2).trans (Nat.div_le_div_left hb.1 (Nat.pos_of_ne_zero h))

theorem NatInterval.mod_contains {x y : NatInterval} {a b : Nat}
    (ha : x.Contains a) (hb : y.Contains b) : (x.mod y).Contains (a%b) := by
  refine ⟨Nat.zero_le _,?_⟩
  change a%b≤if y.lo=0 then x.hi else y.hi-1
  by_cases h : y.lo=0
  · simp only [h,if_true]
    exact (Nat.mod_le a b).trans ha.2
  · simp only [h,if_false]
    have p : 0<b := (Nat.pos_of_ne_zero h).trans_le hb.1
    have r := (Nat.mod_lt a p).trans_le hb.2
    omega

def NatLayout.bounds (registers : IndexBounds) : NatLayout shape → NatInterval
  | .literal n => ⟨n,n⟩
  | .reference sh name => registers sh name
  | .add _ a b => (a.bounds registers).add (b.bounds registers)
  | .mul _ a b => (a.bounds registers).mul (b.bounds registers)
  | .floorDiv _ a b | .divide _ a b => (a.bounds registers).divide (b.bounds registers)
  | .mod _ a b => (a.bounds registers).mod (b.bounds registers)
  | .expand _ e => e.bounds registers

theorem NatLayout.bounded (code : NatLayout shape) (registers : IndexBounds)
    (values : IndexRegisters) (h : ∀ sh r i,(registers sh r).Contains (values sh r i))
    (i : TileIndex shape) : (code.bounds registers).Contains (code.values values i) := by
  induction code with
  | literal n => exact ⟨Nat.le_refl n,Nat.le_refl n⟩
  | reference sh r => exact h sh r i
  | add bc a b x y => exact NatInterval.add_contains (x (bc.leftIndex i)) (y (bc.rightIndex i))
  | mul bc a b x y => exact NatInterval.mul_contains (x (bc.leftIndex i)) (y (bc.rightIndex i))
  | floorDiv bc a b x y => exact NatInterval.div_contains (x (bc.leftIndex i)) (y (bc.rightIndex i))
  | divide bc a b x y => exact NatInterval.div_contains (x (bc.leftIndex i)) (y (bc.rightIndex i))
  | mod bc a b x y => exact NatInterval.mod_contains (x (bc.leftIndex i)) (y (bc.rightIndex i))
  | expand ax e ih => exact ih (TileShape.dropInsertedIndex _ ax 1 i)


def addressRegisters (loop : RegName) (cur : Nat) : IndexRegisters :=
  fun sh name i=>if name=loop then cur else (TileShape.indexToList sh i).headD 0

def addressRegisterBounds (loop : RegName) (limit : Nat) : IndexBounds :=
  fun sh name=>if name=loop then ⟨0,limit-1⟩ else ⟨0,sh.headD 1-1⟩

theorem address_register_bound (loop : RegName) (limit cur : Nat) (inside : cur<limit)
    (sh : TileShape) (n : RegName) (i : TileIndex sh) :
    (addressRegisterBounds loop limit sh n).Contains (addressRegisters loop cur sh n i) := by
  unfold addressRegisterBounds addressRegisters
  by_cases same : n=loop
  · simp only [same,if_true,NatInterval.Contains,Nat.zero_le,true_and]
    omega
  · cases sh with
    | nil => simp [same,TileShape.indexToList,NatInterval.Contains]
    | cons n ns =>
      have nBound := i.1.isLt
      simp [same,TileShape.indexToList,NatInterval.Contains]
      omega

#axiomsClean NatLayout.bounded
end
end VeriTile.Triton.FP.BaddbmmMask


namespace VeriTile.Triton.FP.BaddbmmMask

open Lean Meta Elab Term

private partial def reflectNatLayout (source : Expr) : MetaM Expr := do
  let expr ← withTransparency .all (whnf source)
  let args := expr.getAppArgs
  let name := expr.getAppFn.constName!
  let rhs := args[args.size-1]!
  match name with
  | ``Op.constNat => mkAppM ``NatLayout.literal #[rhs]
  | ``Op.ref => mkAppM ``NatLayout.reference #[args[args.size-2]!,rhs]
  | ``Op.expandDim =>
      mkAppM ``NatLayout.expand #[args[args.size-2]!,← reflectNatLayout rhs]
  | _ =>
      let target ← match name with
        | ``Op.add => pure ``NatLayout.add
        | ``Op.mul => pure ``NatLayout.mul
        | ``Op.div => pure ``NatLayout.divide
        | ``Op.floorDiv => pure ``NatLayout.floorDiv
        | ``Op.mod => pure ``NatLayout.mod
        | _ => throwError "unsupported operation in natural layout {expr}"
      let lhs := args[args.size-2]!
      let shape := args[args.size-3]!
      mkAppM target #[shape,← reflectNatLayout lhs,← reflectNatLayout rhs]

elab "nat_layout% " source:term : term => do
  let e ← elabTerm source none
  reflectNatLayout e

end VeriTile.Triton.FP.BaddbmmMask
