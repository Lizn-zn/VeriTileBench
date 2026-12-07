import VeriTile.Triton.Core.Types
import Lean

/-!
# Port-capacity bounds by position

Every task family defines its buffer bound as

    bounds r = if r ∈ buffers then (sizes.lookup r).getD 0 else 0

Proving `a ≤ bounds "name"` by `decide +kernel` makes an independent kernel replay compare the name with
every earlier entry of two tables; with a few hundred buffers that is seconds per bound.

`PortTable.le_bounds_at` proves the same inequality from the *position* of the name, and the two position
facts are closed by `rfl`, so identical name literals are never decoded. The table facts it relies on
(`PortTable`) are proved once per family. `table_bound` finds the position and builds that proof;
`kernel_decide` tries it and otherwise is exactly `decide +kernel`.
-/

namespace VeriTile.Bench.PortTable

open VeriTile Triton

theorem lookup_at {α β : Type} [DecidableEq α] :
    ∀ (entries : List (α × β)) (k : Nat) (key : α) (value : β), (entries.map Prod.fst).Nodup →
      entries[k]? = some (key, value) → entries.lookup key = some value
  | [], k, a, b, _, h => by simp at h
  | (a', b') :: tl, 0, a, b, _, h => by
      simp at h; obtain ⟨rfl, rfl⟩ := h; simp [List.lookup]
  | (a', b') :: tl, k + 1, a, b, nd, h => by
      simp at h
      have nd' : a' ∉ tl.map Prod.fst ∧ (tl.map Prod.fst).Nodup := List.nodup_cons.mp nd
      have mem : a ∈ tl.map Prod.fst := List.mem_map_of_mem (f := Prod.fst) (List.mem_of_getElem? h)
      have ne : a ≠ a' := fun e => nd'.1 (e ▸ mem)
      have off : (a == a') = Bool.false := beq_false_of_ne ne
      have := lookup_at tl k a b nd'.2 h
      simp [List.lookup, off, this]

/-- The two facts that make positional lookup agree with the scanning definition. -/
class _root_.VeriTile.Bench.PortTable (buffers : List RegionName) (sizes : List (RegionName × Nat)) : Prop where
  declared : sizes.map Prod.fst = buffers
  distinct : buffers.Nodup

theorem bounds_at (buffers : List RegionName) (sizes : List (RegionName × Nat)) [table : PortTable buffers sizes]
    (k : Nat) (r : RegionName) (c : Nat) [inst : Decidable (r ∈ buffers)]
    (name : buffers[k]? = some r) (cap : (sizes[k]?).map Prod.snd = some c) :
    (if r ∈ buffers then (sizes.lookup r).getD 0 else 0) = c := by
  have entry : sizes[k]? = some (r, c) := by
    rw [← table.declared, List.getElem?_map] at name
    cases h : sizes[k]? with
    | none => simp [h] at cap
    | some p => obtain ⟨x, y⟩ := p; simp [h] at name cap; simp [name, cap]
  have member : r ∈ buffers := List.mem_of_getElem? name
  rw [if_pos member, lookup_at _ k r c (table.declared ▸ table.distinct) entry]; rfl

theorem le_bounds_at (buffers : List RegionName) (sizes : List (RegionName × Nat)) [PortTable buffers sizes]
    (k : Nat) (r : RegionName) (c a : Nat) [inst : Decidable (r ∈ buffers)]
    (name : buffers[k]? = some r) (cap : (sizes[k]?).map Prod.snd = some c) (le : Nat.ble a c = Bool.true) :
    a ≤ (if r ∈ buffers then (sizes.lookup r).getD 0 else 0) :=
  (bounds_at buffers sizes k r c name cap).symm ▸ Nat.le_of_ble_eq_true le

open Lean Elab Tactic Meta

/-- Per-process cache of evaluated tables, keyed by the two table expressions. -/
initialize tableCache : IO.Ref (Array (Expr × Expr × Array (String × Nat))) ← IO.mkRef #[]

private def natValue? (e : Expr) : MetaM (Option Nat) := do
  let v ← whnfD e
  if let some n := v.rawNatLit? <|> v.nat? then return some n
  let v ← reduce e
  return v.rawNatLit? <|> v.nat?

private def regionName? (r : Expr) : MetaM (Option String) := do
  let r ← whnfD r
  unless r.isAppOfArity ``Region.mk 2 do return none
  match (← whnfD (r.getArg! 1)) with
  | .lit (.strVal s) => return some s
  | _ => return none

private partial def readList (e : Expr) (acc : Array Expr) : MetaM (Array Expr) := do
  let e ← whnfD e
  if e.isAppOfArity ``List.nil 1 then return acc
  unless e.isAppOfArity ``List.cons 3 do throwError "table_bound: table is not a literal list"
  readList (e.getArg! 2) (acc.push (e.getArg! 1))

private def tableOf (buffers sizes : Expr) : MetaM (Array (String × Nat)) := do
  if let some (_, _, t) := (← tableCache.get).find? fun (b, s, _) => b == buffers && s == sizes then return t
  let names ← (← readList buffers #[]).mapM fun e => do
    let some n ← regionName? e | throwError "table_bound: buffer name is not a literal"
    pure n
  let caps ← (← readList sizes #[]).mapM fun e => do
    let entry ← whnfD e
    unless entry.isAppOfArity ``Prod.mk 4 do throwError "table_bound: unexpected table entry"
    let some c ← natValue? (entry.getArg! 3) | throwError "table_bound: capacity is not a literal"
    pure c
  unless names.size == caps.size do throwError "table_bound: tables differ in length"
  let t := names.zip caps
  tableCache.modify (·.push (buffers, sizes, t))
  return t

/-- Unfold the head of `e` until it is the scanning definition `if r ∈ buffers then … else 0`. -/
private def scanning? (e : Expr) : MetaM (Option (Expr × Expr × Expr × Expr)) := do
  let mut e := e
  for _ in [0:12] do
    e ← whnfCore e
    if e.isAppOfArity ``ite 5 then
      let cond := e.getArg! 1
      let hit := e.getArg! 3
      unless cond.isAppOfArity ``Membership.mem 5 do return none
      unless hit.isAppOfArity ``Option.getD 3 do return none
      let look := hit.getArg! 1
      unless look.isAppOfArity ``List.lookup 5 do return none
      return some (cond.getArg! 3, look.getArg! 4, cond.getArg! 4, e.getArg! 2)
    let some e' ← unfoldDefinition? e | return none
    e := e'
  return none

/-- Close `a ≤ bounds r` by positional lookup (needs a `PortTable` instance for the family's tables). -/
elab "table_bound" : tactic => withMainContext do
  -- Reading a table of a few hundred entries recurses deeply; do not depend on the file's setting.
  withTheReader Core.Context (fun c => { c with maxRecDepth := max c.maxRecDepth 200000 }) do
  let goal ← getMainGoal
  let ty := (← instantiateMVars (← goal.getType)).consumeMData
  let (a, b) ← match ty.getAppFn.constName?, ty.getAppArgs with
    | some ``LE.le, #[_, _, a, b] => pure (a, b)
    | some ``Nat.le, #[a, b] => pure (a, b)
    | _, _ => throwError "table_bound: goal is not `_ ≤ _`"
  let some (buffers, sizes, r, dec) ← scanning? b | throwError "table_bound: right side is not a buffer bound"
  let inst ← synthInstance (mkApp2 (mkConst ``PortTable) buffers sizes)
  let table ← tableOf buffers sizes
  let some name ← regionName? r | throwError "table_bound: region is not a literal name"
  let some k := table.findIdx? (·.1 == name) | throwError "table_bound: {name} is not in the table"
  let c := table[k]!.2
  let some av ← natValue? a | throwError "table_bound: left side is not a literal"
  unless av ≤ c do throwError "table_bound: bound does not hold"
  let region := mkConst ``RegionName
  let some' (α x : Expr) := mkApp2 (mkConst ``Option.some [levelZero]) α x
  let proof := mkAppN (mkConst ``le_bounds_at)
    #[buffers, sizes, inst, mkNatLit k, r, mkNatLit c, a, dec,
      mkApp2 (mkConst ``Eq.refl [levelOne]) (mkApp (mkConst ``Option [levelZero]) region) (some' region r),
      mkApp2 (mkConst ``Eq.refl [levelOne]) (mkApp (mkConst ``Option [levelZero]) (mkConst ``Nat))
        (some' (mkConst ``Nat) (mkNatLit c)),
      mkApp2 (mkConst ``Eq.refl [levelOne]) (mkConst ``Bool) (mkConst ``Bool.true)]
  goal.assign proof
  replaceMainGoal []

/-- `decide +kernel`, except that port-capacity bounds are proved by position. -/
macro "kernel_decide" : tactic => `(tactic| first | table_bound | decide +kernel)

end VeriTile.Bench.PortTable
