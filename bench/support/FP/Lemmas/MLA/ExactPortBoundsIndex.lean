import bench.support.FP.Lemmas.MLA.ExactPortBounds
import Lean
import bench.support.FP.PortTable

/-!
# Looking a port capacity up by position

`ExactPortBounds.bounds io r` scans the buffer names twice (membership, then lookup). Proving
`a ≤ bounds io ⟨"name"⟩` by `decide +kernel` therefore makes the kernel compare `r` with every earlier
name, and string comparison is the expensive step of an independent kernel replay.

`le_bounds_at` proves the same inequality from the *position* of `r` in the table, so the kernel compares
one name. The two table facts it needs (`Table`) are proved once per `io`.

The tactic that finds the position lives in `bench/support/FP/PortTable.lean` (`table_bound`, `kernel_decide`).
-/

namespace VeriTile.Triton.FP.Structural.ExactPortBounds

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

/-- The two facts that make positional lookup agree with `bounds`; proved once per `io`. -/
class Table {α β : Type} (io : ProgramIO α β) : Prop where
  declared : (capacities io).map Prod.fst = io.buffers
  distinct : io.buffers.Nodup

theorem bounds_at {α β : Type} (io : ProgramIO α β) [table : Table io] (k : Nat) (r : RegionName) (c : Nat)
    (name : io.buffers[k]? = some r) (cap : ((capacities io)[k]?).map Prod.snd = some c) :
    bounds io r = c := by
  have entry : (capacities io)[k]? = some (r, c) := by
    rw [← table.declared, List.getElem?_map] at name
    cases h : (capacities io)[k]? with
    | none => simp [h] at cap
    | some p => obtain ⟨x, y⟩ := p; simp [h] at name cap; simp [name, cap]
  have member : r ∈ io.buffers := List.mem_of_getElem? name
  unfold bounds
  rw [if_pos member, lookup_at _ k r c (table.declared ▸ table.distinct) entry]; rfl

theorem le_bounds_at {α β : Type} (io : ProgramIO α β) [Table io] (k : Nat) (r : RegionName) (c a : Nat)
    (name : io.buffers[k]? = some r) (cap : ((capacities io)[k]?).map Prod.snd = some c) (le : a ≤ c) :
    a ≤ bounds io r :=
  (bounds_at io k r c name cap).symm ▸ le

/-- A registered `Table` also serves the generic positional lookup of `bench/support/FP/PortTable.lean`,
which provides `table_bound` and `kernel_decide`. -/
instance {α β : Type} (io : ProgramIO α β) [table : Table io] :
    VeriTile.Bench.PortTable io.buffers (capacities io) := ⟨table.declared, table.distinct⟩

end VeriTile.Triton.FP.Structural.ExactPortBounds
