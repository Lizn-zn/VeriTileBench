import Mathlib.Data.List.Nodup
import Mathlib.Logic.Equiv.Defs
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.Lemmas.MLA.RenamingTable

variable {α : Type} [DecidableEq α]

/-- A finite permutation table acts as the identity outside its listed domain. -/
def rename : List (α × α) → α → α
  | [], key => key
  | (a, b) :: rest, key => if key = a then b else rename rest key

private theorem lookup_pair {table : List (α × α)} {a b : α}
    (distinct : (table.map Prod.fst).Nodup) (present : (a, b) ∈ table) :
    rename table a = b := by
  induction table with
  | nil => simp at present
  | cons pair tail ih =>
    rcases pair with ⟨x, y⟩
    rw [List.map_cons, List.nodup_cons] at distinct
    rcases List.mem_cons.mp present with first | rest
    · cases first
      simp [rename]
    · have different : a ≠ x := by
        intro equal
        have known : a ∈ tail.map Prod.fst := List.mem_map.mpr ⟨(a, b), rest, rfl⟩
        exact distinct.1 (equal ▸ known)
      simp only [rename, if_neg different]
      exact ih distinct.2 rest

private theorem lookup_missing {table : List (α × α)} {a : α}
    (missing : a ∉ table.map Prod.fst) : rename table a = a := by
  induction table with
  | nil => rfl
  | cons pair tail ih =>
    rcases pair with ⟨x, y⟩
    rw [List.map_cons, List.mem_cons, not_or] at missing
    simp only [rename, if_neg missing.1]
    exact ih missing.2

private theorem reversed_keys (table : List (α × α)) :
    (table.map Prod.swap).map Prod.fst = table.map Prod.snd := by
  rw [List.map_map]
  rfl

private theorem reversed_values (table : List (α × α)) :
    (table.map Prod.swap).map Prod.snd = table.map Prod.fst := by
  rw [List.map_map]
  rfl

private theorem reversed_twice (table : List (α × α)) :
    (table.map Prod.swap).map Prod.swap = table := by
  rw [List.map_map]
  change table.map id = table
  exact List.map_id table

private theorem undo (table : List (α × α)) (keys : (table.map Prod.fst).Nodup)
    (values : (table.map Prod.snd).Nodup) (same : ∀ a, a ∈ table.map Prod.fst ↔ a ∈ table.map Prod.snd)
    (a : α) : rename (table.map Prod.swap) (rename table a) = a := by
  by_cases present : a ∈ table.map Prod.fst
  · obtain ⟨⟨x, y⟩, member, hx⟩ := List.mem_map.mp present
    change x = a at hx
    subst x
    rw [lookup_pair keys member]
    exact lookup_pair (by rwa [reversed_keys]) (List.mem_map.mpr ⟨(a, y), member, rfl⟩)
  · rw [lookup_missing present]
    exact lookup_missing (by
      rw [reversed_keys]
      exact fun b => present ((same a).mpr b))

/-- Check the keys, values, and finite support once before using the table in source correspondence. -/
def equivalence (table : List (α × α)) (keys : (table.map Prod.fst).Nodup)
    (values : (table.map Prod.snd).Nodup)
    (keySupport : (table.map Prod.fst).all (fun a => decide (a ∈ table.map Prod.snd)) = Bool.true)
    (valueSupport : (table.map Prod.snd).all (fun a => decide (a ∈ table.map Prod.fst)) = Bool.true) : α ≃ α := by
  have same (a : α) : a ∈ table.map Prod.fst ↔ a ∈ table.map Prod.snd :=
    ⟨fun member => of_decide_eq_true (List.all_eq_true.mp keySupport a member),
      fun member => of_decide_eq_true (List.all_eq_true.mp valueSupport a member)⟩
  refine ⟨rename table, rename (table.map Prod.swap), undo table keys values same, ?_⟩
  intro a
  have reversedSupport (x : α) :
      x ∈ (table.map Prod.swap).map Prod.fst ↔ x ∈ (table.map Prod.swap).map Prod.snd := by
    rw [reversed_keys, reversed_values]
    exact (same x).symm
  have h := undo (table.map Prod.swap) (by rwa [reversed_keys]) (by rwa [reversed_values]) reversedSupport a
  rwa [reversed_twice] at h

#axiomsClean equivalence
end VeriTile.Bench.Lemmas.MLA.RenamingTable
