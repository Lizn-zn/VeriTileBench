import VeriTile.Triton.Float.ProgramIO
import VeriTile.Triton.Core.Reshape
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.Structural.ExactPortBounds

open VeriTile Triton

def channels {α β : Type} (io : ProgramIO α β) : List IOChannel :=
  io.inputs ++ io.outputs ++ io.scratch

def capacities {α β : Type} (io : ProgramIO α β) : List (RegionName × Nat) :=
  (channels io).map fun c => (c.buf, c.shape.headD 0)

def bounds {α β : Type} (io : ProgramIO α β) (region : RegionName) : Nat :=
  if region ∈ io.buffers then ((capacities io).lookup region).getD 0 else 0

private theorem lookup_member {α β : Type} [DecidableEq α]
    {entries : List (α × β)} {key : α} {value : β}
    (distinct : (entries.map Prod.fst).Nodup) (found : (key, value) ∈ entries) :
    entries.lookup key = some value := by
  induction entries with
  | nil => simp at found
  | cons item tail ih =>
    obtain ⟨head, first⟩ := item
    change (head :: tail.map Prod.fst).Nodup at distinct
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp distinct
    rcases List.mem_cons.mp found with here | later
    · cases here
      exact List.lookup_cons_self
    · have other : key ≠ head := by
        intro same
        exact fresh (same ▸ List.mem_map.mpr ⟨(key, value), later, rfl⟩)
      have compare : (key == head) = Bool.false := by simp [other]
      rw [List.lookup_cons, compare]
      exact ih rest later

private theorem address {α β : Type} (io : ProgramIO α β)
    (declared : (capacities io).map Prod.fst = io.buffers)
    (distinct : io.buffers.Nodup) (c : IOChannel)
    (item : c ∈ channels io) (flat : c.shape.length = 1) (index : TileIndex c.shape) :
    TileShape.linearIndex c.shape index < bounds io c.buf := by
  have pair : (c.buf, c.shape.headD 0) ∈ capacities io :=
    List.mem_map.mpr ⟨c, item, rfl⟩
  have present : c.buf ∈ io.buffers := by
    rw [← declared]
    exact List.mem_map.mpr ⟨(c.buf, c.shape.headD 0), pair, rfl⟩
  have lookup : (capacities io).lookup c.buf = some (c.shape.headD 0) :=
    lookup_member (declared.symm ▸ distinct) pair
  have size : c.shape.product = c.shape.headD 0 := by
    obtain ⟨n, axis⟩ := List.length_eq_one_iff.mp flat
    rw [axis]
    simp
  rw [bounds, if_pos present, lookup, Option.getD_some, ← size]
  exact TileShape.linearIndex_lt c.shape index

theorem linear {α β : Type} (io : ProgramIO α β) (vals : io.Inputs)
    (declared : (capacities io).map Prod.fst = io.buffers)
    (distinct : io.buffers.Nodup)
    (flat : ∀ c ∈ channels io, c.shape.length = 1)
    (input : ∀ i j, io.read i vals j = TileShape.linearIndex _ j)
    (output : ∀ o j, io.write o vals j = TileShape.linearIndex _ j)
    (scratch : ∀ i j, io.scratchWrite i vals j = TileShape.linearIndex _ j) :
    io.InBounds (bounds io) vals := by
  refine ⟨fun r missing => if_neg missing, ?_, ?_, ?_⟩
  · intro i index _
    rw [input]
    have member : io.inputs[i] ∈ channels io :=
      List.mem_append_left _ (List.mem_append_left _ (List.getElem_mem i.isLt))
    exact address io declared distinct _ member (flat _ member) index
  · intro i index _
    rw [output]
    have member : io.outputs[i] ∈ channels io :=
      List.mem_append_left _ (List.mem_append_right _ (List.getElem_mem i.isLt))
    exact address io declared distinct _ member (flat _ member) index
  · intro i index _
    rw [scratch]
    have member : io.scratch[i] ∈ channels io :=
      List.mem_append_right _ (List.getElem_mem i.isLt)
    exact address io declared distinct _ member (flat _ member) index

#axiomsClean lookup_member
#axiomsClean address
#axiomsClean linear

end VeriTile.Triton.FP.Structural.ExactPortBounds
