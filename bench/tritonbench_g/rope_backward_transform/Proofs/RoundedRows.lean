import bench.tritonbench_g.rope_backward_transform.FPEquiv
import bench.tritonbench_g.rope_backward_transform.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.RopeBackwardTransform.Actual
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def value {α : Type} [Inhabited α] (M : Algebra α) (r : Request) (m : Source.Memory α)
    (row : Nat) (key side : Bool) (i : Lane r key) : α :=
  Source.laneResult M .fp32 .fp32 (parameters r) (state m row) (region key)
    (r.heads key*r.dimension) (r.heads key) side i
def write {α : Type} [Inhabited α] (M : Algebra α) (r : Request) (m : Source.Memory α)
    (row : Nat) (key side : Bool) (current : Source.Memory α) : Source.Memory α :=
  Source.scatter current (region key) row (r.heads key*r.dimension) (r.heads key) r.dimension
    side (r.paddedHeads key) (r.paddedDim/2) (fun i => .mk .fp32 (value M r m row key side i))

theorem row_writes {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (row : Nat) (m : Source.Memory α) :
    rowMemory M r row m=
      write M r m row Bool.true Bool.true (write M r m row Bool.true Bool.false
        (write M r m row Bool.false Bool.true (write M r m row Bool.false Bool.false m))) := by
  rfl

theorem write_readback {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m current : Source.Memory α) (row : Nat) (key side : Bool) (i : Lane r key)
    (hi : Source.active (r.heads key) r.half i) :
    write M r m row key side current (region key) (address r row key side i)=
      .mk .fp32 (value M r m row key side i) := by
  unfold write address
  exact scatter_readback current _ _ _ _ _ _ _ _ _ i hi
    (address_injective r key side row _ _ (padded_half_le _))

theorem write_frame {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m current : Source.Memory α) (row : Nat) (key side : Bool) (name : RegionName) (o : Nat)
    (h : name≠region key ∨ ∀ i : Lane r key,Source.active (r.heads key) r.half i →
      o≠address r row key side i) :
    write M r m row key side current name o=current name o := by
  apply Source.scatter_frame
  exact h

theorem write_other_key {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m current : Source.Memory α) (row : Nat) (key side : Bool) (o : Nat) :
    write M r m row key side current (region (!key)) o=current (region (!key)) o := by
  apply write_frame
  left
  cases key <;> decide

theorem write_other_side {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m current : Source.Memory α) (row : Nat) (key side : Bool) (i : Lane r key)
    (hi : Source.active (r.heads key) r.half i) :
    write M r m row key side current (region key) (address r row key (!side) i)=
      current (region key) (address r row key (!side) i) := by
  apply write_frame
  right
  intro j hj
  simpa only [address,address_coordinate,Bool.not_not] using halves_apart r key (!side) row i j hi hj

theorem row_readback {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m : Source.Memory α) (row : Nat) (key side : Bool) (i : Lane r key)
    (hi : Source.active (r.heads key) r.half i) :
    rowMemory M r row m (region key) (address r row key side i)=
      .mk .fp32 (value M r m row key side i) := by
  rw [row_writes]
  have hk (side : Bool) (current : Source.Memory α) (o : Nat) :
      write M r m row Bool.true side current (region Bool.false) o=current (region Bool.false) o := by
    simpa only [Bool.not_true] using write_other_key M r m current row Bool.true side o
  have hs (key : Bool) (current : Source.Memory α) (i : Lane r key)
      (hi : Source.active (r.heads key) r.half i) :
      write M r m row key Bool.true current (region key) (address r row key Bool.false i)=
      current (region key) (address r row key Bool.false i) := by
    simpa only [Bool.not_true] using write_other_side M r m current row key Bool.true i hi
  cases key <;> cases side
  · rw [hk,hk,hs _ _ _ hi]
    exact write_readback _ _ _ _ _ _ _ _ hi
  · rw [hk,hk]
    exact write_readback _ _ _ _ _ _ _ _ hi
  · rw [hs _ _ _ hi]
    exact write_readback _ _ _ _ _ _ _ _ hi
  · exact write_readback _ _ _ _ _ _ _ _ hi


theorem value_stable {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m : Source.Memory α) (row other : Nat) (different : other≠row) (key side : Bool) (i : Lane r key)
    (active : Source.active (r.heads key) r.half i) :
    value M r (rowMemory M r other m) row key side i=value M r m row key side i := by
  obtain ⟨hh,hj⟩ := (active_iff _ _ i).mp active
  have stable (side : Bool) : rowMemory M r other m (region key) (address r row key side i)=m (region key) (address r row key side i) := by
    rw [address,address_coordinate]
    exact row_other M r m other row i.1.val _ key hh (half_column r side _ hj) (Or.inl different)
  have cs (o : Nat) : rowMemory M r other m "C" o=m "C" o := row_coefficient M r m other o "C" (Or.inl rfl)
  have sn (o : Nat) : rowMemory M r other m "S" o=m "S" o := row_coefficient M r m other o "S" (Or.inr rfl)
  have sf := stable Bool.false
  have st := stable Bool.true
  cases key <;> cases side
  all_goals simp [address,region,Request.heads,Request.half] at sf st active hj
  all_goals simp [value,Source.laneResult,Source.component,Source.coefficient,Source.readFloat,parameters,state,region,
      Request.half,Request.heads,active,hj,cs,sn,sf,st, address]

theorem row_commute {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m : Source.Memory α) (a b : Nat) :
    rowMemory M r a (rowMemory M r b m)=rowMemory M r b (rowMemory M r a m) := by
  classical
  by_cases eq : a=b
  · subst b; rfl
  funext reg o
  have hit_or_outside (row : Nat) : OutsideRow r row reg o ∨
      ∃ (key side : Bool) (i : Lane r key), Source.active (r.heads key) r.half i ∧ reg=region key ∧ o=address r row key side i := by
    by_cases outside : OutsideRow r row reg o
    · exact Or.inl outside
    · right
      unfold OutsideRow at outside
      push_neg at outside
      obtain ⟨key,side,same,i,active,off⟩ := outside
      exact ⟨key,side,i,active,same,off⟩
  rcases hit_or_outside a with oa|⟨key,side,i,active,rfl,rfl⟩
  · rcases hit_or_outside b with ob|⟨key,side,i,active,rfl,rfl⟩
    · rw [row_frame M r _ a reg o oa,row_frame M r _ b reg o ob,
        row_frame M r _ b reg o ob,row_frame M r _ a reg o oa]
    · rw [row_frame M r _ a _ _ oa,row_readback M r _ b key side i active,
        row_readback M r _ b key side i active, value_stable M r m b a eq key side i active]
  · obtain ⟨hh,hj⟩ := (active_iff _ _ i).mp active
    have ob : OutsideRow r b (region key) (address r a key side i) := by
      rw [address,address_coordinate]
      exact outside_coordinate r b a i.1.val _ key hh (half_column r side _ hj) (Or.inl (Ne.symm eq))
    rw [row_frame M r _ b _ _ ob,row_readback M r _ a key side i active,
      row_readback M r _ a key side i active,value_stable M r m a b (Ne.symm eq) key side i active]

theorem grid_perm {α : Type} [Inhabited α] (M : Algebra α) (r : Request)
    (m : Source.Memory α) (a b : List Nat) (perm : a.Perm b) : grid M r m a=grid M r m b := by
  induction perm with
  | nil => rfl
  | cons i p ih => simp only [grid,ih]
  | swap i j xs => exact row_commute M r (grid M r m xs) j i
  | trans p q hp hq => exact hp.trans hq

#axiomsClean row_readback
#axiomsClean grid_perm
end
end VeriTile.Bench.Repairs.RopeBackwardTransform.Actual
