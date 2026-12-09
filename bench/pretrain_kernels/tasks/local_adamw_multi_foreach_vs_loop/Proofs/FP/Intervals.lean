import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Intervals
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 1000000

/-- Telescope actual memory frames across a finite interval of source phases. -/
theorem memory_between {α : Type} (states : Nat → State α) (q : RegionName) (offset startIndex stopIndex : Nat)
    (lower : startIndex≤stopIndex)
    (step : ∀ j, startIndex≤j → j<stopIndex → (states (j+1)).mem q offset=(states j).mem q offset) :
    (states stopIndex).mem q offset=(states startIndex).mem q offset := by
  have telescope := Nat.le_induction (m := startIndex)
    (P := fun n _ =>
      (∀ j, startIndex≤j → j<n → (states (j+1)).mem q offset=(states j).mem q offset) →
        (states n).mem q offset=(states startIndex).mem q offset)
    (by intro _; rfl)
    (by
      intro n hn previous keep
      rw [keep n hn (Nat.lt_succ_self n)]
      apply previous
      intro j hj bound
      exact keep j hj (bound.trans (Nat.lt_succ_self n)))
    stopIndex lower
  exact telescope step

/-- Distinct source buffers cannot be rewritten after their unique producer. -/
theorem read_after_writer {α : Type} {N : Nat} (states : Nat → State α)
    (dest : Fin N → RegionName) (size : Fin N → Nat) (unique : Function.Injective dest)
    (frame : ∀ (j : Fin N) (q : RegionName) (offset : Nat), q≠dest j ∨ size j≤offset →
      (states (j.val+1)).mem q offset=(states j.val).mem q offset)
    (producer : Fin N) (stopIndex offset : Nat) (lower : producer.val+1≤stopIndex) (upper : stopIndex≤N) :
    (states stopIndex).mem (dest producer) offset=(states (producer.val+1)).mem (dest producer) offset := by
  apply memory_between states (dest producer) offset (producer.val+1) stopIndex lower
  intro j after before
  let ix : Fin N := ⟨j,before.trans_le upper⟩
  apply frame ix (dest producer) offset (Or.inl ?_)
  intro equal
  have same : producer=ix := unique equal
  have values : producer.val=j := congrArg Fin.val same
  omega

/-- A buffer outside the complete write set retains every input cell. -/
theorem input_before {α : Type} {N : Nat} (states : Nat → State α)
    (dest : Fin N → RegionName) (size : Fin N → Nat)
    (frame : ∀ (j : Fin N) (q : RegionName) (offset : Nat), q≠dest j ∨ size j≤offset →
      (states (j.val+1)).mem q offset=(states j.val).mem q offset)
    (q : RegionName) (untouched : ∀ j, q≠dest j) (stopIndex offset : Nat) (upper : stopIndex≤N) :
    (states stopIndex).mem q offset=(states 0).mem q offset := by
  apply memory_between states q offset 0 stopIndex (Nat.zero_le stopIndex)
  intro j _ before
  exact frame ⟨j,before.trans_le upper⟩ q offset (Or.inl (untouched _))

/-- The canonical exterior window is framed by every source phase. -/
theorem exterior_before {α : Type} {N : Nat} (states : Nat → State α)
    (dest : Fin N → RegionName) (size : Fin N → Nat)
    (frame : ∀ (j : Fin N) (q : RegionName) (offset : Nat), q≠dest j ∨ size j≤offset →
      (states (j.val+1)).mem q offset=(states j.val).mem q offset)
    (q : RegionName) (offset : Nat) (outside : ∀ j, q≠dest j ∨ size j≤offset)
    (stopIndex : Nat) (upper : stopIndex≤N) :
    (states stopIndex).mem q offset=(states 0).mem q offset := by
  apply memory_between states q offset 0 stopIndex (Nat.zero_le stopIndex)
  intro j _ before
  exact frame ⟨j,before.trans_le upper⟩ q offset (outside _)

#axiomsClean memory_between
#axiomsClean read_after_writer
#axiomsClean input_before
#axiomsClean exterior_before
end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Intervals
