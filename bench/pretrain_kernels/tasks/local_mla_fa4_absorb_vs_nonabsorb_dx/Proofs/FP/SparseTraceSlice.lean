import bench.support.FP.Lemmas.RegisterRenaming.TraceTransfer
import bench.support.FP.Lemmas.MLA.BoundTransfer
namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_absorb_vs_nonabsorb_dx.SparseTraceSlice

open VeriTile Triton FP.Structural RegisterRenaming
open VeriTile.Triton.FP.StableTopKScratch (Trace)
open VeriTile.Triton.FP.AbsorbCandidateBounds (Transfers trace)

private theorem dropping {names : Renaming} {a b : List ComputeStmt}
    (both : ProgramCorrespondence names a b) (offset : Nat) :
    ProgramCorrespondence names (a.drop offset) (b.drop offset) := by
  induction offset generalizing a b with
  | zero => exact both
  | succ n ih =>
    cases both with
    | empty => exact .empty
    | cons _ tail => exact ih tail

private theorem taking {names : Renaming} {a b : List ComputeStmt}
    (both : ProgramCorrespondence names a b) (count : Nat) :
    ProgramCorrespondence names (a.take count) (b.take count) := by
  induction both generalizing count with
  | empty => simp only [List.take_nil]; exact .empty
  | cons head _ tail =>
    cases count with
    | zero => exact .empty
    | succ n => exact .cons head (tail n)

/-- Structural and capacity correspondence for a program also cover its subtraces. -/
theorem transfer {α : Type} [Inhabited α] {names : Renaming} {a b : List ComputeStmt}
    (M : Algebra α) {former limits : RegionName → Nat}
    (both : ProgramCorrespondence names a b)
    (bounds : Transfers M former (sourceBounds names limits) a)
    (offset count : Nat) (s t : State α)
    (ran : Trace M former ((a.drop offset).take count) (relabel names.symm s) t) :
    Trace M limits ((b.drop offset).take count) s (relabel names t) := by
  have sub := taking (dropping both offset) count
  apply sub.transfer_trace M limits s t ran.ran
  apply trace M former (sourceBounds names limits) _ _ _ ran.safe
  intro stmt inside
  exact bounds stmt (List.mem_of_mem_drop (List.mem_of_mem_take inside))

#axiomsClean transfer
end VeriTile.Bench.PretrainKernels.local_mla_fa4_absorb_vs_nonabsorb_dx.SparseTraceSlice
