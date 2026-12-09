import bench.pretrain_kernels.tasks.local_mla_fa4_hd256_nonabsorb_sink_fwd.Kernels
import VeriTile.Meta.StatementAudit

namespace VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_sink_fwd.StageSources

open VeriTile Triton

set_option maxRecDepth 10000

/-- Partition the checked-in surface program into complete scratch-writing stages. -/
private def splitAtStores (code : List ComputeStmt) : List Nat → List (List ComputeStmt)
  | [] => []
  | count :: rest => code.take count :: splitAtStores (code.drop count) rest

private theorem flatten_split (code : List ComputeStmt) (lengths : List Nat)
    (complete : lengths.sum = code.length) : (splitAtStores code lengths).flatten = code := by
  induction lengths generalizing code with
  | nil => cases code <;> simp_all [splitAtStores]
  | cons count rest ih =>
    have remaining : rest.sum = (code.drop count).length := by
      simp only [List.sum_cons] at complete
      rw [List.length_drop]
      omega
    simp only [splitAtStores, List.flatten_cons, ih (code.drop count) remaining, List.take_append_drop]

def originalStages : List (List ComputeStmt) :=
  splitAtStores Kernels.original.surfaceBody
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 5, 8, 5, 5, 6, 5, 5, 5, 5, 5,
      8, 8, 5, 5, 6, 5, 5, 5, 5, 5, 8, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
      4, 5, 5, 5, 5, 11, 5, 4, 8, 4]

def candidateStages : List (List ComputeStmt) :=
  splitAtStores Kernels.candidate.surfaceBody
    [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 8, 5, 5, 6, 5, 5, 5, 5, 5, 8, 8,
      5, 5, 6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 5, 5, 5,
      5, 4, 5, 4, 4, 4, 5, 5, 5, 11, 5, 4, 5, 5, 4, 5, 4, 4, 4, 5, 5, 5, 11, 5, 4, 5, 8,
      4]

theorem original_source : originalStages.flatten = Kernels.original.surfaceBody := by
  exact flatten_split _ _ rfl

theorem candidate_source : candidateStages.flatten = Kernels.candidate.surfaceBody := by
  exact flatten_split _ _ rfl

#axiomsClean original_source
#axiomsClean candidate_source

end VeriTile.Bench.PretrainKernels.local_mla_fa4_hd256_nonabsorb_sink_fwd.StageSources
