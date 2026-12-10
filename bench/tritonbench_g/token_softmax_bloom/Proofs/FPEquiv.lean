import bench.tritonbench_g.token_softmax_bloom.Proofs.RoundedMigration

import bench.tritonbench_g.token_softmax_llama.Proofs.ConditionalRounded
import bench.tritonbench_g.token_softmax_llama.Proofs.RoundedEmptyAxis

namespace VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided
noncomputable section

theorem equivalence_of_positive_separate (p : Parameters) (work : List Grid.PID)
    (positive : 0<p.width) (sep : Grid.Separate p) (R : Rules) :
    equivalenceProblem p work R :=
  TokenSoftmaxLlama.RoundedFP.equivalence_of_positive_separate p work positive sep R

#axiomsClean equivalence_of_positive_separate
end
end VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
