import bench.bug_detection.tasks.ben_grouped_moe.Kernels
import bench.support.FP.Lemmas.MoETopKRenorm.Source

namespace VeriTile.Triton.FP.GroupedMoE
open VeriTile Triton
open VeriTile.Bench.BugDetection.ben_grouped_moe
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 8500000

def groupedPrefix := Kernels.candidate.surfaceBody.take 17

def candidateExpertBody : List ComputeStmt :=
  match Kernels.candidate.surfaceBody[17]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ body) => body
  | _ => []

def packing := candidateExpertBody.take 2

def groupedBranches := candidateExpertBody.drop 2

theorem original_body :
    Kernels.original.surfaceBody=(FP.MoETopKRenorm.source Bool.false).surfaceBody := rfl

theorem candidate_factors :
    Kernels.candidate.surfaceBody=groupedPrefix ++ [
      .forRangeDyn "expert" (.constNat 0) (.constNat 128) (.constNat 1) (packing ++ groupedBranches)
    ] ++ FP.MoETopKRenorm.sharedCode := rfl

#axiomsClean original_body
#axiomsClean candidate_factors
end
end VeriTile.Triton.FP.GroupedMoE
