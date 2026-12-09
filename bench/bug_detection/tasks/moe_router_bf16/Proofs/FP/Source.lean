import bench.bug_detection.tasks.moe_router_bf16.Kernels
import bench.support.FP.Lemmas.MoETopKRenorm.SourceGraph

namespace VeriTile.Triton.FP.MoERouterBF16
open VeriTile Triton FP.Structural
open VeriTile.Bench.BugDetection.moe_router_bf16
open VeriTile.Triton.FP.MoETopKRenorm (setupCode expertStmt sharedCode emptyLoop)

noncomputable section
set_option maxRecDepth 19000
set_option maxHeartbeats 6000000

def candidateCode := Kernels.candidate.surfaceBody
def routeStmt := candidateCode[10]?.getD emptyLoop
def routeCode :=
  match routeStmt with
  | .forRangeDyn _ _ _ _ code=>code
  | _=>[]

def scoringCode := (candidateCode.drop 5).take 5
def weightsCode := (candidateCode.drop 11).take 8

theorem reference_source :
    Kernels.original=MoETopKRenorm.source Bool.false := rfl

theorem candidate_code :
    candidateCode=setupCode++(scoringCode++([routeStmt]++(weightsCode++([expertStmt]++sharedCode)))) := rfl

theorem route_stmt :
    routeStmt=.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) routeCode := rfl

#axiomsClean reference_source
#axiomsClean candidate_code
end
end VeriTile.Triton.FP.MoERouterBF16
