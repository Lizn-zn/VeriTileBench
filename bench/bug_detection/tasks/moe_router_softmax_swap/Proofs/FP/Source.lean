import bench.bug_detection.tasks.moe_router_softmax_swap.Kernels
import bench.support.FP.Lemmas.MoETopKRenorm.Run

namespace VeriTile.Triton.FP.RouterSoftmaxSwap
open VeriTile Triton
open VeriTile.Bench.BugDetection.moe_router_softmax_swap
open VeriTile.Triton.FP.MoETopKRenorm
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 5000000

def logitsCode := scoreCode.take 3
def sigmoidCode := (scoreCode.drop 3).take 1
def softmaxCode := (Kernels.candidate.surfaceBody.drop 8).take 3

end
end VeriTile.Triton.FP.RouterSoftmaxSwap
