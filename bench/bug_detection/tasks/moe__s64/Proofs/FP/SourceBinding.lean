import bench.support.FP.Lemmas.MoEPacked.Source
import bench.bug_detection.tasks.moe__s64.Kernels
namespace VeriTile.Bench.BugDetection.moe__s64.FPSource
open VeriTile Triton FP.MoEPacked
set_option maxRecDepth 30000
set_option maxHeartbeats 21000000

theorem original_source :
    Kernels.original.surfaceBody = splitCode Bool.false 64 := rfl

#axiomsClean original_source

theorem candidate_source :
    Kernels.candidate.surfaceBody = splitCode Bool.true 64 := rfl

#axiomsClean candidate_source

end VeriTile.Bench.BugDetection.moe__s64.FPSource
