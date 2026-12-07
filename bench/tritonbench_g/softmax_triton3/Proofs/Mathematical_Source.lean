import bench.tritonbench_g.softmax_triton3.Proofs.Mathematical_Kernels
import VeriTile.Triton
import bench.support.FP.Lemmas.TritonDSL.TraceSafety

namespace VeriTile.Bench.TritonBenchG.SoftmaxTriton3
open VeriTile.Triton

set_option maxRecDepth 16000
set_option maxHeartbeats 3000000

private alias erased_kernel := VeriTile.Bench.Lemmas.TritonDSL.eraseDType_toAlgKernel

end VeriTile.Bench.TritonBenchG.SoftmaxTriton3
