import bench.bug_detection.tasks.mlp_tf32_matmul.Proofs.FP.Model
import bench.bug_detection.tasks.mlp_tf32_matmul.Kernels
import bench.bug_detection.tasks.mlp_tf32_matmul.IO
namespace VeriTile.Bench.BugDetection.mlp_tf32_matmul.SourceGraph
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
def originalSource (rows cols width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    k = tl.arange($(width))
    j = tl.arange($(cols))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + (k)[None, :], dtype=tl.float32)
    w = tl.load($(weight_ptr) + (j)[None, :] * $(width) + (k)[:, None], dtype=tl.float32)
    y = tl.dot(x, w, input_precision="ieee").to(tl.float32)
    tl.store($(out_ptr) + r[:, None] * $(cols) + (j)[None, :], y)
  }

def originalExecution (rest : Algebra Carrier) (rows cols width : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (originalSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    ieee_supported,tf32_supported]
  rfl
#axiomsClean originalExecution
def candidateSource (rows cols width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(rows))
    k = tl.arange($(width))
    j = tl.arange($(cols))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + (k)[None, :], dtype=tl.float32)
    w = tl.load($(weight_ptr) + (j)[None, :] * $(width) + (k)[:, None], dtype=tl.float32)
    y = tl.dot(x, w, input_precision="tf32").to(tl.float32)
    tl.store($(out_ptr) + r[:, None] * $(cols) + (j)[None, :], y)
  }

def candidateExecution (rest : Algebra Carrier) (rows cols width : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidateSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    ieee_supported,tf32_supported]
  rfl
#axiomsClean candidateExecution
end
end VeriTile.Bench.BugDetection.mlp_tf32_matmul.SourceGraph
