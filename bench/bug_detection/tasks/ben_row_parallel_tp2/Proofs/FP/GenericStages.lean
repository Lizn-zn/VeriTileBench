import bench.support.FP.Lemmas.BiasAddmm.Model


import bench.bug_detection.tasks.ben_row_parallel_tp2.Kernels
import bench.bug_detection.tasks.ben_row_parallel_tp2.IO
namespace VeriTile.Bench.BugDetection.ben_row_parallel_tp2.SourceGraph.Generic
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices
abbrev Carrier := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.Carrier
abbrev model := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.model
def originalSource (rows cols width : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  let partial_ptr : RegionName := "partial"
  triton {
    r = tl.arange($(rows))
    k = tl.arange($(width))
    j = tl.arange($(cols))
    x = tl.load($(x_ptr) + r[:, None] * $(width) + (k)[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + (j)[None, :] * $(width) + (k)[:, None], dtype=tl.bfloat16)
    y = tl.dot(x, w).to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(cols) + (j)[None, :], y)
  }

def candidateSource (rows cols half : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  let partial_ptr : RegionName := "partial"
  triton {
    r = tl.arange($(rows))
    k = tl.arange($(half))
    j = tl.arange($(cols))
    for shard in range($(2)) {
      x = tl.load($(x_ptr) + r[:, None] * $(2*half) + (k + shard * $(half))[None, :], dtype=tl.bfloat16)
      w = tl.load($(weight_ptr) + (j)[None, :] * $(2*half) + (k + shard * $(half))[:, None], dtype=tl.bfloat16)
      y = tl.dot(x, w).to(tl.bfloat16)
      if shard == $(0) {
        tl.store($(partial_ptr) + r[:, None] * $(cols) + j[None, :], y)
      } else {
        shard_value = tl.load($(partial_ptr) + r[:, None] * $(cols) + j[None, :], dtype=tl.bfloat16)
        y = (shard_value + y).to(tl.bfloat16)
        tl.store($(out_ptr) + r[:, None] * $(cols) + j[None, :], y)
      }
    }
  }
def originalExecution (rest : Algebra Carrier) (rows cols width : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (originalSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.dot_supported]
  rfl
#axiomsClean originalExecution

def setupSource (rows cols half : Nat) : ComputeKernel := triton {
  r = tl.arange($(rows))
  k = tl.arange($(half))
  j = tl.arange($(cols))
}
def body (rows cols half : Nat) := match (candidateSource rows cols half).surfaceBody[3]? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def setupExecution (rest : Algebra Carrier) (rows cols half : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (setupSource rows cols half).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  rfl
#axiomsClean setupExecution

def body0Execution (rest : Algebra Carrier) (rows cols half : Nat) (initial : State Carrier)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val)) :
    {final : State Carrier // run (model rest) (body rows cols half)
      (initial.setReg "shard" .nat [] (fun _=>0))=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.dot_supported,hr,hk,hj]
  rfl
#axiomsClean body0Execution

def body1Execution (rest : Algebra Carrier) (rows cols half : Nat) (initial : State Carrier)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val)) :
    {final : State Carrier // run (model rest) (body rows cols half)
      (initial.setReg "shard" .nat [] (fun _=>1))=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.dot_supported,hr,hk,hj]
  rfl
#axiomsClean body1Execution

def loopCode (rows cols half : Nat) := (candidateSource rows cols half).surfaceBody.drop 3

theorem candidate_code (rows cols half : Nat) :
    (candidateSource rows cols half).surfaceBody=(setupSource rows cols half).surfaceBody++loopCode rows cols half := by rfl

theorem range_two (rest : Algebra Carrier) (code : List ComputeStmt) (initial middle final : State Carrier)
    (first : run (model rest) code (initial.setReg "shard" .nat [] (fun _=>0))=some middle)
    (second : run (model rest) code (middle.setReg "shard" .nat [] (fun _=>1))=some final) :
    range (model rest) "shard" 0 2 1 code initial=some final := by
  simp [range,first,second]

def candidateExecution (rest : Algebra Carrier) (rows cols half : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidateSource rows cols half).surfaceBody initial=some final} := by
  let start := (setupExecution rest rows cols half initial).val
  have hr : start.regs .nat [rows] "r"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  have hk : start.regs .nat [half] "k"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  have hj : start.regs .nat [cols] "j"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  let first := body0Execution rest rows cols half start hr hk hj
  have hr' : first.val.regs .nat [rows] "r"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  have hk' : first.val.regs .nat [half] "k"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  have hj' : first.val.regs .nat [cols] "j"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  let second := body1Execution rest rows cols half first.val hr' hk' hj'
  refine ⟨second.val,?_⟩
  rw [candidate_code,run_append,(setupExecution rest rows cols half initial).property]
  have loop := range_two rest (body rows cols half) start first.val second.val first.property second.property
  simpa [loopCode,body,candidateSource,ComputeKernel.surfaceBody,run,step,evalOp_unfold] using loop
#axiomsClean candidate_code
#axiomsClean range_two
#axiomsClean candidateExecution

end
end VeriTile.Bench.BugDetection.ben_row_parallel_tp2.SourceGraph.Generic
