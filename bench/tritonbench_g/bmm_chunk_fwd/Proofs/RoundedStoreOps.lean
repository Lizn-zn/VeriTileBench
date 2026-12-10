import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedOps
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
noncomputable section

def tailOps (r : Rounding) (plans : Plans) : FPSuccess.Ops Ext :=
  {actualOps r plans with
    scalar := {model r plans with cast:= fun _ src dst v=>(model r plans).cast none src dst v}}

abbrev oldTail (r : Rounding) (plans : Plans) := engine (tailOps r plans).algebra
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
