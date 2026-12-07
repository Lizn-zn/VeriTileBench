import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Model
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.IO
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph

open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip

noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 6000000

abbrev io (α : Type) := VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.IO.FP.io α

private theorem channel_bound {shape : TileShape} {size limit : Nat}
    (shaped : shape = [size])
    (bounded : ∀ j : TileIndex shape, TileShape.linearIndex shape j < limit) :
    size ≤ limit := by
  subst shape
  apply bound_of_lanes
  intro i
  simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using bounded (i, PUnit.unit)

theorem scratch_capacity {α : Type} (values : (io α).Inputs) (bounds : RegionName → Nat)
    (bounded : (io α).InBounds bounds values) (slot : Fin IO.core.nScr) :
    IO.core.sarity slot ≤ bounds (IO.core.sbuf slot) := by
  inline_lets =>
    let entry := fun k : Fin IO.core.nScr =>
      (⟨IO.FP.scratchStorage k, [IO.core.sarity k], IO.core.sbuf k⟩ : IOChannel)
    let i : Fin (io α).scratch.length :=
      ⟨slot.val, by
        change slot.val < (List.ofFn entry).length
        simpa only [List.length_ofFn] using slot.isLt⟩
    have description : (io α).scratch[i] = entry slot := by
      change (List.ofFn entry)[i.val]'i.isLt = entry slot
      exact List.getElem_ofFn i.isLt
    have buffer : (io α).scratch[i].buf = IO.core.sbuf slot := congrArg IOChannel.buf description
    have shape : (io α).scratch[i].shape = [IO.core.sarity slot] := congrArg IOChannel.shape description
    apply channel_bound shape
    intro j
    have raw := bounded.2.2.2 i j trivial
    change TileShape.linearIndex ((io α).scratch[i]).shape j < bounds (IO.FP.io α).scratch[i].buf at raw
    simpa only [buffer] using raw

#axiomsClean scratch_capacity

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
