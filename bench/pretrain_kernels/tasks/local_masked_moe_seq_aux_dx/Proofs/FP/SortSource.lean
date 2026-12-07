import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.OriginalSource
import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.CandidateSource

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort

open VeriTile Triton
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 6400000

structure Regions where
  clean : RegionName
  value : RegionName
  index : RegionName

def originalRegions : Regions := ⟨"vwhere", "vsort_value", "vsort_index"⟩
def candidateRegions : Regions :=
  ⟨"candidate_vwhere", "candidate_vsort_value", "candidate_vsort_index"⟩

def valueSource (n : Nat) (regions : Regions) : ComputeKernel :=
  let vwhere_ptr : RegionName := regions.clean
  let vsort_value_ptr : RegionName := regions.value
  triton {
    r9_z = tl.arange($(n))
    r9_lane = tl.arange($(16))
    r9_row_values = tl.load($(vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_lane[None, :] % $(16))), dtype=tl.float32)
    r9_rank = tl.full([$(n), $(16)], $(0), dtype=tl.int64)
    for r9_other in range($(16)) {
      r9_other_value = tl.load($(vwhere_ptr) + ((((r9_z[:, None] / $(16)) % $(32)) * $(16)) + (r9_other % $(16))), dtype=tl.float32)
      r9_other_nan = r9_other_value != r9_other_value
      r9_row_nan = r9_row_values != r9_row_values
      r9_strict = (r9_other_nan & (~ r9_row_nan)) | (((~ r9_other_nan) & (~ r9_row_nan)) & (r9_other_value > r9_row_values))
      r9_equal = (r9_other_nan & r9_row_nan) | (r9_other_value == r9_row_values)
      r9_rank = r9_rank + tl.where(r9_strict | (r9_equal & (r9_other < r9_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r9_selected = r9_rank == tl.cast((r9_z % $(16))[:, None], tl.int64)
    r9_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r9_cutoff in range($(16)) {
      r9_value = r9_value + tl.cast(tl.sum(r9_selected & (r9_lane[None, :] > r9_cutoff), axis=1), tl.int64)
    }
    r9_value = tl.load($(vwhere_ptr) + ((((r9_z / $(16)) % $(32)) * $(16)) + (tl.cast(r9_value, tl.uint32) % $(16))), dtype=tl.float32)
    r9_value = r9_value.to(tl.float32)
    r9_value = tl.broadcast_to(r9_value, [$(n)])
    tl.store($(vsort_value_ptr) + r9_z, r9_value)
  }

theorem original_value_source :
    original9.surfaceBody = (valueSource 512 originalRegions).surfaceBody := rfl

#axiomsClean original_value_source

theorem candidate_value_source :
    candidate9.surfaceBody = (valueSource 512 candidateRegions).surfaceBody := rfl

#axiomsClean candidate_value_source

def indexSource (n : Nat) (regions : Regions) : ComputeKernel :=
  let vwhere_ptr : RegionName := regions.clean
  let vsort_index_ptr : RegionName := regions.index
  triton {
    r10_z = tl.arange($(n))
    r10_lane = tl.arange($(16))
    r10_row_values = tl.load($(vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_lane[None, :] % $(16))), dtype=tl.float32)
    r10_rank = tl.full([$(n), $(16)], $(0), dtype=tl.int64)
    for r10_other in range($(16)) {
      r10_other_value = tl.load($(vwhere_ptr) + ((((r10_z[:, None] / $(16)) % $(32)) * $(16)) + (r10_other % $(16))), dtype=tl.float32)
      r10_other_nan = r10_other_value != r10_other_value
      r10_row_nan = r10_row_values != r10_row_values
      r10_strict = (r10_other_nan & (~ r10_row_nan)) | (((~ r10_other_nan) & (~ r10_row_nan)) & (r10_other_value > r10_row_values))
      r10_equal = (r10_other_nan & r10_row_nan) | (r10_other_value == r10_row_values)
      r10_rank = r10_rank + tl.where(r10_strict | (r10_equal & (r10_other < r10_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r10_selected = r10_rank == tl.cast((r10_z % $(16))[:, None], tl.int64)
    r10_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r10_cutoff in range($(16)) {
      r10_value = r10_value + tl.cast(tl.sum(r10_selected & (r10_lane[None, :] > r10_cutoff), axis=1), tl.int64)
    }
    r10_value = tl.broadcast_to(r10_value, [$(n)])
    tl.store($(vsort_index_ptr) + r10_z, r10_value)
  }

theorem original_index_source :
    original10.surfaceBody = (indexSource 512 originalRegions).surfaceBody := rfl

#axiomsClean original_index_source

theorem candidate_index_source :
    candidate10.surfaceBody = (indexSource 512 candidateRegions).surfaceBody := rfl

#axiomsClean candidate_index_source

end

end VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort
