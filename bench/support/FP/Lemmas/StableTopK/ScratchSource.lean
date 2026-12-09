import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 5200000

structure Scratch where
  nan : RegionName
  isnan : RegionName
  clean : RegionName
  sortedValue : RegionName
  sortedIndex : RegionName
  gathered : RegionName
  scattered : RegionName

def scratchBindings (useCandidate : Bool) : Scratch :=
  let name := fun r : String=>if useCandidate then "candidate_"++r else r
  ⟨(name "literal_nan"), (name "visnan"), (name "vwhere"), (name "vsort_value"), (name "vsort_index"), (name "vgather"), (name "vscatter_add")⟩

def stage0 (scratch : Scratch) : ComputeKernel :=
  let literal_nan_ptr : RegionName := scratch.nan
  triton {
    r0_z = tl.arange($(1))
    r0_value = tl.bitcast(tl.cast($(2143289344), tl.uint32), tl.float32)
    r0_value = r0_value.to(tl.bfloat16)
    tl.store($(literal_nan_ptr) + r0_z, r0_value)
  }

def stage1 (scratch : Scratch) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let visnan_ptr : RegionName := scratch.isnan
  triton {
    r1_z = tl.arange($(1048576))
    r1_value = (tl.load($(input0_ptr) + ((((r1_z / $(4096)) % $(256)) * $(4096)) + (r1_z % $(4096))), dtype=tl.bfloat16) != tl.load($(input0_ptr) + ((((r1_z / $(4096)) % $(256)) * $(4096)) + (r1_z % $(4096))), dtype=tl.bfloat16))
    r1_value = tl.broadcast_to(r1_value, [$(1048576)])
    tl.store($(visnan_ptr) + r1_z, r1_value)
  }

def stage2 (scratch : Scratch) : ComputeKernel :=
  let visnan_ptr : RegionName := scratch.isnan
  let literal_nan_ptr : RegionName := scratch.nan
  let input0_ptr : RegionName := "input0"
  let vwhere_ptr : RegionName := scratch.clean
  triton {
    r2_z = tl.arange($(1048576))
    r2_value = tl.where(tl.load($(visnan_ptr) + ((((r2_z / $(4096)) % $(256)) * $(4096)) + (r2_z % $(4096))), dtype=tl.int1), tl.load($(literal_nan_ptr) + $(0), dtype=tl.bfloat16), tl.load($(input0_ptr) + ((((r2_z / $(4096)) % $(256)) * $(4096)) + (r2_z % $(4096))), dtype=tl.bfloat16))
    r2_value = r2_value.to(tl.bfloat16)
    r2_value = tl.broadcast_to(r2_value, [$(1048576)])
    tl.store($(vwhere_ptr) + r2_z, r2_value)
  }

def stage3 (scratch : Scratch) : ComputeKernel :=
  let vwhere_ptr : RegionName := scratch.clean
  let vsort_value_ptr : RegionName := scratch.sortedValue
  triton {
    r3_z = tl.arange($(1048576))
    r3_lane = tl.arange($(4096))
    r3_row_values = tl.load($(vwhere_ptr) + ((((r3_z[:, None] / $(4096)) % $(256)) * $(4096)) + (r3_lane[None, :] % $(4096))), dtype=tl.bfloat16)
    r3_rank = tl.full([$(1048576), $(4096)], $(0), dtype=tl.int64)
    for r3_other in range($(4096)) {
      r3_other_value = tl.load($(vwhere_ptr) + ((((r3_z[:, None] / $(4096)) % $(256)) * $(4096)) + (r3_other % $(4096))), dtype=tl.bfloat16)
      r3_other_nan = r3_other_value != r3_other_value
      r3_row_nan = r3_row_values != r3_row_values
      r3_strict = (r3_other_nan & (~r3_row_nan)) | (((~r3_other_nan) & (~r3_row_nan)) & (r3_other_value > r3_row_values))
      r3_equal = (r3_other_nan & r3_row_nan) | (r3_other_value == r3_row_values)
      r3_rank = r3_rank + tl.where(r3_strict | (r3_equal & (r3_other < r3_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r3_selected = r3_rank == tl.cast((r3_z % $(4096))[:, None], tl.int64)
    r3_value = tl.full([$(1048576)], $(0), dtype=tl.int64)
    for r3_cutoff in range($(4096)) {
      r3_value = r3_value + tl.cast(tl.sum(r3_selected & (r3_lane[None, :] > r3_cutoff), axis=1), tl.int64)
    }
    r3_value = tl.load($(vwhere_ptr) + ((((r3_z / $(4096)) % $(256)) * $(4096)) + (tl.cast(r3_value, tl.uint32) % $(4096))), dtype=tl.bfloat16)
    r3_value = r3_value.to(tl.bfloat16)
    r3_value = tl.broadcast_to(r3_value, [$(1048576)])
    tl.store($(vsort_value_ptr) + r3_z, r3_value)
  }

def stage4 (scratch : Scratch) : ComputeKernel :=
  let vwhere_ptr : RegionName := scratch.clean
  let vsort_index_ptr : RegionName := scratch.sortedIndex
  triton {
    r4_z = tl.arange($(1048576))
    r4_lane = tl.arange($(4096))
    r4_row_values = tl.load($(vwhere_ptr) + ((((r4_z[:, None] / $(4096)) % $(256)) * $(4096)) + (r4_lane[None, :] % $(4096))), dtype=tl.bfloat16)
    r4_rank = tl.full([$(1048576), $(4096)], $(0), dtype=tl.int64)
    for r4_other in range($(4096)) {
      r4_other_value = tl.load($(vwhere_ptr) + ((((r4_z[:, None] / $(4096)) % $(256)) * $(4096)) + (r4_other % $(4096))), dtype=tl.bfloat16)
      r4_other_nan = r4_other_value != r4_other_value
      r4_row_nan = r4_row_values != r4_row_values
      r4_strict = (r4_other_nan & (~r4_row_nan)) | (((~r4_other_nan) & (~r4_row_nan)) & (r4_other_value > r4_row_values))
      r4_equal = (r4_other_nan & r4_row_nan) | (r4_other_value == r4_row_values)
      r4_rank = r4_rank + tl.where(r4_strict | (r4_equal & (r4_other < r4_lane[None, :])), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r4_selected = r4_rank == tl.cast((r4_z % $(4096))[:, None], tl.int64)
    r4_value = tl.full([$(1048576)], $(0), dtype=tl.int64)
    for r4_cutoff in range($(4096)) {
      r4_value = r4_value + tl.cast(tl.sum(r4_selected & (r4_lane[None, :] > r4_cutoff), axis=1), tl.int64)
    }
    r4_value = tl.broadcast_to(r4_value, [$(1048576)])
    tl.store($(vsort_index_ptr) + r4_z, r4_value)
  }

def forwardGather (scratch : Scratch) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let vsort_index_ptr : RegionName := scratch.sortedIndex
  let vgather_ptr : RegionName := scratch.gathered
  triton {
    r5_z = tl.arange($(2048))
    r5_value = tl.load($(input0_ptr) + ((((r5_z / $(8)) % $(256)) * $(4096)) + (tl.load($(vsort_index_ptr) + ((((r5_z / $(8)) % $(256)) * $(4096)) + (r5_z % $(8))), dtype=tl.int64) % $(4096))), dtype=tl.bfloat16)
    r5_value = r5_value.to(tl.bfloat16)
    r5_value = tl.broadcast_to(r5_value, [$(2048)])
    tl.store($(vgather_ptr) + r5_z, r5_value)
  }

def forwardOutput (scratch : Scratch) : ComputeKernel :=
  let vgather_ptr : RegionName := scratch.gathered
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(2048))
    value = tl.load($(vgather_ptr) + ((((z / $(8)) % $(256)) * $(8)) + (z % $(8))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(2048)])
    tl.store($(out_ptr) + z, value)
  }

def backwardScatter (scratch : Scratch) : ComputeKernel :=
  let vsort_index_ptr : RegionName := scratch.sortedIndex
  let input1_ptr : RegionName := "input1"
  let vscatter_add_ptr : RegionName := scratch.scattered
  triton {
    r5_z = tl.arange($(1048576))
    r5_value = tl.broadcast_to(tl.cast(0.0, tl.bfloat16), [$(1048576)])
    for r5_lane in range($(8)) {
      r5_value = tl.where(tl.load($(vsort_index_ptr) + ((((r5_z / $(4096)) % $(256)) * $(4096)) + (r5_lane % $(4096))), dtype=tl.int64) == tl.cast((r5_z % $(4096)), tl.int64), (r5_value + tl.load($(input1_ptr) + ((((r5_z / $(4096)) % $(256)) * $(8)) + (r5_lane % $(8))), dtype=tl.bfloat16)), r5_value)
    }
    r5_value = r5_value.to(tl.bfloat16)
    r5_value = tl.broadcast_to(r5_value, [$(1048576)])
    tl.store($(vscatter_add_ptr) + r5_z, r5_value)
  }

def backwardOutput (scratch : Scratch) : ComputeKernel :=
  let vscatter_add_ptr : RegionName := scratch.scattered
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(1048576))
    value = tl.load($(vscatter_add_ptr) + ((((z / $(4096)) % $(256)) * $(4096)) + (z % $(4096))), dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(1048576)])
    tl.store($(out_ptr) + z, value)
  }

def sharedBody (scratch : Scratch) : List ComputeStmt :=
  (stage0 scratch).surfaceBody ++ (stage1 scratch).surfaceBody ++ (stage2 scratch).surfaceBody ++
  (stage3 scratch).surfaceBody ++ (stage4 scratch).surfaceBody

def forwardBody (scratch : Scratch) : List ComputeStmt :=
  sharedBody scratch ++ (forwardGather scratch).surfaceBody ++ (forwardOutput scratch).surfaceBody

def backwardBody (scratch : Scratch) : List ComputeStmt :=
  sharedBody scratch ++ (backwardScatter scratch).surfaceBody ++ (backwardOutput scratch).surfaceBody


end
end VeriTile.Triton.FP.StableTopKScratch
