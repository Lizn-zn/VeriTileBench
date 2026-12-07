import VeriTile.Triton.DSL
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.MTPBoundary
open VeriTile Triton
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 6500000

def originalFlagsWidth (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let veq_ptr : RegionName := "veq"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(input0_ptr) + r0_z, dtype=tl.int64) == tl.full([], $(2), dtype=tl.int64))
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(veq_ptr) + r0_z, r0_value)
  }

abbrev originalFlags := originalFlagsWidth 127

def originalMarkersWidth (n : Nat) : ComputeKernel :=
  let veq_ptr : RegionName := "veq"
  let vwhere_ptr : RegionName := "vwhere"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.where(tl.load($(veq_ptr) + r1_z, dtype=tl.int1), (tl.full([], $(1), dtype=tl.int64) + tl.cast(r1_z, tl.int64)), tl.full([], $(129), dtype=tl.int64))
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(vwhere_ptr) + r1_z, r1_value)
  }

abbrev originalMarkers := originalMarkersWidth 127

def originalSortValuesWidth (n : Nat) : ComputeKernel :=
  let vwhere_ptr : RegionName := "vwhere"
  let vsort_value_ptr : RegionName := "vsort_value"
  triton {
    r2_z = tl.arange($(n))
    r2_lane = tl.arange($(127))
    r2_row_values = tl.load($(vwhere_ptr) + (r2_lane[None, :] % $(127)), dtype=tl.int64)
    r2_rank = tl.full([$(n), $(127)], $(0), dtype=tl.int64)
    for r2_other in range($(127)) {
      r2_rank = r2_rank + tl.where(((tl.load($(vwhere_ptr) + (r2_other % $(127)), dtype=tl.int64) < r2_row_values) | ((tl.load($(vwhere_ptr) + (r2_other % $(127)), dtype=tl.int64) == r2_row_values) & (r2_other < r2_lane[None, :]))), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r2_selected = r2_rank == tl.cast(r2_z[:, None], tl.int64)
    r2_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r2_cutoff in range($(127)) {
      r2_value = r2_value + tl.cast(tl.sum(r2_selected & (r2_lane[None, :] > r2_cutoff), axis=1), tl.int64)
    }
    r2_value = tl.load($(vwhere_ptr) + tl.cast(r2_value, tl.uint32), dtype=tl.int64)
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(vsort_value_ptr) + r2_z, r2_value)
  }

abbrev originalSortValues := originalSortValuesWidth 127

def originalSortIndicesWidth (n : Nat) : ComputeKernel :=
  let vwhere_ptr : RegionName := "vwhere"
  let vsort_index_ptr : RegionName := "vsort_index"
  triton {
    r3_z = tl.arange($(n))
    r3_lane = tl.arange($(127))
    r3_row_values = tl.load($(vwhere_ptr) + (r3_lane[None, :] % $(127)), dtype=tl.int64)
    r3_rank = tl.full([$(n), $(127)], $(0), dtype=tl.int64)
    for r3_other in range($(127)) {
      r3_rank = r3_rank + tl.where(((tl.load($(vwhere_ptr) + (r3_other % $(127)), dtype=tl.int64) < r3_row_values) | ((tl.load($(vwhere_ptr) + (r3_other % $(127)), dtype=tl.int64) == r3_row_values) & (r3_other < r3_lane[None, :]))), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    }
    r3_selected = r3_rank == tl.cast(r3_z[:, None], tl.int64)
    r3_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r3_cutoff in range($(127)) {
      r3_value = r3_value + tl.cast(tl.sum(r3_selected & (r3_lane[None, :] > r3_cutoff), axis=1), tl.int64)
    }
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(vsort_index_ptr) + r3_z, r3_value)
  }

abbrev originalSortIndices := originalSortIndicesWidth 127

def originalClosedOutputIntsWidth (n : Nat) : ComputeKernel :=
  let vsort_value_ptr : RegionName := "vsort_value"
  let vcat_ptr : RegionName := "vcat"
  triton {
    r4_z = tl.arange($(n))
    r4_value = tl.where(r4_z < $(1), tl.full([], $(0), dtype=tl.int64), tl.where(r4_z < $(3), tl.load($(vsort_value_ptr) + ((r4_z - $(1)) % $(127)), dtype=tl.int64), tl.full([], $(128), dtype=tl.int64)))
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vcat_ptr) + r4_z, r4_value)
  }

abbrev originalClosedOutputInts := originalClosedOutputIntsWidth 4

def originalClosedCast64Width (n : Nat) : ComputeKernel :=
  let vcat_ptr : RegionName := "vcat"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r5_z = tl.arange($(n))
    r5_value = tl.toReal(tl.load($(vcat_ptr) + r5_z, dtype=tl.int64))
    r5_value = r5_value.to(tl.float64)
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(vto_copy_ptr) + r5_z, r5_value)
  }

abbrev originalClosedCast64 := originalClosedCast64Width 4

def originalClosedCastBF16Width (n : Nat) : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r6_z = tl.arange($(n))
    r6_value = tl.load($(vto_copy_ptr) + r6_z, dtype=tl.float64)
    r6_value = r6_value.to(tl.bfloat16)
    r6_value = tl.broadcast_to(r6_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r6_z, r6_value)
  }

abbrev originalClosedCastBF16 := originalClosedCastBF16Width 4

def originalClosedReturnWidth (n : Nat) : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vto_copy_1_ptr) + z, dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev originalClosedReturn := originalClosedReturnWidth 4

def originalClosedBody : List ComputeStmt :=
  (originalFlags).surfaceBody ++
  (originalMarkers).surfaceBody ++
  (originalSortValues).surfaceBody ++
  (originalSortIndices).surfaceBody ++
  (originalClosedOutputInts).surfaceBody ++
  (originalClosedCast64).surfaceBody ++
  (originalClosedCastBF16).surfaceBody ++
  (originalClosedReturn).surfaceBody

def candidateFlagsWidth (n : Nat) : ComputeKernel :=
  let input0_ptr : RegionName := "input0"
  let candidate_veq_ptr : RegionName := "candidate_veq"
  triton {
    r0_z = tl.arange($(n))
    r0_value = (tl.load($(input0_ptr) + r0_z, dtype=tl.int64) == tl.full([], $(2), dtype=tl.int64))
    r0_value = tl.broadcast_to(r0_value, [$(n)])
    tl.store($(candidate_veq_ptr) + r0_z, r0_value)
  }

abbrev candidateFlags := candidateFlagsWidth 127

def candidateBitsWidth (n : Nat) : ComputeKernel :=
  let candidate_veq_ptr : RegionName := "candidate_veq"
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  triton {
    r1_z = tl.arange($(n))
    r1_value = tl.where(tl.load($(candidate_veq_ptr) + r1_z, dtype=tl.int1), tl.full([], $(1), dtype=tl.int64), tl.full([], $(0), dtype=tl.int64))
    r1_value = tl.broadcast_to(r1_value, [$(n)])
    tl.store($(candidate_vto_copy_ptr) + r1_z, r1_value)
  }

abbrev candidateBits := candidateBitsWidth 127

def candidateCumsumWidth (n : Nat) : ComputeKernel :=
  let candidate_vto_copy_ptr : RegionName := "candidate_vto_copy"
  let candidate_vcumsum_ptr : RegionName := "candidate_vcumsum"
  triton {
    r2_z = tl.arange($(n))
    r2_value = tl.broadcast_to(tl.full([], $(0), dtype=tl.int64), [$(n)])
    for r2_lane in range($(127)) {
      r2_value = tl.where(r2_lane <= r2_z, (r2_value + tl.load($(candidate_vto_copy_ptr) + (r2_lane % $(127)), dtype=tl.int64)), r2_value)
    }
    r2_value = tl.broadcast_to(r2_value, [$(n)])
    tl.store($(candidate_vcumsum_ptr) + r2_z, r2_value)
  }

abbrev candidateCumsum := candidateCumsumWidth 127

def candidateChooseFirstCountWidth (n : Nat) : ComputeKernel :=
  let candidate_vcumsum_ptr : RegionName := "candidate_vcumsum"
  let candidate_veq_1_ptr : RegionName := "candidate_veq_1"
  triton {
    r3_z = tl.arange($(n))
    r3_value = (tl.load($(candidate_vcumsum_ptr) + r3_z, dtype=tl.int64) == tl.full([], $(1), dtype=tl.int64))
    r3_value = tl.broadcast_to(r3_value, [$(n)])
    tl.store($(candidate_veq_1_ptr) + r3_z, r3_value)
  }

abbrev candidateChooseFirstCount := candidateChooseFirstCountWidth 127

def candidateFirstFlagWidth (n : Nat) : ComputeKernel :=
  let candidate_veq_ptr : RegionName := "candidate_veq"
  let candidate_veq_1_ptr : RegionName := "candidate_veq_1"
  let candidate_vbitwise_and_ptr : RegionName := "candidate_vbitwise_and"
  triton {
    r4_z = tl.arange($(n))
    r4_value = (tl.load($(candidate_veq_ptr) + r4_z, dtype=tl.int1) & tl.load($(candidate_veq_1_ptr) + r4_z, dtype=tl.int1))
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(candidate_vbitwise_and_ptr) + r4_z, r4_value)
  }

abbrev candidateFirstFlag := candidateFirstFlagWidth 127

def candidateFirstPositionWidth (n : Nat) : ComputeKernel :=
  let candidate_vbitwise_and_ptr : RegionName := "candidate_vbitwise_and"
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  triton {
    r5_z = tl.arange($(n))
    r5_value = tl.where(tl.load($(candidate_vbitwise_and_ptr) + r5_z, dtype=tl.int1), (tl.full([], $(1), dtype=tl.int64) + tl.cast(r5_z, tl.int64)), tl.full([], $(0), dtype=tl.int64))
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(candidate_vwhere_ptr) + r5_z, r5_value)
  }

abbrev candidateFirstPosition := candidateFirstPositionWidth 127

def candidateFirstSumWidth (n : Nat) : ComputeKernel :=
  let candidate_vwhere_ptr : RegionName := "candidate_vwhere"
  let candidate_vsum_1_ptr : RegionName := "candidate_vsum_1"
  triton {
    r6_z = tl.arange($(n))
    r6_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r6_lane in range($(127)) {
      r6_value = r6_value + tl.load($(candidate_vwhere_ptr) + r6_lane, dtype=tl.int64)
    }
    r6_value = tl.broadcast_to(r6_value, [$(n)])
    tl.store($(candidate_vsum_1_ptr) + r6_z, r6_value)
  }

abbrev candidateFirstSum := candidateFirstSumWidth 1

def candidateChooseSecondCountWidth (n : Nat) : ComputeKernel :=
  let candidate_vcumsum_ptr : RegionName := "candidate_vcumsum"
  let candidate_veq_2_ptr : RegionName := "candidate_veq_2"
  triton {
    r7_z = tl.arange($(n))
    r7_value = (tl.load($(candidate_vcumsum_ptr) + r7_z, dtype=tl.int64) == tl.full([], $(2), dtype=tl.int64))
    r7_value = tl.broadcast_to(r7_value, [$(n)])
    tl.store($(candidate_veq_2_ptr) + r7_z, r7_value)
  }

abbrev candidateChooseSecondCount := candidateChooseSecondCountWidth 127

def candidateSecondFlagWidth (n : Nat) : ComputeKernel :=
  let candidate_veq_ptr : RegionName := "candidate_veq"
  let candidate_veq_2_ptr : RegionName := "candidate_veq_2"
  let candidate_vbitwise_and_1_ptr : RegionName := "candidate_vbitwise_and_1"
  triton {
    r8_z = tl.arange($(n))
    r8_value = (tl.load($(candidate_veq_ptr) + r8_z, dtype=tl.int1) & tl.load($(candidate_veq_2_ptr) + r8_z, dtype=tl.int1))
    r8_value = tl.broadcast_to(r8_value, [$(n)])
    tl.store($(candidate_vbitwise_and_1_ptr) + r8_z, r8_value)
  }

abbrev candidateSecondFlag := candidateSecondFlagWidth 127

def candidateSecondPositionWidth (n : Nat) : ComputeKernel :=
  let candidate_vbitwise_and_1_ptr : RegionName := "candidate_vbitwise_and_1"
  let candidate_vwhere_1_ptr : RegionName := "candidate_vwhere_1"
  triton {
    r9_z = tl.arange($(n))
    r9_value = tl.where(tl.load($(candidate_vbitwise_and_1_ptr) + r9_z, dtype=tl.int1), (tl.full([], $(1), dtype=tl.int64) + tl.cast(r9_z, tl.int64)), tl.full([], $(0), dtype=tl.int64))
    r9_value = tl.broadcast_to(r9_value, [$(n)])
    tl.store($(candidate_vwhere_1_ptr) + r9_z, r9_value)
  }

abbrev candidateSecondPosition := candidateSecondPositionWidth 127

def candidateSecondSumWidth (n : Nat) : ComputeKernel :=
  let candidate_vwhere_1_ptr : RegionName := "candidate_vwhere_1"
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  triton {
    r10_z = tl.arange($(n))
    r10_value = tl.full([$(n)], $(0), dtype=tl.int64)
    for r10_lane in range($(127)) {
      r10_value = r10_value + tl.load($(candidate_vwhere_1_ptr) + r10_lane, dtype=tl.int64)
    }
    r10_value = tl.broadcast_to(r10_value, [$(n)])
    tl.store($(candidate_vsum_2_ptr) + r10_z, r10_value)
  }

abbrev candidateSecondSum := candidateSecondSumWidth 1

def candidateStackWidth (n : Nat) : ComputeKernel :=
  let candidate_vsum_1_ptr : RegionName := "candidate_vsum_1"
  let candidate_vsum_2_ptr : RegionName := "candidate_vsum_2"
  let candidate_vstack_ptr : RegionName := "candidate_vstack"
  triton {
    r11_z = tl.arange($(n))
    r11_value = tl.where(r11_z < $(1), tl.load($(candidate_vsum_1_ptr) + $(0), dtype=tl.int64), tl.load($(candidate_vsum_2_ptr) + $(0), dtype=tl.int64))
    r11_value = tl.broadcast_to(r11_value, [$(n)])
    tl.store($(candidate_vstack_ptr) + r11_z, r11_value)
  }

abbrev candidateStack := candidateStackWidth 2

def candidateClosedOutputIntsWidth (n : Nat) : ComputeKernel :=
  let candidate_vstack_ptr : RegionName := "candidate_vstack"
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  triton {
    r12_z = tl.arange($(n))
    r12_value = tl.where(r12_z < $(1), tl.full([], $(0), dtype=tl.int64), tl.where(r12_z < $(3), tl.load($(candidate_vstack_ptr) + ((r12_z - $(1)) % $(2)), dtype=tl.int64), tl.full([], $(128), dtype=tl.int64)))
    r12_value = tl.broadcast_to(r12_value, [$(n)])
    tl.store($(candidate_vcat_ptr) + r12_z, r12_value)
  }

abbrev candidateClosedOutputInts := candidateClosedOutputIntsWidth 4

def candidateClosedCastBF16Width (n : Nat) : ComputeKernel :=
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  triton {
    r13_z = tl.arange($(n))
    r13_value = tl.toReal(tl.load($(candidate_vcat_ptr) + r13_z, dtype=tl.int64))
    r13_value = r13_value.to(tl.bfloat16)
    r13_value = tl.broadcast_to(r13_value, [$(n)])
    tl.store($(candidate_vto_copy_1_ptr) + r13_z, r13_value)
  }

abbrev candidateClosedCastBF16 := candidateClosedCastBF16Width 4

def candidateClosedReturnWidth (n : Nat) : ComputeKernel :=
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(n))
    value = tl.load($(candidate_vto_copy_1_ptr) + z, dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev candidateClosedReturn := candidateClosedReturnWidth 4

def candidateClosedBody : List ComputeStmt :=
  (candidateFlags).surfaceBody ++
  (candidateBits).surfaceBody ++
  (candidateCumsum).surfaceBody ++
  (candidateChooseFirstCount).surfaceBody ++
  (candidateFirstFlag).surfaceBody ++
  (candidateFirstPosition).surfaceBody ++
  (candidateFirstSum).surfaceBody ++
  (candidateChooseSecondCount).surfaceBody ++
  (candidateSecondFlag).surfaceBody ++
  (candidateSecondPosition).surfaceBody ++
  (candidateSecondSum).surfaceBody ++
  (candidateStack).surfaceBody ++
  (candidateClosedOutputInts).surfaceBody ++
  (candidateClosedCastBF16).surfaceBody ++
  (candidateClosedReturn).surfaceBody

def originalOpenOutputIntsWidth (n : Nat) : ComputeKernel :=
  let vsort_value_ptr : RegionName := "vsort_value"
  let constant32f19ce4c2_ptr : RegionName := "constant32f19ce4c2"
  let vcat_ptr : RegionName := "vcat"
  triton {
    r4_z = tl.arange($(n))
    r4_value = tl.where(r4_z < $(1), tl.full([], $(0), dtype=tl.int64), tl.where(r4_z < $(3), tl.load($(vsort_value_ptr) + ((r4_z - $(1)) % $(127)), dtype=tl.int64), tl.load($(constant32f19ce4c2_ptr) + ((r4_z - $(3)) % $(2)), dtype=tl.int64)))
    r4_value = tl.broadcast_to(r4_value, [$(n)])
    tl.store($(vcat_ptr) + r4_z, r4_value)
  }

abbrev originalOpenOutputInts := originalOpenOutputIntsWidth 5

def originalOpenCast64Width (n : Nat) : ComputeKernel :=
  let vcat_ptr : RegionName := "vcat"
  let vto_copy_ptr : RegionName := "vto_copy"
  triton {
    r5_z = tl.arange($(n))
    r5_value = tl.toReal(tl.load($(vcat_ptr) + r5_z, dtype=tl.int64))
    r5_value = r5_value.to(tl.float64)
    r5_value = tl.broadcast_to(r5_value, [$(n)])
    tl.store($(vto_copy_ptr) + r5_z, r5_value)
  }

abbrev originalOpenCast64 := originalOpenCast64Width 5

def originalOpenCastBF16Width (n : Nat) : ComputeKernel :=
  let vto_copy_ptr : RegionName := "vto_copy"
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  triton {
    r6_z = tl.arange($(n))
    r6_value = tl.load($(vto_copy_ptr) + r6_z, dtype=tl.float64)
    r6_value = r6_value.to(tl.bfloat16)
    r6_value = tl.broadcast_to(r6_value, [$(n)])
    tl.store($(vto_copy_1_ptr) + r6_z, r6_value)
  }

abbrev originalOpenCastBF16 := originalOpenCastBF16Width 5

def originalOpenReturnWidth (n : Nat) : ComputeKernel :=
  let vto_copy_1_ptr : RegionName := "vto_copy_1"
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(n))
    value = tl.load($(vto_copy_1_ptr) + z, dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev originalOpenReturn := originalOpenReturnWidth 5

def originalOpenBody : List ComputeStmt :=
  (originalFlags).surfaceBody ++
  (originalMarkers).surfaceBody ++
  (originalSortValues).surfaceBody ++
  (originalSortIndices).surfaceBody ++
  (originalOpenOutputInts).surfaceBody ++
  (originalOpenCast64).surfaceBody ++
  (originalOpenCastBF16).surfaceBody ++
  (originalOpenReturn).surfaceBody

def candidateOpenOutputIntsWidth (n : Nat) : ComputeKernel :=
  let candidate_vstack_ptr : RegionName := "candidate_vstack"
  let constant32f19ce4c2_ptr : RegionName := "constant32f19ce4c2"
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  triton {
    r12_z = tl.arange($(n))
    r12_value = tl.where(r12_z < $(1), tl.full([], $(0), dtype=tl.int64), tl.where(r12_z < $(3), tl.load($(candidate_vstack_ptr) + ((r12_z - $(1)) % $(2)), dtype=tl.int64), tl.load($(constant32f19ce4c2_ptr) + ((r12_z - $(3)) % $(2)), dtype=tl.int64)))
    r12_value = tl.broadcast_to(r12_value, [$(n)])
    tl.store($(candidate_vcat_ptr) + r12_z, r12_value)
  }

abbrev candidateOpenOutputInts := candidateOpenOutputIntsWidth 5

def candidateOpenCastBF16Width (n : Nat) : ComputeKernel :=
  let candidate_vcat_ptr : RegionName := "candidate_vcat"
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  triton {
    r13_z = tl.arange($(n))
    r13_value = tl.toReal(tl.load($(candidate_vcat_ptr) + r13_z, dtype=tl.int64))
    r13_value = r13_value.to(tl.bfloat16)
    r13_value = tl.broadcast_to(r13_value, [$(n)])
    tl.store($(candidate_vto_copy_1_ptr) + r13_z, r13_value)
  }

abbrev candidateOpenCastBF16 := candidateOpenCastBF16Width 5

def candidateOpenReturnWidth (n : Nat) : ComputeKernel :=
  let candidate_vto_copy_1_ptr : RegionName := "candidate_vto_copy_1"
  let out_ptr : RegionName := "out"
  triton {
    z = tl.arange($(n))
    value = tl.load($(candidate_vto_copy_1_ptr) + z, dtype=tl.bfloat16)
    value = tl.broadcast_to(value, [$(n)])
    tl.store($(out_ptr) + z, value)
  }

abbrev candidateOpenReturn := candidateOpenReturnWidth 5

def candidateOpenBody : List ComputeStmt :=
  (candidateFlags).surfaceBody ++
  (candidateBits).surfaceBody ++
  (candidateCumsum).surfaceBody ++
  (candidateChooseFirstCount).surfaceBody ++
  (candidateFirstFlag).surfaceBody ++
  (candidateFirstPosition).surfaceBody ++
  (candidateFirstSum).surfaceBody ++
  (candidateChooseSecondCount).surfaceBody ++
  (candidateSecondFlag).surfaceBody ++
  (candidateSecondPosition).surfaceBody ++
  (candidateSecondSum).surfaceBody ++
  (candidateStack).surfaceBody ++
  (candidateOpenOutputInts).surfaceBody ++
  (candidateOpenCastBF16).surfaceBody ++
  (candidateOpenReturn).surfaceBody

end
end VeriTile.Triton.FP.MTPBoundary
