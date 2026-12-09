import bench.support.FP.PointwiseScratch

/-! Read-index bounds shared by several tasks of the same kernel family.
Each states that a lane index of a stage load or store stays inside its region. -/
namespace VeriTile.Bench.Lemmas.IndexBounds
open VeriTile Triton

/-! Fused HC-post kernels. Layouts: flat `[2,4096,2048]` (16777216), wide `[2,4096,4,2048]` (67108864), post `[2,4096,4]` (32768). -/

/-- A flat-layout read stays in the flat region. -/
theorem hcpost_flat (n : Nat) (bounded : n ≤ 16777216) (i : Fin n) : ((((i.val / 8388608) % 2) * 8388608) + (((i.val / 2048) % 4096) * 2048) + (i.val % 2048)) < 16777216 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_flat

/-- A wide-layout read stays in the wide region. -/
theorem hcpost_wide (n : Nat) (bounded : n ≤ 67108864) (i : Fin n) : ((((i.val / 33554432) % 2) * 33554432) + (((i.val / 8192) % 4096) * 8192) + (((i.val / 2048) % 4) * 2048) + (i.val % 2048)) < 67108864 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_wide

/-- A post-layout read stays in the post region. -/
theorem hcpost_post (n : Nat) (bounded : n ≤ 32768) (i : Fin n) : ((((i.val / 16384) % 2) * 16384) + (((i.val / 4) % 4096) * 4) + (i.val % 4)) < 32768 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_post

/-- A wide-indexed lane reads inside the flat region. -/
theorem hcpost_wide_to_flat (n : Nat) (bounded : n ≤ 67108864) (i : Fin n) : ((((i.val / 33554432) % 2) * 8388608) + (((i.val / 8192) % 4096) * 2048) + (i.val % 2048)) < 16777216 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_wide_to_flat

/-- A wide-indexed lane reads inside the post region. -/
theorem hcpost_wide_to_post (n : Nat) (bounded : n ≤ 67108864) (i : Fin n) : ((((i.val / 33554432) % 2) * 16384) + (((i.val / 8192) % 4096) * 4) + ((i.val / 2048) % 4)) < 32768 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_wide_to_post

/-- A flat lane broadcast over the 4 posts reads inside the wide region. -/
theorem hcpost_flat_tile_to_wide (n : Nat) (bounded : n ≤ 16777216) (i : TileIndex [n,4]) : ((((i.1.val / 8388608) % 2) * 33554432) + (((i.1.val / 2048) % 4096) * 8192) + (i.2.1.val * 2048) + (i.1.val % 2048)) < 67108864 := by
  have hi := i.1.isLt
  have hj := i.2.1.isLt
  omega
#axiomsClean hcpost_flat_tile_to_wide

/-- A post lane broadcast over 2048 channels reads inside the wide region. -/
theorem hcpost_post_tile_to_wide (n : Nat) (bounded : n ≤ 32768) (i : TileIndex [n,2048]) : ((((i.1.val / 16384) % 2) * 33554432) + (((i.1.val / 4) % 4096) * 8192) + ((i.1.val % 4) * 2048) + i.2.1.val) < 67108864 := by
  have hi := i.1.isLt
  have hj := i.2.1.isLt
  omega
#axiomsClean hcpost_post_tile_to_wide

/-- The channel coordinate of a flat lane is below 2048. -/
theorem hcpost_channel (n : Nat) (bounded : n ≤ 16777216) (i : Fin n) : (i.val % 2048) < 2048 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_channel

/-- A bias read stays in the 2048-element bias. -/
theorem hcpost_bias (n : Nat) (bounded : n ≤ 2048) (i : Fin n) : i.val < 2048 := by
  have hi := i.isLt
  omega
#axiomsClean hcpost_bias

/-! Fused SwiGLU kernels: a `[4096,640]` half row and its two halves in the `[4096,1280]` input. -/

/-- A `[4096,640]` read stays in its region. -/
theorem swiglu_half (n : Nat) (bounded : n ≤ 2621440) (i : Fin n) : ((((i.val / 640) % 4096) * 640) + (i.val % 640)) < 2621440 := by
  have hi := i.isLt
  omega
#axiomsClean swiglu_half

/-- The first-half read of a `[4096,1280]` row stays in the input. -/
theorem swiglu_input_lo (n : Nat) (bounded : n ≤ 2621440) (i : Fin n) : ((((i.val / 640) % 4096) * 1280) + (i.val % 640)) < 5242880 := by
  have hi := i.isLt
  omega
#axiomsClean swiglu_input_lo

/-- The second-half read of a `[4096,1280]` row stays in the input. -/
theorem swiglu_input_hi (n : Nat) (bounded : n ≤ 2621440) (i : Fin n) : ((((i.val / 640) % 4096) * 1280) + (i.val % 640) + 640) < 5242880 := by
  have hi := i.isLt
  omega
#axiomsClean swiglu_input_hi

/-! Muon spectral normalisation over a `[3,249,517]` batch. -/

/-- A `[3,249,517]` read stays in the batch. -/
theorem muon_matrix (n : Nat) (bounded : n ≤ 386199) (i : Fin n) : ((((i.val / 128733) % 3) * 128733) + (((i.val / 517) % 249) * 517) + (i.val % 517)) < 386199 := by
  have hi := i.isLt
  omega
#axiomsClean muon_matrix

/-- The batch coordinate is below 3. -/
theorem muon_batch (n : Nat) (bounded : n ≤ 386199) (i : Fin n) : ((i.val / 128733) % 3) < 3 := by
  have hi := i.isLt
  omega
#axiomsClean muon_batch

/-- A per-matrix scale read stays in the 3 scales. -/
theorem muon_scale (n : Nat) (bounded : n ≤ 3) (i : Fin n) : i.val < 3 := by
  have hi := i.isLt
  omega
#axiomsClean muon_scale

/-! Expert-bias update over `[4,128]` experts. -/

/-- A `[4,128]` read stays in the 512 experts. -/
theorem expert_bias_flat (n : Nat) (bounded : n ≤ 512) (i : Fin n) : ((((i.val / 128) % 4) * 128) + (i.val % 128)) < 512 := by
  have hi := i.isLt
  omega
#axiomsClean expert_bias_flat

/-- The row coordinate is below 4. -/
theorem expert_bias_row (n : Nat) (bounded : n ≤ 512) (i : Fin n) : ((i.val / 128) % 4) < 4 := by
  have hi := i.isLt
  omega
#axiomsClean expert_bias_row

/-- A row-tile read stays in the 512 experts. -/
theorem expert_bias_tile (n : Nat) (bounded : n ≤ 4) (i : TileIndex [n,128]) : ((i.1.val * 128) + i.2.1.val) < 512 := by
  have hi := i.1.isLt
  have hj := i.2.1.isLt
  omega
#axiomsClean expert_bias_tile

/-! Router scoring over `[256,128]` logits. -/

/-- A `[256,128]` read stays in the logits. -/
theorem router_score (n : Nat) (bounded : n ≤ 32768) (i : Fin n) : ((((i.val / 128) % 256) * 128) + (i.val % 128)) < 32768 := by
  have hi := i.isLt
  omega
#axiomsClean router_score

/-- The MTP roll reconstructs a `[2,128]` lane from its coordinates. -/
theorem mtp_roll_linear_index (i : Fin 256) : (i.val / 128 % 2) * 128 + i.val % 128 = i.val := by
  have := i.isLt
  omega
#axiomsClean mtp_roll_linear_index

/-- A count is at most `limit` when every lane below it is below `limit`. -/
theorem count_le_of_lanes (count limit : Nat) (h : ∀ i : Fin count, i.val < limit) : count ≤ limit := by
  by_contra outside
  exact Nat.lt_irrefl limit (h ⟨limit, Nat.lt_of_not_ge outside⟩)
#axiomsClean count_le_of_lanes

end VeriTile.Bench.Lemmas.IndexBounds
