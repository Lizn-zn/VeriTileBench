import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedArrays
import bench.tritonbench_g.mixed_sparse_attention.Proofs.IOAccessBounds
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
open KernelIO (Values reads queryReads sparseReads keyReads valueReads sequence blockCount columnCount slot selected keyActive)
noncomputable section
open Classical
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

/-- Only the metadata in the original finite footprint controls the dynamic
accesses. No constraint on the unused suffix of an input array is added. -/
structure MetadataEq (c : Config) (xs ys : Values Ext c) (p : Program) : Prop where
  seq : sequence c ys p=sequence c xs p
  blocks : blockCount c ys p=blockCount c xs p
  cols : columnCount c ys p=columnCount c xs p
  offsets : ∀ n,n<blockCount c xs p → KernelIO.offsets c ys (slot c p*c.NS+n)=KernelIO.offsets c xs (slot c p*c.NS+n)
  columns : ∀ n,n<columnCount c xs p → KernelIO.columns c ys (slot c p*c.NV+n)=KernelIO.columns c xs (slot c p*c.NV+n)

theorem metadata_eq (c : Config) (xs ys : Values Ext c)
    (same : ∀ i off,off∈reads c i xs → ys i off=xs i off)
    (p : Program) (hp : p∈programs (grid c)) : MetadataEq c xs ys p := by
  constructor
  · exact same (3:Fin 8) _ (List.mem_map.mpr ⟨p,hp,rfl⟩)
  · exact same (4:Fin 8) _ (List.mem_map.mpr ⟨p,hp,rfl⟩)
  · exact same (6:Fin 8) _ (List.mem_map.mpr ⟨p,hp,rfl⟩)
  · intro n hn
    exact same (5:Fin 8) _ (List.mem_flatMap.mpr ⟨p,hp,List.mem_map.mpr ⟨n,List.mem_range.mpr hn,rfl⟩⟩)
  · intro n hn
    exact same (7:Fin 8) _ (List.mem_flatMap.mpr ⟨p,hp,List.mem_map.mpr ⟨n,List.mem_range.mpr hn,rfl⟩⟩)

theorem selected_eq (c : Config) (xs ys : Values Ext c) (p : Program) (h : MetadataEq c xs ys p)
    (ph : Bool) (n : Nat) (j : Fin c.BN) : selected c ys p ph n j=selected c xs p ph n j := by
  cases ph
  · simp only [selected,Bool.false_eq_true,if_false,h.blocks]
    split <;> simp [h.offsets, *]
  · simp only [selected,if_true,h.cols]
    split
    · rename_i hh
      have e := h.columns (n+j.val) hh.1
      simpa [Nat.add_assoc] using e
    · rfl

theorem keyActive_eq (c : Config) (xs ys : Values Ext c) (p : Program) (h : MetadataEq c xs ys p)
    (ph : Bool) (n : Nat) (j : Fin c.BN) : keyActive c ys p ph n j=keyActive c xs p ph n j := by
  cases ph <;> simp [KernelIO.keyActive,h.cols,h.blocks,h.seq,selected_eq c xs ys p h]

theorem sparseReads_eq (c : Config) (xs ys : Values Ext c) (p : Program) (h : MetadataEq c xs ys p)
    (ph : Bool) (ds ts : Nat) : sparseReads c ys p ph ds ts=sparseReads c xs p ph ds ts := by
  unfold sparseReads
  rw [h.cols,h.blocks]
  apply List.flatMap_congr
  intro n hn
  have mask : (fun i : TileIndex [c.BN,c.BD] => decide (keyActive c ys p ph n i.1))=
      (fun i : TileIndex [c.BN,c.BD] => decide (keyActive c xs p ph n i.1)) := by
    funext i; rw [keyActive_eq c xs ys p h]
  rw [mask]
  apply List.map_congr_left
  intro i hi
  rw [selected_eq c xs ys p h]

theorem reads_eq (c : Config) (xs ys : Values Ext c)
    (same : ∀ i off,off∈reads c i xs → ys i off=xs i off) : ∀ i,reads c i ys=reads c i xs := by
  have hm p hp := metadata_eq c xs ys same p hp
  intro i
  change Fin 8 at i
  fin_cases i
  · apply List.flatMap_congr
    intro p hp
    unfold queryReads
    rw [(hm p hp).seq]
  · apply List.flatMap_congr
    intro p hp
    unfold keyReads
    rw [sparseReads_eq _ _ _ _ (hm p hp),sparseReads_eq _ _ _ _ (hm p hp)]
  · apply List.flatMap_congr
    intro p hp
    unfold valueReads
    rw [sparseReads_eq _ _ _ _ (hm p hp),sparseReads_eq _ _ _ _ (hm p hp)]
  · rfl
  · rfl
  · apply List.flatMap_congr; intro p hp; rw [(hm p hp).blocks]
  · rfl
  · apply List.flatMap_congr; intro p hp; rw [(hm p hp).cols]
#axiomsClean metadata_eq
#axiomsClean reads_eq
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
