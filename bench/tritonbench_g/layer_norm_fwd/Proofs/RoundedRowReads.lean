import bench.tritonbench_g.layer_norm_fwd.Proofs.RoundedRow

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
open TypedSource
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 12000

theorem combined_reads (rnd : Rounding) (plans : Plans) (f : Flags) (r : Regions)
    (stride : Strides) (M N : Nat) (p : ℝ) (row block : Nat)
    (s initial : State Ext) (h : ReadsEqual f r s initial) :
    combinedValues (model rnd plans) (cmp rnd plans) f s r stride M N p row block =
    combinedValues (model rnd plans) (cmp rnd plans) f initial r stride M N p row block := by
  let A:=model rnd plans
  let C:=cmp rnd plans
  have x : (fun j : TileIndex [block] => raw A s r.x (row*stride.x) N j.1.val) =
      (fun j => raw A initial r.x (row*stride.x) N j.1.val) := by
    funext j
    simp [raw,h r.x (by simp [Domain.readRegion])]
  change residualCombined A f r stride s N row
      (secondCombined A C f r stride s M N row p
        (streamValues A C f s r row p (fun j => raw A s r.x (row*stride.x) N j.1.val))) =
    residualCombined A f r stride initial N row
      (secondCombined A C f r stride initial M N row p
        (streamValues A C f initial r row p (fun j => raw A initial r.x (row*stride.x) N j.1.val)))
  rw [x,streamValues_reads A C f r s initial h,
    secondCombined_reads A C f r stride s initial h,
    residualCombined_reads A f r stride s initial h]

theorem row_write_eq (rnd : Rounding) (plans : Plans) (f : Flags) (r : Regions)
    (stride : Strides) (M N : Nat) (eps p : ℝ) (row block : Nat) (width : N≤block)
    (s initial u v : State Ext) (reads : ReadsEqual f r s initial)
    (uPost : ActualRowPost rnd plans f r stride M N eps p block row s u)
    (vPost : ActualRowPost rnd plans f r stride M N eps p block row initial v)
    (reg : RegionName) (off : Nat) (written : Contract.written f r stride M N row reg off) :
    u.mem reg off=v.mem reg off := by
  dsimp only [ActualRowPost] at uPost vPost
  have combined := combined_reads rnd plans f r stride M N p row block s initial reads
  rcases uPost with ⟨_,⟨uRes,uMask,uMask1⟩,uY,uY1,uStd,uMean⟩
  rcases vPost with ⟨_,⟨vRes,vMask,vMask1⟩,vY,vY1,vStd,vMean⟩
  rcases written with ⟨hf,rfl,h⟩ | ⟨rfl,h⟩ | ⟨rfl,rfl⟩ | ⟨hf,rfl,rfl⟩ |
    ⟨hf,rfl,h⟩ | ⟨hd,hm,hx,rfl,h⟩ | ⟨hd,hm,rfl,h⟩
  · obtain ⟨j,hj,rfl⟩:=Contract.inRow_iff_col.mp h
    let k:TileIndex [block]:=lane width ⟨j,hj⟩
    change u.mem r.y1 (row*stride.y1+k.1.val) = v.mem r.y1 (row*stride.y1+k.1.val)
    rw [uY1 hf k hj,vY1 hf k hj,combined]
    exact affineValue_reads (affineModel rnd plans) f r s initial reads f.b1 r.weight1 r.bias1
      (by simp [Domain.readRegion,hf]) (by intro hb; simp [Domain.readRegion,hf,hb]) N j _
      |> congrArg (Cell.mk .real)
  · obtain ⟨j,hj,rfl⟩:=Contract.inRow_iff_col.mp h
    let k:TileIndex [block]:=lane width ⟨j,hj⟩
    change u.mem r.y (row*stride.y+k.1.val) = v.mem r.y (row*stride.y+k.1.val)
    rw [uY k hj,vY k hj,combined]
    exact affineValue_reads (affineModel rnd plans) f r s initial reads f.bias r.weight r.bias
      (by simp [Domain.readRegion]) (by intro hb; simp [Domain.readRegion,hb]) N j _
      |> congrArg (Cell.mk .real)
  · rw [uStd,vStd,combined]
  · rw [uMean hf,vMean hf,combined]
  · obtain ⟨j,hj,rfl⟩:=Contract.inRow_iff_col.mp h
    let k:TileIndex [block]:=lane width ⟨j,hj⟩
    change u.mem r.residualOut (row*stride.residualOut+k.1.val) = v.mem r.residualOut (row*stride.residualOut+k.1.val)
    rw [uRes hf k hj,vRes hf k hj,combined]
  · obtain ⟨j,hj,rfl⟩:=Contract.inRow_iff_col.mp h
    let k:TileIndex [block]:=lane width ⟨j,hj⟩
    change u.mem r.dropoutMask ((M+row)*N+k.1.val) = v.mem r.dropoutMask ((M+row)*N+k.1.val)
    rw [uMask1 hd hm hx k hj,vMask1 hd hm hx k hj,reads r.seeds (by simp [Domain.readRegion,hd])]
  · obtain ⟨j,hj,rfl⟩:=Contract.inRow_iff_col.mp h
    let k:TileIndex [block]:=lane width ⟨j,hj⟩
    change u.mem r.dropoutMask (row*N+k.1.val) = v.mem r.dropoutMask (row*N+k.1.val)
    rw [uMask hd hm k hj,vMask hd hm k hj,reads r.seeds (by simp [Domain.readRegion,hd])]

#axiomsClean combined_reads
#axiomsClean row_write_eq
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
