import bench.tritonbench_g.mixed_sparse_attention.Proofs.MixedSparseAttention_Source_Reference
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt
namespace VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.Whole
open VeriTile Triton FP.Structural Source
noncomputable section

structure Contiguous (c : Config) : Prop where
  qz : c.sqz=c.H*c.T*c.BD
  qh : c.sqh=c.T*c.BD
  qm : c.sqm=c.BD
  qk : c.sqk=1
  kz : c.skz=c.H*c.T*c.BD
  kh : c.skh=c.T*c.BD
  kn : c.skn=c.BD
  kk : c.skk=1
  vz : c.svz=c.H*c.T*c.BD
  vh : c.svh=c.T*c.BD
  vn : c.svn=c.BD
  vk : c.svk=1
  oz : c.soz=c.H*c.T*c.BD
  oh : c.soh=c.T*c.BD
  om : c.som=c.BD
  ok : c.sok=1

structure Shape (c : Config) : Prop where
  batches : 0<c.Z
  heads : 0<c.H
  bm : c.BM∈[16,32,64,128]
  bn : c.BN∈[16,32,64,128]
  dim : c.BD∈[16,32,64,128]
  rows : c.NR=(c.T+c.BM-1)/c.BM
  contiguous : Contiguous c

alias ceil_cover := VeriTile.Bench.Lemmas.IndexBounds.le_ceil_div_mul

alias query_lane_bound := VeriTile.Bench.Lemmas.IndexBounds.block_lane_lt_padded_of_pos

theorem row_program_bound (N block n : Nat) (hb : 0<block) (hn : n<N) :
    n/block<(N+block-1)/block :=
  (Nat.div_lt_iff_lt_mul hb).mpr (lt_of_lt_of_le hn (ceil_cover N block hb))



theorem contiguous_address {α : Type} [Inhabited α] (c : Config) (layout : Contiguous c)
    (s : State α) (i : TileIndex [c.BM,c.BD]) :
    queryBase c s+(rowStart c s+i.1.val)*c.som+i.2.1.val*c.sok=
      (s.pids 1*c.T+(s.pids 0*c.BM+i.1.val))*c.BD+i.2.1.val := by
  rw [queryBase,rowStart,layout.qz,layout.qh,layout.om,layout.ok,Nat.mul_one]
  have hp : s.pids 1/c.H*c.H+s.pids 1%c.H=s.pids 1 := by
    simpa [Nat.mul_comm] using Nat.div_add_mod (s.pids 1) c.H
  calc
    _=((s.pids 1/c.H*c.H+s.pids 1%c.H)*c.T+(s.pids 0*c.BM+i.1.val))*c.BD+i.2.1.val := by ring
    _=_ := by rw [hp]

#axiomsClean contiguous_address
end
end VeriTile.Bench.Repairs.MixedSparseAttention.Whole002.Whole
