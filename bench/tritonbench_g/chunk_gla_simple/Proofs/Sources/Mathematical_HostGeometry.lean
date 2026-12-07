import bench.tritonbench_g.chunk_gla_simple.Proofs.Sources.Mathematical_WholeShape
import VeriTile.Triton.Launch.Grid
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt
import bench.support.FP.Lemmas.Numerics.Sums

namespace VeriTile.Bench.TritonBenchG.ChunkGlaSimple.Host
open VeriTile.Triton

def grid (c : Shape) : Grid := ⟨c.grid⟩

theorem block_pos (n : Nat) : 0 < min (nextPowerOfTwo n) 64 := by
  simp only [lt_min_iff,nextPowerOfTwo]
  exact ⟨Nat.pow_pos (by decide), by decide⟩

alias div_lt_cdiv := VeriTile.Bench.Lemmas.IndexBounds.div_lt_ceil_div

def index (c : Shape) (v : Fin c.NV) (t : Fin c.NT) (h : Fin c.heads) : GridIndex (grid c) :=
  fun a => match a with
    | ⟨0,_⟩ => v
    | ⟨1,_⟩ => t
    | ⟨2,_⟩ => h
    | ⟨n+3,hn⟩ => False.elim (by have : n+3 < 3 := hn; omega)

def owner (c : Shape) (ht : 0 < c.BT) (h : Fin c.heads) (t : Fin c.T) (v : Fin c.V) :
    GridIndex (grid c) :=
  index c ⟨v.val/c.BV,div_lt_cdiv v.isLt (block_pos c.V)⟩
    ⟨t.val/c.BT,div_lt_cdiv t.isLt ht⟩ h

#guard_msgs (drop info) in
#auditModuleAxioms
end VeriTile.Bench.TritonBenchG.ChunkGlaSimple.Host
