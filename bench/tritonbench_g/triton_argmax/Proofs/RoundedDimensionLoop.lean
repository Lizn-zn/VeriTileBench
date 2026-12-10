import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionStep

namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
open VeriTile.Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def vectorLoop (r : Rounding) (plans : Plans) (initial : State Ext) (X : RegionName) (M N K BM BN row inner : Nat)
    (positive : 0<BN) (cur : Nat) (current : Fin BM → Ext × Nat) : Fin BM → Ext × Nat :=
  if h : cur<N then vectorLoop r plans initial X M N K BM BN row inner positive (cur+BN)
    (next r plans initial X M N K BM BN row inner cur positive current) else current
termination_by N-cur
decreasing_by omega

theorem next_memory (r : Rounding) (plans : Plans) (initial s : State Ext) (X : RegionName) (same : s.mem X=initial.mem X)
    (M N K BM BN row inner cur : Nat) (positive : 0<BN) (current : Fin BM → Ext × Nat) :
    next r plans s X M N K BM BN row inner cur positive current=
      next r plans initial X M N K BM BN row inner cur positive current := by
  funext i
  have loads : loaded r plans s X M N K BM BN row inner cur i=loaded r plans initial X M N K BM BN row inner cur i := by
    funext j
    simp only [loaded,same]
  simp only [next,loads,same]

theorem loop_memory (r : Rounding) (plans : Plans) (initial s : State Ext) (X : RegionName) (same : s.mem X=initial.mem X)
    (M N K BM BN row inner : Nat) (positive : 0<BN) (cur : Nat) (current : Fin BM → Ext × Nat) :
    vectorLoop r plans s X M N K BM BN row inner positive cur current =
      vectorLoop r plans initial X M N K BM BN row inner positive cur current := by
  conv_lhs => rw [vectorLoop]
  conv_rhs => rw [vectorLoop]
  by_cases h : cur<N
  · simp only [h,dif_pos,next_memory r plans initial s X same]
    exact loop_memory r plans initial s X same M N K BM BN row inner positive (cur+BN) _
  · simp [h]
termination_by N-cur
decreasing_by omega
#axiomsClean next_memory
#axiomsClean loop_memory

def written (s : State Ext) (O : Region .int) (M K BM row inner : Nat)
    (current : Fin BM → Ext × Nat) : State Ext :=
  (TileShape.allIndices [BM]).foldl (fun t i =>
    if row+i.1.val<M then t.write (Region.cast O) ((row+i.1.val)*K+inner)
      (.mk .int (Int.ofNat (current i.1).2)) else t) s

theorem written_memory (s initial : State Ext) (same : s.mem=initial.mem) (O : Region .int)
    (M K BM row inner : Nat) (current : Fin BM → Ext × Nat) :
    (written s O M K BM row inner current).mem=(written initial O M K BM row inner current).mem := by
  simp only [written,Typed.fold_memory,same]
#axiomsClean written_memory

end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
