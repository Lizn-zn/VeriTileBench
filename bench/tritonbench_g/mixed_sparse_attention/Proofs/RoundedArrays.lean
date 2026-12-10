import bench.tritonbench_g.mixed_sparse_attention.FPEquiv
import bench.tritonbench_g.mixed_sparse_attention.Proofs.IOBinding
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked KernelIO
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

def readArrays (c : Config) (s : State Ext) : KernelIO.Values Ext c := fun i off =>
  (s.mem (KernelIO.inputs c)[i].buf off).read (KernelIO.inputs c)[i].dtype

theorem actual_reads (c : Config) (s : State Ext) : KernelIO.Reads c (readArrays c s) s := by
  constructor <;> intro off <;> rfl

/-- The public finite arrays agree with the actual read-only storage on every
address in the advertised capacity. The arbitrary suffix remains in the state. -/
theorem within (c : Config) (caps : Fin (KernelIO.inputs c).length→Nat)
    (xs : (IO.FP.io c caps).Inputs) (s : State Ext) (cells : (IO.FP.io c caps).InputCells xs s)
    (i : Fin (KernelIO.inputs c).length) (off : Nat) (h : off<caps i) :
    readArrays c s i off=arrays c caps xs i off := by
  let j : Fin (List.ofFn (ArrayIO.whole (KernelIO.inputs c) caps)).length := i.cast List.length_ofFn.symm
  let k : TileIndex ((List.ofFn (ArrayIO.whole (KernelIO.inputs c) caps))[j]).shape :=
    Eq.mpr (by rw [Algorithm.get_ofFn];rfl) ((⟨off,h⟩,()) : TileIndex [caps i])
  have binding := cells j k trivial
  unfold arrays ArrayIO.extend
  rw [dif_pos h]
  fin_cases i <;> exact congrArg (Cell.read _) binding

#axiomsClean actual_reads
#axiomsClean within
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
