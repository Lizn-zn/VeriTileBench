import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.Words
import bench.support.FP.Lemmas.MaskFill.WitnessValues
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem q_zero (row : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "q" (row.val*128+k.val))=value16 zero16 := by
  simp [witnessState,Cell.read_same]
theorem key_at (col : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "k" (col.val*128+k.val))=
      value16 (if col.val=1 then nan16 else zero16) := by
  have offset : (col.val*128+k.val)/128%16=col.val := by omega
  simp [witnessState,Cell.read_same,keyWord,offset]
theorem value_one (row : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "v" (row.val*128+k.val))=value16 one16 := by
  simp [witnessState,Cell.read_same]
#axiomsClean q_zero
#axiomsClean key_at
#axiomsClean value_one
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph

