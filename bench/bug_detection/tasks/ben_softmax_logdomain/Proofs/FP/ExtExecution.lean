import bench.support.FP.Lemmas.LogDomainSoftmax.Source
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.LogDomainSoftmax.ExtExecution
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_softmax_logdomain.RoundedExec
open VeriTile.Bench.Lemmas.LogDomainSoftmax VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedExec
open VeriTile.Triton.FP.LogSoftmax (source originalSource candidateSource)
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 1800

theorem output_zero (M : Algebra Ext) (candidate : Bool) (rows width : Nat) (s : State Ext)
    (rowPositive : 0 < rows) (widthPositive : 0 < width) :
    (execution M candidate rows width s widthPositive).val.mem "out" 0 =
      Cell.mk .bf16 (result M candidate rows width s
        (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)) := by
  simpa only [offset, Nat.zero_mul, Nat.zero_add] using
    output_cell M candidate rows width s widthPositive (⟨0,rowPositive⟩,⟨0,widthPositive⟩,PUnit.unit)

#axiomsClean output_zero
end
end VeriTile.Bench.BugDetection.ben_softmax_logdomain.RoundedExec

