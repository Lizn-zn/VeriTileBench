import bench.tritonbench_g.fast_ce_loss.Proofs.ZeroInputs
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedForward
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedChunked
import bench.tritonbench_g.fast_ce_loss.Proofs.RoundedPair
import bench.support.FP.Rounded.StrictLaunches

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource
noncomputable section

private def zeroProgram (chunked : Bool) : LaunchProgram :=
  programOf (PublicIO.forwardInvocation Exact.back emptyParameters 0 0 chunked)

theorem forward_empty_public (M : Algebra Ext)
    (vals : (IO.FP.io emptyParameters (.forward 0)).Inputs)
    (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((originalForward emptyParameters 0).launches vals) xs)
    (hy : Serialization ((candidateForward emptyParameters 0).launches vals) ys) :
    runSchedule (runsOn xs M) s=none ∧ runSchedule (runsOn ys M) s=none := by
  have hl : xs=[(KernelSource.forward emptyParameters,zeroProgram Bool.false)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have hr : ys=[((SourceEquivalence.forwardProgram Bool.true emptyParameters).kernel,zeroProgram Bool.false)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  subst xs ys
  constructor
  · change runSchedule [(zeroProgram Bool.false).on (KernelSource.forward emptyParameters) M] s=none
    rw [runSchedule_singleton]
    exact ActualForward.forward_empty M emptyParameters rfl _
  · change runSchedule [(zeroProgram Bool.false).on (SourceEquivalence.forwardProgram Bool.true emptyParameters).kernel M] s=none
    rw [runSchedule_singleton]
    exact (ActualPair.forward_congr M emptyParameters _).1.symm.trans (ActualForward.forward_empty M emptyParameters rfl _)

theorem chunked_empty_public (M : Algebra Ext)
    (vals : (IO.FP.io emptyParameters (.chunked 0 0)).Inputs)
    (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((originalChunked emptyParameters 0 0).launches vals) xs)
    (hy : Serialization ((candidateChunked emptyParameters 0 0).launches vals) ys) :
    runSchedule (runsOn xs M) s=none ∧ runSchedule (runsOn ys M) s=none := by
  have hl : xs=[(KernelSource.chunked emptyParameters,zeroProgram Bool.true)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have hr : ys=[((SourceEquivalence.chunkedProgram Bool.true emptyParameters).kernel,zeroProgram Bool.true)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  subst xs ys
  constructor
  · change runSchedule [(zeroProgram Bool.true).on (KernelSource.chunked emptyParameters) M] s=none
    rw [runSchedule_singleton]
    exact ActualChunked.chunked_empty M emptyParameters rfl _
  · change runSchedule [(zeroProgram Bool.true).on (SourceEquivalence.chunkedProgram Bool.true emptyParameters).kernel M] s=none
    rw [runSchedule_singleton]
    exact (ActualPair.chunked_congr M emptyParameters _).1.symm.trans (ActualChunked.chunked_empty M emptyParameters rfl _)

#axiomsClean forward_empty_public
#axiomsClean chunked_empty_public
end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
