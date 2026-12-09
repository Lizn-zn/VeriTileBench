import bench.support.FP.Rounded.Model
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

abbrev DotOracle := {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n]
def DotSupport (M : Algebra Ext) (dot : DotOracle) : Prop :=
  ∀ (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot a b)

def setupSource (seq depth : Nat) : ComputeKernel := triton {
  r = tl.arange($(seq))
  j = tl.arange($(seq))
  h = tl.arange($(depth))
  scale = tl.extra.cuda.libdevice.pow(128.0, -0.5).to(tl.float32)
}
def scale (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) : Ext :=
  rest.cast (some .fp32) .real .real
    (rest.binary (some .fp32) .real .pow (rest.literal (some .fp32) .real 128)
      (rest.literal (some .fp32) .real (-1/2)))
def setupExecution (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (seq depth : Nat) (initial : State Ext) :
    {final : State Ext // run rest (setupSource seq depth).surfaceBody initial=some final} := by
  unfold DotSupport at supported
  refine ⟨?_,?_⟩
  swap
  simp [setupSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  rfl
#axiomsClean setupExecution
end
end VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt

