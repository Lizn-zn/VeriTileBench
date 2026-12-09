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
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section

set_option linter.unusedVariables false


def siluWith (M : Algebra Ext) (g : Ext) : Ext :=
  let w := M.cast p32 .bf16 .real g
  M.cast none .real .bf16 (M.binary p32 .real .mul w (M.unary p32 .sigmoid w))

def activationWith (M : Algebra Ext) (g u : Ext) : Ext :=
  M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul (siluWith M g) u)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

