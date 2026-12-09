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
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
abbrev Carrier := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32
abbrev model := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.model
abbrev dot_supported := @VeriTile.Bench.Lemmas.MaskFill.SourceGraph.dot_supported
end
end VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph

