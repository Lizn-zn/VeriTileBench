import bench.support.FP.SiluExpansion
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
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertExecution
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices List.finRange

def expertOffset (token : Nat) (i : TileIndex [1,2048]) := token*2048+i.2.1.val

theorem expert_offset_injective (token : Nat) : Function.Injective (expertOffset token) := by
  intro i j same
  have values : i.2.1.val=j.2.1.val := by unfold expertOffset at same; omega
  exact Prod.ext (Subsingleton.elim _ _) (Prod.ext (Fin.ext values) (Subsingleton.elim _ _))

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices List.finRange

theorem finish_memory (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertActivated rest s token slot) :
    (finishExpert rest token slot s ready).val.mem=
      ((TileShape.allIndices [1,2048]).foldl
        (fun t i=>t.write "out" (expertOffset token i) (Cell.mk .bf16 (outputAfter rest s.mem token slot slot i))) s).mem := by
  simp only [finishExpert, writeExpert, projectDown]
  simp only [FP.SiluExpansion.scatter_memory]
  simp only [expertOffset,outputAfter,expertValue,dotOutput,downInput,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply,id_eq]

theorem finish_written (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertActivated rest s token slot) (c : Fin 2048) :
    (finishExpert rest token slot s ready).val.mem "out" (token*2048+c.val)=
      Cell.mk .bf16 (outputAfter rest s.mem token slot slot (0,c,PUnit.unit)) := by
  rw [finish_memory]
  exact State.scatter_readback "out" (expertOffset token)
    (fun i=>Cell.mk .bf16 (outputAfter rest s.mem token slot slot i)) s (0,c,PUnit.unit) (expert_offset_injective token)

theorem finish_frame (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertActivated rest s token slot) (r : RegionName) (i : Nat)
    (outside : r≠"out" ∨ ∀ c : Fin 2048, i≠token*2048+c.val) :
    (finishExpert rest token slot s ready).val.mem r i=s.mem r i := by
  rw [finish_memory]
  exact State.scatter_frame "out" (expertOffset token) _ _ r i (outside.imp_right fun h j _=>h j.2.1) s

theorem finish_axes (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertActivated rest s token slot) :
    Axes (finishExpert rest token slot s ready).val := by
  constructor <;> simp [finishExpert, writeExpert, projectDown, State.setReg, State.scatter_regs,ready.axes.tokens,ready.axes.hidden,
    ready.axes.experts,ready.axes.slots,ready.axes.intermediate]

theorem finish_token (rest : Algebra Carrier) (token slot : Nat) (s : State Carrier)
    (ready : ExpertActivated rest s token slot) :
    (finishExpert rest token slot s ready).val.regs .nat [] "token"=some (fun _=>token) := by
  simp [finishExpert, writeExpert, projectDown, State.setReg, State.scatter_regs,ready.tokenIndex]

#axiomsClean finish_written
#axiomsClean finish_frame
end
end VeriTile.Triton.FP.MoETopKRenorm

