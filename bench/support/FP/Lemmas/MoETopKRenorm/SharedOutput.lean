import bench.support.FP.SiluExpansion
import bench.support.FP.KernelReplay
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false

attribute [local irreducible] List.finRange TileShape.allIndices dot16

def writeShared (rest : Algebra Carrier) (s : State Carrier) : State Carrier :=
  matrixScatter "out" (fun i => Cell.mk .bf16 (sharedValue rest s.mem i)) s

theorem write_shared_memory (rest : Algebra Carrier) (s t : State Carrier) (same : s.mem = t.mem) :
    (writeShared rest s).mem = (writeShared rest t).mem := by
  simp only [writeShared, matrixScatter, FP.SiluExpansion.scatter_memory, same]

theorem no_shared_gate (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (r : RegionName)
    (zeroes : ∀ off, mem r off=Cell.mk .bf16 (value16 zero16)) (j : Fin 512) :
    dotOutput rest (xValues mem) (sharedGate mem r) (0,j,PUnit.unit)=value16 zero16 := by
  have x (i : Fin 2048) : xValues mem (0,i,PUnit.unit)=value16 (singleWord one16 i.val) :=
    x_lane mem sample 0 i
  have k (i : Fin 2048) : sharedGate mem r (i,j,PUnit.unit)=value16 (singleWord zero16 i.val) := by
    simp [sharedGate,zeroes,read_word,singleWord]
  have arithmetic : wordDot 2048 (fun i=>singleWord one16 i.val) (fun i=>singleWord zero16 i.val)=zero32 :=
    sparse_dot 2047 one16 zero16 zero32 (by decide +kernel) zero_add_zero
  have product : dot16 rest (xValues mem) (sharedGate mem r) (0,j,PUnit.unit)=value32 zero32 := by
    simpa only [dot16, dotScalar] using
      (ordered_words rest _ _ (0:Fin 16) j _ _ x k).trans (congrArg value32 arithmetic)
  unfold dotOutput
  rw [product]
  exact congrArg value16 narrow_zero

theorem no_shared_delta (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) :
    sharedDelta rest mem (0,0,PUnit.unit)=value16 zero16 := by
  have activation (i : Fin 512) :
      sharedActivation rest mem (0,i,PUnit.unit)=value16 zero16 := by
    unfold sharedActivation
    rw [no_shared_gate rest mem sample "shared_gate" sample.sharedGate,
      no_shared_gate rest mem sample "shared_up" sample.sharedUp]
    exact activation_word rest Bool.false
  have down (i : Fin 512) : sharedDown mem (i,0,PUnit.unit)=value16 zero16 := by
    simp only [sharedDown,sample.sharedDown,read_word]
  have product : dot16 rest (sharedActivation rest mem) (sharedDown mem) (0,0,PUnit.unit)=value32 zero32 := by
    simpa only [dot16, dotScalar] using
      (ordered_words rest _ _ (0:Fin 16) (0:Fin 2048) _ _ activation down).trans
        (congrArg value32 (dot_zero 512))
  unfold sharedDelta dotOutput
  rw [product]
  exact congrArg value16 narrow_zero

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot16)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false

attribute [local irreducible] List.finRange TileShape.allIndices dot16

private theorem finish_memory (rest : Algebra Carrier) (s : State Carrier)
    (ready : SharedActivated rest s) :
    (finishShared rest s ready).val.mem = (writeShared rest s).mem := by
  simp only [finishShared, writeShared, matrixScatter, FP.SiluExpansion.scatter_memory,
    TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  simp only [sharedValue, sharedDelta, sharedDown, ofFloat, toFloat,
    Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply, id_eq, bop]
  try rfl

attribute [local irreducible] loadShared activateShared finishShared in
theorem shared_memory (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    (sharedStage rest s ready).val.mem = (writeShared rest s).mem := by
  inline_lets =>
    let loaded := loadShared rest s ready
    let loadedReady := shared_loaded rest s ready
    let active := activateShared rest loaded.val loadedReady
    let activeReady := shared_activated rest loaded.val loadedReady
    have intact := (shared_activation_memory rest loaded.val loadedReady).trans (shared_load_memory rest s ready)
    change (finishShared rest active.val activeReady).val.mem = (writeShared rest s).mem
    exact (finish_memory rest active.val activeReady).trans (write_shared_memory rest active.val s intact)

attribute [local irreducible] sharedStage in
theorem shared_read (rest : Algebra Carrier) (s : State Carrier) (ready : SharedReady s) :
    (sharedStage rest s ready).val.mem "out" 0 = Cell.mk .bf16 (sharedValue rest s.mem (0,0,PUnit.unit)) := by
  have observed := congrArg (fun m : RegionName → Nat → Cell Carrier => m "out" 0) (shared_memory rest s ready)
  have stored : (writeShared rest s).mem "out" 0 = Cell.mk .bf16 (sharedValue rest s.mem (0,0,PUnit.unit)) := by
    have exactCell := matrixScatter_at "out" (fun i => Cell.mk .bf16 (sharedValue rest s.mem i)) s
      (0 : Fin 16) (0 : Fin 2048)
    simpa only [writeShared, Fin.val_zero, Nat.zero_mul, Nat.add_zero] using exactCell
  exact observed.trans stored

#axiomsClean shared_memory
#axiomsClean shared_read

theorem shared_preserves (rest : Algebra Carrier) (candidate : Bool) (s : State Carrier) (ready : SharedReady s)
    (sample : SampleMemory s.mem) (value : s.mem "out" 0=Cell.mk .bf16 (value16 (weight16 candidate))) :
    (sharedStage rest s ready).val.mem "out" 0=Cell.mk .bf16 (value16 (weight16 candidate)) := by
  rw [shared_read]
  unfold sharedValue
  have loc : (0 : Fin 16).val*2048+(0 : Fin 2048).val=0 := by
    rw [show (0:Fin 16).val=0 by rfl,show (0:Fin 2048).val=0 by rfl]
  have idCast (a : Carrier) : (profile rest).cast none .bf16 .bf16 a=a := rfl
  have add (a b : FP.Value .bf16) :
      (profile rest).binary p32 .bf16 .add (value16 a) (value16 b)=value16 (FP.add .ieeeValue a b) := rfl
  have sum : FP.add .ieeeValue (weight16 candidate) zero16=weight16 candidate := by
    cases candidate <;> decide +kernel
  simp only [loc,value,read_word,no_shared_delta rest s.mem sample,idCast,add,sum]

#axiomsClean shared_preserves
end
end VeriTile.Triton.FP.MoETopKRenorm

