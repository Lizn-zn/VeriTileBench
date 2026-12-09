import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NShared
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertValues
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NMatrixTrace
import bench.support.FP.SiluExpansion
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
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
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source

namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


attribute [local irreducible] List.finRange TileShape.allIndices

private def writeShared (rest : Algebra Ext) (s : State Ext) : State Ext :=
  matrixScatter "out" (fun i => Cell.mk .bf16 (sharedValue rest s.mem i)) s

private theorem finish_memory (rest : Algebra Ext) (s : State Ext)
    (ready : SharedActivated rest s) :
    (finishShared rest s ready).val.mem = (writeShared rest s).mem := by
  simp only [finishShared, writeShared, matrixScatter, FP.SiluExpansion.scatter_memory,
    TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  simp only [sharedValue, sharedDelta, sharedDown, ofFloat, toFloat,
    Broadcast.leftIndex, Broadcast.rightIndex, Function.comp_apply, id_eq, bop]
  try rfl

private theorem write_shared_memory (rest : Algebra Ext) (s t : State Ext) (same : s.mem = t.mem) :
    (writeShared rest s).mem = (writeShared rest t).mem := by
  simp only [writeShared, matrixScatter, FP.SiluExpansion.scatter_memory, same]

attribute [local irreducible] loadShared activateShared finishShared in
theorem shared_memory (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s) :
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
theorem shared_read (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s) :
    (sharedStage rest s ready).val.mem "out" 0 = Cell.mk .bf16 (sharedValue rest s.mem (0,0,PUnit.unit)) := by
  have observed := congrArg (fun m : RegionName → Nat → Cell Ext => m "out" 0) (shared_memory rest s ready)
  have stored : (writeShared rest s).mem "out" 0 = Cell.mk .bf16 (sharedValue rest s.mem (0,0,PUnit.unit)) := by
    have exactCell := matrixScatter_at "out" (fun i => Cell.mk .bf16 (sharedValue rest s.mem i)) s
      (0 : Fin 16) (0 : Fin 2048)
    simpa only [writeShared, Fin.val_zero, Nat.zero_mul, Nat.add_zero] using exactCell
  exact observed.trans stored


open VeriTile.Bench.RoundedExt.Single in
theorem no_shared_gate (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : RegionName)
    (zeroes : ∀ off, mem r off=Cell.mk .bf16 (value16 zero16)) (j : Fin 512) :
    dotOutput rest (xValues mem) (sharedGate mem r) (0,j,PUnit.unit)=value16 zero16 := by
  have x (i : Fin 2048) : xValues mem (0,i,PUnit.unit)=Ext.fin (if i.val=0 then 1 else 0) :=
    (x_lane mem sample 0 i).trans (choose_fin _ _ _)
  have k (i : Fin 2048) : sharedGate mem r (i,j,PUnit.unit)=Ext.fin 0 := by
    simp only [sharedGate,zeroes,read_word]
  have product := dot16_zero rest (xValues mem) (sharedGate mem r) (0 : Fin 16) j
    (fun i=>if i.val=0 then 1 else 0) (fun _=>0) x k (fun _ => mul_zero _)
  unfold dotOutput
  rw [product, back_cast16, nearestIn_zero]

open VeriTile.Bench.RoundedExt.Single in
theorem no_shared_delta (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) :
    sharedDelta rest mem (0,0,PUnit.unit)=value16 zero16 := by
  have activation (i : Fin 512) :
      sharedActivation rest mem (0,i,PUnit.unit)=Ext.fin 0 := by
    unfold sharedActivation
    rw [no_shared_gate rest mem sample "shared_gate" sample.sharedGate,
      no_shared_gate rest mem sample "shared_up" sample.sharedUp]
    have none := activation_pair rest False
    simpa using none
  have down (i : Fin 512) : sharedDown mem (i,0,PUnit.unit)=Ext.fin 0 := by
    simp only [sharedDown,sample.sharedDown,read_word]
  have product := dot16_zero rest (sharedActivation rest mem) (sharedDown mem) (0 : Fin 16) (0 : Fin 2048)
    (fun _=>0) (fun _=>0) activation down (fun _ => mul_zero _)
  unfold sharedDelta dotOutput
  rw [product, back_cast16, nearestIn_zero]

open VeriTile.Bench.RoundedExt.Single in
/-- The shared branch adds nothing to output cell 0. -/
theorem shared_preserves (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s)
    (sample : SampleMemory s.mem) (v : ℝ) (value : s.mem "out" 0=Cell.mk .bf16 (Ext.fin v))
    (kept : VeriTile.Bench.RoundedExt.nearestIn f8 v = Ext.fin v) :
    (sharedStage rest s ready).val.mem "out" 0=Cell.mk .bf16 (Ext.fin v) := by
  rw [shared_read]
  unfold sharedValue
  have loc : (0 : Fin 16).val*2048+(0 : Fin 2048).val=0 := by
    rw [show (0:Fin 16).val=0 by rfl,show (0:Fin 2048).val=0 by rfl]
  simp only [loc,value,read_word,no_shared_delta rest s.mem sample,back_add16s,back_cast16,add_zero,kept]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
