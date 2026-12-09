import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtIteration
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 22500
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


open VeriTile.Bench.RoundedExt.Exact in
theorem zero_shared_gate (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (r : RegionName) (zeroes : ∀ off, mem r off=Cell.mk .bf16 (value16 zero16)) (row : Fin 16) (j : Fin 512) :
    dotOutput rest (xValues mem) (sharedGate mem r) (row,j,PUnit.unit)=value16 zero16 := by
  have x (i : Fin 2048) : xValues mem (row,i,PUnit.unit)=Ext.fin (if i.val=0 then 1 else 0) :=
    (x_lane mem sample row i).trans (choose_fin _ _ _)
  have k (i : Fin 2048) : sharedGate mem r (i,j,PUnit.unit)=Ext.fin 0 := by
    simp only [sharedGate,zeroes,read_word]
  have product := dot16_fin rest (xValues mem) (sharedGate mem r) row j
    (fun i=>if i.val=0 then 1 else 0) (fun _=>0) x k
  simp only [mul_zero,Finset.sum_const_zero] at product
  unfold dotOutput
  rw [product]
  exact back_cast _ _ _ _

open VeriTile.Bench.RoundedExt.Exact in
theorem zero_shared_delta (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (row : Fin 16) (col : Fin 2048) :
    sharedDelta rest mem (row,col,PUnit.unit)=value16 zero16 := by
  have activation (i : Fin 512) :
      sharedActivation rest mem (row,i,PUnit.unit)=Ext.fin 0 := by
    unfold sharedActivation
    rw [zero_shared_gate rest mem sample "shared_gate" sample.sharedGate,
      zero_shared_gate rest mem sample "shared_up" sample.sharedUp, activation_fin]
    simp
  have down (i : Fin 512) : sharedDown mem (i,col,PUnit.unit)=Ext.fin 0 := by
    simp only [sharedDown,sample.sharedDown,read_word]
  have product := dot16_fin rest (sharedActivation rest mem) (sharedDown mem) row col
    (fun _=>0) (fun _=>0) activation down
  simp only [mul_zero,Finset.sum_const_zero] at product
  unfold sharedDelta dotOutput
  rw [product]
  exact back_cast _ _ _ _

attribute [local irreducible] matrixScatter sharedStage in
theorem shared_at (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s)
    (row : Fin 16) (col : Fin 2048) :
    (sharedStage rest s ready).val.mem "out" (row.val*2048+col.val)=
      Cell.mk .bf16 (sharedValue rest s.mem (row,col,PUnit.unit)) := by
  let payload : TileIndex [16,2048] → Cell Ext := fun i => Cell.mk .bf16 (sharedValue rest s.mem i)
  have same : (sharedStage rest s ready).val.mem = (matrixScatter "out" payload s).mem :=
    shared_memory rest s ready
  exact (congrArg (fun m => m "out" (row.val * 2048 + col.val)) same).trans
    (matrixScatter_at "out" payload s row col)

open VeriTile.Bench.RoundedExt.Exact in
attribute [local irreducible] matrixScatter sharedStage in
theorem shared_keeps_word (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s)
    (sample : SampleMemory s.mem) (row : Fin 16) (col : Fin 2048) (w : ℝ)
    (old : s.mem "out" (row.val*2048+col.val)=Cell.mk .bf16 (Ext.fin w)) :
    (sharedStage rest s ready).val.mem "out" (row.val*2048+col.val)=Cell.mk .bf16 (Ext.fin w) := by
  rw [shared_at]
  unfold sharedValue
  simp only [old,read_word,zero_shared_delta rest s.mem sample,back_add,back_cast,add_zero]

end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
