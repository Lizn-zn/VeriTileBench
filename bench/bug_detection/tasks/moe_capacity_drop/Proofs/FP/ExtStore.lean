import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtLoads
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtStore
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt (combineTiles previousTile writeRow)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7600000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


attribute [local irreducible] TileShape.allIndices List.finRange

def weightedTile (M : Algebra Ext) (delta : Values Ext .bf16 [1,2048]) (weight : Ext) :
    Values Ext .bf16 [1,2048] :=
  fun i => M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul weight (delta i))

def keptOutput (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) : Values Ext .bf16 [1,2048] :=
  let previous := previousTile s token
  let combined := combineTiles M previous (weightedTile M delta weight)
  fun i=>if active then combined i else previous i

def storeRegisters (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) : State Ext :=
  let weighted := weightedTile M delta weight
  let previous := previousTile s token
  let combined := combineTiles M previous weighted
  let next := keptOutput M s token active delta weight
  (((s.setReg "y" .bf16 [1,2048] weighted).setReg "out" .bf16 [1,2048] previous).setReg
    "y" .bf16 [1,2048] combined).setReg "y" .bf16 [1,2048] next

def storeState (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) : State Ext :=
  writeRow (storeRegisters M s token active delta weight) token (keptOutput M s token active delta weight)

theorem write_run (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext)
    (hh : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (ht : s.regs .nat [] "token"=some (fun _=>token))
    (ha : s.regs .bool [] "active"=some (fun _=>active))
    (hw : s.regs .bf16 [] "weight"=some (fun _=>weight))
    (hy : s.regs .bf16 [1,2048] "y"=some delta) :
    run M storeCode s=some (storeState M s token active delta weight) := by
  simp [storeCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.axisDim,
    hh,ht,ha,hw,hy,storeState,writeRow,storeRegisters,keptOutput,previousTile,combineTiles,weightedTile,expertOffset,
    store,State.scatter_regs,toFloat,ofFloat,Function.comp_apply] <;> rfl

theorem write_safe (M : Algebra Ext) (s : State Ext) (token : Nat) (tokenInside : token<16)
    (b : RegionName → Nat) (bound : 32768≤b "out") (active : Bool) (delta : Values Ext .bf16 [1,2048]) (weight : Ext)
    (hh : s.regs .nat [2048] "h"=some (fun i=>i.1.val))
    (ht : s.regs .nat [] "token"=some (fun _=>token))
    (ha : s.regs .bool [] "active"=some (fun _=>active))
    (hw : s.regs .bf16 [] "weight"=some (fun _=>weight))
    (hy : s.regs .bf16 [1,2048] "y"=some delta) :
    Safety.traceSafeList M b storeCode s := by
  simp [storeCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,hh,ht,ha,hw,hy,store,State.scatter_regs]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have hi:=i.isLt; exact Nat.lt_of_lt_of_le (by omega) bound)
    | (intro i j; have hi:=i.isLt; have hj:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) bound)

theorem write_result (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) (column : Fin 2048) :
    (storeState M s token active delta weight).mem "out" (token*2048+column.val)=
      Cell.mk .bf16 (keptOutput M s token active delta weight (0,column,PUnit.unit)) :=
  State.scatter_readback "out" (expertOffset token) (fun i=>Cell.mk .bf16 (keptOutput M s token active delta weight i))
    (storeRegisters M s token active delta weight) (0,column,PUnit.unit) (expert_offset_injective token)

theorem write_frame (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) (r : RegionName) (i : Nat)
    (outside : r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) :
    (storeState M s token active delta weight).mem r i=s.mem r i := by
  unfold storeState writeRow
  apply State.scatter_frame
  exact outside.imp_right fun h j _=>h j.2.1

theorem write_regs (M : Algebra Ext) (s : State Ext) (token : Nat) (active : Bool)
    (delta : Values Ext .bf16 [1,2048]) (weight : Ext) (dtype : TileDType) (shape : TileShape) (name : RegName)
    (old : name≠"out") (new : name≠"y") :
    (storeState M s token active delta weight).regs dtype shape name=s.regs dtype shape name := by
  simp [storeState,writeRow,storeRegisters,State.scatter_regs,State.setReg,old,new]


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
