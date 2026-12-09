import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NRun
import bench.bug_detection.tasks.moe_router_bf16.IO
import bench.support.FP.PortTable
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
set_option maxRecDepth 20000
set_option maxHeartbeats 15000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


abbrev interface (α : Type) := VeriTile.Bench.BugDetection.moe_router_bf16.IO.FP.io α
abbrev admissible {α : Type} := @VeriTile.Bench.BugDetection.moe_router_bf16.IO.FP.admissible α

def vals : (interface Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i=>Fin.elim0 i))))))))
  · exact fun i=>value16 (xWord i.1.val)
  · exact fun _=>value32 (zero32)
  · exact fun i=>value16 (singleWord one16 i.1.val)
  · exact fun i=>value16 (singleWord one16 i.1.val)
  · exact fun i=>value16 (singleWord one16 i.1.val)
  · exact fun _=>value16 (zero16)
  · exact fun _=>value16 (zero16)
  · exact fun _=>value16 (zero16)

def witnessState : State Ext where
  mem := fun r i=>
    if r="router" then Cell.mk .real (value32 zero32)
    else if r="x" then Cell.mk .bf16 (value16 (xWord i))
    else if r="gate" then Cell.mk .bf16 (value16 (singleWord one16 i))
    else if r="up" then Cell.mk .bf16 (value16 (singleWord one16 i))
    else if r="down" then Cell.mk .bf16 (value16 (singleWord one16 i))
    else Cell.mk .bf16 (value16 zero16)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

def bounds (r : RegionName) : Nat :=
  if r∈(interface Ext).buffers then
    if r="x" ∨ r="out" then 32768
    else if r="router" then 262144
    else if r="gate" ∨ r="up" ∨ r="down" then 167772160
    else if r="shared_gate" ∨ r="shared_up" ∨ r="shared_down" then 1048576
    else 96
  else 0

theorem bound_x : bounds "x"=32768 := by kernel_decide
theorem bound_router : bounds "router"=262144 := by kernel_decide
theorem bound_gate : bounds "gate"=167772160 := by kernel_decide
theorem bound_up : bounds "up"=167772160 := by kernel_decide
theorem bound_down : bounds "down"=167772160 := by kernel_decide
theorem bound_shared_gate : bounds "shared_gate"=1048576 := by kernel_decide
theorem bound_shared_up : bounds "shared_up"=1048576 := by kernel_decide
theorem bound_shared_down : bounds "shared_down"=1048576 := by kernel_decide
theorem bound_route_index : bounds "route_index"=96 := by kernel_decide
theorem bound_route_score : bounds "route_score"=96 := by kernel_decide
theorem bound_route_prob : bounds "route_prob"=96 := by kernel_decide
theorem bound_out : bounds "out"=32768 := by kernel_decide

theorem bounded : (interface Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    exact if_neg outside
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j<bounds "x"
      simpa only [bound_x,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [262144] at j
      change TileShape.linearIndex [262144] j<bounds "router"
      simpa only [bound_router,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [167772160] at j
      change TileShape.linearIndex [167772160] j<bounds "gate"
      simpa only [bound_gate,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [167772160] at j
      change TileShape.linearIndex [167772160] j<bounds "up"
      simpa only [bound_up,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [167772160] at j
      change TileShape.linearIndex [167772160] j<bounds "down"
      simpa only [bound_down,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [1048576] at j
      change TileShape.linearIndex [1048576] j<bounds "shared_gate"
      simpa only [bound_shared_gate,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [1048576] at j
      change TileShape.linearIndex [1048576] j<bounds "shared_up"
      simpa only [bound_shared_up,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [1048576] at j
      change TileShape.linearIndex [1048576] j<bounds "shared_down"
      simpa only [bound_shared_down,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
  · intro o j _
    have index : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j<bounds "out"
    simpa only [bound_out,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
  · intro k j _
    fin_cases k
    · change TileIndex [96] at j
      change TileShape.linearIndex [96] j<bounds "route_index"
      simpa only [bound_route_index,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [96] at j
      change TileShape.linearIndex [96] j<bounds "route_score"
      simpa only [bound_route_score,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [96] at j
      change TileShape.linearIndex [96] j<bounds "route_prob"
      simpa only [bound_route_prob,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt

theorem witness_typed : (interface Ext).InputCells vals witnessState := by
  intro i j _
  fin_cases i
  · change witnessState.mem "x" (TileShape.linearIndex [32768] j)=
      Cell.mk .bf16 (value16 (xWord j.1.val))
    rw [show TileShape.linearIndex [32768] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "router" (TileShape.linearIndex [262144] j)=
      Cell.mk .real (value32 (zero32))
    rw [show TileShape.linearIndex [262144] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "gate" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (singleWord one16 j.1.val))
    rw [show TileShape.linearIndex [167772160] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "up" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (singleWord one16 j.1.val))
    rw [show TileShape.linearIndex [167772160] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "down" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (singleWord one16 j.1.val))
    rw [show TileShape.linearIndex [167772160] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "shared_gate" (TileShape.linearIndex [1048576] j)=
      Cell.mk .bf16 (value16 (zero16))
    rw [show TileShape.linearIndex [1048576] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "shared_up" (TileShape.linearIndex [1048576] j)=
      Cell.mk .bf16 (value16 (zero16))
    rw [show TileShape.linearIndex [1048576] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "shared_down" (TileShape.linearIndex [1048576] j)=
      Cell.mk .bf16 (value16 (zero16))
    rw [show TileShape.linearIndex [1048576] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl

def job (rest : Algebra Ext) (candidate : Bool) : Invocation Ext :=
  {kernel:=source candidate,backend:=profile rest,pids:=fun _=>0}

theorem witness_sample (invocation : Invocation Ext) : SampleMemory (invocation.initial witnessState).mem := by
  constructor <;> intro i <;> rw [Invocation.initial_mem] <;> rfl

def seed (rest : Algebra Ext) : State Ext := (job rest Bool.false).initial witnessState

theorem accesses : Bounds bounds := ⟨le_of_eq bound_x.symm, le_of_eq bound_router.symm, le_of_eq bound_gate.symm, le_of_eq bound_up.symm, le_of_eq bound_down.symm, le_of_eq bound_shared_gate.symm, le_of_eq bound_shared_up.symm, le_of_eq bound_shared_down.symm, le_of_eq bound_out.symm, le_of_eq bound_route_index.symm, le_of_eq bound_route_score.symm, le_of_eq bound_route_prob.symm⟩

theorem original_execution (rest : Algebra Ext) :
    ScheduleSafe bounds [job rest Bool.false] witnessState ∧
    ∃ left, runSchedule [job rest Bool.false] witnessState=some left ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.false)) := by
  obtain ⟨left,oldRun,oldSafe,oldWord⟩ :=
    run_source rest bounds accesses (seed rest) (witness_sample (job rest Bool.false))
  refine ⟨?_,left,?_,oldWord⟩
  · rw [scheduleSafe_singleton]; exact oldSafe
  · rw [runSchedule_singleton]; exact oldRun


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
