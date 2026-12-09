import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CRun
import bench.bug_detection.tasks.ben_grouped_moe.IO
import bench.support.FP.PortTable
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase

namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 15000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


abbrev interface (α : Type) := VeriTile.Bench.BugDetection.ben_grouped_moe.IO.FP.io α
abbrev admissible {α : Type} := @VeriTile.Bench.BugDetection.ben_grouped_moe.IO.FP.admissible α

def vals : (interface Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i=>Fin.elim0 i))))))))
  · exact fun i=>value16 (xWord i.1.val)
  · exact fun i=>value32 (routerWord i.1.val)
  · exact fun i=>value16 (gateWord i.1.val)
  · exact fun i=>value16 (gateWord i.1.val)
  · exact fun i=>value16 (downWord i.1.val)
  · exact fun _=>value16 (zero16)
  · exact fun _=>value16 (zero16)
  · exact fun _=>value16 (zero16)

def witnessState : State Ext where
  mem := fun r i=>
    if r="router" then Cell.mk .real (value32 (routerWord i))
    else if r="x" then Cell.mk .bf16 (value16 (xWord i))
    else if r="gate" then Cell.mk .bf16 (value16 (gateWord i))
    else if r="up" then Cell.mk .bf16 (value16 (gateWord i))
    else if r="down" then Cell.mk .bf16 (value16 (downWord i))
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
    else if r="packed_token" ∨ r="packed_weight" then 16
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
theorem bound_packed_token : bounds "packed_token"=16 := by kernel_decide
theorem bound_packed_weight : bounds "packed_weight"=16 := by kernel_decide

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
    · change TileIndex [16] at j
      change TileShape.linearIndex [16] j<bounds "packed_token"
      simpa only [bound_packed_token,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt
    · change TileIndex [16] at j
      change TileShape.linearIndex [16] j<bounds "packed_weight"
      simpa only [bound_packed_weight,TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using j.1.isLt

theorem witness_typed : (interface Ext).InputCells vals witnessState := by
  intro i j _
  fin_cases i
  · change witnessState.mem "x" (TileShape.linearIndex [32768] j)=
      Cell.mk .bf16 (value16 (xWord j.1.val))
    rw [show TileShape.linearIndex [32768] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "router" (TileShape.linearIndex [262144] j)=
      Cell.mk .real (value32 (routerWord j.1.val))
    rw [show TileShape.linearIndex [262144] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "gate" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (gateWord j.1.val))
    rw [show TileShape.linearIndex [167772160] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "up" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (gateWord j.1.val))
    rw [show TileShape.linearIndex [167772160] j=j.1.val by simp [TileShape.linearIndex,TileShape.product]]
    rfl
  · change witnessState.mem "down" (TileShape.linearIndex [167772160] j)=
      Cell.mk .bf16 (value16 (downWord j.1.val))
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

theorem caccesses : CBounds bounds := ⟨accesses, le_of_eq bound_packed_token.symm, le_of_eq bound_packed_weight.symm⟩

theorem reference_source :
    VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.original=source Bool.false := rfl

/-- The two launches of the task. -/
def launch (kernel : ComputeKernel) : Invocation Ext := {kernel:=kernel,backend:=back,pids:=fun _=>0}

theorem executions :
    ScheduleSafe bounds [launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.original] witnessState ∧
    ScheduleSafe bounds [launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate] witnessState ∧
    ∃ left right, runSchedule [launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.original] witnessState=some left ∧
      runSchedule [launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (Ext.fin 1) ∧
      right.mem "out" 0=Cell.mk .bf16 (Ext.fin (129/128)) := by
  have old : launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.original = job back Bool.false := by
    unfold launch job
    rw [reference_source]
  obtain ⟨left,oldRun,oldSafe,oldWord⟩ :=
    run_source back bounds accesses (seed back) (witness_sample (job back Bool.false))
  obtain ⟨right,newRun,newSafe,newWord⟩ :=
    run_candidate back bounds caccesses
      ((launch VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate).initial witnessState) (witness_sample _)
  refine ⟨?_,?_,left,right,?_,?_,oldWord,newWord⟩
  · rw [old, scheduleSafe_singleton]; exact oldSafe
  · rw [scheduleSafe_singleton]; exact newSafe
  · rw [old, runSchedule_singleton]; exact oldRun
  · rw [runSchedule_singleton]; exact newRun

end
end VeriTile.Triton.FP.GroupedMoE.OnG
