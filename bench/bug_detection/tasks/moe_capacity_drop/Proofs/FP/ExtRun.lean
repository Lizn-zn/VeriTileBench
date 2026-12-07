import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtShared
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt (prefixCode prefix_ready)
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 9500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def referencePlan (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) :
    ExpertPlan (profile rest) b where
  body := MoETopKRenorm.expertCode
  policy := fun _=>expectedAfter Bool.false
  initial := fun _=>rfl
  iteration := MoETopKRenorm.OnExt.expert_step rest Bool.false b valid

def capacityPlan (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) :
    ExpertPlan (profile rest) b where
  body := slots
  policy := expected
  initial := fun token=>by by_cases h : token=0 <;> simp [expected,h,expectedAfter]
  iteration := expert_step rest b valid

def plan (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) (candidate : Bool) :=
  if candidate then capacityPlan rest b valid else referencePlan rest b valid

def source (candidate : Bool) : ComputeKernel := if candidate then Kernels.candidate else Kernels.original

def outputWord (candidate : Bool) (token : Nat) : Ext :=
  if candidate ∧ token≠0 then zero16 else out16 Bool.false

/-- The value of column 0 of each token row, as a real number. -/
def outputReal (candidate : Bool) (token : Nat) : ℝ :=
  if candidate ∧ token≠0 then 0 else weightReal Bool.false * unit

theorem output_fin (candidate : Bool) (token : Nat) :
    outputWord candidate token = Ext.fin (outputReal candidate token) := by
  unfold outputWord outputReal
  split_ifs <;> rfl

theorem policy_final (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) (candidate : Bool) (token : Nat) :
    (plan rest b valid candidate).policy token 6=outputWord candidate token := by
  cases candidate <;> by_cases h : token=0 <;>
    simp [plan,capacityPlan,referencePlan,expected,expectedAfter,outputWord,h]

theorem code (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) (candidate : Bool) :
    (source candidate).surfaceBody=prefixCode++([(plan rest b valid candidate).launch]++sharedCode) := by
  cases candidate
  · rw [show (source Bool.false)=Kernels.original by rfl,reference_source]
    rfl
  · rfl

attribute [local irreducible] matrixScatter sharedStage in
theorem expert_tail (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) (candidate : Bool)
    (s : State Ext) (ready : DispatchReady Bool.false s) (zeros : ∀ j, j<16 → storesWord s.mem j zero16) :
    ∃ t, run (profile rest) ([(plan rest b valid candidate).launch]++sharedCode) s=some t ∧
      Safety.traceSafeList (profile rest) b ([(plan rest b valid candidate).launch]++sharedCode) s ∧
      ∀ row : Fin 16, storesWord t.mem row.val (outputWord candidate row.val) := by
  inline_lets =>
    obtain ⟨mid,ran,safe,retained,words⟩ := run_plan (profile rest) b (plan rest b valid candidate) s ready zeros
    let shared := sharedStage rest mid retained.shared
    let final := shared.val
    have obs (row : Fin 16) : storesWord final.mem row.val (outputWord candidate row.val) := by
      have before := words row.val row.isLt
      rw [policy_final rest b valid candidate row.val] at before
      have exactCell : mid.mem "out" (row.val*2048+(0:Fin 2048).val)=
          Cell.mk .bf16 (value16 (outputWord candidate row.val)) := by
        simpa only [storesWord,show (0:Fin 2048).val=0 by rfl,Nat.add_zero] using before
      have same := shared_keeps_word rest mid retained.shared retained.sample row (0:Fin 2048)
        (outputReal candidate row.val) (by rw [← output_fin]; exact exactCell)
      rw [← output_fin] at same
      simpa only [final,storesWord,show (0:Fin 2048).val=0 by rfl,Nat.add_zero] using same
    exact ⟨final,append_run _ _ _ _ _ _ ran shared.property,
      append_safe _ _ _ _ _ _ ran safe
        (shared_safe rest b mid retained.shared valid.sharedGate valid.sharedUp valid.sharedDown valid.output),obs⟩

private theorem first_clear (mem : RegionName → Nat → Cell Ext) (all : ∀ j : Fin 16, cleared mem j)
    (j : Nat) (valid : j < 16) : storesWord mem j zero16 := by
  let col : Fin 2048 := ⟨0, by decide⟩
  exact (congrArg (mem "out") (Nat.add_zero (j * 2048))).symm.trans (all ⟨j,valid⟩ col)

theorem executions (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b) (candidate : Bool)
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (source candidate).surfaceBody s=some t ∧
      Safety.traceSafeList (profile rest) b (source candidate).surfaceBody s ∧
      ∀ row : Fin 16, storesWord t.mem row.val (outputWord candidate row.val) := by
  obtain ⟨mid,ran,safe,ready,zeros⟩ := prefix_ready rest b valid s sample
  obtain ⟨t,done,bounded,out⟩ := expert_tail rest b valid candidate mid ready (first_clear mid.mem zeros)
  rw [code rest b valid candidate]
  exact ⟨t,append_run _ _ _ _ _ _ ran done,append_safe _ _ _ _ _ _ ran safe bounded,out⟩


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
