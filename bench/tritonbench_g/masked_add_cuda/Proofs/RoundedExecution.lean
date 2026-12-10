import bench.tritonbench_g.masked_add_cuda.FPEquiv
import bench.tritonbench_g.masked_add_cuda.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MaskedAddCuda
open VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs (offset)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev fields (n : Nat) := parameters "grad" "data" "mask" n

theorem candidate_memory (M : Algebra Ext) (good : (∀ p d x y,M.binary p d .add x y=M.binary p d .add y x))
    (storage : MaskStorage) (n : Nat) (a : ℝ) (s : State Ext) :
    (Variant.execution M storage (fields n) a s).val.mem = expectedMemory M (fields n) a s := by
  cases storage
  all_goals
    simp [Variant.execution,expectedMemory,fields,parameters,offset,active,resultCell,updateValue,alphaValue,bop,
      Broadcast.leftIndex,Broadcast.rightIndex,
      VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,State.setReg]
    congr 1
    funext mem i
    by_cases h : s.pids 0*blockSize+i.1.val<n
    · by_cases zero : (s.mem "mask" (s.pids 0*blockSize+i.1.val)).read .int=0
      · simp [h,zero,numeric,ofFloat,toFloat]
        rw [good]
      · simp [h,zero]
    · simp [h]

theorem local_safe (M : Algebra Ext) (cand : Bool) (storage : MaskStorage) (n : Nat) (a : ℝ) (s : State Ext)
    (b : RegionName→Nat)
    (inb : ∀ j : Fin blockSize,j.val+s.pids 0*blockSize<n →
      j.val+s.pids 0*blockSize<b "mask" ∧ j.val+s.pids 0*blockSize<b "grad" ∧ j.val+s.pids 0*blockSize<b "data")
    (outb : ∀ j : Fin blockSize,s.pids 0*blockSize+j.val<n →
      (s.mem "mask" (s.pids 0*blockSize+j.val)).read .int=0 → s.pids 0*blockSize+j.val<b "grad") :
    TraceSafe M b (if cand then commuted_masked_addKernel storage "grad" "data" "mask" n a
      else masked_add_kernel storage "grad" "data" "mask" n a) s := by
  cases storage <;> cases cand
  all_goals
    simp [TraceSafe,masked_add_kernel,commuted_masked_addKernel,ComputeKernel.surfaceBody,
      Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,
      ComputeDType.eraseDType,State.setReg]
  all_goals repeat' apply And.intro
  all_goals intro j hj
  all_goals try intro hz
  all_goals have h:=inb j (by simpa only [Nat.add_comm] using hj)
  all_goals first | simpa only [Nat.add_comm] using h.1 | simpa only [Nat.add_comm] using h.2.1 | simpa only [Nat.add_comm] using h.2.2

#axiomsClean candidate_memory
#axiomsClean local_safe
end
end VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
