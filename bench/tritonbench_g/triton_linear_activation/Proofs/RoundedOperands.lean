import bench.tritonbench_g.triton_linear_activation.FPEquiv
import bench.tritonbench_g.triton_linear_activation.Proofs.KernelMemory
import bench.tritonbench_g.triton_linear_activation.Proofs.SourceSafety
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelValues KernelPrefix KernelLoop KernelTail
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
def model := RoundedKernelPair.backend

def dots (r : Rounding) (plans : Plans) : Dot Ext where
  apply := fun p l rt out options {batch} {m k n} a b =>
    match dotSpec r p out (decide ((format p l).prec=24 ∧ (format p rt).prec=24)) {options with outDType:=none} with
    | some ds => dotValues r p ds plans.dots batch a b none
    | none => fun _=>.nan

theorem dot_fp32 (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : Values Ext .fp32 [m,k]) (b : Values Ext .fp32 [k,n]) :
    (model r plans).dotTyped (some .fp32) .fp32 .fp32 .fp32 {} (batch:=[]) a b =
      some (fun i=>ofFloat .fp32 ((dots r plans).apply (some .fp32) .fp32 .fp32 .fp32 {} (batch:=[]) a b i)) := rfl

theorem dot_fp16 (r : Rounding) (plans : Plans) {m k n : Nat}
    (a : Values Ext .fp16 [m,k]) (b : Values Ext .fp16 [k,n]) :
    (model r plans).dotTyped (some .fp32) .fp16 .fp16 .fp32 {} (batch:=[]) a b =
      some (fun i=>ofFloat .fp32 ((dots r plans).apply (some .fp32) .fp16 .fp16 .fp32 {} (batch:=[]) a b i)) := rfl

theorem zero_slots (r : Rounding) (pl : Plans) : (model r pl).literal none .real 0=(model r pl).literal (some .fp32) .real 0 := by
  change r.round none none .real 0 = r.round none (some .fp32) .real 0
  rw [r.round_none_zero,r.round_none_zero]

theorem zero_cast (r : Rounding) (pl : Plans) (d : FloatDType) :
    (model r pl).cast none .real d ((model r pl).literal (some .fp32) .real 0)=
    (model r pl).cast (some .fp32) .real d ((model r pl).literal (some .fp32) .real 0) := by
  change r.apply none none d (r.round none (some .fp32) .real 0)=
    r.apply none (some .fp32) d (r.round none (some .fp32) .real 0)
  rw [r.round_none_zero]
  change r.round none none d 0 = r.round none (some .fp32) d 0
  rw [r.round_none_zero,r.round_none_zero]

theorem actual_seeds_run (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters) (s t : State Ext)
    (h : Offsets p s t) :
    ∃ u, FP.Structural.run (model r plans) (seeds mode p) t=some u ∧
      Ready p s u 0 (initial (model r plans) mode p s) := by
  cases mode <;> cases hb : p.hasBias <;>
    simp [seeds,flagged,source,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
      evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,
      h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk,hb,
      zero_slots,dot_fp32,dot_fp16]
  all_goals constructor
  all_goals first
    | (constructor <;> simp [State.setReg,h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk])
    | (simp [State.setReg,aPointer,bPointer,aOffset,bOffset,initial,biasValue,KernelValues.read,zero,paddedZero,hb,
        h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk,ofFloat,toFloat,dtype])
  all_goals first | rfl | (funext i; simp [aPointer,bPointer,aOffset,bOffset,bop,initial,biasValue,
    KernelValues.read,zero,paddedZero,hb,h.mem,h.offn,h.offm,ofFloat,toFloat,Region.cast,dtype,zero_cast])


theorem actual_body_run (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (cur : Nat) (a : Accumulator Ext p) (h : Ready p s t cur a) :
    ∃ u, FP.Structural.run (model r plans) (body mode p)
      (t.setReg "__rev_k" .int [] (fun _ => mirror p cur))=some u ∧
      Ready p s u (cur+1) (update (model r plans) (dots r plans) mode p s cur a) := by
  cases mode <;> by_cases mask : p.inner%p.blockInner=0
  all_goals
    simp [body,statement,flagged,source,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
      evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,integralFloorDiv,integralMod,
      Region.cast,ofFloat,toFloat,State.setReg,h.mem,h.pids,h.undef,
      h.rawm,h.rawn,h.offm,h.offn,h.offk,h.aptr,h.bptr,h.acc,
      zero_slots,dot_fp32,dot_fp16,mask,mirror]
  all_goals constructor
  all_goals first
    | (constructor <;> simp [State.setReg,h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk])
    | (simp [State.setReg,h.mem,h.pids,h.undef,h.rawm,h.rawn,h.offm,h.offn,h.offk,h.aptr,h.bptr,h.acc,
        update,aValues,bValues,KernelValues.read,dtype,mask,mirror,paddedZero,
        aPointer,bPointer,aOffset,bOffset,bop,ofFloat,toFloat,Region.cast])
  all_goals first | rfl | (funext i; simp [aPointer,bPointer,aOffset,bOffset,bop,Nat.add_mul,Nat.add_assoc])
  all_goals
    rcases i with ⟨i,j,⟨⟩⟩
    unfold KernelValues.update KernelValues.aValues KernelValues.bValues
    simp [KernelValues.read,paddedZero,dtype,aOffset,bOffset,mask,ofFloat,toFloat,
      Nat.add_assoc,Nat.cast_mul,zero_cast]


#axiomsClean actual_seeds_run
#axiomsClean actual_body_run
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
