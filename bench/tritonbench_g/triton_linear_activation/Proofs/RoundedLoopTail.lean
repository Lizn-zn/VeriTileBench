import bench.tritonbench_g.triton_linear_activation.Proofs.RoundedOperands
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelValues KernelPrefix KernelLoop KernelTail
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

theorem actual_statement_eval (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters) (s : State Ext) :
    step (model r plans) (statement mode p) s=
      rangeInt (model r plans) "__rev_k" (mirror p 0) 0 p.blockInner (body mode p) s := by
  cases mode <;> cases hl : (p.inner%p.blockInner==0)
  all_goals simp [statement,body,flagged,source,typed,kernel_fmaKernel,dtype,hl,ComputeKernel.surfaceBody,step,evalOp_unfold,mirror,
    numeric,bop,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex]

theorem actual_loop_run (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (positive : 0<p.blockInner) (cur : Nat)
    (bound : cur≤ceilDiv p.inner p.blockInner)
    (h : Ready p s t cur (foldN (update (model r plans) (dots r plans) mode p s) cur (initial (model r plans) mode p s))) :
    ∃ u, rangeInt (model r plans) "__rev_k" (mirror p cur) 0 p.blockInner (body mode p) t=some u ∧
      Ready p s u (ceilDiv p.inner p.blockInner) (accumulated (model r plans) (dots r plans) mode p s) := by
  by_cases inside : cur<ceilDiv p.inner p.blockInner
  · have upper := ceil_upper p.inner p.blockInner positive
    have product := Nat.mul_le_mul_right p.blockInner (Nat.succ_le_of_lt inside)
    have active : mirror p cur<0 := by simp only [mirror]; push_cast; nlinarith
    obtain ⟨v,he,hv⟩ := actual_body_run r plans mode p s t cur _ h
    have next : mirror p cur+(p.blockInner:Int)=mirror p (cur+1) := by simp [mirror,Nat.add_mul]; ring
    have nextReady : Ready p s v (cur+1) (foldN (update (model r plans) (dots r plans) mode p s) (cur+1) (initial (model r plans) mode p s)) := by
      simpa only [foldN] using hv
    obtain ⟨u,hu,final⟩ := actual_loop_run r plans mode p s v positive (cur+1) (by omega) nextReady
    refine ⟨u,?_,final⟩
    rw [rangeInt]
    simp only [Nat.ne_of_gt positive,if_false,active,if_true,he,bind,Option.bind_some,next]
    exact hu
  · have last : cur=ceilDiv p.inner p.blockInner := by omega
    have cover := ceil_cover p.inner p.blockInner positive
    have inactive : ¬mirror p cur<0 := by simp only [mirror,last]; push_cast; omega
    refine ⟨t,?_,?_⟩
    · rw [rangeInt]
      simp [Nat.ne_of_gt positive,inactive]
    · simpa only [last,accumulated] using h
termination_by ceilDiv p.inner p.blockInner-cur


/-- Actual store conversion has an untagged context. Keep it separate from the old formula. -/
def actualOutputCell (M : Algebra Ext) (mode : Mode) (x : Ext) : Cell Ext :=
  .mk (dtype mode).toTileDType (ofFloat (dtype mode) (M.cast none .real (dtype mode) x))

def actualScatter (M : Algebra Ext) (mode : Mode) (p : Parameters) (geometry base : State Ext)
    (region : RegionName) (off : TileIndex [p.blockRows,p.blockColumns] → Nat) (values : Accumulator Ext p) : State Ext :=
  (TileShape.allIndices [p.blockRows,p.blockColumns]).foldl
    (fun t i => if active p geometry i then t.write region (off i) (actualOutputCell M mode (values i)) else t) base

theorem actual_save_run (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t : State Ext) (acc : Accumulator Ext p) (h : TailReady p s t acc) (hm : t.mem=s.mem) :
    ∃ u, FP.Structural.run (model r plans) (saveCode mode p) t=some u ∧ TailReady p s u acc ∧
      u.mem=(if p.saveInputs then actualScatter (model r plans) mode p s s p.saved (savedOffset p s) acc else s).mem := by
  cases mode <;> cases saved : p.saveInputs
  all_goals
    simp [saveCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
      evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,store,
      h.rawm,h.rawn,h.acc,saved,zero_slots,zero_cast]
  all_goals refine ⟨?_,?_⟩
  all_goals first
    | (constructor <;> simp [State.setReg,h.rawm,h.rawn,h.acc,State.masked_scatter_eq_filter])
    | exact hm
    | (simp only [actualScatter,active,savedOffset,actualOutputCell,dtype,ofFloat,decide_eq_true_eq,Bool.and_eq_true];
       apply fold_memory_congr; exact hm)

private theorem activation_cases (name : String) :
    name="tanh" ∨ name="gelu" ∨ name="fast_gelu" ∨ name="relu" ∨
      (name≠"tanh" ∧ name≠"gelu" ∧ name≠"fast_gelu" ∧ name≠"relu") := by
  by_cases ht : name="tanh" <;> by_cases hg : name="gelu" <;>
    by_cases hf : name="fast_gelu" <;> by_cases hr : name="relu" <;> tauto

theorem actual_activation_run (r : Rounding) (plans : Plans) (p : Parameters) (s t : State Ext)
    (acc : Accumulator Ext p) (h : TailReady p s t acc) :
    ∃ u, FP.Structural.run (model r plans) (KernelTail.activationCode p) t=some u ∧
      TailReady p s u (fun i => KernelValues.activation (model r plans) p.activation (acc i)) ∧ u.mem=t.mem := by
  simp only [KernelTail.activationCode,flagged,typed,kernel_fmaKernel,dtype,
    Bool.false_eq_true,if_false,if_true,ComputeKernel.surfaceBody,List.drop,List.take]
  cases name : p.activation with
  | none =>
    simp [KernelTail.activationCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
      evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,ofFloat,toFloat,name,KernelValues.activation]
    exact h
  | some value =>
    rcases activation_cases value with ht | hg | hf | hr | ⟨ht,hg,hf,hr⟩
    all_goals
      simp_all [KernelTail.activationCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
        evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
        numeric,bop,ofFloat,toFloat,h.rawm,h.rawn,h.acc,
        zero_slots,zero_cast,KernelValues.activation,zero,show (2.0:ℝ)=2 by norm_num]
    all_goals constructor
    all_goals simp [h.rawm,h.rawn,h.acc,bop]
    all_goals rfl

theorem actual_store_run (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s t base : State Ext) (acc : Accumulator Ext p) (h : TailReady p s t acc) (hm : t.mem=base.mem) :
    ∃ u, FP.Structural.run (model r plans) (storeCode mode p) t=some u ∧
      u.mem=(actualScatter (model r plans) mode p s base p.output (KernelValues.outputOffset p s) acc).mem := by
  cases mode
  all_goals
    simp [storeCode,tailCode,source,flagged,typed,kernel_fmaKernel,dtype,ComputeKernel.surfaceBody,FP.Structural.run,step,
      evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,bop,natLt,numericLt,Region.cast,ofFloat,toFloat,State.setReg,store,
      h.rawm,h.rawn,h.acc,zero_slots,zero_cast]
  all_goals simp only [actualScatter,active,KernelValues.outputOffset,actualOutputCell,dtype,ofFloat,decide_eq_true_eq,Bool.and_eq_true]
  all_goals apply fold_memory_congr
  all_goals exact hm


#axiomsClean actual_statement_eval
#axiomsClean actual_loop_run
#axiomsClean actual_save_run
#axiomsClean actual_activation_run
#axiomsClean actual_store_run
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
