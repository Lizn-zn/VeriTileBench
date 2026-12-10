import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedInputRun
import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedWeightRun
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open FPGridForward (Address Heap entry)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

def heap (s : State Ext) : Heap Ext := fun a=>s.mem a.1 a.2

def prg (count : Nat) (arguments : List (RegisterBinding Ext)) (i : Fin count) : LaunchProgram :=
  {arguments:=arguments,clearRegisters:=Bool.true,pids:=fun _=>i.val,numPids:=some fun _=>count}

def inv (A : Algebra Ext) (k : ComputeKernel) (count : Nat) (arguments : List (RegisterBinding Ext)) (i : Fin count) : Invocation Ext :=
  (prg count arguments i).on k A

def epsBinding (eps : Ext) : List (RegisterBinding Ext) := [⟨"eps",.real,[],fun _ => eps⟩]

private def base (count : Nat) (i : Fin count) (s : State Ext) : State Ext :=
  {s with regs:=fun _ _ _=>none,pids:=fun _=>i.val,numPids:=fun _=>count}

private theorem forward_step (r : Rounding) (plans : Plans) (h : Call) (eps : Ext) (i : Fin h.rows) (s : State Ext) :
    ((inv (model r plans) (Kernels.forwardRuntime h) h.rows (epsBinding eps) i).run s).map heap =
      RuntimeForward.Grid.execute (model r plans) h eps i (heap s) := by
  let M:=model r plans
  obtain ⟨v,ran,mem⟩ := RuntimeForward.Source.forward_memory M h eps (base h.rows i s)
  obtain ⟨w,other,omem⟩ := RuntimeForward.Source.forward_memory M h eps (entry (heap s) i.val h.rows)
  change (exec M (Kernels.forwardRuntime h) (RuntimeForward.Source.bind (base h.rows i s) eps)).map heap = _
  rw [forward_run,ran]
  unfold RuntimeForward.Grid.execute
  dsimp only [M] at other
  rw [other]
  simp only [Option.map_some]
  apply congrArg some
  funext a
  change v.mem a.1 a.2=w.mem a.1 a.2
  rw [mem,omem]
  rfl

private theorem input_step (r : Rounding) (plans : Plans) (h : Call) (i : Fin h.rows) (s : State Ext) :
    ((inv (model r plans) (Kernels.backward h) h.rows [] i).run s).map heap =
      FPGridBackward.execute (model r plans) h i (heap s) := by
  let M:=model r plans
  obtain ⟨v,ran,mem⟩ := FPBackward.source_memory M h (base h.rows i s)
  obtain ⟨w,other,omem⟩ := FPBackward.source_memory M h (entry (heap s) i.val h.rows)
  change (exec M (Kernels.backward h) (base h.rows i s)).map heap=_
  rw [backward_run,ran]
  unfold FPGridBackward.execute
  dsimp only [M] at other
  rw [other]
  simp only [Option.map_some]
  apply congrArg some
  funext a
  change v.mem a.1 a.2=w.mem a.1 a.2
  rw [mem,omem]
  rfl

private theorem weight_step (r : Rounding) (plans : Plans) (h : Call) (i : Fin (Geometry.featureCount h)) (s : State Ext) :
    ((inv (model r plans) (Kernels.weightBackward h 256) (Geometry.featureCount h) [] i).run s).map heap =
      FPGridWeight.execute (model r plans) h i (heap s) := by
  let M:=model r plans
  obtain ⟨v,ran,mem⟩ := FPWeightMemory.source_memory M h 256 (base _ i s)
  obtain ⟨w,other,omem⟩ := FPWeightMemory.source_memory M h 256 (entry (heap s) i.val (Geometry.featureCount h))
  change (exec M (Kernels.weightBackward h 256) (base _ i s)).map heap=_
  rw [weight_run,ran]
  unfold FPGridWeight.execute
  dsimp only [M] at other
  rw [other]
  simp only [Option.map_some]
  apply congrArg some
  funext a
  change v.mem a.1 a.2=w.mem a.1 a.2
  rw [mem,omem]
  rfl

private theorem map_run {ι : Type} (jobs : List ι) (job : ι → Invocation Ext)
    (execute : ι → Heap Ext → Option (Heap Ext))
    (head : ∀ i s,((job i).run s).map heap=execute i (heap s)) (s : State Ext) :
    (runSchedule (jobs.map job) s).map heap=GridRun.run execute jobs (heap s) := by
  induction jobs generalizing s with
  | nil=>rfl
  | cons i rest ih=>
    simp only [List.map_cons,runSchedule,GridRun.run]
    rw [←head i s]
    cases ran : (job i).run s <;> simp [ran,ih]

/-- Complete phase for any order of all identifiers; compare all cells with the
independent reference and preserve each cell outside the union of its writes. -/
theorem forward_phase (r : Rounding) (plans : Plans) (h : Call) (eps : Ext)
    (work : List (Fin h.rows)) (perm : work.Perm (List.finRange h.rows)) (s : State Ext) :
    ∃ t,runSchedule (work.map (inv (model r plans) (Kernels.forwardRuntime h) h.rows (epsBinding eps))) s=some t ∧
      (∀ row : Fin h.rows,∀ i,heap t (RuntimeForward.Grid.address h row i)=RuntimeForward.Grid.expected (model r plans) h eps (heap s) row i) ∧
      (∀ addr,(∀ row : Fin h.rows,¬RuntimeForward.Grid.writes h row addr) → heap t addr=heap s addr) := by
  let M:=model r plans
  open RuntimeForward.Grid in
  obtain ⟨final,ran,ho,hf⟩ := GridRun.complete (execute M h eps) (fun _=>Output h) (address h) id
    (expected M h eps) (reads h) (writes h) (inside h) work (perm.nodup_iff.mpr (List.nodup_finRange _))
    (fun a _ b _=>separate h a b) (fun w _=>step_complete M h eps w)
    (fun w _=>expected_stable M h eps w) (heap s)
  have run := map_run work (inv M (Kernels.forwardRuntime h) h.rows (epsBinding eps)) _ (forward_step r plans h eps) s
  rw [ran] at run
  cases he : runSchedule (work.map (inv M (Kernels.forwardRuntime h) h.rows (epsBinding eps))) s with
  | none => simp [he] at run
  | some t =>
    rw [he,Option.map_some] at run
    have hm:=Option.some.inj run
    exact ⟨t,rfl,fun row i=>by rw [hm];exact ho row (perm.mem_iff.mpr (List.mem_finRange row)) i,
      fun addr outside=>by rw [hm];exact hf addr (fun row _=>outside row)⟩

theorem input_phase (r : Rounding) (plans : Plans) (h : Call)
    (work : List (Fin h.rows)) (perm : work.Perm (List.finRange h.rows)) (s : State Ext) :
    ∃ t,runSchedule (work.map (inv (model r plans) (Kernels.backward h) h.rows [])) s=some t ∧
      (∀ row : Fin h.rows,∀ i,heap t (FPGridBackward.address h row i)=FPGridBackward.expected (model r plans) h (heap s) row i) ∧
      (∀ addr,(∀ row : Fin h.rows,¬FPGridBackward.writes h row addr) → heap t addr=heap s addr) := by
  let M:=model r plans
  open FPGridBackward in
  obtain ⟨final,ran,ho,hf⟩ := GridRun.complete (execute M h) (fun _=>Fin h.cols) (address h) id
    (expected M h) (reads h) (writes h) (fun _ j=>⟨j,rfl⟩) work (perm.nodup_iff.mpr (List.nodup_finRange _))
    (fun a _ b _=>separate h a b) (fun w _=>step_complete M h w)
    (fun w _=>expected_stable M h w) (heap s)
  have run := map_run work (inv M (Kernels.backward h) h.rows []) _ (input_step r plans h) s
  rw [ran] at run
  cases he : runSchedule (work.map (inv M (Kernels.backward h) h.rows [])) s with
  | none => simp [he] at run
  | some t =>
    rw [he,Option.map_some] at run
    have hm:=Option.some.inj run
    exact ⟨t,rfl,fun row i=>by rw [hm];exact ho row (perm.mem_iff.mpr (List.mem_finRange row)) i,
      fun addr outside=>by rw [hm];exact hf addr (fun row _=>outside row)⟩

theorem weight_phase (r : Rounding) (plans : Plans) (h : Call)
    (work : List (Fin (Geometry.featureCount h))) (perm : work.Perm (List.finRange (Geometry.featureCount h))) (s : State Ext) :
    ∃ t,runSchedule (work.map (inv (model r plans) (Kernels.weightBackward h 256) (Geometry.featureCount h) [])) s=some t ∧
      (∀ pid : Fin (Geometry.featureCount h),∀ i,heap t (FPGridWeight.address h pid i)=FPGridWeight.expected (model r plans) h (heap s) pid i) ∧
      (∀ addr,(∀ pid : Fin (Geometry.featureCount h),¬FPGridWeight.writes h pid addr) → heap t addr=heap s addr) := by
  let M:=model r plans
  open FPGridWeight in
  obtain ⟨final,ran,ho,hf⟩ := GridRun.complete (execute M h) (Output h) (address h) id
    (expected M h) (reads h) (writes h) (fun _ j=>⟨j,rfl⟩) work (perm.nodup_iff.mpr (List.nodup_finRange _))
    (fun a _ b _=>separate h a b) (fun w _=>step_complete M h w)
    (fun w _=>expected_stable M h w) (heap s)
  have run := map_run work (inv M (Kernels.weightBackward h 256) (Geometry.featureCount h) []) _ (weight_step r plans h) s
  rw [ran] at run
  cases he : runSchedule (work.map (inv M (Kernels.weightBackward h 256) (Geometry.featureCount h) [])) s with
  | none => simp [he] at run
  | some t =>
    rw [he,Option.map_some] at run
    have hm:=Option.some.inj run
    exact ⟨t,rfl,fun row i=>by rw [hm];exact ho row (perm.mem_iff.mpr (List.mem_finRange row)) i,
      fun addr outside=>by rw [hm];exact hf addr (fun row _=>outside row)⟩

#axiomsClean forward_phase
#axiomsClean weight_phase
#axiomsClean input_phase
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
