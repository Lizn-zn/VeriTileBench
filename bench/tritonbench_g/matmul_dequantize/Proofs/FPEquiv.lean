import bench.tritonbench_g.matmul_dequantize.FPEquiv
import bench.tritonbench_g.matmul_dequantize.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchDomain
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MatmulDequantize.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.MatmulDequantizeWhole001
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
private def prog (pid : Nat) : LaunchProgram := {pids := axis0 pid}
private theorem serial1 (n : Nat) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k n] order) :
    ∃ ids : List Nat, ids.Perm (List.range n) ∧ order=ids.map (fun i=>(k,prog i)) :=
  serialization_mapped k (List.range n) prog (fun g=>g.pids 0) (fun i=>rfl) order h

private theorem serial2 (g : Geometry.Layout) (valid : Geometry.Valid g) (program : Nat → LaunchProgram)
    (axes : ∀ pid,(program pid).pids 0=Geometry.blockRow g pid ∧ (program pid).pids 1=Geometry.blockColumn g pid)
    (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [⟨k,(List.range (Geometry.count g)).map program⟩] order) :
    ∃ ids : List Nat, ids.Perm (List.range (Geometry.count g)) ∧ order=ids.map (fun i=>(k,program i)) := by
  apply serialization_mapped_injective_on _ _ _ _ order h
  intro i hi j hj eq
  have hp := List.mem_range.mp hi
  have hq := List.mem_range.mp hj
  have positive : 0<Geometry.gridColumns g := by
    by_contra h
    have z : Geometry.gridColumns g=0 := by omega
    simp [Geometry.count,z] at hp
  apply GroupedGrid.injective (Geometry.gridRows g) (Geometry.gridColumns g) g.groupRows positive valid.groupRows i j hp hq
  · exact (axes i).1.symm.trans ((congrArg (fun x : LaunchProgram=>x.pids 0) eq).trans (axes j).1)
  · exact (axes i).2.symm.trans ((congrArg (fun x : LaunchProgram=>x.pids 1) eq).trans (axes j).2)

private theorem first_backend (r : Rounding) (plans : Plans) :
    ∃ D : Candidate.First.Dot Ext, VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.backend (RoundedKernelPair.backend r plans) D=RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  let D : Candidate.First.Dot Ext := ⟨fun prec opts {batch} {m k n} a b =>
    (M.dotTyped prec .fp16 .fp16 .fp32 opts (batch:=batch) (m:=m) (k:=k) (n:=n) a b).getD (fun _=>Ext.fin 0)⟩
  refine ⟨D,?_⟩
  have he : (VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.backend M D).dotTyped=M.dotTyped := by
    funext prec left right out opts batch m k n a b
    cases left <;> cases right <;> cases out <;> rfl
  change {M with dotTyped := (VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.backend M D).dotTyped}=M
  rw [he]

specification equivalenceGptq (p : Candidate.First.Parameters) (R : Rules) : originalGptq p ≡[R] candidateGptq p := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (originalGptq p) (candidateGptq p) rfl
    (fun M=>∃ D : Candidate.First.Dot Ext,VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.backend M D=M)
  · exact first_backend
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨D,back⟩ := good
  obtain ⟨valid,hA,hW,hS,hZ⟩ := dom.1
  obtain ⟨l,lp,le⟩ := serial1 (Geometry.count (FirstGrid.geometry p)) (VeriTile.Bench.TritonBenchG.MatmulDequantize.FPTypedFirst.source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serial1 (Geometry.count (FirstGrid.geometry p)) (Candidate.First.source p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (FirstIO.invocation M D p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,axis0,LaunchProgram.on,FirstIO.invocation,back]
    intro i hi; rfl
  have rs : runsOn (ys vals) M=r.map (Candidate.First.invocation M D p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,axis0,LaunchProgram.on,Candidate.First.invocation,FirstIO.invocation,back]
    intro i hi; rfl
  have il : (FirstIO.program M D p l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (FirstIO.program M D p r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := FirstIO.expression_implements M D p valid hA hW hS hZ l lp vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := FirstIO.expression_implements M D p valid hA hW hS hZ r rp vals trivial bounds bounded initial ir
  have con := ScalarAddress.schedule_execution (FirstIO.invocation M D p) (Candidate.First.invocation M D p)
    (ScalarAddress.First.launch_execution M D p) r initial
  have saf := ScalarAddress.schedule_safety (FirstIO.invocation M D p) (Candidate.First.invocation M D p)
    (ScalarAddress.First.launch_execution M D p) (ScalarAddress.First.launch_safety M D p) r bounds initial
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact saf.mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact con.symm.trans hb
  · intro o j active
    exact (va o j active).trans (vb o j active).symm

private theorem second_backend (r : Rounding) (plans : Plans) :
    ∃ D : Candidate.Second.Dot Ext, FPTypedSecond.backend (RoundedKernelPair.backend r plans) D=RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  let D : Candidate.Second.Dot Ext := ⟨fun prec opts {batch} {m k n} a b =>
    (M.dotTyped prec .fp16 .fp16 .fp32 opts (batch:=batch) (m:=m) (k:=k) (n:=n) a b).getD (fun _=>Ext.fin 0)⟩
  refine ⟨D,?_⟩
  have he : (FPTypedSecond.backend M D).dotTyped=M.dotTyped := by
    funext prec left right out opts batch m k n a b
    cases left <;> cases right <;> cases out <;> rfl
  change {M with dotTyped := (FPTypedSecond.backend M D).dotTyped}=M
  rw [he]

specification equivalenceS2 (p : Candidate.Second.Parameters) (R : Rules) : originalS2 p ≡[R] candidateS2 p := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (originalS2 p) (candidateS2 p) rfl
    (fun M=>∃ D : Candidate.Second.Dot Ext,FPTypedSecond.backend M D=M)
  · exact second_backend
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨D,back⟩ := good
  obtain ⟨valid,hA,hW,hS,hZ⟩ := dom.1
  obtain ⟨l,lp,le⟩ := serial1 (Geometry.count (SecondGrid.geometry p)) (FPTypedSecond.source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serial1 (Geometry.count (SecondGrid.geometry p)) (Candidate.Second.source p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (SecondIO.invocation M D p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,axis0,LaunchProgram.on,SecondIO.invocation,back]
    intro i hi; rfl
  have rs : runsOn (ys vals) M=r.map (Candidate.Second.invocation M D p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,axis0,LaunchProgram.on,Candidate.Second.invocation,SecondIO.invocation,back]
    intro i hi; rfl
  have il : (SecondIO.program M D p l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (SecondIO.program M D p r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := SecondIO.expression_implements M D p valid hA hW hS hZ l lp vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := SecondIO.expression_implements M D p valid hA hW hS hZ r rp vals trivial bounds bounded initial ir
  have con := ScalarAddress.schedule_execution (SecondIO.invocation M D p) (Candidate.Second.invocation M D p)
    (ScalarAddress.Second.launch_execution M D p) r initial
  have saf := ScalarAddress.schedule_safety (SecondIO.invocation M D p) (Candidate.Second.invocation M D p)
    (ScalarAddress.Second.launch_execution M D p) (ScalarAddress.Second.launch_safety M D p) r bounds initial
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact saf.mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact con.symm.trans hb
  · intro o j active
    exact (va o j active).trans (vb o j active).symm

private def progD32 (p : Candidate.D32.Parameters) (pid : Nat) : LaunchProgram := programOf (D32IO.invocation Exact.back p pid)
private theorem serialD32 (p : Candidate.D32.Parameters) (valid : Geometry.Valid (DequantGrid32.geometry p))
    (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k ((List.range (Geometry.count (DequantGrid32.geometry p))).map (D32IO.invocation Exact.back p))] order) :
    ∃ ids : List Nat, ids.Perm (List.range (Geometry.count (DequantGrid32.geometry p))) ∧ order=ids.map (fun i=>(k,progD32 p i)) := by
  exact serial2 (DequantGrid32.geometry p) valid (progD32 p) (fun i=>⟨rfl,rfl⟩) k order
    (by simpa [KernelLaunch.ofJobs,progD32,List.map_map] using h)

specification equivalenceDequant32 (p : Candidate.D32.Parameters) (R : Rules) : originalDequant32 p ≡[R] candidateDequant32 p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (originalDequant32 p) (candidateDequant32 p) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨valid,hW,hS,hZ⟩ := dom.1
  obtain ⟨l,lp,le⟩ := serialD32 p valid (Dequant32.source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialD32 p valid (Candidate.D32.source p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (D32IO.invocation M p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,progD32,programOf,LaunchProgram.on,D32IO.invocation]
  have rs : runsOn (ys vals) M=r.map (Candidate.D32.invocation M p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,progD32,programOf,LaunchProgram.on,Candidate.D32.invocation,D32IO.invocation]
  have il : (D32IO.program M p l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (D32IO.program M p r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := D32IO.expression_implements M p valid hW hS hZ l lp vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := D32IO.expression_implements M p valid hW hS hZ r rp vals trivial bounds bounded initial ir
  have con := ScalarAddress.schedule_execution (D32IO.invocation M p) (Candidate.D32.invocation M p)
    (ScalarAddress.D32.launch_execution M p) r initial
  have saf := ScalarAddress.schedule_safety (D32IO.invocation M p) (Candidate.D32.invocation M p)
    (ScalarAddress.D32.launch_execution M p) (ScalarAddress.D32.launch_safety M p) r bounds initial
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact saf.mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact con.symm.trans hb
  · intro o j active
    exact (va o j active).trans (vb o j active).symm

private def progD16 (p : Candidate.D16.Parameters) (pid : Nat) : LaunchProgram := programOf (D16IO.invocation Exact.back p pid)
private theorem serialD16 (p : Candidate.D16.Parameters) (valid : Geometry.Valid (DequantGrid16.geometry p))
    (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k ((List.range (Geometry.count (DequantGrid16.geometry p))).map (D16IO.invocation Exact.back p))] order) :
    ∃ ids : List Nat, ids.Perm (List.range (Geometry.count (DequantGrid16.geometry p))) ∧ order=ids.map (fun i=>(k,progD16 p i)) := by
  exact serial2 (DequantGrid16.geometry p) valid (progD16 p) (fun i=>⟨rfl,rfl⟩) k order
    (by simpa [KernelLaunch.ofJobs,progD16,List.map_map] using h)

specification equivalenceDequant16 (p : Candidate.D16.Parameters) (R : Rules) : originalDequant16 p ≡[R] candidateDequant16 p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (originalDequant16 p) (candidateDequant16 p) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨valid,hW,hS,hZ⟩ := dom.1
  obtain ⟨l,lp,le⟩ := serialD16 p valid (VeriTile.Bench.TritonBenchG.MatmulDequantInt4.FPTyped.source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialD16 p valid (Candidate.D16.source p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (D16IO.invocation M p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,progD16,programOf,LaunchProgram.on,D16IO.invocation]
  have rs : runsOn (ys vals) M=r.map (Candidate.D16.invocation M p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,progD16,programOf,LaunchProgram.on,Candidate.D16.invocation,D16IO.invocation]
  have il : (D16IO.program M p l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (D16IO.program M p r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := D16IO.expression_implements M p valid hW hS hZ l lp vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := D16IO.expression_implements M p valid hW hS hZ r rp vals trivial bounds bounded initial ir
  have con := ScalarAddress.schedule_execution (D16IO.invocation M p) (Candidate.D16.invocation M p)
    (ScalarAddress.D16.launch_execution M p) r initial
  have saf := ScalarAddress.schedule_safety (D16IO.invocation M p) (Candidate.D16.invocation M p)
    (ScalarAddress.D16.launch_execution M p) (ScalarAddress.D16.launch_safety M p) r bounds initial
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact saf.mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact con.symm.trans hb
  · intro o j active
    exact (va o j active).trans (vb o j active).symm
#axiomsClean equivalenceGptq
#axiomsClean equivalenceS2
#axiomsClean equivalenceDequant32
#axiomsClean equivalenceDequant16
private def witnessGptq : Candidate.First.Parameters := ⟨"I","O","S","W","Z",1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,Bool.false⟩
theorem legal_inputsGptq :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (Selected.gptq witnessGptq)).Inputs,
      IO.FP.admissible (Selected.gptq witnessGptq) vals ∧ StandardInputs (IO.FP.io (Selected.gptq witnessGptq)) vals ∧
      ∃ bounds st, (IO.FP.io (Selected.gptq witnessGptq)).InBounds bounds vals ∧ (IO.FP.io (Selected.gptq witnessGptq)).InputCells vals st := by
  classical
  let vals : (IO.FP.io (Selected.gptq witnessGptq)).Inputs := fun i _=>defaultValue (IO.FP.io (Selected.gptq witnessGptq)).inputs[i].dtype
  let st : State Ext :=
    {mem := fun r _=>if r="W" ∨ r="Z" then Cell.mk .int 0 else Cell.mk .fp16 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io (Selected.gptq witnessGptq)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,st,?_,?_⟩
  · refine ⟨⟨Nat.one_pos,Nat.one_pos,Nat.one_pos,?_⟩,by decide,by decide,by decide,by decide⟩
    intro x y _
    change Fin 1 × Fin 1 at x y
    exact @Subsingleton.elim (Fin 1 × Fin 1) inferInstance x y
  · intro i j _
    change Fin 4 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 4 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 4 at i; fin_cases i
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
#axiomsClean legal_inputsGptq

private def witnessS2 : Candidate.Second.Parameters := ⟨"I","O","S","W","Z",1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputsS2 :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (Selected.s2 witnessS2)).Inputs,
      IO.FP.admissible (Selected.s2 witnessS2) vals ∧ StandardInputs (IO.FP.io (Selected.s2 witnessS2)) vals ∧
      ∃ bounds st, (IO.FP.io (Selected.s2 witnessS2)).InBounds bounds vals ∧ (IO.FP.io (Selected.s2 witnessS2)).InputCells vals st := by
  classical
  let vals : (IO.FP.io (Selected.s2 witnessS2)).Inputs := fun i _=>defaultValue (IO.FP.io (Selected.s2 witnessS2)).inputs[i].dtype
  let st : State Ext :=
    {mem := fun r _=>if r="W" ∨ r="Z" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io (Selected.s2 witnessS2)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,st,?_,?_⟩
  · refine ⟨⟨Nat.one_pos,Nat.one_pos,Nat.one_pos,?_⟩,by decide,by decide,by decide,by decide⟩
    intro x y _
    change Fin 1 × Fin 1 at x y
    exact @Subsingleton.elim (Fin 1 × Fin 1) inferInstance x y
  · intro i j _
    change Fin 4 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 4 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 4 at i; fin_cases i
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
#axiomsClean legal_inputsS2

private def witnessDequant32 : Candidate.D32.Parameters := ⟨"W","S","Z","O",1,1,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputsDequant32 :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (Selected.dequant32 witnessDequant32)).Inputs,
      IO.FP.admissible (Selected.dequant32 witnessDequant32) vals ∧ StandardInputs (IO.FP.io (Selected.dequant32 witnessDequant32)) vals ∧
      ∃ bounds st, (IO.FP.io (Selected.dequant32 witnessDequant32)).InBounds bounds vals ∧ (IO.FP.io (Selected.dequant32 witnessDequant32)).InputCells vals st := by
  classical
  let vals : (IO.FP.io (Selected.dequant32 witnessDequant32)).Inputs := fun i _=>defaultValue (IO.FP.io (Selected.dequant32 witnessDequant32)).inputs[i].dtype
  let st : State Ext :=
    {mem := fun r _=>if r="W" ∨ r="Z" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io (Selected.dequant32 witnessDequant32)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,st,?_,?_⟩
  · refine ⟨⟨Nat.one_pos,Nat.one_pos,Nat.one_pos,?_⟩,by decide,by decide,by decide⟩
    intro x y _
    change Fin 1 × Fin 1 at x y
    exact @Subsingleton.elim (Fin 1 × Fin 1) inferInstance x y
  · intro i j _
    change Fin 3 at i; fin_cases i
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
#axiomsClean legal_inputsDequant32

private def witnessDequant16 : Candidate.D16.Parameters := ⟨"W","S","Z","O",1,1,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputsDequant16 :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (Selected.dequant16 witnessDequant16)).Inputs,
      IO.FP.admissible (Selected.dequant16 witnessDequant16) vals ∧ StandardInputs (IO.FP.io (Selected.dequant16 witnessDequant16)) vals ∧
      ∃ bounds st, (IO.FP.io (Selected.dequant16 witnessDequant16)).InBounds bounds vals ∧ (IO.FP.io (Selected.dequant16 witnessDequant16)).InputCells vals st := by
  classical
  let vals : (IO.FP.io (Selected.dequant16 witnessDequant16)).Inputs := fun i _=>defaultValue (IO.FP.io (Selected.dequant16 witnessDequant16)).inputs[i].dtype
  let st : State Ext :=
    {mem := fun r _=>if r="W" ∨ r="Z" then Cell.mk .int 0 else Cell.mk .fp16 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io (Selected.dequant16 witnessDequant16)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,st,?_,?_⟩
  · refine ⟨⟨Nat.one_pos,Nat.one_pos,Nat.one_pos,?_⟩,by decide,by decide,by decide⟩
    intro x y _
    change Fin 1 × Fin 1 at x y
    exact @Subsingleton.elim (Fin 1 × Fin 1) inferInstance x y
  · intro i j _
    change Fin 3 at i; fin_cases i
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
    · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; rfl
#axiomsClean legal_inputsDequant16

end
end VeriTile.Bench.Repairs.MatmulDequantize.RoundedFP
