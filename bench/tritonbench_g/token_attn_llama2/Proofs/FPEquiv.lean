import bench.tritonbench_g.token_attn_llama2.FPEquiv
import bench.tritonbench_g.token_attn_llama2.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.TokenAttnLlama2GridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole KernelNative
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
private def prog (c : Call) (j : Whole.Program) : LaunchProgram := programOf (Interface.invocation (fun _=>Exact.back) c (hostScale c.dim) j)
private theorem serialized (c : Call) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs c)] order) :
    ∃ ids' : List Whole.Program, ids'.Perm (programs c.grid) ∧ order=ids'.map (fun i => (k,prog c i)) := by
  exact serialization_mapped k (programs c.grid) (prog c) (fun g => (g.pids 0,g.pids 1,g.pids 2))
    (fun i => by rcases i with ⟨b,h,n⟩; simp [prog,programOf,Interface.invocation,ids]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

specification equivalence (c : Call) (m : Metadata c) (R : Rules) : original c m ≡[R] candidate c m := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c m) (candidate c m) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  let scale := hostScale c.dim
  obtain ⟨l,lp,le⟩ := serialized c (source (c.parameters scale)) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized c (reuseSource (c.parameters scale)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (Interface.invocation (fun _=>M) c scale) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation,scale]
  have rs : runsOn (ys vals) M=r.map (Interface.reuseInvocation (fun _=>M) c scale) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Interface.invocation,Interface.reuseInvocation,scale]
  let encode : RegionName → Nat → Ext → Ext := fun _ _ x=>x
  let formula := fun x => Interface.result (Reference.score (fun _=>M) encode c m scale x)
  have il : (Interface.io (fun _=>M) c m scale l encode id).InputBinding vals initial := by
    exact ProgramIO.InputCells.toInputBinding cells
  have ir : (Interface.io (fun _=>M) c m scale r encode id).InputBinding vals initial := il
  obtain ⟨sl,a,ha,va,fa⟩ := IOImplements.observed (fun _=>M) c m scale l lp.symm encode id dom.1.1 formula (fun _ _ _ _ _=>rfl) vals dom.1.2 bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := IOImplements.observed (fun _=>M) c m scale r rp.symm encode id dom.1.1 formula (fun _ _ _ _ _=>rfl) vals dom.1.2 bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (ReuseEquivalence.schedule_safety (fun _=>M) c scale r bounds initial).mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (ReuseEquivalence.schedule_execution (fun _=>M) c scale r initial).symm.trans hb
  · intro o j active; exact (va o j active).trans (vb o j active).symm

private def witnessCall : Call := ⟨1,1,1,16,1,1,1,16,16,1,16,16,1,1,1,1,1,16,16,1,1⟩
private def witnessMetadata : Metadata witnessCall := ⟨fun _=>0,fun _=>0,fun _=>0⟩
private theorem witness_valid : Valid witnessCall witnessMetadata := by
  constructor
  · exact Or.inl rfl
  · decide
  · decide
  · rfl
  · intro b; simp [witnessMetadata,witnessCall]
  · intro b; simp [witnessMetadata,Metadata.begin,Metadata.len,finiteRead,witnessCall]
  · intro b t ht; simp [witnessMetadata,Metadata.len,finiteRead] at ht
  · intro b hb h hh d hd; simp [witnessCall] at *; omega
  · intro row hr h hh d hd; simp [witnessCall] at *; omega
  · intro b hb w hw; simp [witnessCall] at *; omega
  · intro h hh t ht; simp [witnessCall] at *; omega
  · intro h hh h' hh' t ht t' ht' same; simp [witnessCall] at *; omega
  · intro b hb b' hb' t ht t' ht' _; simp [witnessMetadata,Metadata.len,finiteRead] at ht
  · decide

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessCall witnessMetadata).Inputs,
      IO.FP.admissible witnessCall witnessMetadata vals ∧ StandardInputs (IO.FP.io witnessCall witnessMetadata) vals ∧
      ∃ bounds s, (IO.FP.io witnessCall witnessMetadata).InBounds bounds vals ∧ (IO.FP.io witnessCall witnessMetadata).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessCall witnessMetadata).Inputs := fun i _ => defaultValue (IO.FP.io witnessCall witnessMetadata).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r="Length" ∨ r="Start" ∨ r="Loc" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessCall witnessMetadata).buffers then 16 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨witness_valid,?_⟩,?_,bounds,s,?_,?_⟩
  · exact ⟨fun _=>rfl,fun _=>rfl,fun _=>rfl⟩
  · intro i j _; change Fin 5 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · trivial
    · trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 5 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 16 × PUnit at j
        have hb := j.1.isLt; have hh := j.2.1.isLt; have hd := j.2.2.1.isLt
        change j.1.val*16+j.2.1.val*16+j.2.2.1.val*1<16
        omega
      · change Fin 1 × Fin 1 × Fin 16 × PUnit at j
        have hb := j.1.isLt; have hh := j.2.1.isLt; have hd := j.2.2.1.isLt
        change j.1.val*16+j.2.1.val*16+j.2.2.1.val*1<16
        omega
      · change Fin 1 × PUnit at j; have hb := j.1.isLt; change j.1.val<16; omega
      · change Fin 1 × PUnit at j; have hb := j.1.isLt; change j.1.val<16; omega
      · change Fin 1 × PUnit at j; have hb := j.1.isLt; change j.1.val<16; omega
    · intro i j active; change Fin 1 at i; fin_cases i
      have h : witnessMetadata.len j.1.val = 0 := by simp [witnessMetadata,Metadata.len,finiteRead]
      change j.2.2.1.val < witnessMetadata.len j.1.val at active
      rw [h] at active
      exact False.elim (Nat.not_lt_zero _ active)
    · intro i; exact i.elim0
  · intro i j _; change Fin 5 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.TokenAttnLlama2GridAxesChecked.RoundedFP
