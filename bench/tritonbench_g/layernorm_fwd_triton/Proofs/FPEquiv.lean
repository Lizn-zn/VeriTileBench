import bench.tritonbench_g.layernorm_fwd_triton.FPEquiv
import bench.tritonbench_g.layernorm_fwd_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchInjective
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LayernormFwdTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Address
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
private def prog (shape : Shape) (st : Strides) (eps : Ext) (row : Row shape) : LaunchProgram :=
  programOf (KernelPublicIO.invocation Exact.back shape st eps row) (KernelPublicIO.invocation Exact.back shape st eps row).arguments
private theorem serialized (shape : Shape) (st : Strides) (eps : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k ((Source.programs shape).map (KernelPublicIO.invocation Exact.back shape st eps))] order) :
    ∃ ids : List (Row shape), ids.Perm (Source.programs shape) ∧ order=ids.map (fun i => (k,prog shape st eps i)) := by
  refine serialization_mapped_injective k (Source.programs shape) (prog shape st eps) ?_ order ?_
  · intro a b eq
    have e0 := congrArg (fun g : LaunchProgram=>g.pids 0) eq
    have e1 := congrArg (fun g : LaunchProgram=>g.pids 1) eq
    apply Prod.ext
    · apply Fin.ext; simpa [prog,programOf,KernelPublicIO.invocation] using e0
    · apply Fin.ext; simpa [prog,programOf,KernelPublicIO.invocation] using e1
  · simpa [KernelLaunch.ofInvocations,prog,List.map_map] using h

specification equivalence (shape : Shape) (st : Strides) (eps : Ext) (R : Rules) : original shape st eps ≡[R] candidate shape st eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original shape st eps) (candidate shape st eps) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized shape st eps (Source.kernel (Source.parameters st shape.columns)) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized shape st eps (Source.candidateKernel (Source.parameters st shape.columns)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (KernelPublicIO.invocation M shape st eps) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,KernelPublicIO.invocation]
  have rs : runsOn (ys vals) M=r.map (PairIO.candidateInvocation M shape st eps) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.candidateInvocation,KernelPublicIO.invocation]
  have hx : ∀ row : Row shape, ∀ j : Fin shape.columns, xOffset st row j.val<bounds "X" := fun row j=>bounded.2.1 (0 : Fin 2) (row.1,row.2,j,()) trivial
  have hw : ∀ row : Row shape, ∀ j : Fin shape.columns, wOffset st row j.val<bounds "W" := fun row j=>bounded.2.1 (1 : Fin 2) (row.1,row.2,j,()) trivial
  have hy : ∀ row : Row shape, ∀ j : Fin shape.columns, yOffset st row j.val<bounds "Y" := fun row j=>bounded.2.2.1 (0 : Fin 1) (row.1,row.2,j,()) trivial
  obtain ⟨a,ha,ea⟩ := KernelGrid.rows_complete M dom.1 eps l initial
  obtain ⟨b0,hb0,eb⟩ := KernelGrid.rows_complete M dom.1 eps r initial
  have ha' := (KernelPublicIO.schedule_run M shape st eps l initial).trans ha
  have hb' := (KernelPublicIO.schedule_run M shape st eps r initial).trans hb0
  obtain ⟨b,hb,mem,undef⟩ := PairIO.schedule_transport M shape st eps r initial initial b0 rfl rfl hb'
  have frame (t : State Ext) (rows : List (Row shape)) (h : KernelGrid.Effect M st eps rows initial t) : (IO.FP.io shape st eps).Frame vals initial t := by
    intro reg off outside
    apply h.frame
    by_cases eq : reg="Y"
    · right
      intro row _ col same
      exact (outside.1 (0 : Fin 1) (row.1,row.2,col,()) trivial).elim (fun hn=>hn eq) (fun hn=>hn same)
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l ea,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact KernelPublicIO.schedule_safe M shape st eps l initial bounds hx hw hy
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact PairIO.candidate_safe M shape st eps r initial bounds hx hw hy
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha'
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact hb
  · intro o j _; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem "Y" (yOffset st (KernelPublicIO.rowOf shape j) j.2.2.1.val)) = mapCell id (b.mem "Y" (yOffset st (KernelPublicIO.rowOf shape j) j.2.2.1.val))
    rw [mem,ea.output _ (lp.mem_iff.mpr (KernelGrid.mem_programs _)) _,eb.output _ (rp.mem_iff.mpr (KernelGrid.mem_programs _)) _]
  · intro reg off outside; rw [mem]; exact frame b0 r eb reg off outside

private def witnessShape : Shape := ⟨1,1,1⟩
private def witnessStrides : Strides := ⟨1,1,1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessShape witnessStrides (.fin 0)).Inputs,
      IO.FP.admissible witnessShape witnessStrides (.fin 0) vals ∧ StandardInputs (IO.FP.io witnessShape witnessStrides (.fin 0)) vals ∧
      ∃ bounds s, (IO.FP.io witnessShape witnessStrides (.fin 0)).InBounds bounds vals ∧ (IO.FP.io witnessShape witnessStrides (.fin 0)).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessShape witnessStrides (.fin 0)).Inputs := fun i _ => defaultValue (IO.FP.io witnessShape witnessStrides (.fin 0)).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessShape witnessStrides (.fin 0)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · intro a b _; exact (show ∀ (a b : (Fin 1 × Fin 1) × Fin 1), a=b from fun a b=>Subsingleton.elim a b) a b
  · intro i j _; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i <;> change Fin 1 × Fin 1 × Fin 1 × PUnit at j <;> have eq : j=(0,0,0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.LayernormFwdTriton.RoundedFP
