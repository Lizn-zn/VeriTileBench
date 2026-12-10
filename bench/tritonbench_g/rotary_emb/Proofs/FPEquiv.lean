import bench.tritonbench_g.rotary_emb.Proofs.LegacyFPEquiv
import bench.tritonbench_g.rotary_emb.Proofs.RoundedExecution
import bench.tritonbench_g.rotary_emb.Proofs.RoundedSafety
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Typed
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

private def ports (M : Algebra Ext) : Ops Ext :=
  ⟨M.binary (some .fp32) .real .mul,M.binary (some .fp32) .real .sub,M.binary (some .fp32) .real .add⟩

theorem branch_pids (M : Algebra Ext) (p : Kernels.Layout) (s u : State Ext) (key : Bool) :
    (branch M p s key u).pids=u.pids := by
  simp [branch,VeriTile.Bench.TritonBenchG.RotaryEmbNopad.Pair.written,
    VeriTile.Bench.TritonBenchG.RotaryEmbNopad.Pair.halfScatter]

theorem original_frame (M : Algebra Ext) (shape : Shape) (s : State Ext)
    (r : RegionName) (o : Nat) (outside : Typed.Outside shape s r o) :
    (execution M (layout shape) s).val.mem r o=s.mem r o := by
  rw [execution_memory]
  let t:=branch M (layout shape) s Bool.false s
  have same := branch_pids M (layout shape) s s Bool.false
  have ps : t.pids=s.pids := same
  have ha (key : Bool) : Typed.active (layout shape) t key=Typed.active (layout shape) s key := by
    funext j
    simp only [Typed.active,Typed.token,Typed.head,ps]
  have ho (key : Bool) : Typed.offset (layout shape) t key=Typed.offset (layout shape) s key := by
    funext odd j
    simp only [Typed.offset,Typed.token,Typed.head,ps]
  have hout : Typed.Outside shape t r o := by
    intro key
    simpa only [ha,ho] using outside key
  change (branch M (layout shape) t Bool.true t).mem r o=s.mem r o
  unfold branch
  rw [VeriTile.Bench.TritonBenchG.RotaryEmbNopad.Pair.frame _ _ _ _ _ _ _ (hout Bool.true)]
  exact VeriTile.Bench.TritonBenchG.RotaryEmbNopad.Pair.frame _ _ _ _ _ _ _ (outside Bool.false)

specification equivalence (shape : Shape) (pids : Nat → Nat) (R : Rules) :
    original shape pids ≡[R] candidate shape pids := by
  apply RoundedKernelPair.of_equivalent R (p:=original shape pids) (q:=candidate shape pids) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  let a:=Kernels._rotary_kernel (Typed.layout shape)
  let z:=Candidate.optimized (Typed.layout shape)
  let g:LaunchProgram:={pids:=pids}
  have lx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
  have ly : ys=[(z,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
  rw [lx,ly]
  let M:=RoundedKernelPair.backend r plans
  let i:State Ext:={s with pids:=pids}
  have safe : TraceSafe M bounds a i := by
    apply source_trace_safe
    · intro key odd j live
      rw [RotaryIO.offset_eq]
      exact RotaryIO.payload_bounds M (ports M) shape pids vals bounds hb key odd j live
    · intro sine odd j live
      have bound := RotaryIO.coefficient_bounds M (ports M) shape pids vals bounds hb sine odd
        (j.1,0,j.2.2) live
      cases sine <;> cases odd <;>
        simpa [Typed.coefficientOffset,Typed.layout,RotaryIO.coefficientOffset,Nat.add_assoc] using bound
  let u:=execution M (layout shape) i
  have ranZ := (Candidate.execution_equiv M (layout shape) i).symm.trans u.property
  have frame : (IO.FP.io shape pids).Frame vals s u.val := by
    intro rg off outside
    exact original_frame M shape i rg off (RotaryIO.outside_typed M (ports M) shape pids vals s rg off outside)
  refine ⟨⟨safe,fun _ _=>trivial⟩,⟨candidate_trace_safe M _ _ bounds safe,fun _ _=>trivial⟩,
    u.val,u.val,?_,?_,fun _ _ _=>rfl,frame,frame⟩
  · change (FP.Structural.exec M a i).bind some=some u.val
    have e : FP.Structural.exec M a i=some u.val := u.property
    exact congrArg (fun x : Option (State Ext)=>x.bind some) e
  · change (FP.Structural.exec M z i).bind some=some u.val
    exact congrArg (fun x : Option (State Ext)=>x.bind some) ranZ

theorem legal_inputs :
    let shape : Shape := ⟨1,1,1,2,2,2,2⟩
    let pids : Nat → Nat := fun _=>0
    let io:=IO.FP.io shape pids
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : io.Inputs,
      IO.FP.admissible shape pids vals ∧ StandardInputs io vals ∧
      ∃ b s,io.InBounds b vals ∧ io.InputCells vals s := by
  let shape : Shape := ⟨1,1,1,2,2,2,2⟩
  let pids : Nat → Nat := fun _=>0
  let io:=IO.FP.io shape pids
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>.mk .real (.fin 0),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun d _ _=>defaultValue d}
  let b (rg : RegionName):=if rg∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨by decide,by decide,by decide,by decide,by decide,by decide,by decide⟩,?_,b,s,?_,?_⟩
  · intro k j act;change Fin 8 at k;fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act;change Fin 8 at k;fin_cases k
      all_goals
        simp [b,io,shape,pids,IO.FP.io,ofMemory,RotaryIO.memory,RotaryIO.inputChannels,RotaryIO.payloadOffset,RotaryIO.coefficientOffset,RotaryIO.payloadActive,RotaryIO.coefficientActive,Fin.cases,Fin.induction,Fin.induction.go] at act ⊢
        omega
    · intro k j act;change Fin 4 at k;fin_cases k
      all_goals
        simp [b,io,shape,pids,IO.FP.io,ofMemory,RotaryIO.memory,RotaryIO.outputChannels,RotaryIO.payloadOffset,RotaryIO.payloadActive,Fin.cases,Fin.induction,Fin.induction.go] at act ⊢
        omega
    · intro k;exact k.elim0
  · intro k j act;change Fin 8 at k;fin_cases k <;> rfl

#axiomsClean legal_inputs
#axiomsClean original_frame
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.RotaryEmb.RoundedFP
