import bench.tritonbench_g.attention_kernel.Proofs.RoundedBodySafety
import bench.tritonbench_g.attention_kernel.Proofs.RoundedPrefixSteps
import bench.tritonbench_g.attention_kernel.Proofs.RoundedTailSteps
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 36000

private abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))

private theorem list_run (A B : Algebra Ext) (code : List ComputeStmt)
    (steps : ∀ i : Fin code.length,∀ s,step A code[i] s=step B code[i] s) :
    ∀ s,run A code s=run B code s := by
  have h : ∀ st∈code,∀ s,step A st s=step B st s := by
    intro st hs s
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hs
    exact steps ⟨i,hi⟩ s
  clear steps
  induction code with
  | nil=>intro s; simp [run]
  | cons st rest ih=>
    intro s
    simp only [run,h st (List.mem_cons_self) s]
    cases hs : step B st s
    · rfl
    · exact ih (fun x hx=>h x (List.mem_cons_of_mem _ hx)) _

theorem source_run_with_slots (r : Rounding) (slots : CastSlots r) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (Source.kernel p) s=exec (old r plans) (Source.kernel p) s := by
  have hp := list_run (model r plans) (old r plans) (Source.parts p).before
    (fun i t=>before_steps r slots plans p t i)
  have ht := list_run (model r plans) (old r plans) (Source.parts p).after
    (fun i t=>after_steps r slots plans p t i)
  have body : BackendCongruent (model r plans) (old r plans) [Source.sourceLoop p] := by
    unfold Source.sourceLoop
    apply dynamic_range_backend_congruence
    · exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_steps r plans p t i) (fun i t b=>original_safe_steps r plans p t b i)
    · intro t; simp [evalOp_unfold]
    · intro b t; simp [Safety.safeOp_unfold]
  change run (model r plans) (Source.kernel p).surfaceBody s=run (old r plans) (Source.kernel p).surfaceBody s
  have hbfun : run (model r plans) [Source.sourceLoop p] = run (old r plans) [Source.sourceLoop p] :=
    funext fun t=>(body t).1
  have htfun : run (model r plans) (Source.parts p).after = run (old r plans) (Source.parts p).after :=
    funext ht
  rw [Source.source_body,run_append,run_append,run_append,run_append,hp,hbfun,htfun]

#axiomsClean source_run_with_slots
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
