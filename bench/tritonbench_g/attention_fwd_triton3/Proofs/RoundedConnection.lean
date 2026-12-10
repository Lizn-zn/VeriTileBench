import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedOriginalSteps
import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedCandidateSteps
import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedPrefixSteps
import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedTailSteps
namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open Host
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 36000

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

private theorem int_run_congr (A B : Algebra Ext) (idx : RegName) (start stop : Int) (stride : Nat)
    (body : List ComputeStmt) (h : ∀ s,run A body s=run B body s) (s : State Ext) :
    rangeInt A idx start stop stride body s=rangeInt B idx start stop stride body s := by
  induction start using (measure (fun i : Int=>(stop-i).toNat)).wf.induction generalizing s with
  | h cur ih=>
    by_cases zero : stride=0
    · simp [rangeInt,zero]
    by_cases inside : cur<stop
    · have less : (stop-(cur+stride:Int)).toNat < (stop-cur).toNat := by omega
      rw [rangeInt,rangeInt]
      simp only [zero,if_false,inside,if_true,h]
      cases hh : run B body (s.setReg idx .int [] (fun _=>cur)) with
      | none=>rfl
      | some t=>exact ih (cur+stride) less t
    · simp [rangeInt,zero,inside]

private def loopStmt (c : Call) (body : List ComputeStmt) : ComputeStmt :=
  .forRangeInt "__veritile_statement_jit_local_11_start_n"
    (.ref .int [] "__veritile_statement_jit_local_11_lo")
    (.ref .int [] "__veritile_statement_jit_local_11_hi") (.constNat c.BN) body
private theorem loop_match (A B : Algebra Ext) (c : Call) (body : List ComputeStmt)
    (h : ∀ s,run A body s=run B body s) (s : State Ext) :
    step A (loopStmt c body) s=step B (loopStmt c body) s := by
  simp [loopStmt,step,evalOp_unfold,Option.bind]
  cases s.regs .int [] "__veritile_statement_jit_local_11_lo" <;>
    cases s.regs .int [] "__veritile_statement_jit_local_11_hi" <;>
    simp [int_run_congr A B _ _ _ _ body h s]

private theorem original_loop (c : Call) :
    (Kernels.source c).surfaceBody=(Reference.parts c).before++
      [loopStmt c (Reference.parts c).body]++(Reference.parts c).after := rfl
private theorem candidate_loop (c : Call) :
    (Kernels.keyMaskCSE c).surfaceBody=(Reference.parts c).before++
      [loopStmt c (KeyMaskCSE.parts c).body]++(Reference.parts c).after := rfl

private theorem code_match (r : Rounding) (plans : Plans) (c : Call) (body : List ComputeStmt)
    (h : ∀ s,run (model r plans) body s=run (old r plans) body s) (s : State Ext) :
    run (model r plans) ((Reference.parts c).before++[loopStmt c body]++(Reference.parts c).after) s =
      run (old r plans) ((Reference.parts c).before++[loopStmt c body]++(Reference.parts c).after) s := by
  have hp:=list_run (model r plans) (old r plans) (Reference.parts c).before (fun i t=>prefix_steps r plans c t i)
  have ht:=list_run (model r plans) (old r plans) (Reference.parts c).after (fun i t=>tail_steps r plans c t i)
  have hb : run (model r plans) [loopStmt c body]=run (old r plans) [loopStmt c body] := by
    funext t
    simp [run,loop_match _ _ c body h t]
  have ht' : run (model r plans) (Reference.parts c).after=run (old r plans) (Reference.parts c).after := funext ht
  rw [run_append,run_append,run_append,run_append,hp,hb,ht']

theorem original_run (r : Rounding) (plans : Plans) (c : Call) (s : State Ext) :
    exec (model r plans) (Kernels.source c) s=exec (old r plans) (Kernels.source c) s := by
  change run (model r plans) (Kernels.source c).surfaceBody s=run (old r plans) (Kernels.source c).surfaceBody s
  rw [original_loop]
  exact code_match r plans c _
    (list_run _ _ _ (fun i t=>original_steps r plans c t i)) s

theorem candidate_run (r : Rounding) (plans : Plans) (c : Call) (s : State Ext) :
    exec (model r plans) (Kernels.keyMaskCSE c) s=exec (old r plans) (Kernels.keyMaskCSE c) s := by
  change run (model r plans) (Kernels.keyMaskCSE c).surfaceBody s=run (old r plans) (Kernels.keyMaskCSE c).surfaceBody s
  rw [candidate_loop]
  exact code_match r plans c _
    (list_run _ _ _ (fun i t=>candidate_steps r plans c t i)) s
#axiomsClean original_run
#axiomsClean candidate_run
end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
