import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedBodySafety
import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedHoistedSafety
import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedHoistedSteps
import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedEdges
import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedHoistedEdges
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

private abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))
private def Cong (A B : Algebra Ext) (code : List ComputeStmt) : Prop :=
  ∀ s, run A code s=run B code s ∧
    ∀ bounds,Safety.traceSafeList A bounds code s ↔ Safety.traceSafeList B bounds code s

private theorem from_steps (A B : Algebra Ext) (code : List ComputeStmt)
    (steps : ∀ i : Fin code.length, ∀ s,step A code[i] s=step B code[i] s)
    (safe : ∀ i : Fin code.length, ∀ s bounds,Safety.stepSafe A bounds code[i] s ↔ Safety.stepSafe B bounds code[i] s) : Cong A B code := by
  have hstep : ∀ st∈code,∀ s,step A st s=step B st s := by
    intro st hm s
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hm
    exact steps ⟨i,hi⟩ s
  have hsafe : ∀ st∈code,∀ s bounds,Safety.stepSafe A bounds st s ↔ Safety.stepSafe B bounds st s := by
    intro st hm s bounds
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hm
    exact safe ⟨i,hi⟩ s bounds
  clear steps safe
  induction code with
  | nil=>intro s; simp [run,Safety.traceSafeList_nil]
  | cons st rest ih=>
    have next := ih (fun st hm=>hstep st (List.mem_cons_of_mem _ hm)) (fun st hm=>hsafe st (List.mem_cons_of_mem _ hm))
    intro s
    constructor
    · simp only [run,hstep st (List.mem_cons_self) s]
      cases hs : step B st s <;> simp [Option.bind,(next _).1]
    · intro bounds
      simp only [Safety.traceSafeList_cons,hstep st (List.mem_cons_self) s,hsafe st (List.mem_cons_self) s bounds]
      exact and_congr Iff.rfl (forall_congr' fun t=>imp_congr_right fun _=>(next t).2 bounds)

private theorem append (A B : Algebra Ext) (c d : List ComputeStmt)
    (hc : Cong A B c) (hd : Cong A B d) : Cong A B (c++d) := by
  intro s
  exact append_backend_congruence A B c d
    (fun t=>(hc t).1) (fun t=>(hd t).1) (fun b t=>(hc t).2 b) (fun b t=>(hd t).2 b) s

private theorem dynamic (A B : Algebra Ext) (idx : RegName) (start stop stride : Op .nat []) (body : List ComputeStmt)
    (h : Cong A B body)
    (he : ∀ s,evalOp A none start s=evalOp B none start s ∧ evalOp A none stop s=evalOp B none stop s ∧ evalOp A none stride s=evalOp B none stride s)
    (hs : ∀ bounds s,(Safety.safeOp A none bounds s start ↔ Safety.safeOp B none bounds s start) ∧
      (Safety.safeOp A none bounds s stop ↔ Safety.safeOp B none bounds s stop) ∧
      (Safety.safeOp A none bounds s stride ↔ Safety.safeOp B none bounds s stride)) :
    Cong A B [.forRangeDyn idx start stop stride body] := by
  intro s
  have h₀:=he s
  have loops (a b d : Nat) := range_backend_congruence A B idx a b d body
    (fun t=>(h t).1) (fun bounds t=>(h t).2 bounds) s
  constructor
  · simp only [run,step,h₀.1,h₀.2.1,h₀.2.2]
    cases h1 : evalOp B none start s <;> cases h2 : evalOp B none stop s <;> cases h3 : evalOp B none stride s <;>
      simp [Option.bind,(loops _ _ _).1]
  · intro bounds
    have h₁:=hs bounds s
    simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,
      Safety.stepSafe_unfold,h₁.1,h₁.2.1,h₁.2.2,h₀.1,h₀.2.1,h₀.2.2]
    cases h1 : evalOp B none start s <;> cases h2 : evalOp B none stop s <;> cases h3 : evalOp B none stride s <;>
      simp [(loops _ _ _).2 bounds]

private theorem original_headers (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    evalOp (model r plans) none (Source.parts p).start s=evalOp (old r plans) none (Source.parts p).start s ∧
    evalOp (model r plans) none (Source.parts p).stop s=evalOp (old r plans) none (Source.parts p).stop s ∧
    evalOp (model r plans) none (Source.parts p).stride s=evalOp (old r plans) none (Source.parts p).stride s := by
  simp [Source.parts,Source.kernel,TypedSource.repaired,_attn_fwdKernel,ComputeKernel.surfaceBody,Source.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,evalOp_unfold,numeric,Option.bind]

private theorem original_headers_safe (r : Rounding) (plans : Plans) (p : Parameters) (bounds : RegionName→Nat) (s : State Ext) :
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).start ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).start) ∧
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).stop ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).stop) ∧
    (Safety.safeOp (model r plans) none bounds s (Source.parts p).stride ↔ Safety.safeOp (old r plans) none bounds s (Source.parts p).stride) := by
  simp [Source.parts,Source.kernel,TypedSource.repaired,_attn_fwdKernel,ComputeKernel.surfaceBody,Source.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,Safety.safeOp_unfold]

theorem source_congr (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (Source.kernel p) s=exec (old r plans) (Source.kernel p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (Source.kernel p) s ↔ TraceSafe (old r plans) bounds (Source.kernel p) s := by
  have h : Cong (model r plans) (old r plans) (Source.kernel p).surfaceBody := by
    rw [Source.source_body]
    apply append
    · apply append
      · exact fun t=>⟨original_prefix r plans p t,fun b=>original_prefix_safe r plans p t b⟩
      · apply dynamic
        · exact from_steps _ _ _ (fun i t=>body_steps r plans p t i) (fun i t b=>original_safe_steps r plans p t b i)
        · exact original_headers r plans p
        · exact original_headers_safe r plans p
    · exact fun t=>⟨original_tail r plans p t,fun b=>original_tail_safe r plans p t b⟩
  exact h s

#axiomsClean source_congr

private theorem hoisted_headers (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    evalOp (model r plans) none (HoistedSource.parts p).start s=evalOp (old r plans) none (HoistedSource.parts p).start s ∧
    evalOp (model r plans) none (HoistedSource.parts p).stop s=evalOp (old r plans) none (HoistedSource.parts p).stop s ∧
    evalOp (model r plans) none (HoistedSource.parts p).stride s=evalOp (old r plans) none (HoistedSource.parts p).stride s := by
  simp [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,ComputeKernel.surfaceBody,HoistedSource.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,evalOp_unfold,numeric,Option.bind]

private theorem hoisted_headers_safe (r : Rounding) (plans : Plans) (p : Parameters) (bounds : RegionName→Nat) (s : State Ext) :
    (Safety.safeOp (model r plans) none bounds s (HoistedSource.parts p).start ↔ Safety.safeOp (old r plans) none bounds s (HoistedSource.parts p).start) ∧
    (Safety.safeOp (model r plans) none bounds s (HoistedSource.parts p).stop ↔ Safety.safeOp (old r plans) none bounds s (HoistedSource.parts p).stop) ∧
    (Safety.safeOp (model r plans) none bounds s (HoistedSource.parts p).stride ↔ Safety.safeOp (old r plans) none bounds s (HoistedSource.parts p).stride) := by
  simp [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,ComputeKernel.surfaceBody,HoistedSource.counter,
    Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,Safety.safeOp_unfold]

theorem hoisted_congr (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (HoistedSource.kernel p) s=exec (old r plans) (HoistedSource.kernel p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (HoistedSource.kernel p) s ↔ TraceSafe (old r plans) bounds (HoistedSource.kernel p) s := by
  have h : Cong (model r plans) (old r plans) (HoistedSource.kernel p).surfaceBody := by
    rw [HoistedSource.source_body]
    apply append
    · apply append
      · exact fun t=>⟨hoisted_prefix r plans p t,fun b=>hoisted_prefix_safe r plans p t b⟩
      · apply dynamic
        · exact from_steps _ _ _ (fun i t=>hoisted_steps r plans p t i) (fun i t b=>hoisted_safe_steps r plans p t b i)
        · exact hoisted_headers r plans p
        · exact hoisted_headers_safe r plans p
    · exact fun t=>⟨hoisted_tail r plans p t,fun b=>hoisted_tail_safe r plans p t b⟩
  exact h s

#axiomsClean hoisted_congr

end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
