import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedPrefixSteps
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedPostSteps
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedMixedModel
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedSafetyParts
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed FP.Structural.Safety AddressBounds
noncomputable section
set_option maxRecDepth 40000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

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

private theorem loop_run_congr (A B : Algebra Ext) (idx : RegName) (start stop : Nat)
    (body : List ComputeStmt) (h : ∀ s, run A body s=run B body s) (s : State Ext) :
    loop A idx start stop body s=loop B idx start stop body s := by
  induction start using (measure (fun i : Nat=>stop-i)).wf.induction generalizing s with
  | h cur ih=>
    by_cases inside : cur<stop
    · have less : stop-(cur+1)<stop-cur := by omega
      rw [loop,loop]
      simp only [inside,if_true,h]
      cases hh : run B body (s.setReg idx .nat [] (fun _=>cur)) with
      | none=>rfl
      | some t=>exact ih (cur+1) less t
    · simp [loop,inside]

private theorem run_prefix (r : Rounding) (plans : Plans) (c : Config) :
    ∀ s,run (model r plans) (Typed.parts c).before s=run (old r plans) (Typed.parts c).before s :=
  list_run _ _ _ (fun i t=>prefix_step r plans c t i)
private theorem run_body (r : Rounding) (plans : Plans) (c : Config) :
    ∀ s,run (model r plans) (Typed.parts c).body s=run (old r plans) (Typed.parts c).body s :=
  list_run _ _ _ (fun i t=>body_step r plans c t i)
private theorem run_post (r : Rounding) (plans : Plans) (c : Config) :
    ∀ s,run (model r plans) ((Typed.parts c).after.take 17) s=run (oldStores r plans) ((Typed.parts c).after.take 17) s :=
  list_run _ _ _ (fun i t=>post_step r plans c t i)
private theorem run_stores (r : Rounding) (plans : Plans) (c : Config) :
    ∀ s,run (model r plans) ((Typed.parts c).after.drop 17) s=run (oldStores r plans) ((Typed.parts c).after.drop 17) s :=
  list_run _ _ _ (fun i t=>stores_step r plans c t i)

private theorem step_loop (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
    step (model r plans) (.forLoop "i_v" (valueBlocks c) (Typed.parts c).body) s =
      step (old r plans) (.forLoop "i_v" (valueBlocks c) (Typed.parts c).body) s := by
  rw [step.eq_5,step.eq_5]
  exact loop_run_congr _ _ _ _ _ _ (run_body r plans c) s

private theorem run_after (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
    run (model r plans) (Typed.parts c).after s=run (oldStores r plans) (Typed.parts c).after s := by
  rw [←List.take_append_drop 17 (Typed.parts c).after,run_append,run_append,run_post]
  rw [show run (model r plans) ((Typed.parts c).after.drop 17) =
    run (oldStores r plans) ((Typed.parts c).after.drop 17) from funext (run_stores r plans c)]

theorem actual_run (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
    exec (model r plans) (Whole.kernel c) s =
      some (mixedFinal (adapted r plans) (storeModel r plans) (actualDot r plans) c s) := by
  let M:=adapted r plans
  let W:=storeModel r plans
  let D:=actualDot r plans
  change run (model r plans) (Whole.kernel c).surfaceBody s=some (mixedFinal M W D c s)
  rw [Typed.source_parts,List.append_assoc,run_append,run_prefix]
  change (run (engine (withDot M D)) (Typed.parts c).before s).bind _ = _
  rw [(entry M D c s).property]
  simp only [Option.bind_some,List.singleton_append,run]
  rw [step_loop]
  change (step (engine (withDot M D)) (.forLoop "i_v" (valueBlocks c) (Typed.parts c).body)
    (entry M D c s).val).bind _ = _
  rw [loop_runs]
  simp only [Option.bind_some]
  rw [run_after]
  exact finish_runs W D c (loopState M D c s).val (loopState M D c s).property

private theorem setup_run (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
    run (model r plans) ((Whole.kernel c).surfaceBody.take 4) s =
      some (TypedSourceSafety.addressSetup (adapted r plans) (actualDot r plans) c s).val := by
  simp only [Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,List.take]
  simp [TypedSourceSafety.addressSetup,run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,Option.bind,
    numeric,natLt,bop,TileShape.axisDim,Region.cast,State.setReg]

private theorem entry_safe_actual (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) (a : CTA c)
    (bounds : RegionName→Nat) (cap : Capacity c bounds) :
    traceSafeList (model r plans) bounds (Typed.parts c).before (Typed.prepare c s a) := by
  rw [←List.take_append_drop 7 (Typed.parts c).before,traceSafeList_append]
  refine ⟨?_,fun t _=>actual_entry_suffix (model r plans) c bounds t⟩
  have split : (Typed.parts c).before.take 7=(Whole.kernel c).surfaceBody.take 4++
    (((Whole.kernel c).surfaceBody.drop 4).take 3) := rfl
  rw [split,traceSafeList_append]
  refine ⟨actual_address_setup_safe (model r plans) c bounds _,?_⟩
  intro t ht
  have eq:=Option.some.inj (ht.symm.trans (setup_run r plans c (Typed.prepare c s a)))
  subst t
  exact actual_entry_loads_safe (model r plans) (adapted r plans) (actualDot r plans) c s a bounds cap

private theorem loop_safe_actual (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) (a : CTA c)
    (n start : Nat) (current : {s : State Ext // Ready c s})
    (ctx : Context (adapted r plans) c (Typed.prepare c s a)
      (accumulated (adapted r plans) (actualDot r plans) c (Typed.prepare c s a) start) current.val)
    (bounds : RegionName→Nat) (cap : Capacity c bounds) :
    loopSafe (model r plans) bounds "i_v" start (start+n) (Typed.parts c).body current.val := by
  induction n generalizing start current with
  | zero=>rw [loopSafe_unfold];simp
  | succ n ih=>
    rw [loopSafe_unfold]
    simp only [show (1:Nat)≠0 from by decide,if_false,
      show start<start+(n+1) from by omega,if_true]
    let M:=adapted r plans
    let D:=actualDot r plans
    refine ⟨actual_body_safe (model r plans) M D c s current.val a _ ctx start bounds cap,?_⟩
    rw [run_body]
    rw [body_runs]
    have next:=body_context M D c (Typed.prepare c s a) current.val start _ ctx current.property
    simpa only [Nat.add_assoc,Nat.add_comm 1 n] using
      ih (start+1) ⟨body M D c current.val current.property start,
        body_ready M D c current.val current.property start⟩ next

private theorem after_safe_actual (r : Rounding) (plans : Plans) (c : Config) (s current : State Ext) (a : CTA c)
    (carry : Carries Ext c) (ctx : Context (storeModel r plans) c (Typed.prepare c s a) carry current)
    (bounds : RegionName→Nat) (cap : Capacity c bounds) :
    traceSafeList (model r plans) bounds (Typed.parts c).after current := by
  rw [←List.take_append_drop 17 (Typed.parts c).after,traceSafeList_append]
  let W:=storeModel r plans
  let D:=actualDot r plans
  refine ⟨actual_calculate_safe (model r plans) W D c s current a carry ctx bounds cap,?_⟩
  intro t ht
  rw [run_post] at ht
  have eq:=Option.some.inj (ht.symm.trans (contextPost W D c _ current carry ctx).property)
  subst t
  exact actual_stores_safe (model r plans) W D c s _ a carry (contextPost_context W D c _ current carry ctx) bounds cap

theorem actual_safe (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) (a : CTA c)
    (bounds : RegionName→Nat) (cap : Capacity c bounds) :
    TraceSafe (model r plans) bounds (Whole.kernel c) (Typed.prepare c s a) := by
  let M:=adapted r plans
  let W:=storeModel r plans
  let D:=actualDot r plans
  let initial:=Typed.prepare c s a
  change traceSafeList (model r plans) bounds (Whole.kernel c).surfaceBody initial
  rw [Typed.source_parts,List.append_assoc,traceSafeList_append]
  refine ⟨entry_safe_actual r plans c s a bounds cap,?_⟩
  intro t ht
  rw [run_prefix] at ht
  have eq:=Option.some.inj (ht.symm.trans (entry M D c initial).property)
  subst t
  rw [List.singleton_append,traceSafeList_cons]
  constructor
  · rw [stepSafe_unfold]
    change loopSafe (model r plans) bounds "i_v" 0 (valueBlocks c) (Typed.parts c).body (entry M D c initial).val
    simpa only [Nat.zero_add] using loop_safe_actual r plans c s a (valueBlocks c) 0
      ⟨(entry M D c initial).val,entry_ready M D c initial⟩ (entry_context M D c initial) bounds cap
  · intro u hu
    rw [step_loop] at hu
    have equal:=Option.some.inj (hu.symm.trans (loop_runs M D c initial))
    subst u
    exact after_safe_actual r plans c s _ a _
      (context_compatible M W (round_compatible r plans) c initial _ _ (loop_context M D c initial)) bounds cap

#axiomsClean actual_run
#axiomsClean actual_safe
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
