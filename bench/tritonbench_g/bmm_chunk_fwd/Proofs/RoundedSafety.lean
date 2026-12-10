import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedSafetyParts
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedConnection

namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface RoundedExt FPSuccess SourcePointers BmmIO.Native.SourceSafety
noncomputable section
open Classical
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false


theorem actual_iterations_safe (r : Rounding) (plans : Plans) (h : Host.Call) (c : Host.Config)
    (d : Coordinates) (cur : Nat) (bounds : RegionName → Nat) (s : State Ext)
    (hs : StateAt h c d cur s) (hbounds : Bounds h c d bounds)
    (ha : h.aStorage=.fp32) (hb : h.bStorage=.fp32) :
    Safety.rangeIntSafe (model r plans) bounds "k" cur (Host.cdiv h.shape.K c.K) 1 (parts h c).body s := by
  by_cases less : cur < Host.cdiv h.shape.K c.K
  · obtain ⟨mid,hm,hr,hmem⟩ := SourcePointers.body (actualOps r plans) h c d cur s hs ha hb
    rw [←body_match r plans h c ha hb] at hm
    rw [Safety.rangeIntSafe_unfold,if_neg (by decide),if_pos (by exact_mod_cast less),hm]
    refine ⟨actual_body_safe r plans h c d cur bounds s hs (hbounds.a cur less) (hbounds.b cur less) ha hb,
      ?_⟩
    simpa only [Int.natCast_add,Int.natCast_one] using
      actual_iterations_safe r plans h c d (cur+1) bounds mid hr hbounds ha hb
  · rw [Safety.rangeIntSafe_unfold,if_neg (by decide),if_neg (by exact_mod_cast less)]
    trivial
termination_by Host.cdiv h.shape.K c.K-cur

/-- The actual source trace is safe at each intermediate state returned by the
already-proved source phases. No hypothetical execution is substituted. -/
theorem actual_program_safe (r : Rounding) (plans : Plans) (h : Host.Call) (c : Host.Config)
    (bounds : RegionName → Nat) (s : State Ext)
    (hbounds : NativeReference.activeBlock h c (NativeReference.coordinatesFor h c s.pids)=Bool.true →
      Bounds h c (NativeReference.coordinatesFor h c s.pids) bounds)
    (ha : h.aStorage=.fp32) (hb : h.bStorage=.fp32) :
    TraceSafe (model r plans) bounds (Kernels.source h c) s := by
  let d := NativeReference.coordinatesFor h c s.pids
  obtain ⟨entry,hpre,hbase,hmem,hactive,hcontrols⟩ := FPSuccess.prologue (actualOps r plans) h c s
  rw [←condition_match r plans h c ha hb] at hactive
  rw [←prefix_match r plans h c ha hb] at hpre
  have controls : SourcePointers.Controls d entry := hcontrols
  change Safety.traceSafeList (model r plans) bounds (Kernels.source h c).surfaceBody s
  rw [source_split,Safety.traceSafeList_append]
  refine ⟨actual_prologue_safe r plans h c bounds s ha hb,?_⟩
  intro entry' runEntry
  have same : entry'=entry := Option.some.inj (runEntry.symm.trans hpre)
  subst entry'
  apply Safety.traceSafeList_cons_intro
  · rw [Safety.stepSafe]
    constructor
    · cases causal : h.causal <;>
        simp [branch,Kernels.source,Host.Call.kernel,ha,hb,TypedSource.specialize,VeriTile.Bench.Repairs.BmmChunkFwd.Kernels.mainSource,VeriTile.Bench.Repairs.BmmChunkFwd._bmm_chunk_fwd_kernel_repairedKernel,causal,
          Source.conditional?,Source.signedRange?,ComputeKernel.surfaceBody,Safety.safeOp.eq_def]
    · rw [hactive]
      cases act : FPSuccess.active h c s
      · trivial
      · have bounded := hbounds (show NativeReference.activeBlock h c d=Bool.true from act)
        obtain ⟨prepared,hsetup,hstate,hm0⟩ := SourcePointers.setup (actualOps r plans) h c d entry controls ha hb
        obtain ⟨terminal,hrange,hterminal,hm1⟩ := SourcePointers.iterations (actualOps r plans) h c d
          0 (Host.cdiv h.shape.K c.K) (Nat.zero_le _) prepared hstate ha hb
        rw [←setup_match r plans h c ha hb] at hsetup
        rw [←loop_match r plans h c ha hb] at hrange
        have hs : evalOp (model r plans) none (parts h c).start prepared=some (fun _=>(0 : Int)) := by
          simp only [parts,branch,Kernels.source,Host.Call.kernel,ha,hb,TypedSource.specialize]; rfl
        have he : evalOp (model r plans) none (parts h c).stop prepared=some (fun _=>(Host.cdiv h.shape.K c.K : Int)) := by
          have bound_source : (parts h c).stop =
              Op.truncDiv .nil (.add .int .nil (.castNatToInt (.constNat h.shape.K))
                (.sub .int .nil (.constInt (Int.ofNat c.K)) (.constInt 1)))
                (.constInt (Int.ofNat c.K)) := by
            cases ha : h.aStorage <;> cases hb : h.bStorage <;>
              simp only [parts,branch,Kernels.source,Host.Call.kernel,ha,hb,TypedSource.specialize] <;> rfl
          rw [bound_source,FP.Structural.eval_truncDiv]
          simp [FP.Structural.evalOp_unfold,FP.Structural.numeric,FP.Structural.bop,
            Option.bind,ControlArithmetic.cdiv_signed_int,Host.cdiv]
          funext i
          exact ControlArithmetic.cdiv_signed_int h.shape.K c.K
        have hd : evalOp (model r plans) none (parts h c).stride prepared=some (fun _=>(1 : Nat)) := by
          simp only [parts,branch,Kernels.source,Host.Call.kernel,ha,hb,TypedSource.specialize]; rfl
        have hloop : step (model r plans)
            (.forRangeInt "k" (parts h c).start (parts h c).stop (parts h c).stride (parts h c).body)
            prepared=some terminal := by
          simpa only [step,hs,he,hd,Option.bind_some] using hrange
        change Safety.traceSafeList (model r plans) bounds (branch h c).yes entry
        rw [branch_split,List.append_assoc,Safety.traceSafeList_append]
        refine ⟨actual_setup_safe r plans h c d bounds entry controls ha hb,?_⟩
        intro prepared' runPrepared
        have same : prepared'=prepared := Option.some.inj (runPrepared.symm.trans hsetup)
        subst prepared'
        apply Safety.traceSafeList_cons_of_step (t:=terminal) (executed:=hloop)
        · rw [Safety.stepSafe,hs,he,hd]
          refine ⟨?_,?_,?_,actual_iterations_safe r plans h c d 0 bounds prepared hstate bounded ha hb⟩
          all_goals
            cases causal : h.causal <;>
              simp [parts,branch,Kernels.source,Host.Call.kernel,ha,hb,TypedSource.specialize,VeriTile.Bench.Repairs.BmmChunkFwd.Kernels.mainSource,VeriTile.Bench.Repairs.BmmChunkFwd._bmm_chunk_fwd_kernel_repairedKernel,causal,
                Source.conditional?,Source.signedRange?,ComputeKernel.surfaceBody,Safety.safeOp.eq_def]
        · exact actual_epilogue_safe r plans h c d _ bounds terminal hterminal bounded.rowSeq bounded.colSeq bounded.out ha hb
  · intro final _
    exact Safety.traceSafeList_nil _ _ final

#axiomsClean actual_iterations_safe
#axiomsClean actual_program_safe
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
