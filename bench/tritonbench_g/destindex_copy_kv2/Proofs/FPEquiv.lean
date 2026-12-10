import bench.tritonbench_g.destindex_copy_kv2.FPEquiv
import bench.tritonbench_g.destindex_copy_kv2.Proofs.LegacyFPEquiv
import bench.tritonbench_g.destindex_copy_kv1.Proofs.FPEquiv

namespace VeriTile.Bench.Repairs.DestindexCopyKv2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private theorem source_run_eq (M : Algebra Ext) (p : Layout) (width : p.head_dim=p.BLOCK_DMODEL) (s : State Ext) :
    FP.Structural.exec M (kernel p) s = FP.Structural.exec M (DestindexCopyKv1.kernel p) s := by
  have w (i : Fin p.BLOCK_DMODEL) : i.val < p.head_dim := by rw [width]; exact i.isLt
  simp (config := {contextual := Bool.true}) [kernel, _fwd_kernel_destindex_copy_kvKernel, DestindexCopyKv1.kernel, DestindexCopyKv1._fwd_kernel_destindex_copy_kvKernel,
    ComputeKernel.surfaceBody,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,evalDeltas,Option.bind,natLt,
    ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,Region.cast,
    FP.Structural.store,TileShape.dropInsertedIndex, w, Broadcast.leftIndex, Broadcast.rightIndex]

private theorem source_safe_eq (M : Algebra Ext) (p : Layout) (width : p.head_dim=p.BLOCK_DMODEL) (s : State Ext) (bounds : RegionName → Nat) :
    TraceSafe M bounds (kernel p) s ↔ TraceSafe M bounds (DestindexCopyKv1.kernel p) s := by
  have w (i : Fin p.BLOCK_DMODEL) : i.val < p.head_dim := by rw [width]; exact i.isLt
  simp (config := {contextual := Bool.true}) [TraceSafe,kernel,_fwd_kernel_destindex_copy_kvKernel,DestindexCopyKv1.kernel,DestindexCopyKv1._fwd_kernel_destindex_copy_kvKernel,
    ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
    natLt,ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,
    Region.cast,store,TileShape.dropInsertedIndex,w,Broadcast.leftIndex,Broadcast.rightIndex]
private theorem candidate_safe_eq (M : Algebra Ext) (p : Layout) (width : p.head_dim=p.BLOCK_DMODEL) (s : State Ext) (bounds : RegionName → Nat) :
    TraceSafe M bounds (indexCommutedKernel p) s ↔ TraceSafe M bounds (DestindexCopyKv1.kernel p) s := by
  have w (i : Fin p.BLOCK_DMODEL) : i.val < p.head_dim := by rw [width]; exact i.isLt
  simp (config := {contextual := Bool.true}) [TraceSafe,indexCommutedKernel,_fwd_kernel_destindex_copy_kv_index_commutedKernel,DestindexCopyKv1.kernel,DestindexCopyKv1._fwd_kernel_destindex_copy_kvKernel,
    ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
    natLt,ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,
    Region.cast,store,TileShape.dropInsertedIndex,w,Broadcast.leftIndex,Broadcast.rightIndex,Nat.mul_comm]
private def prog (c : Config) (pid : Nat) : LaunchProgram := programOf (CopyIO.invocation Exact.back c pid)
private def inv (M : Algebra Ext) (c : Config) (k : ComputeKernel) (pid : Nat) : Invocation Ext :=
  {DestindexCopyKv1.ActualIO.invocation M c pid with kernel := k}
private theorem serialized (c : Config) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs c)] order) :
    ∃ ids : List Nat, ids.Perm (List.range c.count) ∧ order=ids.map (fun i => (k,prog c i)) := by
  exact serialization_mapped k (List.range c.count) (prog c) (fun g => g.pids 0)
    (fun i => by simp [prog,programOf,CopyIO.invocation]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)
private theorem schedules (M : Algebra Ext) (c : Config) (width : block c.dims=c.dims) (ps : List Nat) (s : State Ext) (candidateSide : Bool) :
    let k := if candidateSide then indexCommutedKernel (layout c) else kernel (layout c)
    runSchedule (ps.map (inv M c k)) s = runSchedule (ps.map (DestindexCopyKv1.ActualIO.invocation M c)) s ∧
    ∀ bounds, ScheduleSafe bounds (ps.map (inv M c k)) s ↔ ScheduleSafe bounds (ps.map (DestindexCopyKv1.ActualIO.invocation M c)) s := by
  have w : (layout c).head_dim=(layout c).BLOCK_DMODEL := width.symm
  apply schedule_congruence
  · intro pid t
    cases candidateSide
    · exact source_run_eq M (layout c) w _
    · exact (Rewrite.exec_eq M (layout c) _).symm.trans (source_run_eq M (layout c) w _)
  · intro pid t bounds
    cases candidateSide
    · exact source_safe_eq M (layout c) w _ bounds
    · exact candidate_safe_eq M (layout c) w _ bounds

specification equivalence (c : Config) (R : Rules) : original c ≡[R] candidate c := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c) (candidate c) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized c (kernel (layout c)) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized c (indexCommutedKernel (layout c)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (inv M c (kernel (layout c))) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,inv,DestindexCopyKv1.ActualIO.invocation,DestindexCopyKv1.CopyIO.invocation,CopyIO.invocation]
  have rs : runsOn (ys vals) M=r.map (inv M c (indexCommutedKernel (layout c))) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,inv,DestindexCopyKv1.ActualIO.invocation,DestindexCopyKv1.CopyIO.invocation,CopyIO.invocation]
  have read := DestindexCopyKv1.ActualIO.reads M c l vals dom.1.1 initial (ProgramIO.InputCells.toInputBinding cells)
  have unique := DestindexCopyKv1.CopyIO.destination_unique c vals dom.1.1
  have lm : ∀ p∈l,p<c.count := fun p hp => List.mem_range.mp (lp.subset hp)
  have rm : ∀ p∈r,p<c.count := fun p hp => List.mem_range.mp (rp.subset hp)
  let a := DestindexCopyKv1.ActualGrid.run M c l initial
  let b := DestindexCopyKv1.ActualGrid.run M c r initial
  have lcon := schedules M c dom.1.2 l initial Bool.false
  have rcon := schedules M c dom.1.2 r initial Bool.true
  have frame (ps : List Nat) (pm : ∀ p∈ps,p<c.count) : (IO.FP.io c).Frame vals initial (DestindexCopyKv1.ActualGrid.run M c ps initial) := by
    intro reg off outside
    by_cases hr : reg=DestindexCopyKv1.outputRegion
    · subst reg
      apply DestindexCopyKv1.ActualGrid.run_frame M c ps initial (DestindexCopyKv1.CopyIO.source c vals) (DestindexCopyKv1.CopyIO.destination c vals) read pm
      intro pid hp head dim hh hd
      have row := pm pid hp
      have h := outside.1 (0 : Fin 1) (⟨pid,row⟩,⟨head,hh⟩,⟨dim,hd⟩,()) trivial
      simpa [IO.FP.io,windows,CopyIO.copyIO,DestindexCopyKv1.CopyIO.memory,DestindexCopyKv1.CopyIO.outputChannels,DestindexCopyKv1.CopyIO.destination,row] using h
    · exact DestindexCopyKv1.ActualGrid.other_frame M c ps initial reg off hr
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lm,frame r rm⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]
    exact (lcon.2 bounds).mpr (DestindexCopyKv1.ActualIO.schedule_safe M c l vals bounds bounded initial read lm)
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact (rcon.2 bounds).mpr (DestindexCopyKv1.ActualIO.schedule_safe M c r vals bounds bounded initial read rm)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]
    exact lcon.1.trans (DestindexCopyKv1.ActualIO.schedule_run M c l initial)
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]
    exact rcon.1.trans (DestindexCopyKv1.ActualIO.schedule_run M c r initial)
  · intro o j _; change Fin 1 at o; fin_cases o
    rcases j with ⟨row,head,dim,⟨⟩⟩
    change mapCell id (a.mem DestindexCopyKv1.outputRegion (flat c (DestindexCopyKv1.CopyIO.destinationWord c vals row).toNat head.val dim.val)) = mapCell id (b.mem DestindexCopyKv1.outputRegion (flat c (DestindexCopyKv1.CopyIO.destinationWord c vals row).toNat head.val dim.val))
    have eq : (DestindexCopyKv1.CopyIO.destinationWord c vals row).toNat = DestindexCopyKv1.CopyIO.destination c vals row.val := by simp [DestindexCopyKv1.CopyIO.destination,row.isLt]
    dsimp [a,b]
    rw [eq]
    rw [DestindexCopyKv1.ActualGrid.run_read M c l initial (DestindexCopyKv1.CopyIO.source c vals) (DestindexCopyKv1.CopyIO.destination c vals) read unique lm row.val head.val dim.val (lp.mem_iff.mpr (List.mem_range.mpr row.isLt)) head.isLt dim.isLt]
    rw [DestindexCopyKv1.ActualGrid.run_read M c r initial (DestindexCopyKv1.CopyIO.source c vals) (DestindexCopyKv1.CopyIO.destination c vals) read unique rm row.val head.val dim.val (rp.mem_iff.mpr (List.mem_range.mpr row.isLt)) head.isLt dim.isLt]

private def witnessConfig : Config := ⟨1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessConfig).Inputs,
      IO.FP.admissible witnessConfig vals ∧ StandardInputs (IO.FP.io witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io witnessConfig).InBounds bounds vals ∧ (IO.FP.io witnessConfig).InputCells vals s := by
  obtain ⟨r,adm,vals,admissible,std,bounds,s,ib,ic⟩ := DestindexCopyKv1.RoundedFP.legal_inputs
  exact ⟨r,adm,vals,⟨admissible,by decide⟩,std,bounds,s,ib,ic⟩
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DestindexCopyKv2.RoundedFP
