import bench.tritonbench_g.bmm_chunk_bwd.FPEquiv
import bench.tritonbench_g.bmm_chunk_bwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkBwd
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def source (v : Bool) (h : HostCall) (c : Tuning) :=
  if v then Kernels.indexCommuted h c else Kernels.fp32Source h c
private def headIndex (v : Bool) (h : HostCall) : ComputeStmt :=
  .assign .int [] "pid_h" (.alg (.sub .int .nil (.ref .int [] "pid_ch")
    (if v then .mul .int .nil (.castNatToInt (.constNat h.groupCount)) (.ref .int [] "pid_c")
     else .mul .int .nil (.ref .int [] "pid_c") (.castNatToInt (.constNat h.groupCount)))))
private theorem split_source (v : Bool) (h : HostCall) (c : Tuning) :
    (source v h c).surfaceBody = (source Bool.false h c).surfaceBody.take 24 ++
      headIndex v h :: (source Bool.false h c).surfaceBody.drop 25 := by
  cases v <;> rfl
private theorem index_run (M : Algebra Ext) (h : HostCall) (s : State Ext) :
    step M (headIndex Bool.false h) s=step M (headIndex Bool.true h) s := by
  cases hp : s.regs .int [] "pid_ch" <;> cases hc : s.regs .int [] "pid_c" <;>
    simp [headIndex,step,evalExpr,evalOp_unfold,hp,hc,numeric,Option.bind]
  congr 1
  funext i
  simp [FP.Structural.bop,Int.mul_comm]

theorem same_source (M : Algebra Ext) (h : HostCall) (c : Tuning) (s : State Ext) :
    exec M (source Bool.false h c) s=exec M (source Bool.true h c) s ∧
    ∀ b,TraceSafe M b (source Bool.false h c) s ↔ TraceSafe M b (source Bool.true h c) s := by
  constructor
  · change run M (source Bool.false h c).surfaceBody s=run M (source Bool.true h c).surfaceBody s
    conv_lhs => rw [split_source Bool.false h c]
    conv_rhs => rw [split_source Bool.true h c]
    rw [run_append,run_append]
    simp only [run,index_run]
  · intro b
    change Safety.traceSafeList M b (source Bool.false h c).surfaceBody s ↔ Safety.traceSafeList M b (source Bool.true h c).surfaceBody s
    conv_lhs => rw [split_source Bool.false h c]
    conv_rhs => rw [split_source Bool.true h c]
    rw [Safety.traceSafeList_append,Safety.traceSafeList_append]
    have safe (s : State Ext) : Safety.stepSafe M b (headIndex Bool.false h) s ↔ Safety.stepSafe M b (headIndex Bool.true h) s := by
      simp [headIndex,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]
    simp only [Safety.traceSafeList_cons,index_run,safe]

theorem no_strong_refutation (h : HostCall) (choice : Fin 9) :
    ¬ ((original h choice).pair (candidate h choice)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let c := tuning choice
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys := ps.map fun p=>(source Bool.true h c,p)
  have hy : Serialization ((candidate h choice).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    exact ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on (source Bool.false h c) (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on (source Bool.true h c) (RoundedKernelPair.backend r plans))
      (fun p t=>(same_source _ h c ((p.on (source Bool.false h c) (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun p t b=>(same_source _ h c ((p.on (source Bool.false h c) (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

theorem input_channel_dtype (h : HostCall) (c : Tuning) (i : Fin (IO.FP.io h c).inputs.length)
    (hi : i.val<2) : (IO.FP.io h c).inputs[i].dtype=.fp32 := by
  unfold IO.FP.io ofAlgorithmAt ofAlgorithm
  rw [Algorithm.get_ofFn]
  simp [Algorithm.input,Algorithm.dtype,PublicIO.memory,show i.val≠2 by omega]

theorem public_input_reads_default (h : HostCall) (c : Tuning) (vals : (IO.FP.io h c).Inputs)
    (s : State Ext) (cells : (IO.FP.io h c).InputCells vals s)
    (i : Fin (IO.FP.io h c).inputs.length) (hi : i.val<2)
    (j : TileIndex ((IO.FP.io h c).inputs[i]).shape) (active : (IO.FP.io h c).inputMask i vals j) :
    (s.mem (IO.FP.io h c).inputs[i].buf ((IO.FP.io h c).read i vals j)).read .real = defaultValue .real := by
  rw [cells i j active]
  simp only [Cell.read]
  split
  · rename_i hh
    have e:=input_channel_dtype h c i hi
    rw [hh] at e
    contradiction
  · rfl

private def loopBody (v : Bool) (h : HostCall) (c : Tuning) : List ComputeStmt :=
  match ((source v h c).surfaceBody[37]? : Option ComputeStmt) with
  | some (ComputeStmt.forRangeInt _ _ _ _ code) => code
  | _ => []

/-- The two actual contraction-load statements read the `.fp32` compute
operation, whose Structural interpreter reads a `.real` cell. -/
theorem contraction_loads (v : Bool) (h : HostCall) (c : Tuning) :
    (∃ dm : MemAccess .real [c.BM,c.BCS], ∃ mask : MaskOpt .real [c.BM,c.BCS],
      (loopBody v h c)[0]? = some (ComputeStmt.assign .real [c.BM,c.BCS] "__veritile_load_0"
        (.compute (.load .fp32 dm mask)))) ∧
    (∃ am : MemAccess .real [c.BCS,c.BN], ∃ mask : MaskOpt .real [c.BCS,c.BN],
      (loopBody v h c)[2]? = some (ComputeStmt.assign .real [c.BCS,c.BN] "__veritile_load_1"
        (.compute (.load .fp32 am mask)))) := by
  cases v
  all_goals exact ⟨⟨_,_,rfl⟩,⟨_,_,rfl⟩⟩

theorem actual_load_uses_real_cells (M : Algebra Ext) {shape : TileShape}
    (mem : MemAccess .real shape) (mask : MaskOpt .real shape) (s : State Ext) :
    evalComputeOp M (.load .fp32 mem mask) s = (do
      let v ← evalOp M (some .fp32) (.load .real mem mask) s
      return fun i=>M.fp32Load (v i)) := rfl

#axiomsClean same_source
#axiomsClean no_strong_refutation
#axiomsClean input_channel_dtype
#axiomsClean public_input_reads_default
#axiomsClean contraction_loads
#axiomsClean actual_load_uses_real_cells
end
end VeriTile.Bench.Repairs.BmmChunkBwd.RoundedFP
