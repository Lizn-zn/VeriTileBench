import bench.tritonbench_g.fused_rotary_embedding.Proofs.RoundedSchedule
import bench.tritonbench_g.fused_rotary_embedding.Proofs.RoundedSafety
import bench.tritonbench_g.fused_rotary_embedding.Proofs.IOBounds
import bench.tritonbench_g.fused_rotary_embedding.Proofs.IOLayout
import bench.tritonbench_g.fused_rotary_embedding.Proofs.SourcePair
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FusedRotaryEmbedding
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000

private theorem serialized (c : Config) (k : ComputeKernel) (order : List (ComputeKernel×LaunchProgram))
    (h : Serialization [launch k c] order) :
    ∃ ids : List Program,ids.Perm (programs c.shape) ∧ order=ids.map (fun i=>(k,Actual.program c i)) :=
  serialization_mapped k (programs c.shape) (Actual.program c) (fun g=>(g.pids 0,g.pids 1))
    (fun i=>by cases i; rfl) order h

private theorem grid_safe (M : Algebra Ext) (c : Config) (valid : c.Valid)
    (vals : (IO.FP.io c).Inputs) (bounds : RegionName→Nat)
    (inb : (IO.FP.io c).InBounds bounds vals)
    (ids : List Program) (legal : ∀ pid∈ids,pid∈programs c.shape)
    (initial : State Ext) (md : Source.MetadataBinding c initial.mem) :
    ScheduleSafe bounds (ids.map (Actual.job M c)) initial := by
  induction ids generalizing initial with
  | nil => trivial
  | cons pid ids ih =>
    have hp:=legal pid (by simp)
    let entry := (Actual.job M c pid).initial initial
    refine ⟨?_,?_⟩
    · apply Actual.source_safe
      apply PublicIO.bounds_mem_congr (Source.parameters c.shape) entry (Source.state pid initial.mem) rfl rfl bounds
      exact PublicIO.program_bounds M (Actual.ops M) id (fun _=>id) c valid vals bounds inb pid hp initial.mem md
    · intro t ran
      obtain ⟨u,ru,mu,mdU⟩ := Actual.program_data M c valid pid hp initial md
      have eq : t=u := Option.some.inj (ran.symm.trans ru)
      subst t
      exact ih (fun i h=>legal i (by simp [h])) u mdU

specification equivalence (c : Config) (R : Rules) : original c ≡[R] candidate c := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c) (candidate c) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  let ko := Source.decoding_fused_rotary_embedding_kernel (Source.parameters c.shape)
  let kc := Source.decoding_fused_rotary_embedding_kernel_sharedKernel (Source.parameters c.shape)
  obtain ⟨l,lp,le⟩ := serialized c ko (xs vals) (hxs vals)
  obtain ⟨u,up,ue⟩ := serialized c kc (ys vals) (hys vals)
  have valid := dom.1.1
  have binding : (PublicIO.io M (Actual.ops M) id (fun _=>id) c).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have md := PublicIO.binding_metadata M (Actual.ops M) id (fun _=>id) c valid vals dom.1.2 initial binding
  have ls : runsOn (xs vals) M=l.map (Actual.job M c) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,Actual.job,ko]
  have us : runsOn (ys vals) M=u.map (fun i=>(Actual.program c i).on kc M) := by
    rw [ue]; simp [runsOn,List.map_map,Function.comp_def]
  have safe (ids : List Program) (pr : ids.Perm (programs c.shape)) :=
    grid_safe M c valid vals bounds inb ids (fun i h=>pr.mem_iff.mp h) initial md
  have run (ids : List Program) (pr : ids.Perm (programs c.shape)) :=
    Actual.complete M c valid ids (fun i h=>pr.mem_iff.mp h)
      ((List.Perm.nodup_iff (pr.flatMap_right (programWork c.shape))).mpr (by rw [←schedule_flat];exact schedule_nodup c.shape)) initial md
  obtain ⟨a,ha,fa,ra⟩:=run l lp
  obtain ⟨b,hb,fb,rb⟩:=run u up
  have perm := (lp.trans up.symm).flatMap_right (programWork c.shape)
  have same : a.mem=b.mem := by
    funext reg o
    classical
    by_cases hit : ∃ w∈l.flatMap (programWork c.shape),Actual.writes c w reg o
    · obtain ⟨w,hw,reg,off|off⟩:=hit
      · subst reg o; rw [ra w hw Bool.false,rb w (perm.mem_iff.mp hw) Bool.false]
      · subst reg o; rw [ra w hw Bool.true,rb w (perm.mem_iff.mp hw) Bool.true]
    · rw [fa reg o (fun w hw h=>hit ⟨w,hw,h⟩),fb reg o (fun w hw h=>hit ⟨w,perm.mem_iff.mpr hw,h⟩)]
  have frame : (IO.FP.io c).Frame vals initial a := by
    intro r o outside
    apply fa
    intro w hw hit
    obtain ⟨pid,hpid,hm⟩:=List.mem_flatMap.mp hw
    have act := Actual.work_active c pid (lp.mem_iff.mp hpid) w hm
    have miss := PublicIO.outside_footprint M (Actual.ops M) id (fun _=>id) c vals r o outside
    apply miss
    rw [hit.1,Source.decoded_output]
    apply writes_footprint c valid w act
    exact ⟨rfl,hit.2⟩
  have con := schedule_congruence (Actual.job M c) (fun i=>(Actual.program c i).on kc M)
    (fun i s=>SourcePair.source_exec M (Source.parameters c.shape) ((Actual.job M c i).initial s))
    (fun i s bounds=>SourcePair.source_safe M (Source.parameters c.shape) ((Actual.job M c i).initial s) bounds) u initial
  refine ⟨?_,?_,a,b,?_,?_,?_,frame,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact safe l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [us]; exact (con.2 bounds).mp (safe u up)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [us]; exact con.1.symm.trans hb
  · intro o j active; rw [same]; rfl
  · intro r o outside; rw [←same]; exact frame r o outside

private def witnessConfig : Config :=
  ⟨⟨1,1,1,2,1,1,1,1,1,2,Bool.false⟩,⟨fun _=>1, fun _=>0⟩⟩

private def witnessVals : (IO.FP.io witnessConfig).Inputs := fun i =>
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => fun _=>.fin 0
  | ⟨5,_⟩ => fun _=>(1 : Int)
  | ⟨6,_⟩ => fun _=>(0 : Int)
  | ⟨n+7,h⟩ => False.elim (by simp [IO.FP.io,PublicIO.inputChannels] at h)

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessConfig).Inputs,
      IO.FP.admissible witnessConfig vals ∧ StandardInputs (IO.FP.io witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io witnessConfig).InBounds bounds vals ∧
        (IO.FP.io witnessConfig).InputCells vals s := by
  let io := IO.FP.io witnessConfig
  let vals := witnessVals
  let s : State Ext :=
    { mem := fun r _=>if r="context_lengths" then Cell.mk .int 1 else
        if r="BLOCK_TABLES" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs:=fun _ _ _=>none
      pids:=fun _=>0
      numPids:=fun _=>1
      undef:=fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor
    · constructor
      · constructor <;> decide
      · intro t ht; norm_num [witnessConfig,Config.past,Config.block]
      · intro t ht; norm_num [witnessConfig,Config.past,Config.block]
      · intro t ht; norm_num [witnessConfig,Config.past,Config.block]
      · intro t ht; norm_num [witnessConfig,Config.past,Config.block]
      · intro t ht; norm_num [witnessConfig,Config.past,Config.block]
      · intro t ht u hu _ _
        change t<1 at ht
        change u<1 at hu
        omega
    · constructor
      · intro i; simp [vals,witnessVals,witnessConfig]
      · intro t ht h; simp [vals,witnessVals,witnessConfig,Config.block]
  · intro i j active; change Fin 7 at i; fin_cases i
    all_goals first | exact ⟨0,rfl,by norm_num [standardBound]⟩ | trivial
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 7 at i; fin_cases i
      all_goals rcases j with ⟨f,u⟩
      all_goals fin_cases f <;> cases u <;> decide
    · intro i j active; change Fin 3 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × Fin 2 × PUnit at j
      all_goals rcases j with ⟨a,b,d,u⟩
      all_goals fin_cases a <;> fin_cases b <;> fin_cases d <;> cases u <;> decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 7 at i; fin_cases i <;> try rfl
    all_goals simp [s,vals,witnessVals,IO.FP.io,witnessConfig,mapValue]

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP
