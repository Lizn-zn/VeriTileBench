import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedReadStable
import bench.support.FP.Rounded.ScheduleWrites
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface SourcePointers BmmIO.Native
noncomputable section
open Classical
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

abbrev PID (p : Parameters) (c : Host.Config) := Host.PID (parameters p) c

def prg (p : Parameters) (c : Host.Config) (pid : PID p c) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=pid.toPids,numPids:=some ((parameters p).grid c).toNumPids}

def inv (M : Algebra Ext) (p : Parameters) (c : Host.Config) (pid : PID p c) : Invocation Ext :=
  (prg p c pid).on (Kernels.fp32Source (parameters p) c) M

def activeLane (p : Parameters) (c : Host.Config) (pid : PID p c) (i : TileIndex [c.M,c.N]) : Prop :=
  NativeReference.activeBlock (parameters p) c (coordinates p c pid)=Bool.true ∧
    SourceAccess.outMask (parameters p) c (coordinates p c pid) i.1 i.2.1=Bool.true

def offset (p : Parameters) (c : Host.Config) (pid : PID p c) (i : TileIndex [c.M,c.N]) : Nat :=
  outOffset (parameters p) c (coordinates p c pid) i.1 i.2.1

def writes (p : Parameters) (c : Host.Config) (pid : PID p c) (region : RegionName) (off : Nat) : Prop :=
  region=p.Out ∧ ∃ i,activeLane p c pid i ∧ off=offset p c pid i

def laneCell (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config) (pid : PID p c) (s : State Ext)
    (i : TileIndex [c.M,c.N]) : Cell Ext :=
  .mk .fp32 (output r plans (parameters p) c (coordinates p c pid) (capture (parameters p) s.mem) i)

theorem active_host (p : Parameters) (c : Host.Config) (pid : PID p c) (i : TileIndex [c.M,c.N])
    (a : activeLane p c pid i) : Host.active (parameters p) c pid i := by
  have mask : row c (coordinates p c pid) i.1 < p.shape.chunk ∧ col c (coordinates p c pid) i.2.1 < p.shape.chunk := by
    simpa [SourceAccess.outMask] using a.2
  exact ⟨a.1,mask⟩

theorem unique_lane (p : Parameters) (c : Host.Config) (pid : PID p c) (i j : TileIndex [c.M,c.N])
    (hi : activeLane p c pid i) (hj : activeLane p c pid j) (eq : offset p c pid i=offset p c pid j) : i=j := by
  apply Host.output_distinct (parameters p) c _ _ _ _ _ (active_host p c pid i hi) (active_host p c pid j hj)
  simpa only [offset,output_address] using eq

theorem unique_owner (p : Parameters) (c : Host.Config) (pid q : PID p c) (region : RegionName) (off : Nat)
    (hi : writes p c pid region off) (hj : writes p c q region off) : pid=q := by
  obtain ⟨_,i,hi,ei⟩:=hi
  obtain ⟨_,j,hj,ej⟩:=hj
  exact Host.output_owner (parameters p) c (Nat.zero_lt_of_lt i.1.isLt) (Nat.zero_lt_of_lt i.2.1.isLt)
    pid q i j (active_host p c pid i hi) (active_host p c q j hj)
    (by simpa only [offset,output_address] using ei.symm.trans ej)

theorem writes_bound (p : Parameters) (c : Host.Config) (pid : PID p c) (region : RegionName) (off : Nat)
    (hw : writes p c pid region off) : region=p.Out ∧ off<p.shape.outputSize := by
  obtain ⟨hr,i,hi,rfl⟩:=hw
  exact ⟨hr,output_address_bound p c pid hi.1 i.1 i.2.1 hi.2⟩

private theorem fold_frame {ι : Type} (l : List ι) (r : RegionName) (off : ι→Nat) (value : ι→Cell Ext)
    (mask : ι→Prop) [DecidablePred mask] (mem : RegionName→Nat→Cell Ext) (q : RegionName) (o : Nat)
    (miss : ∀ i∈l,mask i→ ¬(q=r ∧ o=off i)) :
    (l.foldl (fun m i=>if mask i then writeMemory m r (off i) (value i) else m) mem) q o=mem q o := by
  induction l generalizing mem with
  | nil=>rfl
  | cons i is ih=>
    rw [List.foldl_cons,ih _ (fun j hj=>miss j (List.mem_cons_of_mem _ hj))]
    by_cases hi : mask i
    · simp [hi,writeMemory,miss i List.mem_cons_self hi]
    · simp [hi]

private theorem fold_value {ι : Type} (l : List ι) (r : RegionName) (off : ι→Nat) (value : ι→Cell Ext)
    (mask : ι→Prop) [DecidablePred mask] (mem : RegionName→Nat→Cell Ext) (o : Nat) (v : Cell Ext)
    (consistent : ∀ i ∈ l, mask i → o = off i → value i = v)
    (hit : ∃ i ∈ l, mask i ∧ o = off i) :
    (l.foldl (fun m i=>if mask i then writeMemory m r (off i) (value i) else m) mem) r o=v := by
  induction l generalizing mem with
  | nil=>simpa using hit
  | cons i is ih=>
    rw [List.foldl_cons]
    by_cases hrest : ∃ j ∈ is, mask j ∧ o = off j
    · exact ih _ (fun j hj=>consistent j (List.mem_cons_of_mem _ hj)) hrest
    · rw [fold_frame is r off value mask _ r o (by
        intro j hj hm he;exact hrest ⟨j,hj,hm,he.2⟩)]
      obtain ⟨j,hj,hm,he⟩:=hit
      rcases List.mem_cons.mp hj with rfl | hj
      · simp [hm,writeMemory,he,consistent j List.mem_cons_self hm he]
      · exact False.elim (hrest ⟨j,hj,hm,he⟩)

theorem local_post (r : Rounding) (plans : Plans) (p : Parameters) (c : Host.Config)
    (pid : PID p c) (s : State Ext) :
    ∃ t,(inv (model r plans) p c pid).run s=some t ∧
      (∀ i,activeLane p c pid i → t.mem p.Out (offset p c pid i)=laneCell r plans p c pid s i) ∧
      (∀ q o,¬writes p c pid q o → t.mem q o=s.mem q o) := by
  have hs := program_reference r plans (parameters p) c rfl rfl ((inv (model r plans) p c pid).initial s)
  obtain ⟨t,run,mem⟩:=hs
  have actual : Kernels.fp32Source (parameters p) c=Kernels.source (parameters p) c := Kernels.fp32Source_eq _ _ rfl rfl
  have ran : (inv (model r plans) p c pid).run s=some t := by
    change exec (model r plans) (Kernels.fp32Source (parameters p) c) _=some t
    rw [actual]
    exact run
  change t.mem=evaluate r plans (parameters p) c (coordinates p c pid) s.mem at mem
  refine ⟨t,ran,?_,?_⟩
  · intro i hi
    rw [mem]
    unfold evaluate
    have act : activeBlock (parameters p) c (coordinates p c pid)=Bool.true:=hi.1
    simp only [act,if_true]
    unfold scatter
    apply fold_value
    · intro j hj mask eq
      have as : activeLane p c pid j:=⟨hi.1,mask⟩
      have he := unique_lane p c pid i j hi as eq
      subst j
      rfl
    · exact ⟨i,TileShape.mem_allIndices _ i,hi.2,rfl⟩
  · intro q o outside
    rw [mem]
    unfold evaluate
    split
    · rename_i act
      unfold scatter
      apply fold_frame
      intro i hi mask eq
      exact outside ⟨eq.1,i,⟨act,mask⟩,eq.2⟩
    · rfl

#axiomsClean unique_lane
#axiomsClean unique_owner
#axiomsClean local_post
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
