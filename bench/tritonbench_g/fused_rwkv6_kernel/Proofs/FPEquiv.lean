import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.RoundedWitness
import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.RoundedBridge
import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.RoundedWriteIndependence
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleWrites

namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt FusedRwkv6Kernel
open Source
open scoped VeriTile.Spec
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

private def sourceFor (v : Bool) (c : Shape) : ComputeKernel :=
  if v then earlyUKernel c else kernel c
private def launchProgram (c : Shape) (scale : Ext) (p : FusedRwkv6Kernel.Program) : LaunchProgram :=
  programOf (Interface.invocation Exact.back c scale p) (Interface.invocation Exact.back c scale p).arguments
private def inv (rnd : Rounding) (plans : RoundedExt.Plans) (v : Bool) (c : Shape)
    (scale : Ext) (p : FusedRwkv6Kernel.Program) : Invocation Ext :=
  (launchProgram c scale p).on (sourceFor v c) (model rnd plans)
private def start (rnd : Rounding) (plans : RoundedExt.Plans) (c : Shape) (scale : Ext)
    (p : FusedRwkv6Kernel.Program) (s : State Ext) := (inv rnd plans Bool.false c scale p).initial s

private theorem serial (v : Bool) (c : Shape) (scale : Ext) (live : Launches c)
    (xs : List (ComputeKernel×LaunchProgram)) (h : Serialization (launch (sourceFor v c) c scale) xs) :
    ∃ ps : List FusedRwkv6Kernel.Program,ps.Perm (programs c) ∧ xs=ps.map (fun p=>(sourceFor v c,launchProgram c scale p)) := by
  have h' : Serialization [⟨sourceFor v c,(programs c).map (launchProgram c scale)⟩] xs := by
    simpa only [launch,if_pos live,KernelLaunch.ofInvocations,List.map_map,Function.comp_def,launchProgram] using h
  apply serialization_mapped (sourceFor v c) (programs c) (launchProgram c scale)
    (fun p=>⟨p.pids 2,p.pids 1,p.pids 0⟩) _ xs h'
  intro p
  cases p
  rfl

private theorem start_program (rnd : Rounding) (plans : RoundedExt.Plans) (c : Shape) (scale : Ext)
    (p : FusedRwkv6Kernel.Program) (s : State Ext) : program (start rnd plans c scale p s)=p :=
  Interface.Execution.invocation_program (model rnd plans) c scale p s
private theorem start_scalar (rnd : Rounding) (plans : RoundedExt.Plans) (c : Shape) (scale : Ext)
    (p : FusedRwkv6Kernel.Program) (s : State Ext) : (start rnd plans c scale p s).regs .real [] "scale"=some (fun _=>scale) :=
  Interface.Execution.invocation_scalar (model rnd plans) c scale p s

private def writeSet (c : Shape) (p : FusedRwkv6Kernel.Program) (r : RegionName) (b : Nat) : Prop :=
  (r="o" ∧ Writes c p .o b) ∨ (r="ht" ∧ Writes c p .ht b)
private def writeValue (rnd : Rounding) (plans : RoundedExt.Plans) (c : Shape) (scale : Ext) (initial : State Ext)
    (p : FusedRwkv6Kernel.Program) (r : RegionName) (b : Nat) : Cell Ext :=
  finalMemory (model rnd plans) c (start rnd plans c scale p initial) scale r b

private theorem run_row (rnd : Rounding) (plans : RoundedExt.Plans) (v : Bool) (c : Shape) (scale : Ext)
    (initial : State Ext) (p : FusedRwkv6Kernel.Program) (s : State Ext) (h : ReadEq s initial) :
    ∃ t,(inv rnd plans v c scale p).run s=some t ∧ ReadEq t initial ∧
      (∀ r b,writeSet c p r b→t.mem r b=writeValue rnd plans c scale initial p r b) ∧
      (∀ r b,¬writeSet c p r b→t.mem r b=s.mem r b) := by
  let A:=model rnd plans
  let st:=start rnd plans c scale p s
  obtain ⟨t,old,mem⟩:=Source.source_memory A c st scale (start_scalar rnd plans c scale p s)
  have runOrig : (inv rnd plans Bool.false c scale p).run s=some t :=
    (source_compatible rnd plans c st).1.trans old
  have ran : (inv rnd plans v c scale p).run s=some t := by
    cases v
    · exact runOrig
    · exact (Pair.kernel_run A c st).trans runOrig
  have localFrame (r : RegionName) (b : Nat) (no : ¬writeSet c p r b) : t.mem r b=s.mem r b := by
    rw [mem]
    by_cases ro : r="o"
    · subst r
      apply SourceCells.final_frame A c st scale .o b
      rw [start_program rnd plans c scale p s]
      exact fun hw=>no (.inl ⟨rfl,hw⟩)
    by_cases rh : r="ht"
    · subst r
      apply SourceCells.final_frame A c st scale .ht b
      rw [start_program rnd plans c scale p s]
      exact fun hw=>no (.inr ⟨rfl,hw⟩)
    · exact SourceCells.untracked_frame A c st scale r b ro rh
  refine ⟨t,ran,?_,?_,localFrame⟩
  · intro r b ro rh
    exact (localFrame r b (by simp [writeSet,ro,rh])).trans (h r b ro rh)
  · intro r b w
    have input : ReadEq st (start rnd plans c scale p initial) := h
    have gp : st.pids=(start rnd plans c scale p initial).pids := rfl
    rcases w with ⟨rfl,w⟩|⟨rfl,w⟩
    · rw [mem]
      apply write_equal A c st _ input gp scale .o b
      simpa only [st,start_program rnd plans c scale p s] using w
    · rw [mem]
      apply write_equal A c st _ input gp scale .ht b
      simpa only [st,start_program rnd plans c scale p s] using w

private theorem whole_order (rnd : Rounding) (plans : RoundedExt.Plans) (v : Bool) (c : Shape) (scale : Ext)
    (initial : State Ext) (ps : List FusedRwkv6Kernel.Program) (valid : ∀ p∈ps,Valid c p) :
    ∃ t,runSchedule (ps.map (inv rnd plans v c scale)) initial=some t ∧ ReadEq t initial ∧
      (∀ p∈ps,∀ r b,writeSet c p r b→t.mem r b=writeValue rnd plans c scale initial p r b) ∧
      (∀ r b,(∀ p∈ps,¬writeSet c p r b)→t.mem r b=initial.mem r b) := by
  apply schedule_writes (job:=inv rnd plans v c scale) (valid:=Valid c) (reads:=fun s=>ReadEq s initial)
    (writes:=writeSet c) (value:=writeValue rnd plans c scale initial)
  · intro p q hp hq r b wp wq
    rcases wp with ⟨rfl,wp⟩ | ⟨rfl,wp⟩
    · rcases wq with ⟨_,wq⟩|⟨bad,_⟩
      · rw [unique_owner c p q hp hq wp wq]
      · contradiction
    · rcases wq with ⟨bad,_⟩|⟨_,wq⟩
      · contradiction
      · rw [unique_owner c p q hp hq wp wq]
  · intro p _ s h
    exact run_row rnd plans v c scale initial p s h
  · exact valid
  · intro r b ro rh
    rfl

private theorem row_safe (rnd : Rounding) (plans : RoundedExt.Plans) (v : Bool) (c : Shape) (hc : Sizes c)
    (scale : Ext) (vals : (IO.FP.io c scale).Inputs) (bounds : RegionBounds) (bounded : (IO.FP.io c scale).InBounds bounds vals)
    (live : Launches c) (p : FusedRwkv6Kernel.Program) (valid : Valid c p) (s : State Ext) :
    (inv rnd plans v c scale p).Safe bounds s := by
  let A :=model rnd plans
  let st:=start rnd plans c scale p s
  have hs : (inv rnd plans Bool.false c scale p).Safe bounds s :=
    (source_compatible rnd plans c st).2 bounds |>.mpr
      (Interface.SafetyProof.invocation_safe A c hc scale vals bounds bounded live p valid s)
  cases v
  · exact hs
  · exact (Pair.kernel_safe A c bounds st).mpr hs

private theorem whole_safe (rnd : Rounding) (plans : RoundedExt.Plans) (v : Bool) (c : Shape) (hc : Sizes c)
    (scale : Ext) (vals : (IO.FP.io c scale).Inputs) (bounds : RegionBounds) (bounded : (IO.FP.io c scale).InBounds bounds vals)
    (live : Launches c) (ps : List FusedRwkv6Kernel.Program) (valid : ∀ p∈ps,Valid c p) (s : State Ext) :
    ScheduleSafe bounds (ps.map (inv rnd plans v c scale)) s := by
  induction ps generalizing s with
  | nil=>trivial
  | cons p ps ih =>
    exact ⟨row_safe rnd plans v c hc scale vals bounds bounded live p (valid p (by simp)) s,
      fun t _=>ih (fun q hq=>valid q (by simp [hq])) t⟩

private theorem outside_write (rnd : Rounding) (plans : RoundedExt.Plans) (c : Shape) (hc : Sizes c)
    (scale : Ext) (vals : (IO.FP.io c scale).Inputs) (r : RegionName) (b : Nat)
    (outside : (IO.FP.io c scale).Outside vals r b) (p : FusedRwkv6Kernel.Program) (valid : Valid c p) :
    ¬writeSet c p r b := by
  intro w
  have no := Interface.ValueProof.outside (model rnd plans) c hc scale vals r b outside
  rcases w with ⟨rfl,w⟩ | ⟨rfl,w⟩
  · exact no ((Interface.Execution.output_at c .o b).mpr (writes_output c p valid w))
  · exact no ((Interface.Execution.output_at c .ht b).mpr (writes_output c p valid w))

specification equivalence (c : Shape) (scale : Ext) (R : Rules) : original c scale ≡[R] candidate c scale := by
  apply RoundedKernelPair.of_equivalent R (p:=original c scale) (q:=candidate c scale) rfl
  intro rnd ok plans vals hc std bounds bounded initial cells xs hx ys hy
  by_cases live : Launches c
  · obtain ⟨l,lp,le⟩:=serial Bool.false c scale live xs hx
    obtain ⟨rr,rp,re⟩:=serial Bool.true c scale live ys hy
    have lvalid : ∀ p∈l,Valid c p := fun p h=>(mem_programs c p).mp (lp.mem_iff.mp h)
    have rvalid : ∀ p∈rr,Valid c p := fun p h=>(mem_programs c p).mp (rp.mem_iff.mp h)
    have ls : runs xs rnd plans=l.map (inv rnd plans Bool.false c scale) := by
      rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv]
    have rs : runs ys rnd plans=rr.map (inv rnd plans Bool.true c scale) := by
      rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,inv]
    obtain ⟨a,ar,_,aw,af⟩:=whole_order rnd plans Bool.false c scale initial l lvalid
    obtain ⟨b,br,_,bw,bf⟩:=whole_order rnd plans Bool.true c scale initial rr rvalid
    have frame (ps : List FusedRwkv6Kernel.Program) (valid : ∀ p∈ps,Valid c p) (t : State Ext)
      (hf : ∀ r b,(∀ p∈ps,¬writeSet c p r b)→t.mem r b=initial.mem r b) :
      (IO.FP.io c scale).Frame vals initial t := by
      intro r b outside
      apply hf
      intro p hp
      exact outside_write rnd plans c hc scale vals r b outside p (valid p hp)
    refine ⟨?_,?_,a,b,?_,?_,?_,frame l lvalid a af,frame rr rvalid b bf⟩
    · rw [ls]; exact whole_safe rnd plans Bool.false c hc scale vals bounds bounded live l lvalid initial
    · rw [rs]; exact whole_safe rnd plans Bool.true c hc scale vals bounds bounded live rr rvalid initial
    · rw [ls]; exact ar
    · rw [rs]; exact br
    · intro o j active
      let r:RegionName:=(IO.FP.io c scale).outputs[o].buf
      let off:Nat:=(IO.FP.io c scale).write o vals j
      change mapCell id (a.mem r off)=mapCell id (b.mem r off)
      by_cases touched : ∃ p∈programs c,writeSet c p r off
      · obtain ⟨p,hp,w⟩:=touched
        rw [aw p (lp.mem_iff.mpr hp) r off w,bw p (rp.mem_iff.mpr hp) r off w]
      · rw [af r off (fun p hp w=>touched ⟨p,lp.mem_iff.mp hp,w⟩),
          bf r off (fun p hp w=>touched ⟨p,rp.mem_iff.mp hp,w⟩)]
  · have le : xs=[] := (serialization_nil_iff _).mp (by simpa [original,launch,live] using hx)
    have re : ys=[] := (serialization_nil_iff _).mp (by simpa [candidate,launch,live] using hy)
    subst xs ys
    exact ⟨trivial,trivial,initial,initial,rfl,rfl,fun _ _ _=>rfl,fun _ _ _=>rfl,fun _ _ _=>rfl⟩

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
