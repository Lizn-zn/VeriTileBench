import bench.tritonbench_g.token_softmax_llama.Proofs.RoundedPair
import bench.tritonbench_g.token_softmax_bloom.Proofs.IOSafety
import bench.tritonbench_g.token_softmax_bloom.Proofs.IOBinding
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.StrictLaunches

/-! Complete public work-list comparison under the original positive-width and read/write separation hypotheses. Independent serializations use the actual Structural backend. -/

namespace VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Strided
open VeriTile.Bench.Repairs.TokenSoftmaxBloom
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def program (p : Parameters) (pid : Grid.PID) : LaunchProgram :=
  programOf (SoftmaxIO.invocation Exact.back p pid)
private def inv (M : Algebra Ext) (p : Parameters) (pid : Grid.PID) : Invocation Ext :=
  (program p pid).on (kernel .fp32 p) M
private def cand (M : Algebra Ext) (p : Parameters) (pid : Grid.PID) : Invocation Ext :=
  (program p pid).on (KernelSource.candidateKernel p) M

private theorem serial (p : Parameters) (work : List Grid.PID) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (work.map (SoftmaxIO.invocation Exact.back p))] xs) :
    ∃ ls : List Grid.PID, ls.Perm work ∧ xs=ls.map (fun pid=>(k,program p pid)) := by
  exact serialization_mapped k work (program p)
    (fun g=>(g.pids 0,g.pids 1)) (fun i=>by cases i; rfl) xs
    (by simpa [KernelLaunch.ofInvocations,program,List.map_map] using h)

private theorem events_mem_perm (p : Parameters) (s : State Ext) (work ls : List Grid.PID)
    (perm : ls.Perm work) (e : Grid.PID × TileIndex [p.width]) :
    e∈Grid.events p s.mem ls ↔ e∈Grid.events p s.mem work := by
  rw [Grid.mem_events,Grid.mem_events,perm.mem_iff]

private theorem result (M : Algebra Ext) (p : Parameters) (positive : 0<p.width)
    (sep : Grid.Separate p) (work ls : List Grid.PID) (perm : ls.Perm work)
    (s : State Ext) (unique : Grid.Unique p s.mem work) :
    ∃ final, runSchedule (ls.map (inv M p)) s=some final ∧
      (∀ e∈Grid.events p s.mem work,final.mem p.output (Grid.offset p s.mem e.1 e.2)=
        .mk .fp32 (Grid.values M p s.mem e)) ∧
      (∀ r o,(r≠p.output ∨ ∀ e∈Grid.events p s.mem work,o≠Grid.offset p s.mem e.1 e.2)→
        final.mem r o=s.mem r o) := by
  have un : Grid.Unique p s.mem ls := by
    intro e he f hf eq
    exact unique e ((events_mem_perm p s work ls perm e).mp he) f ((events_mem_perm p s work ls perm f).mp hf) eq
  obtain ⟨raw,rr,_,values,frame⟩ := Grid.whole M p positive ls s.mem sep un
  obtain ⟨final,ran,graph⟩ := IOSchedule.complete M p positive ls s
  have mem : final.mem=raw := graph.trans
    (Option.some.inj ((Grid.complete M p positive ls s.mem).symm.trans rr))
  refine ⟨final,ran,?_,?_⟩
  · intro e active
    rw [mem]
    exact values e ((events_mem_perm p s work ls perm e).mpr active)
  · intro r o outside
    rw [mem]
    apply frame
    exact outside.imp id (fun h e he=>h e ((events_mem_perm p s work ls perm e).mp he))

theorem equivalence_of_positive_separate (p : Parameters) (work : List Grid.PID)
    (positive : 0<p.width) (sep : Grid.Separate p) (R : Rules) :
    equivalenceProblem p work R := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original p work) (candidate p work) rfl
  intro M allowed xs ys hxs hys vals domain bounds inside initial cells
  let obs : Fin p.width → Ext → Ext := fun _=>id
  have hb : (SoftmaxIO.io Exact.back id p obs work).InBounds bounds vals := inside
  have binding : (SoftmaxIO.io Exact.back id p obs work).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have unique := IOBinding.unique Exact.back id p obs work vals initial binding domain.1
  have bounded := IOBinding.row_bounds Exact.back id p obs work vals initial binding bounds hb
  obtain ⟨l,lp,le⟩ := serial p work (kernel .fp32 p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serial p work (KernelSource.candidateKernel p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (inv M p) := by rw [le]; simp [runsOn,List.map_map,Function.comp_def,inv]
  have rs : runsOn (ys vals) M=r.map (cand M p) := by rw [re]; simp [runsOn,List.map_map,Function.comp_def,cand]
  obtain ⟨a,ar,aw,af⟩ := result M p positive sep work l lp initial unique
  obtain ⟨b,br,bw,bf⟩ := result M p positive sep work r rp initial unique
  have actualSafe (ls : List Grid.PID) (perm : ls.Perm work) :
    ScheduleSafe bounds (ls.map (inv M p)) initial :=
    IOSafety.schedule M p positive sep ls bounds initial.mem (fun pid member=>bounded pid (perm.subset member)) initial (fun _ _=>rfl)
  have cg := schedule_congruence (inv M p) (cand M p)
    (fun pid state=>(RoundedPair.congr M p ((inv M p pid).initial state)).1)
    (fun pid state bnd=>(RoundedPair.congr M p ((inv M p pid).initial state)).2 bnd) r initial
  have frame (t : State Ext)
    (f : ∀ reg off,(reg≠p.output ∨ ∀ e∈Grid.events p initial.mem work,off≠Grid.offset p initial.mem e.1 e.2)→
      t.mem reg off=initial.mem reg off) :
      (IO.FP.io p work).Frame vals initial t := by
    intro reg off outside
    apply f
    by_cases eq : reg=p.output
    · right
      intro e active
      have h := (Grid.mem_events p initial.mem work e).mp active
      obtain ⟨j,hj⟩ := List.mem_iff_get.mp h.1
      have live : e.2.1.val<SoftmaxIO.length p work vals j := by
        have hl := h.2
        rw [←hj] at hl
        simpa only [Grid.active,IOBinding.length_read Exact.back id p obs work vals initial binding j] using hl
      have miss := (outside.1 (0:Fin 1) (j,e.2.1,()) live).resolve_left (fun h=>h eq)
      rw [←hj,IOBinding.offset_read Exact.back id p obs work vals initial binding j]
      exact miss
    · exact .inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a af,frame b bf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact actualSafe l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (cg.2 bounds).mp (actualSafe r rp)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ar
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs,←cg.1]; exact br
  · intro o j active
    have eo : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (a.mem p.output (SoftmaxIO.outputOffset p work vals j.1 j.2.1.val)) =
      mapCell id (b.mem p.output (SoftmaxIO.outputOffset p work vals j.1 j.2.1.val))
    rw [←IOBinding.offset_read Exact.back id p obs work vals initial binding j.1 (j.2.1,())]
    let e : Grid.PID × TileIndex [p.width] := (work.get j.1,(j.2.1,()))
    have live : e∈Grid.events p initial.mem work := by
      apply (Grid.mem_events p initial.mem work e).mpr
      refine ⟨List.get_mem _ _,?_⟩
      simpa only [e,Grid.active,IOBinding.length_read Exact.back id p obs work vals initial binding j.1] using active
    rw [aw e live,bw e live]

#axiomsClean equivalence_of_positive_separate
end
end VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedFP
