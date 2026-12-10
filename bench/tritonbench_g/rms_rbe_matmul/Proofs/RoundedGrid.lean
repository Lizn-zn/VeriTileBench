import bench.tritonbench_g.rms_rbe_matmul.FPEquiv
import bench.tritonbench_g.rms_rbe_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private def program (fp8 : Bool) (p : KernelSource.Parameters) (q : KernelGrid.Program) : LaunchProgram :=
  programOf (PublicIO.invocation ops fp8 p q)
private def inv (M : Algebra Ext) (fp8 : Bool) (p : KernelSource.Parameters) (q : KernelGrid.Program) : Invocation Ext :=
  (program fp8 p q).on (KernelSource.kernel fp8 p) M
private def cand (M : Algebra Ext) (fp8 : Bool) (p : KernelSource.Parameters) (q : KernelGrid.Program) : Invocation Ext :=
  (program fp8 p q).on (SourcePair.candidate fp8 p) M

private theorem serial (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) (k : ComputeKernel)
    (xs : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs fp8 B p)] xs) :
    ∃ order : List KernelGrid.Program,order.Perm (KernelGrid.programs B p) ∧
      xs=order.map (fun q=>(k,program fp8 p q)) := by
  apply serialization_mapped k (KernelGrid.programs B p) (program fp8 p)
    (fun g=>(g.pids 0,g.pids 1)) (fun q=>by cases q; rfl)
  simpa [KernelLaunch.ofInvocations,jobs,program,List.map_map] using h

private theorem same (M : Algebra Ext) (fp8 : Bool) (p : KernelSource.Parameters)
    (ids : List KernelGrid.Program) (s : State Ext) :
    runSchedule (ids.map (inv M fp8 p)) s = runSchedule (ids.map (cand M fp8 p)) s ∧
    ∀ bounds, ScheduleSafe bounds (ids.map (inv M fp8 p)) s ↔
      ScheduleSafe bounds (ids.map (cand M fp8 p)) s :=
  schedule_congruence (inv M fp8 p) (cand M fp8 p)
    (fun q t=>SourcePair.execution M fp8 p (KernelGrid.atProgram t q))
    (fun q t b=>SourcePair.trace_safe M fp8 p b (KernelGrid.atProgram t q)) ids s

theorem no_strong_refutation (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) :
    ¬ ((original fp8 B p).pair (candidate fp8 B p)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩ := h
  obtain ⟨ids,perm,le⟩ := serial fp8 B p (KernelSource.kernel fp8 p) xs hxs
  let ys := ids.map (fun q=>(SourcePair.candidate fp8 p,program fp8 p q))
  have hy : Serialization ((candidate fp8 B p).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ids.map (program fp8 p),?_,?_⟩
    · simpa [candidate,KernelLaunch.ofInvocations,jobs,List.map_map,Function.comp_def,program] using perm.map (program fp8 p)
    · simp [ys,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
  obtain ⟨_,b,br,o,j,active,ne⟩ := rest ys hy
  have eq : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,le]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (same _ fp8 p ids s).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

/-- The old grid theorem works for every independent serialization once the
actual rounded backend and the installed legacy source are connected. -/
theorem equivalence_of_backend (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) (R : Rules)
    (connection : ∀ r, AdmitsTable r → ∀ plans,
      ∃ a : KernelSource.Operations Ext, ∀ s,
        exec (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) (KernelSource.kernel fp8 p) s =
          exec (KernelSource.engine a) (KernelSource.kernel fp8 p) s ∧
        ∀ bounds,TraceSafe (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) bounds (KernelSource.kernel fp8 p) s ↔
          TraceSafe (KernelSource.engine a) bounds (KernelSource.kernel fp8 p) s) :
    original fp8 B p ≡[R] candidate fp8 B p := by
  apply RoundedKernelPair.of_equivalent R (p:=original fp8 B p) (q:=candidate fp8 B p) rfl
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  obtain ⟨a,conn⟩ := connection r ok plans
  let M := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
  have binding : (PublicIO.io a fp8 B p).InputBinding vals s := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨l,lp,le⟩ := serial fp8 B p (KernelSource.kernel fp8 p) xs hxs
  obtain ⟨rr,rp,re⟩ := serial fp8 B p (SourcePair.candidate fp8 p) ys hys
  have ls : runs xs r plans=l.map (inv M fp8 p) := by
    rw [runs_eq_runsOn,le]; simp [runsOn,List.map_map,Function.comp_def,inv,M]
  have rs : runs ys r plans=rr.map (cand M fp8 p) := by
    rw [runs_eq_runsOn,re]; simp [runsOn,List.map_map,Function.comp_def,cand,M]
  have actual (ids : List KernelGrid.Program) (perm : ids.Perm (KernelGrid.programs B p)) :=
    KernelGrid.programs_complete_reads a fp8 p ids s
      (fun q member cur _=>PublicIO.program_bytes a fp8 B p vals adm s binding q (perm.subset member) cur)
  obtain ⟨lstate,lr,lout⟩:=actual l lp
  obtain ⟨rstate,rrun,rout⟩:=actual rr rp
  have lran : runSchedule (l.map (PublicIO.invocation a fp8 p)) s=some lstate :=
    (PublicIO.schedule_run a fp8 p l s).trans lr
  have rran : runSchedule (rr.map (PublicIO.invocation a fp8 p)) s=some rstate :=
    (PublicIO.schedule_run a fp8 p rr s).trans rrun
  have safe (ids : List KernelGrid.Program) (perm : ids.Perm (KernelGrid.programs B p)) :=
    PublicIO.programs_safe a fp8 B p vals adm bounds inb ids (fun q m=>perm.subset m) s binding
  have g (ids : List KernelGrid.Program) :=
    schedule_congruence (inv M fp8 p) (PublicIO.invocation a fp8 p)
      (fun q t=>(conn (KernelGrid.atProgram t q)).1)
      (fun q t b=>(conn (KernelGrid.atProgram t q)).2 b) ids s
  have peer := same M fp8 p rr s
  have frame (ids : List KernelGrid.Program) (perm : ids.Perm (KernelGrid.programs B p))
      (t : State Ext) (eff : KernelGrid.Effect a fp8 p ids s t) : (IO.FP.io fp8 B p).Frame vals s t := by
    intro reg off outside
    apply eff.frame reg off
    by_cases different : reg≠"OUT"
    · exact .inl different
    · right
      intro q member i active
      obtain ⟨x,rfl,rfl⟩ := KernelGrid.covers p q (perm.subset member) i active
      rw [KernelGrid.owner_offset]
      exact (outside.1 (0:Fin 1) (x.1,x.2.1,x.2.2,()) trivial).resolve_left different
  refine ⟨?_,?_,lstate,rstate,?_,?_,?_,frame l lp lstate lout,frame rr rp rstate rout⟩
  · rw [ls]; exact ((g l).2 bounds).mpr (safe l lp)
  · rw [rs]; exact (peer.2 bounds).mp (((g rr).2 bounds).mpr (safe rr rp))
  · rw [ls,(g l).1]; exact lran
  · rw [rs,←peer.1,(g rr).1]; exact rran
  · intro o j _
    have eo : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    let x := PublicIO.coordinate B p j
    have a1:=lout.output (KernelGrid.owner p x) (lp.mem_iff.mpr (KernelGrid.owner_mem p x))
      (KernelGrid.lane x) (KernelGrid.owner_active p x)
    have b1:=rout.output (KernelGrid.owner p x) (rp.mem_iff.mpr (KernelGrid.owner_mem p x))
      (KernelGrid.lane x) (KernelGrid.owner_active p x)
    rw [KernelGrid.owner_offset] at a1 b1
    change mapCell id (lstate.mem "OUT" (KernelGrid.flat p x))=mapCell id (rstate.mem "OUT" (KernelGrid.flat p x))
    rw [a1,b1]

#axiomsClean no_strong_refutation
#axiomsClean equivalence_of_backend
end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
