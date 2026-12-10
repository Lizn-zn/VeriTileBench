import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedConnection
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def pg (p : Parameters) (i : Program) : LaunchProgram :=
    {clearRegisters:=Bool.true,pids:=ids i,numPids:=some (dimensions (grid p))}
def readPG (j : LaunchProgram) : Program := (j.pids 0,j.pids 1,j.pids 2)
theorem pg_inverse (p : Parameters) : Function.LeftInverse readPG (pg p) := by
  intro i
  rcases i with ⟨x,y,z⟩
  rfl

def actual (r : Rounding) (plans : Plans) (bf16 cand : Bool) (p : Parameters) (i : Program) :=
  (pg p i).on (if cand then Pair.candidateKernel bf16 p else Pair.originalKernel bf16 p) (model r plans)
def legacy (r : Rounding) (plans : Plans) (bf16 : Bool) (p : Parameters) (i : Program) :=
  (pg p i).on (Pair.originalKernel bf16 p) (old r plans)

theorem schedule_agrees (r : Rounding) (plans : Plans) (bf16 cand : Bool) (p : Parameters) (work : List Program) (s : State Ext) :
  runSchedule (work.map (actual r plans bf16 cand p)) s = runSchedule (work.map (legacy r plans bf16 p)) s ∧
  ∀ b, ScheduleSafe b (work.map (actual r plans bf16 cand p)) s ↔
    ScheduleSafe b (work.map (legacy r plans bf16 p)) s := by
  apply schedule_congruence
  · intro i t
    exact actual_run r plans bf16 cand p _
  · intro i t b
    exact actual_safe r plans bf16 cand p _ b

theorem legacyFp16 (r : Rounding) (plans : Plans) (p : Parameters) (work : List Program) :
    work.map (legacy r plans Bool.false p)=Interface.jobs (model r plans) (primitives r plans) p work := rfl
theorem legacyBf16 (r : Rounding) (plans : Plans) (p : Parameters) (work : List Program) :
    work.map (legacy r plans Bool.true p)=BF16.Interface.jobs (model r plans) (primitives r plans) p work := rfl

theorem completeFp16 (p : Parameters) (R : Rules) : originalFp16 p ≡[R] candidateFp16 p := by
  apply RoundedKernelPair.of_equivalent R (p:=originalFp16 p) (q:=candidateFp16 p) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  obtain ⟨g⟩:=adm.1
  obtain ⟨left,lp,lx⟩ := serialization_mapped (Pair.originalKernel Bool.false p) (programs (grid p)) (pg p) readPG (pg_inverse p) xs hx
  obtain ⟨right,rp,ry⟩ := serialization_mapped (Pair.candidateKernel Bool.false p) (programs (grid p)) (pg p) readPG (pg_inverse p) ys hy
  have leftRuns : runs xs r plans=left.map (actual r plans Bool.false Bool.false p) := by
    rw [runs_eq_runsOn,lx]
    simp [runsOn,actual,List.map_map,Function.comp_def]
  have rightRuns : runs ys r plans=right.map (actual r plans Bool.false Bool.true p) := by
    rw [runs_eq_runsOn,ry]
    simp [runsOn,actual,List.map_map,Function.comp_def]
  rw [leftRuns,rightRuns]
  have input : ∀ i : Interface.Point p,Interface.pointAddress p i<bounds (Interface.inputRegion p i.role) :=
    Interface.point_bound .fp16 p bounds (fun i j=>hb.2.1 i j trivial)
  have output : ∀ b : Fin p.batches,∀ h : Fin p.heads,∀ n : Fin p.length,∀ d : Fin p.head,
      offset (oStrides p) b.val h.val n.val d.val<bounds p.output :=
    fun b h n d=>hb.2.2.1 (0 : Fin 1) (b,h,n,d,PUnit.unit) trivial
  have sep:=adm.2

  obtain ⟨a,ar,av,af⟩ := RawKernel.complete (model r plans) (primitives r plans) p g sep s left lp.symm
  obtain ⟨b,br,bv,bf⟩ := RawKernel.complete (model r plans) (primitives r plans) p g sep s right rp.symm
  have ls := schedule_agrees r plans Bool.false Bool.false p left s
  have rs := schedule_agrees r plans Bool.false Bool.true p right s
  rw [legacyFp16] at ls rs
  have safeL := Interface.schedule_safe (model r plans) (primitives r plans) p g bounds input output left (fun i hi=>lp.subset hi) s
  have safeR := Interface.schedule_safe (model r plans) (primitives r plans) p g bounds input output right (fun i hi=>rp.subset hi) s
  refine ⟨(ls.2 bounds).mpr safeL,(rs.2 bounds).mpr safeR,a,b,
    ls.1.trans ((Interface.jobs_run _ _ _ _ _).trans ar),rs.1.trans ((Interface.jobs_run _ _ _ _ _).trans br),?_,?_,?_⟩
  · intro o j active
    have ho : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    have ha:=av _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt
    have hb:=bv _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt
    change mapCell id (a.mem p.output (Whole.logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val)) =
      mapCell id (b.mem p.output (Whole.logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))
    rw [ha,hb]
  · intro reg off outside
    apply af reg off
    by_cases ne : reg≠p.output
    · exact Or.inl ne
    · right
      intro b hb h hh n hn d hd
      exact (outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,PUnit.unit) trivial).resolve_left ne
  · intro reg off outside
    apply bf reg off
    by_cases ne : reg≠p.output
    · exact Or.inl ne
    · right
      intro b hb h hh n hn d hd
      exact (outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,PUnit.unit) trivial).resolve_left ne
#axiomsClean completeFp16

theorem completeBf16 (p : Parameters) (R : Rules) : originalBf16 p ≡[R] candidateBf16 p := by
  apply RoundedKernelPair.of_equivalent R (p:=originalBf16 p) (q:=candidateBf16 p) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  obtain ⟨g⟩:=adm.1
  obtain ⟨left,lp,lx⟩ := serialization_mapped (Pair.originalKernel Bool.true p) (programs (grid p)) (pg p) readPG (pg_inverse p) xs hx
  obtain ⟨right,rp,ry⟩ := serialization_mapped (Pair.candidateKernel Bool.true p) (programs (grid p)) (pg p) readPG (pg_inverse p) ys hy
  have leftRuns : runs xs r plans=left.map (actual r plans Bool.true Bool.false p) := by
    rw [runs_eq_runsOn,lx]
    simp [runsOn,actual,List.map_map,Function.comp_def]
  have rightRuns : runs ys r plans=right.map (actual r plans Bool.true Bool.true p) := by
    rw [runs_eq_runsOn,ry]
    simp [runsOn,actual,List.map_map,Function.comp_def]
  rw [leftRuns,rightRuns]
  have input : ∀ i : Interface.Point p,Interface.pointAddress p i<bounds (Interface.inputRegion p i.role) :=
    Interface.point_bound .bf16 p bounds (fun i j=>hb.2.1 i j trivial)
  have output : ∀ b : Fin p.batches,∀ h : Fin p.heads,∀ n : Fin p.length,∀ d : Fin p.head,
      offset (oStrides p) b.val h.val n.val d.val<bounds p.output :=
    fun b h n d=>hb.2.2.1 (0 : Fin 1) (b,h,n,d,PUnit.unit) trivial
  have sep : BF16.Whole.Nonempty p → BF16.Whole.Separated p := by
    intro live
    have h:=adm.2 live
    exact ⟨h.query,h.key,h.value,h.bias⟩

  obtain ⟨a,ar,av,af⟩ := BF16.RawKernel.complete (model r plans) (primitives r plans) p g sep s left lp.symm
  obtain ⟨b,br,bv,bf⟩ := BF16.RawKernel.complete (model r plans) (primitives r plans) p g sep s right rp.symm
  have ls := schedule_agrees r plans Bool.true Bool.false p left s
  have rs := schedule_agrees r plans Bool.true Bool.true p right s
  rw [legacyBf16] at ls rs
  have safeL := BF16.Interface.schedule_safe (model r plans) (primitives r plans) p g bounds input output left (fun i hi=>lp.subset hi) s
  have safeR := BF16.Interface.schedule_safe (model r plans) (primitives r plans) p g bounds input output right (fun i hi=>rp.subset hi) s
  refine ⟨(ls.2 bounds).mpr safeL,(rs.2 bounds).mpr safeR,a,b,
    ls.1.trans ((BF16.Interface.jobs_run _ _ _ _ _).trans ar),rs.1.trans ((BF16.Interface.jobs_run _ _ _ _ _).trans br),?_,?_,?_⟩
  · intro o j active
    have ho : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    have ha:=av _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt
    have hb:=bv _ j.1.isLt _ j.2.1.isLt _ j.2.2.1.isLt _ j.2.2.2.1.isLt
    change mapCell id (a.mem p.output (BF16.Whole.logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val)) =
      mapCell id (b.mem p.output (BF16.Whole.logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val))
    rw [ha,hb]
  · intro reg off outside
    apply af reg off
    by_cases ne : reg≠p.output
    · exact Or.inl ne
    · right
      intro b hb h hh n hn d hd
      exact (outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,PUnit.unit) trivial).resolve_left ne
  · intro reg off outside
    apply bf reg off
    by_cases ne : reg≠p.output
    · exact Or.inl ne
    · right
      intro b hb h hh n hn d hd
      exact (outside.1 (0 : Fin 1) (⟨b,hb⟩,⟨h,hh⟩,⟨n,hn⟩,⟨d,hd⟩,PUnit.unit) trivial).resolve_left ne
#axiomsClean completeBf16
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
