import bench.tritonbench_g.triton_matmul.FPEquiv
import bench.tritonbench_g.triton_matmul.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPValue
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000

private def actualDot (M : Algebra Ext) : DotAcc Ext :=
  ⟨fun p l r o opts {batch} {m k n} a b c =>
    let ans := (M.dotAcc p l r o opts (batch:=batch) (m:=m) (k:=k) (n:=n)
      (fun i=>ofFloat l (a i)) (fun i=>ofFloat r (b i)) (fun i=>ofFloat o (c i))).getD (fun _=>ofFloat o (.fin 0))
    fun i=>toFloat o (ans i)⟩

private def actualNumerics (r : Rounding) (plans : Plans) (st : Storage) : Numerics Ext :=
  let M := RoundedKernelPair.backend r plans
  { zero := M.literal (some .fp32) .real 0
    loadZero := M.cast none .real (dtype st) (M.literal none .real 0.0)
    dotAcc := fun k a b c => dotEntry r (some .fp32) ⟨id,some .mma,some .mma,.real⟩ (plans.dots k) (some c) a b
    castOutput := fun a=>M.cast none (dtype st) (dtype st) (M.cast none .real (dtype st) a) }

private def Good (M : Algebra Ext) : Prop :=
  ∃ D : DotAcc Ext, FPValue.backend M D=M ∧ ∀ st, ∃ Q, PrimitiveLaws M D Q st

private theorem good_rounded (r : Rounding) (plans : Plans) : Good (RoundedKernelPair.backend r plans) := by
  let M := RoundedKernelPair.backend r plans
  refine ⟨actualDot M,?_,?_⟩
  · have eq : (FPValue.backend M (actualDot M)).dotAcc=M.dotAcc := by
      funext pr l ri out opts batch m k n a b c
      cases l <;> cases ri <;> cases out <;> rfl
    change {M with dotAcc := (FPValue.backend M (actualDot M)).dotAcc}=M
    rw [eq]
  · intro st
    refine ⟨actualNumerics r plans st,rfl,rfl,?_,fun _=>rfl⟩
    intro m k n a b c i
    cases st <;> rfl

private def prog (g : Geometry) (pid : Nat) : LaunchProgram :=
  programOf (PublicIO.invocation g Exact.back (actualDot Exact.back) pid)
private theorem serialized (g : Geometry) (k : ComputeKernel) (seq : List (ComputeKernel×LaunchProgram))
    (h : Serialization [.ofJobs k (jobs g)] seq) :
    ∃ ids : List Nat, ids.Perm (List.range (programs g.request)) ∧ seq=ids.map (fun i=>(k,prog g i)) := by
  apply serialization_mapped k (List.range (programs g.request)) (prog g) (fun p=>p.pids 0) (fun i=>rfl) seq
  have eq : (jobs g).map (fun j=>programOf j) = (List.range (programs g.request)).map (prog g) := by
    unfold jobs; rw [List.map_map]; rfl
  change Serialization [⟨k,(jobs g).map (fun j=>programOf j)⟩] seq at h
  rwa [eq] at h

specification equivalence (g : Geometry) (R : Rules) : original g ≡[R] candidate g := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original g) (candidate g) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨D,back,law⟩ := good
  obtain ⟨Q,numericLaw⟩ := law g.storage
  obtain ⟨left,lp,le⟩ := serialized g (Source.typed g.request.parameters g.storage) (xs vals) (hxs vals)
  obtain ⟨right,rp,re⟩ := serialized g (CandidateSource.typed g.request.parameters g.storage) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=left.map (PublicIO.invocation g M D) := by
    rw [le]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation,back]
  have rs : runsOn (ys vals) M=right.map (Pair.invocation g M D) := by
    rw [re]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,Pair.invocation,PublicIO.invocation,back]
  have safe (ids : List Nat) (perm : ids.Perm (List.range (programs g.request))) :
      ScheduleSafe bounds (ids.map (PublicIO.invocation g M D)) initial := by
    apply PublicIO.schedule_safe g M D bounds
    · intro r k hr hk
      exact inb.2.1 (0 : Fin 2) (⟨r,hr⟩,⟨k,hk⟩,()) trivial
    · intro k n hk hn
      exact inb.2.1 (1 : Fin 2) (⟨k,hk⟩,⟨n,hn⟩,()) trivial
    · intro r n hr hn
      exact inb.2.2.1 (0 : Fin 1) (⟨r,hr⟩,⟨n,hn⟩,()) trivial
    · intro pid hpid
      exact List.mem_range.mp (perm.mem_iff.mp hpid)
  obtain ⟨a,ha,va,fa⟩ := grid_order_correct M D Q g.request numericLaw initial left lp dom.1.1 dom.1.2
  obtain ⟨b,hb,vb,fb⟩ := grid_order_correct M D Q g.request numericLaw initial right rp dom.1.1 dom.1.2
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact safe left lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (Pair.schedule_safe g M D bounds right initial).mp (safe right rp)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact (PublicIO.schedule_eq g M D left initial).trans ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs]; exact (Pair.schedule_run g M D right initial).symm.trans ((PublicIO.schedule_eq g M D right initial).trans hb)
  · intro o j active
    have hz : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    have ha := va j.1.val j.1.isLt j.2.1.val j.2.1.isLt
    have hb := vb j.1.val j.1.isLt j.2.1.val j.2.1.isLt
    change mapCell id (a.mem g.request.C (outputOffset g.request j.1.val j.2.1.val)) =
      mapCell id (b.mem g.request.C (outputOffset g.request j.1.val j.2.1.val))
    rw [ha,hb]
  · intro reg offset outside
    apply fa
    rintro ⟨hregion,r,hr,n,hn,hoff⟩
    have miss := outside.1 (0 : Fin 1) (⟨r,hr⟩,⟨n,hn⟩,()) trivial
    exact (miss.resolve_left (fun h=>h hregion)) hoff
  · intro reg offset outside
    apply fb
    rintro ⟨hregion,r,hr,n,hn,hoff⟩
    have miss := outside.1 (0 : Fin 1) (⟨r,hr⟩,⟨n,hn⟩,()) trivial
    exact (miss.resolve_left (fun h=>h hregion)) hoff

private def witnessGeometry : Geometry := ⟨"A","B","C",.half,1,1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessGeometry).Inputs,
      IO.FP.admissible witnessGeometry vals ∧ StandardInputs (IO.FP.io witnessGeometry) vals ∧
      ∃ bounds s, (IO.FP.io witnessGeometry).InBounds bounds vals ∧ (IO.FP.io witnessGeometry).InputCells vals s := by
  let io := IO.FP.io witnessGeometry
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .fp16 (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨by decide,by decide⟩,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i <;>
        (change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide)
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.TritonBenchG.TritonMatmul.Repair.KernelOnly.RoundedFP
