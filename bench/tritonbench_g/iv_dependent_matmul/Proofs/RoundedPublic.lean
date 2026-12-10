import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedGrid
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels Whole SourceArithmetic
open IvDependentMatmul
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false

def prg (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

theorem serial (rd : Rounding) (plans : Plans) (g : Kernel.Geometry) (schedule : Schedule)
    (xs : List (ComputeKernel×LaunchProgram)) (h : Serialization [launch g schedule] xs) :
    ∃ work : List Nat,work.Perm (List.range (programs g.request)) ∧
      runs xs rd plans=work.map (IO.invocation (model rd plans) .accumulator (IO.reschedule g schedule)) := by
  obtain ⟨work,perm,eq⟩:=serialization_mapped _ (List.range (programs g.request)) prg (fun p=>p.pids 0)
    (fun _=>rfl) xs h
  refine ⟨work,perm,?_⟩
  rw [runs_eq_runsOn,eq]
  simp [runsOn,List.map_map,Function.comp_def,prg,LaunchProgram.on,IO.invocation,IO.reschedule,axis0]
  intro i hi
  constructor <;> rfl

theorem schedule_safe (rd : Rounding) (plans : Plans) (g : Kernel.Geometry)
    (bounds : RegionName→Nat) (W : SourceSafety.Windows g.request bounds)
    (work : List Nat) (valid : ∀ pid∈work,pid<programs g.request) (s : State Ext) :
    ScheduleSafe bounds (work.map (IO.invocation (model rd plans) .accumulator g)) s := by
  induction work generalizing s with
  | nil=>trivial
  | cons pid rest ih=>
    exact ⟨actual_safe rd plans g.request .accumulator bounds W pid (valid pid (by simp)) s,
      fun t _=>ih (fun j hj=>valid j (by simp [hj])) t⟩

theorem complete (g : Kernel.Geometry) (schedule : Schedule) (R : Rules) :
    original g schedule ≡[R] candidate g schedule := by
  apply RoundedKernelPair.of_equivalent R (p:=original g schedule) (q:=candidate g schedule) rfl
  intro rd ok plans vals adm std bounds hb s cells xs hx ys hy
  obtain ⟨L⟩ := adm.1
  let leftG:=IO.reschedule g g.schedule
  let rightG:=IO.reschedule g schedule
  obtain ⟨left,lp,lx⟩:=serial rd plans g g.schedule xs hx
  obtain ⟨right,rp,ry⟩:=serial rd plans g schedule ys hy
  rw [lx,ry]
  have lperm : left.Perm (List.range (programs leftG.request)):=lp
  have rperm : right.Perm (List.range (programs rightG.request)):=rp
  have bounded : (IO.matmulIO (model rd plans) .accumulator g).InBounds bounds vals:=hb
  have hw := IOBinding.windows (model rd plans) .accumulator g vals bounds bounded
  have wl : SourceSafety.Windows leftG.request bounds:=⟨hw.input,hw.weight,hw.output⟩
  have wr : SourceSafety.Windows rightG.request bounds:=⟨hw.input,hw.weight,hw.output⟩
  obtain ⟨a,ar,ao,af⟩:=complete_grid rd plans .accumulator leftG.request s left lperm L.freshA L.freshB
  obtain ⟨b,br,bo,bf⟩:=complete_grid rd plans .accumulator rightG.request s right rperm L.freshA L.freshB
  refine ⟨schedule_safe rd plans leftG bounds wl left (fun i hi=>List.mem_range.mp (lperm.subset hi)) s,
    schedule_safe rd plans rightG bounds wr right (fun i hi=>List.mem_range.mp (rperm.subset hi)) s,
    a,b,(IOBinding.schedule_run _ _ _ _ _).trans ar,(IOBinding.schedule_run _ _ _ _ _).trans br,?_,?_,?_⟩
  · intro o j _
    have ho : o=(0:Fin 1):=Fin.eq_zero o
    subst o
    have h1:=ao j.1.val j.1.isLt j.2.1.val j.2.1.isLt
    have h2:=bo j.1.val j.1.isLt j.2.1.val j.2.1.isLt
    change a.mem g.C (max g.columns 1*j.1.val+j.2.1.val)=
      .mk .fp32 (reference rd plans .accumulator leftG.request s j.1.val j.2.1.val) at h1
    change b.mem g.C (max g.columns 1*j.1.val+j.2.1.val)=
      .mk .fp32 (reference rd plans .accumulator rightG.request s j.1.val j.2.1.val) at h2
    have refs : reference rd plans .accumulator leftG.request s j.1.val j.2.1.val=
      reference rd plans .accumulator rightG.request s j.1.val j.2.1.val:=rfl
    change mapCell id (a.mem g.C (j.1.val*max g.columns 1+j.2.1.val)) =
      mapCell id (b.mem g.C (j.1.val*max g.columns 1+j.2.1.val))
    rw [Nat.mul_comm j.1.val,h1,h2,refs]
  · intro reg off outside
    exact af reg off (IOBinding.outside (model rd plans) .accumulator g vals reg off outside)
  · intro reg off outside
    exact bf reg off (IOBinding.outside (model rd plans) .accumulator g vals reg off outside)
#axiomsClean serial
#axiomsClean schedule_safe
#axiomsClean complete
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
