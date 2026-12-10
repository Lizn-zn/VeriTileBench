import bench.tritonbench_g.token_softmax_bloom.FPEquiv
import bench.tritonbench_g.token_softmax_bloom.Proofs.LegacyFPEquiv
import bench.tritonbench_g.token_softmax_llama.Proofs.RoundedPair
import bench.tritonbench_g.token_softmax_llama.Proofs.RoundedEmptyAxis
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 20000

theorem candidate_same (p : Parameters) : KernelRewrite.candidateKernel p=TokenSoftmaxLlama.KernelSource.candidateKernel p := rfl

theorem actual_congr (M : Algebra Ext) (p : Parameters) (s : State Ext) :
    exec M (kernel .fp32 p) s=exec M (KernelRewrite.candidateKernel p) s ∧
    ∀ bounds, TraceSafe M bounds (kernel .fp32 p) s ↔ TraceSafe M bounds (KernelRewrite.candidateKernel p) s := by
  rw [candidate_same]
  exact TokenSoftmaxLlama.RoundedPair.congr M p s

theorem no_strong_refutation (p : Parameters) (work : List Grid.PID) :
    ¬ ((original p work).pair (candidate p work)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=kernel .fp32 p
  let right:=KernelRewrite.candidateKernel p
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate p work).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
      (fun j t=>(actual_congr _ p ((j.on left (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun j t b=>(actual_congr _ p ((j.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

#axiomsClean candidate_same
#axiomsClean actual_congr
#axiomsClean no_strong_refutation
#axiomsClean TokenSoftmaxLlama.RoundedEmptyAxis.legal_empty_bloom
open TokenSoftmaxLlama.RoundedEmptyAxis in
theorem public_empty_run_bloom (M : Algebra Ext)
    (vals : (IO.FP.io emptyParameters oneWork).Inputs)
    (s : State Ext) (xs ys : List (ComputeKernel × LaunchProgram))
    (hx : Serialization ((original emptyParameters oneWork).launches vals) xs)
    (hy : Serialization ((candidate emptyParameters oneWork).launches vals) ys) :
    runSchedule (runsOn xs M) s=none ∧ runSchedule (runsOn ys M) s=none :=
  TokenSoftmaxLlama.RoundedEmptyAxis.public_empty_run M vals s xs ys hx hy
#axiomsClean public_empty_run_bloom
end
end VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
