import bench.tritonbench_g.parallel_attention.Proofs.RoundedQuery
namespace VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ParallelAttention IOData
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

theorem forward_no_strong_refutation (shape : Shape) (scale : ℝ) :
    ¬ ((originalForward shape scale).pair (candidateForward shape scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,p,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=forwardKernel (forwardConfig shape scale)
  let right:=Fused.forward (forwardConfig shape scale)
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun g=>(right,g)
  have hy : Serialization ((candidateForward shape scale).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r p) s=runSchedule (runs ys r p) s := by
    rw [eq,runs_eq_runsOn,runs_eq_runsOn]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun g:LaunchProgram=>g.on left (model r p))
      (fun g:LaunchProgram=>g.on right (model r p))
      (fun g t=>(forward_source r p (forwardConfig shape scale) ((g.on left (model r p)).initial t)).1)
      (fun g t b=>(forward_source r p (forwardConfig shape scale) ((g.on left (model r p)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

def listed (jobs : List (Invocation Ext)) : List (ComputeKernel×LaunchProgram) :=
  jobs.map fun j=>(j.kernel,programOf j)

theorem singleton_serializes (jobs : List (Invocation Ext)) (order : List (ComputeKernel×LaunchProgram))
    (h : Serialization (KernelLaunch.each jobs) order) : order=listed jobs := by
  induction jobs generalizing order with
  | nil=>exact (serialization_nil_iff _).mp h
  | cons j rest ih=>
    change Serialization (⟨j.kernel,[programOf j]⟩::KernelLaunch.each rest) order at h
    obtain ⟨ps,tail,perm,hr,eq⟩:=(serialization_cons_iff _ _ _).mp h
    have ep:=List.perm_singleton.mp perm
    rw [eq,ep,ih tail hr]
    rfl

def actualJob (r : Rounding) (p : RoundedExt.Plans) (j : Invocation Ext) := (programOf j).on j.kernel (model r p)
def queryOld (shape : Shape) (scale : ℝ) (i : Program shape 64) := IOData.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _=>default⟩ shape scale i
def queryNew (shape : Shape) (scale : ℝ) (i : Program shape 64) := Fused.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _=>default⟩ shape scale i
def kv (shape : Shape) (scale : ℝ) (i : Program shape 64) := IOData.keyValueJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _=>default⟩ shape scale i

theorem backward_jobs (r : Rounding) (p : RoundedExt.Plans) (shape : Shape) (scale : ℝ) (work : List (Program shape 64)) :
    List.Forall₂ Fused.JobEq
      ((work.flatMap fun i=>[queryOld shape scale i,kv shape scale i]).map (actualJob r p))
      ((work.flatMap fun i=>[queryNew shape scale i,kv shape scale i]).map (actualJob r p)) := by
  induction work with
  | nil=>exact .nil
  | cons i rest ih=>
    simp only [List.flatMap_cons,List.cons_append,List.nil_append,List.map_cons]
    refine .cons ⟨?_,?_⟩ (.cons (Fused.JobEq.refl _) ih)
    · intro s
      exact actual_query_run r p (dqConfig shape scale i.tile) _
    · intro b s
      exact actual_query_safe r p (dqConfig shape scale i.tile) b _

theorem backward_no_strong_refutation (shape : Shape) (scale : ℝ) :
    ¬ ((originalBackward shape scale).pair (candidateBackward shape scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,p,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let work:=programs shape 64
  let left:=work.flatMap fun i=>[queryOld shape scale i,kv shape scale i]
  let right:=work.flatMap fun i=>[queryNew shape scale i,kv shape scale i]
  have le : xs=listed left := singleton_serializes _ _ hxs
  have hy : Serialization ((candidateBackward shape scale).launches vals) (listed right) := by
    have h:=Serialization.listed (KernelLaunch.each right)
    have e : (KernelLaunch.each right).flatMap (fun l=>l.programs.map (fun g=>(l.kernel,g)))=listed right := by
      generalize right=jobs
      induction jobs with
      | nil=>rfl
      | cons j rest ih=>
        simp only [KernelLaunch.each,List.map_cons,List.flatMap_cons,List.cons_append,List.nil_append,listed]
        simpa only [KernelLaunch.each,listed] using congrArg (List.cons (j.kernel,programOf j)) ih
    rw [e] at h
    exact h
  obtain ⟨_,z,br,o,j,active,ne⟩:=rest _ hy
  have same : runSchedule (runs xs r p) s=runSchedule (runs (listed right) r p) s := by
    rw [le,runs_eq_runsOn,runs_eq_runsOn]
    simp only [listed,runsOn,List.map_map,Function.comp_def,actualJob]
    exact Fused.schedule_run (backward_jobs r p shape scale work) s
  rw [ar,br] at same
  cases same
  exact ne rfl
#axiomsClean forward_no_strong_refutation
#axiomsClean singleton_serializes
#axiomsClean backward_jobs
#axiomsClean backward_no_strong_refutation
end
end VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
