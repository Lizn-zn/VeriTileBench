import bench.tritonbench_g.triton_attention.FPEquiv
import bench.tritonbench_g.triton_attention.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source
open VeriTile.Bench.Repairs.TritonAttention.Whole001
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000

def sourceFor (cand : Bool) (c : Shape) (scale : ℝ) (kind : Native.Kind) : ComputeKernel :=
  if cand then match kind with
    | .forward=>forwardKernel c scale
    | .preprocess=>CandidateSource.preprocessKernel c
    | .backward=>backwardKernel c scale
  else Native.kernelFor c scale kind

theorem source_pair (M : Algebra Ext) (c : Shape) (scale : ℝ) (kind : Native.Kind) (s : State Ext) :
    FP.Structural.exec M (sourceFor Bool.false c scale kind) s =
      FP.Structural.exec M (sourceFor Bool.true c scale kind) s ∧
    ∀ b,TraceSafe M b (sourceFor Bool.false c scale kind) s ↔ TraceSafe M b (sourceFor Bool.true c scale kind) s := by
  cases kind
  · exact ⟨rfl,fun _=>Iff.rfl⟩
  · exact ⟨Pair.kernel_run M c s,fun b=>Pair.kernel_safe M b c s⟩
  · exact ⟨rfl,fun _=>Iff.rfl⟩

def order (cand : Bool) (c : Shape) (scale : ℝ) (fw pw bw : List LaunchProgram) : List (ComputeKernel×LaunchProgram) :=
  fw.map (fun j=>(sourceFor cand c scale .forward,j)) ++
    pw.map (fun j=>(sourceFor cand c scale .preprocess,j)) ++
    bw.map (fun j=>(sourceFor cand c scale .backward,j))

theorem serial_match (c : Shape) (scale : ℝ) (vals : (IO.FP.io c).Inputs) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization ((original c scale).launches vals) xs) :
    ∃ fw pw bw, xs=order Bool.false c scale fw pw bw ∧
      Serialization ((candidate c scale).launches vals) (order Bool.true c scale fw pw bw) := by
  change Serialization [stage (sourceFor Bool.false c scale .forward) c .forward,
    stage (sourceFor Bool.false c scale .preprocess) c .preprocess,
    stage (sourceFor Bool.false c scale .backward) c .backward] xs at hx
  obtain ⟨fw,tail,hf,ht,eqf⟩:=(serialization_cons_iff _ _ _).mp hx
  obtain ⟨pw,rest,hp,hr,eqp⟩:=(serialization_cons_iff _ _ _).mp ht
  obtain ⟨bw,hb,eqb⟩:=(serialization_launch _ _).mp hr
  refine ⟨fw,pw,bw,?_ ,?_⟩
  · rw [eqf,eqp,eqb,order,List.append_assoc]
    rfl
  · unfold order
    change Serialization [stage (sourceFor Bool.true c scale .forward) c .forward,
      stage (sourceFor Bool.true c scale .preprocess) c .preprocess,
      stage (sourceFor Bool.true c scale .backward) c .backward] _
    rw [List.append_assoc]
    exact Serialization.cons hf (Serialization.cons hp ((serialization_launch _ _).mpr ⟨bw,hb,rfl⟩))

theorem schedule_same (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ)
    (fw pw bw : List LaunchProgram) (s : State Ext) :
    runSchedule (runs (order Bool.false c scale fw pw bw) r p) s =
      runSchedule (runs (order Bool.true c scale fw pw bw) r p) s ∧
    ∀ b,ScheduleSafe b (runs (order Bool.false c scale fw pw bw) r p) s ↔
      ScheduleSafe b (runs (order Bool.true c scale fw pw bw) r p) s := by
  let M := RoundedKernelPair.backend r p
  let work : List (Native.Kind × LaunchProgram) := fw.map (fun g=>(.forward,g)) ++
    pw.map (fun g=>(.preprocess,g)) ++ bw.map (fun g=>(.backward,g))
  let job (cand : Bool) (entry : Native.Kind × LaunchProgram) := entry.2.on (sourceFor cand c scale entry.1) M
  have jobsEq (cand : Bool) : runs (order cand c scale fw pw bw) r p=work.map (job cand) := by
    simp [runs_eq_runsOn,order,runsOn,work,job,List.map_append,List.map_map,Function.comp_def]
    rfl
  rw [jobsEq,jobsEq]
  exact schedule_congruence (job Bool.false) (job Bool.true)
    (fun g u=>(source_pair M c scale g.1 ((job Bool.false g).initial u)).1)
    (fun g u b=>(source_pair M c scale g.1 ((job Bool.false g).initial u)).2 b) work s

theorem no_strong_refutation (c : Shape) (scale : ℝ) :
    ¬ ((original c scale).pair (candidate c scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨fw,pw,bw,eq,hy⟩:=serial_match c scale vals xs hxs
  obtain ⟨_,z,br,o,j,active,ne⟩:=rest _ hy
  rw [eq] at ar
  have same := (schedule_same r plans c scale fw pw bw s).1
  rw [ar,br] at same
  cases same
  exact ne rfl
#axiomsClean source_pair
#axiomsClean serial_match
#axiomsClean schedule_same
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP
