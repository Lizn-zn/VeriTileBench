import bench.tritonbench_g.matmul_persistent_triton.FPEquiv
import bench.tritonbench_g.matmul_persistent_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.MatmulPersistentTriton
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
private def source (v : Bool) (p : Core.Parameters) : ComputeKernel := if v then Pair.candidate p else Core.source p

theorem no_strong_refutation (p : Core.Parameters) :
    ¬ ((original p).pair (candidate p)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp hxs
  let ys:=ps.map fun g=>(source Bool.true p,g)
  have hy : Serialization ((candidate p).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  let M:=FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun g:LaunchProgram=>g.on (source Bool.false p) M)
      (fun g:LaunchProgram=>g.on (source Bool.true p) M)
      (fun g t=>Pair.kernel_equal M p ((g.on (source Bool.false p) M).initial t))
      (fun g t b=>Pair.kernel_safety_equal M p b ((g.on (source Bool.false p) M).initial t))
      ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

private def p : Core.Parameters := ⟨⟨129,1,1,2,.fp16⟩,1,1,1,1,0,1⟩
private def lane : Core.CIndex := (0,0,())
private def vals : (IO.FP.io p).Inputs := fun _ _ => defaultValue _
private def bounds (r : RegionName) : Nat := if r="A" then 129 else if r="B"∨r="C" then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .fp16 (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

/-- A legal current public shape has two different actual persistent CTA
tiles with active output lanes whose physical C addresses coincide. -/
theorem legal_overlap :
    AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧ StandardInputs (IO.FP.io p) vals ∧
    (IO.FP.io p).InBounds bounds vals ∧ (IO.FP.io p).InputCells vals initial ∧
    p.problem.grid=2 ∧
    0<p.problem.work 0 ∧ 0<p.problem.work 1 ∧
    p.problem.tile 0 0≠p.problem.tile 1 0 ∧
    Core.active p (p.problem.tile 0 0) lane ∧ Core.active p (p.problem.tile 1 0) lane ∧
    Core.cOffset p (p.problem.tile 0 0) lane=Core.cOffset p (p.problem.tile 1 0) lane := by
  refine ⟨nearestExactSingle_admitsTable,by change 0<p.problem.SMS; decide,?_,?_,?_,by decide,by decide,by decide,by decide,by decide,by decide,by decide⟩
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      change r∉(["A","B","C"]:List RegionName) at outside
      have ha : r≠"A" := fun e=>outside (by rw [e]; decide)
      have hb : r≠"B" := fun e=>outside (by rw [e]; decide)
      have hc : r≠"C" := fun e=>outside (by rw [e]; decide)
      simp [bounds,ha,hb,hc]
    · intro i j active
      change Fin 2 at i
      fin_cases i
      · have hj : j.1.val<129 := j.1.isLt
        have hk : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
        change j.1.val*1+j.2.1.val*1<129
        omega
      · have hk : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
        have hj : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
        change j.1.val*1+j.2.1.val*1<1
        omega
    · intro i j active
      change Fin 1 at i
      fin_cases i
      have hj : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
      change j.1.val*0+j.2.1.val*1<1
      omega
    · intro i; exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl
#axiomsClean no_strong_refutation
#axiomsClean legal_overlap
end
end VeriTile.Bench.Repairs.MatmulPersistentTritonScalarCast.RoundedFP
