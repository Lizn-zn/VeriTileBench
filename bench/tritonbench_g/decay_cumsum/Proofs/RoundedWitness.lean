import bench.tritonbench_g.decay_cumsum.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 3000000
private def h : Call := ⟨1,1,1,1,1,1,by decide,by decide⟩
private def p : Phase := mainPhase h
private def prog : Geometry.Program h p := ⟨0,0,0,by decide,by decide,by decide⟩
private def vals : (IO.FP.io .forward h p prog 1).Inputs := fun _ _=>defaultValue _
private def bounds (r : RegionName) := if r="g"∨r="go" then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible .forward h p prog 1 vals ∧
    StandardInputs (IO.FP.io .forward h p prog 1) vals ∧
    (IO.FP.io .forward h p prog 1).InBounds bounds vals ∧
    (IO.FP.io .forward h p prog 1).InputCells vals initial := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_⟩
  · change p∈phases h
    simp [p,h,phases,mainPhase]
  · intro i j active
    change Fin 1 at i
    fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      change r∉(["g","go"]:List RegionName) at outside
      have hg : r≠"g" := fun eq=>outside (by rw [eq]; decide)
      have ho : r≠"go" := fun eq=>outside (by rw [eq]; decide)
      simp [bounds,hg,ho]
    · intro i j active
      change Fin 1 at i
      fin_cases i
      have ec : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
      have ej : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
      change DecayIO.address h p prog j.1.val j.2.1.val<bounds "g"
      rw [ec,ej]; decide
    · intro i j active
      change Fin 1 at i
      fin_cases i
      have ec : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
      have ej : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
      change DecayIO.address h p prog j.1.val j.2.1.val<bounds "go"
      rw [ec,ej]; decide
    · intro i; exact i.elim0
  · intro i j active
    change Fin 1 at i
    fin_cases i
    rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
