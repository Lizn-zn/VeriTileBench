import bench.tritonbench_g.iv_dependent_matmul.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels Whole
open IvDependentMatmul
noncomputable section

private def g : Kernel.Geometry := ⟨"A","B","C",1,1,1,1,1,1,by decide,by decide,by decide,.preLoad⟩
private def vals : (IO.FP.io g .postLoad).Inputs := fun _ _=>defaultValue _
private def bounds (r : RegionName) : Nat := if r∈(["A","B","C"] : List RegionName) then 1 else 0
private def s : State Ext where
  mem:=fun _ _=>.mk .fp32 (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

private def layout : IO.Layout g where
  freshA:=by decide
  freshB:=by decide
  baseA:=0
  baseB:=4
  baseC:=8
  physicalFreshA:=by decide
  physicalFreshB:=by decide
  alignA:=by decide
  alignB:=by decide
  alignC:=by decide
  inputAddressable:=by decide
  weightAddressable:=by decide
  outputAddressable:=by decide

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible g .postLoad vals ∧
    StandardInputs (IO.FP.io g .postLoad) vals ∧ (IO.FP.io g .postLoad).InBounds bounds vals ∧
    (IO.FP.io g .postLoad).InputCells vals s ∧ programs g.request=1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨⟨layout⟩,⟨by decide,by decide,by decide,by decide⟩,by decide⟩,?_,?_,?_,rfl⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["A","B","C"] : List RegionName) at h
      simp [bounds,h]
    · intro i j _
      change Fin 2 at i
      fin_cases i <;> rcases j with ⟨a,b,⟨⟩⟩ <;>
        have ha : a.val=0:=Nat.lt_one_iff.mp a.isLt
      all_goals have hb : b.val=0:=Nat.lt_one_iff.mp b.isLt
      all_goals first | change a.val*1+b.val < bounds "A" | change a.val*1+b.val < bounds "B"
      all_goals simp [ha,hb,bounds,g]
    · intro i j _
      change Fin 1 at i
      fin_cases i
      rcases j with ⟨a,b,⟨⟩⟩
      have ha : a.val=0:=Nat.lt_one_iff.mp a.isLt
      have hb : b.val=0:=Nat.lt_one_iff.mp b.isLt
      change a.val*1+b.val < bounds "C"
      simp [ha,hb,bounds]
    · intro i;exact i.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
