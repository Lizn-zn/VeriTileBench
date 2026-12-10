import bench.tritonbench_g.triton_argmax.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option linter.unusedSimpArgs false
private def c : DimConfig := ⟨1,1,1,fun _ _ _ => .leaf ⟨0,by decide⟩⟩
private def selected : Selected := .dimension c Bool.true
private def vals : (IO.FP.io selected).Inputs := fun _ _=>defaultValue _
private def bounds (r : RegionName) : Nat := if r∈[BoundSource.X,Region.cast BoundSource.O] then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
theorem legal_dimension_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible selected vals ∧
    StandardInputs (IO.FP.io selected) vals ∧ (IO.FP.io selected).InBounds bounds vals ∧
    (IO.FP.io selected).InputCells vals initial ∧ c.outer=1 := by
  refine ⟨nearestExactSingle_admitsTable,by change 0 < 1; decide,?_,?_,?_,rfl⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉[BoundSource.X,Region.cast BoundSource.O] at h
      simp [bounds,h]
    · intro i j _
      change Fin 1 at i
      fin_cases i
      rcases j with ⟨a,b,d,⟨⟩⟩
      have ha : a.val=0:=Nat.lt_one_iff.mp a.isLt
      have hb : b.val=0:=Nat.lt_one_iff.mp b.isLt
      have hd : d.val=0:=Nat.lt_one_iff.mp d.isLt
      change a.val*1*1+b.val*1+d.val < bounds BoundSource.X
      simp [ha,hb,hd,bounds]
    · intro i j _
      change Fin 1 at i
      fin_cases i
      rcases j with ⟨a,b,⟨⟩⟩
      have ha : a.val=0:=Nat.lt_one_iff.mp a.isLt
      have hb : b.val=0:=Nat.lt_one_iff.mp b.isLt
      change a.val*1+b.val<bounds (Region.cast BoundSource.O)
      simp [ha,hb,bounds]
    · intro i;exact i.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    rfl
#axiomsClean legal_dimension_inputs
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
