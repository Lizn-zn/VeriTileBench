import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionGrid
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem completeDimension (c : DimConfig) (wide : Bool) (R : Rules) : originalDimension c wide ≡[R] candidateDimension c wide := by
  apply RoundedKernelPair.of_equivalent R (p:=originalDimension c wide) (q:=candidateDimension c wide) rfl
  intro r ok plans vals adm std bounds hb s cells xs hx ys hy
  obtain ⟨left,lp,lx⟩:=Dim.serialized r plans c Bool.false wide xs hx
  obtain ⟨right,rp,ry⟩:=Dim.serialized r plans c Bool.true wide ys hy
  rw [lx,ry]
  have leftValid (job : Nat×Nat) (member : job∈left) := BoundSource.group_inner c job (lp.subset member)
  have rightValid (job : Nat×Nat) (member : job∈right) := BoundSource.group_inner c job (rp.subset member)
  have input (row col inner : Nat) (hr : row<c.outer) (hc : col<c.extent) (hi : inner<c.inner) :
      row*c.extent*c.inner+col*c.inner+inner<bounds BoundSource.X :=
    hb.2.1 (0 : Fin 1) (⟨row,hr⟩,⟨col,hc⟩,⟨inner,hi⟩,PUnit.unit) trivial
  have output (row inner : Nat) (hr : row<c.outer) (hi : inner<c.inner) :
      row*c.inner+inner<bounds (Region.cast BoundSource.O) :=
    hb.2.2.1 (0 : Fin 1) (⟨row,hr⟩,⟨inner,hi⟩,PUnit.unit) trivial
  obtain ⟨a,ar,ao,af⟩:=Dim.grid_execution r plans c Bool.false wide left leftValid s s rfl
  obtain ⟨b,br,bo,bf⟩:=Dim.grid_execution r plans c Bool.true wide right rightValid s s rfl
  refine ⟨Dim.schedule_safe r plans c Bool.false wide left leftValid s bounds input output,
    Dim.schedule_safe r plans c Bool.true wide right rightValid s bounds input output,a,b,ar,br,?_,?_,?_⟩
  · intro o j _
    have ho : o=(0 : Fin 1):=Fin.eq_zero o
    subst o
    have member : (j.1.val/128,j.2.1.val)∈BoundSource.groups c := by
      simp only [BoundSource.groups,List.mem_flatMap,List.mem_map,List.mem_range]
      exact ⟨j.1.val/128,by have h:=j.1.isLt;omega,j.2.1.val,j.2.1.isLt,rfl⟩
    have x:=ao j.1.val j.2.1.val j.1.isLt j.2.1.isLt
    have y:=bo j.1.val j.2.1.val j.1.isLt j.2.1.isLt
    rw [if_pos (lp.mem_iff.mpr member)] at x
    rw [if_pos (rp.mem_iff.mpr member)] at y
    change mapCell id (a.mem (Region.cast BoundSource.O) (j.1.val*c.inner+j.2.1.val)) =
      mapCell id (b.mem (Region.cast BoundSource.O) (j.1.val*c.inner+j.2.1.val))
    rw [x,y]
  · intro reg off outside
    apply af
    by_cases ne:reg≠Region.cast BoundSource.O
    · exact Or.inl ne
    · right
      intro row inner hr hi
      exact (outside.1 (0:Fin 1) (⟨row,hr⟩,⟨inner,hi⟩,PUnit.unit) trivial).resolve_left ne
  · intro reg off outside
    apply bf
    by_cases ne:reg≠Region.cast BoundSource.O
    · exact Or.inl ne
    · right
      intro row inner hr hi
      exact (outside.1 (0:Fin 1) (⟨row,hr⟩,⟨inner,hi⟩,PUnit.unit) trivial).resolve_left ne
#axiomsClean completeDimension
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
