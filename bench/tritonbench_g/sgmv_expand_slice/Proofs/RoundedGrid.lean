import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedDotBridge
import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedOrderedResult
import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedTypedCells
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 40000
set_option linter.unusedSimpArgs false

theorem equivalence_full_on (starts lengths adapters : MetadataWidth) (add : Bool)
    (original_congr : ∀ (r : Rounding) (plans : Plans) (p : KernelArgs) (s : State Ext),
      exec (model r plans) (kernel (abi starts lengths adapters add) p) s =
        exec (adapted r plans) (kernel (abi starts lengths adapters add) p) s ∧
      ∀ bounds, TraceSafe (model r plans) bounds (kernel (abi starts lengths adapters add) p) s ↔
        TraceSafe (adapted r plans) bounds (kernel (abi starts lengths adapters add) p) s)
    (candidate_congr : ∀ (r : Rounding) (plans : Plans) (p : KernelArgs) (s : State Ext),
      exec (model r plans) (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s =
        exec (adapted r plans) (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s ∧
      ∀ bounds, TraceSafe (model r plans) bounds (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s ↔
        TraceSafe (adapted r plans) bounds (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters add) p) s)
    (p : KernelArgs)
    (shape : Shape) (segments : List Segment) (R : Rules) :
    original starts lengths adapters add p shape segments ≡[R] candidate starts lengths adapters add p shape segments := by
  apply RoundedKernelPair.of_equivalent R (p:=original starts lengths adapters add p shape segments)
    (q:=candidate starts lengths adapters add p shape segments) rfl
  intro r ok plans vals adm std bounds inside initial cells xs hxs ys hys
  rcases adm with ⟨md,sep,fits,inner,cols,slice,capacity,layout⟩
  let a := abi starts lengths adapters add
  let M := model r plans
  let D := dot r plans
  let back := adapted r plans
  have binding : (PublicIO.io back a p shape segments).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have inb : (PublicIO.io back a p shape segments).InBounds bounds vals := by
    refine ⟨⟨inside.1,inside.2.1,?_,inside.2.2.2⟩,?_⟩
    · intro o j _
      exact inside.2.2.1 o j trivial
    · intro o j _
      exact inside.2.2.1 o j trivial
  have meta0 := PublicIO.binding_metadata back a p shape segments vals md initial binding
  have mb := PublicIO.bounds_metadata back a p shape segments vals bounds inb
  have data := PublicIO.data_bounds back a p shape segments vals bounds inb
  have memory := PublicIO.binding_inputs back a rfl rfl p shape segments vals initial binding inner cols
  have output := PublicIO.binding_output back a rfl p shape segments vals initial binding
  have typed : TypedOutput p shape initial := by
    intro row col hr hc
    have eq := cells (⟨2,by decide⟩ : Fin 6) (⟨row,hr⟩,⟨col,hc⟩,()) trivial
    exact ⟨_,eq⟩
  have hx : Serialization (launchList (kernel a) p shape 0 segments) xs := by
    rw [←public_launches]
    exact hxs
  have hy : Serialization (launchList (ByteSeparated.IndexReuse.kernel a) p shape 0 segments) ys := by
    rw [←public_launches]
    exact hys
  obtain ⟨l,lo,le⟩:=serial (kernel a) p shape 0 segments xs hx
  obtain ⟨rr,ro,re⟩:=serial (ByteSeparated.IndexReuse.kernel a) p shape 0 segments ys hy
  have ls : runs xs r plans=l.map (PublicIO.invocation M a p) := by
    rw [runs_eq_runsOn,le]
    simp only [runsOn,List.map_map,Function.comp_def,item]
    rfl
  have rs : runs ys r plans=rr.map (ByteSeparated.IndexPair.invocation M a p) := by
    rw [runs_eq_runsOn,re]
    simp only [runsOn,List.map_map,Function.comp_def,item]
    rfl
  let X := PublicIO.inputValues vals
  let W := PublicIO.weightValues vals
  let previous := PublicIO.entryValues vals
  let update := fun seg=>cellUpdate M D a p shape seg X W
  have law : ∀ batch seg,seg∈segments → seg.active → 0<shape.columns →
      SourceGrid.ValueLaw M D a {p with batch:=batch} shape seg X W id (update seg) := by
    intro batch seg hs live positive
    exact value_law M D a {p with batch:=batch} shape seg X W (fits seg hs) live positive slice capacity
  have whole (js : List Job) (serial : BatchOrder shape.columns 0 segments js) :=
    ordered_result M D a p shape segments X W update law sep fits slice capacity layout
      0 js serial initial previous memory output meta0
  have infos (js : List Job) (serial : BatchOrder shape.columns 0 segments js) :
      ∀ j∈js,PublicIO.JobInfo bounds p shape segments initial j :=
    fun j h=>PublicIO.jobs_info bounds p shape segments 0 initial meta0 mb j ((order_mem _ _ _ _ serial).subset h)
  obtain ⟨left,lrun,lout,_⟩ := whole l lo
  obtain ⟨right,rrun,rout,_⟩ := whole rr ro
  have lr : runSchedule (l.map (PublicIO.invocation back a p)) initial=some left :=
    (PublicIO.schedule_run back a p l initial).trans lrun
  have rr0 : runSchedule (rr.map (PublicIO.invocation back a p)) initial=some right :=
    (PublicIO.schedule_run back a p rr initial).trans rrun
  have ltyped := typed_schedule M D a rfl p shape segments sep cols bounds l initial (infos l lo) typed left lr
  have rtyped := typed_schedule M D a rfl p shape segments sep cols bounds rr initial (infos rr ro) typed right rr0
  have sl := PublicIO.schedule_safe_frame M D a rfl rfl p shape segments sep fits inner cols slice capacity layout
    bounds data l initial (infos l lo)
  have sr := PublicIO.schedule_safe_frame M D a rfl rfl p shape segments sep fits inner cols slice capacity layout
    bounds data rr initial (infos rr ro)
  have peer := ByteSeparated.IndexPair.schedule_pair M D a rfl rfl rfl p shape segments sep fits inner cols slice
    capacity layout bounds data rr initial (infos rr ro)
  have gc1 := schedule_congruence (PublicIO.invocation M a p) (PublicIO.invocation back a p)
    (fun j s=> (original_congr r plans {p with batch:=j.batch}
      ((PublicIO.invocation M a p j).initial s)).1)
    (fun j s b=> (original_congr r plans {p with batch:=j.batch}
      ((PublicIO.invocation M a p j).initial s)).2 b) l initial
  have gc2 := schedule_congruence (ByteSeparated.IndexPair.invocation M a p) (ByteSeparated.IndexPair.invocation back a p)
    (fun j s=> (candidate_congr r plans {p with batch:=j.batch}
      ((ByteSeparated.IndexPair.invocation M a p j).initial s)).1)
    (fun j s b=> (candidate_congr r plans {p with batch:=j.batch}
      ((ByteSeparated.IndexPair.invocation M a p j).initial s)).2 b) rr initial
  have outside (reg : RegionName) (off : Nat) (h : (IO.FP.io p shape segments).Outside vals reg off) :
      ¬ PublicIO.Footprint p shape segments reg off := by
    apply PublicIO.outside_footprint back a p shape segments fits capacity vals reg off
    refine ⟨?_,h.2⟩
    intro o j _
    exact h.1 o j trivial
  refine ⟨?_,?_,left,right,?_,?_,?_,?_,?_⟩
  · rw [ls]; exact (gc1.2 bounds).mpr sl.1
  · rw [rs]; exact (gc2.2 bounds).mpr peer.1
  · rw [ls,gc1.1]; exact lr
  · rw [rs,gc2.1,peer.2.1]; exact rr0
  · intro o j _
    have ho : o=(0:Fin 1) := Fin.eq_zero o
    subst o
    let row := j.1.val
    let col := j.2.1.val
    let off := row*p.outputRowStride+col*p.outputColumnStride
    obtain ⟨u,hu⟩:=ltyped row col j.1.isLt j.2.1.isLt
    obtain ⟨v,hv⟩:=rtyped row col j.1.isLt j.2.1.isLt
    have el := lout row col j.1.isLt j.2.1.isLt
    have er := rout row col j.1.isLt j.2.1.isLt
    change (left.mem p.output off).read .real = _ at el
    change (right.mem p.output off).read .real = _ at er
    rw [hu,Cell.read_same] at el
    rw [hv,Cell.read_same] at er
    change mapCell id (left.mem p.output off)=mapCell id (right.mem p.output off)
    rw [hu,hv,el.trans er.symm]
  · intro reg off h
    exact sl.2 left lr reg off (outside reg off h)
  · intro reg off h
    exact sr.2 right rr0 reg off (outside reg off h)

#axiomsClean equivalence_full_on
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
