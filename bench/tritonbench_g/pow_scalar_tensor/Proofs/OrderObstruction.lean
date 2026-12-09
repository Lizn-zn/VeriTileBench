import bench.tritonbench_g.pow_scalar_tensor.FPEquiv
import bench.tritonbench_g.pow_scalar_tensor.Proofs.LegacyFPEquiv
import bench.tritonbench_g.pow_scalar_tensor.Proofs.IOInterface
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ReluStridedBuffer
open VeriTile.Bench.TritonBenchG.PowScalarTensor WholeTile
open StructuralGrid StructuralControl
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private def inputView : SignedView.View := ⟨"X",0,1⟩
private def outputView : SignedView.View := ⟨"Y",0,0⟩
private def geom : Checked.Parameters := parameters 2 (KernelInterface.arguments inputView outputView 513)
private def initial : State Ext where
  mem := fun r o => Cell.mk .fp32 (.fin (if r="X" ∧ 512≤o then 1 else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d
private def values : (IO.FP.io 2 inputView outputView 513).Inputs :=
  Fin.cases (fun j => Ext.fin (if 512 ≤ j.1.val then 1 else 0)) (fun i => i.elim0)
private def bounds (r : RegionName) := if r="X" then 513 else if r="Y" then 1 else 0
private theorem base_pow (x : ℝ) : scalarResult Exact.back 2 (.fin x) = Ext.fin ((2 : ℝ)^x) := by
  unfold scalarResult scalarBase
  rw [Exact.back_literal,Exact.back_cast,Exact.back_cast,Exact.back_cast,Exact.back_pow _ _ _ _ (by norm_num),Exact.back_cast]
private def inv (side : Bool) (pid : Nat) : Invocation Ext := Interface.invocation Exact.back 2 side inputView outputView 513 pid
private theorem one_run (side : Bool) (pid : Nat) (s : State Ext) : ∃ t, (inv side pid).run s=some t ∧ t.mem=tileOutput Exact.back (config geom side) pid s.mem := by
  have hi : kernelIds geom ((inv side pid).initial s)=[pid] := by
    have h : geom.oneTile=Bool.true := by decide
    simp [kernelIds,h,inv,Interface.invocation,Invocation.initial,bindRegisters]
  obtain ⟨t,flat,ran,other,obs⟩ := kernel_execution Exact.back geom side ((inv side pid).initial s)
  rw [hi] at other
  have eq : flat=flatState (tileOutput Exact.back (config geom side)) pid ((inv side pid).initial s) := by
    apply Option.some.inj
    simpa [runTiles,flatTile] using other.symm
  refine ⟨t,ran,?_⟩
  rw [obs.1,eq]
  rfl
private def rawVal (i : Nat) : Ext := Ext.fin (if 512 ≤ i then 1 else 0)
private theorem inputs_initial (i : Nat) : initial.mem "X" i=Cell.mk .fp32 (rawVal i) := by simp [initial,rawVal]
private theorem projection (side : Bool) (pid : Nat) (hp : pid<2) (mem : WholeTile.Memory Ext)
    (input : ∀ i,mem "X" i=Cell.mk .fp32 (rawVal i)) :
    tileOutput Exact.back (config geom side) pid mem "Y" 0 = Cell.mk .fp32 (.fin (if pid=0 then 1 else 2)) ∧
    ∀ i,tileOutput Exact.back (config geom side) pid mem "X" i=mem "X" i := by
  have geomB : (config geom side).B=512 := rfl
  have geomN : (config geom side).n=513 := rfl
  have iRegion : (config geom side).inputView.region="X" := rfl
  have oRegion : (config geom side).outputView.region="Y" := rfl
  have iOff (i : Nat) : (config geom side).inputView.address i=i := by change (0+(i:Int)*1).toNat=i; simp
  have oOff (i : Nat) : (config geom side).outputView.address i=0 := by change (0+(i:Int)*0).toNat=0; simp
  let c := config geom side
  let laneValue (j : TileIndex [c.B]) := Cell.mk .fp32 (scalarResult Exact.back c.base ((mem c.inputView.region (c.inputView.address (pid*c.B+j.1.val))).read .fp32))
  let dst := Cell.mk .fp32 (.fin (if pid=0 then 1 else 2) : Ext)
  have lane_eq (j : TileIndex [c.B]) : laneValue j=dst := by
    change Cell.mk .fp32 (scalarResult Exact.back 2 ((mem c.inputView.region (c.inputView.address (pid*c.B+j.1.val))).read .fp32))=dst
    rw [iRegion,iOff,input,Cell.read_same]
    unfold rawVal dst
    have hj : j.1.val<512 := by simpa [c,geomB] using j.1.isLt
    by_cases h : pid=0
    · subst pid; simp [base_pow,show ¬512≤j.1.val from by omega]
    · have he : pid=1 := by omega
      subst pid
      have hc : 512≤c.B+j.1.val := by simp [c,geomB]
      simp [hc,base_pow]
  have writes (lanes : List (TileIndex [c.B])) (m : WholeTile.Memory Ext) :
      let final := lanes.foldl (fun current i => if pid*c.B+i.1.val<c.n then writeCell current "Y" 0 (laneValue i) else current) m
      (final "Y" 0=if ∃ j∈lanes,pid*c.B+j.1.val<c.n then dst else m "Y" 0) ∧ ∀ i,final "X" i=m "X" i := by
    induction lanes generalizing m with
    | nil => simp
    | cons j js ih =>
      simp only [List.foldl_cons]
      by_cases active : pid*c.B+j.1.val<c.n
      · simp only [active,if_true]
        rw [lane_eq j]
        obtain ⟨hy,hx⟩ := ih (writeCell m "Y" 0 dst)
        constructor
        · have hasActive : ∃ k∈j::js,pid*c.B+k.1.val<c.n := ⟨j,by simp,active⟩
          rw [if_pos hasActive,hy]
          split <;> simp [writeCell]
        · intro i; rw [hx]; simp [writeCell]
      · simp only [active,if_false]
        have eq : (∃ k∈j::js,pid*c.B+k.1.val<c.n) ↔ ∃ k∈js,pid*c.B+k.1.val<c.n := by simp [List.mem_cons,active]
        simpa only [eq] using ih m
  have live : ∃ j∈TileShape.allIndices [c.B], pid*c.B+j.1.val<c.n := by
    let j : TileIndex [c.B] := (⟨0,by change 0<(config geom side).B; rw [geomB]; decide⟩,())
    refine ⟨j,TileShape.mem_allIndices _ _,?_⟩
    change pid*c.B+0<c.n
    have B : c.B=512 := geomB
    have N : c.n=513 := geomN
    rw [B,N]; omega
  have eq := writes (TileShape.allIndices [c.B]) mem
  dsimp only at eq
  rw [if_pos live] at eq
  unfold tileOutput
  simpa only [oRegion,oOff,laneValue,c,dst] using eq
private theorem run_pair (side : Bool) (a b : Nat) (ha : a<2) (hb : b<2) :
    ∃ t, runSchedule [inv side a,inv side b] initial=some t ∧ t.mem "Y" 0=Cell.mk .fp32 (.fin (if b=0 then 1 else 2)) := by
  obtain ⟨u,ru,mu⟩ := one_run side a initial
  have au : ∀ i,u.mem "X" i=Cell.mk .fp32 (rawVal i) := by
    intro i; rw [mu,(projection side a ha initial.mem inputs_initial).2 i]; exact inputs_initial i
  obtain ⟨v,rv,mv⟩ := one_run side b u
  refine ⟨v,?_,?_⟩
  · simp [runSchedule,ru,rv]
  · rw [mv]; exact (projection side b hb u.mem au).1
private def prog (side : Bool) (pid : Nat) : LaunchProgram := programOf (inv side pid) (inv side pid).arguments
private def order (side : Bool) (ids : List Nat) : List (ComputeKernel × LaunchProgram) :=
  ids.map fun i => (sourceOf side 2 inputView outputView 513,prog side i)
private theorem serialized (side : Bool) (ids : List Nat) (perm : ids.Perm [0,1]) :
    Serialization [.ofInvocations (sourceOf side 2 inputView outputView 513) (jobs side 2 inputView outputView 513)] (order side ids) := by
  apply (serialization_launch _ _).mpr
  refine ⟨ids.map (prog side),?_,?_⟩
  · have count : (KernelInterface.arguments inputView outputView 513).C=2 := by decide
    simpa [KernelLaunch.ofInvocations,jobs,prog,inv,List.map_map,count] using perm.map (prog side)
  · simp [order,List.map_map,Function.comp_def,KernelLaunch.ofInvocations]
private theorem run_serial (side : Bool) (ids : List Nat) : runs (order side ids) exact Exact.plans=ids.map (inv side) := by
  simp [runs_eq_runsOn,runsOn,order,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,inv,Interface.invocation,sourceOf,Exact.back]

/-- Legal exact-table inputs and two actual schedules yield different output
cells because the public view admits a zero output stride. This demonstrates
failure of order-independent readback, not all-orders refutation. -/
theorem order_obstruction :
    AdmitsTable exact ∧ IO.FP.admissible 2 inputView outputView 513 values ∧
    StandardInputs (IO.FP.io 2 inputView outputView 513) values ∧
    (IO.FP.io 2 inputView outputView 513).InBounds bounds values ∧
    (IO.FP.io 2 inputView outputView 513).InputCells values initial ∧
    ∃ xs ys, Serialization ((original 2 inputView outputView 513).launches values) xs ∧
      Serialization ((candidate 2 inputView outputView 513).launches values) ys ∧
      ScheduleSafe bounds (runs xs exact Exact.plans) initial ∧
      ScheduleSafe bounds (runs ys exact Exact.plans) initial ∧
      ∃ a b, runSchedule (runs xs exact Exact.plans) initial=some a ∧
      runSchedule (runs ys exact Exact.plans) initial=some b ∧
      outputCell (IO.FP.io 2 inputView outputView 513) values (0 : Fin 1) (0,()) a≠
        outputCell (IO.FP.io 2 inputView outputView 513) values (0 : Fin 1) (0,()) b := by
  classical
  refine ⟨exact_admitsTable,trivial,?_,?_,?_,order Bool.false [0,1],order Bool.true [1,0],?_,?_,?_,?_,?_⟩
  · intro i j _; change Fin 1 at i; fin_cases i
    change Bounded (rawVal j.1.val)
    unfold rawVal; split
    · exact ⟨1,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h; have hx : r≠"X" := fun eq=>h (eq ▸ by decide); have hy : r≠"Y" := fun eq=>h (eq ▸ by decide)
      simp [bounds,hx,hy]
    · intro i j _; change Fin 1 at i; fin_cases i
      change inputView.address j.1.val<513
      simpa [inputView,SignedView.View.address,SignedView.View.signedAddress] using j.1.isLt
    · intro i j _; change Fin 1 at i; fin_cases i
      change outputView.address j.1.val<1
      simp [outputView,SignedView.View.address,SignedView.View.signedAddress]
    · intro i; exact i.elim0
  · intro i j _; change Fin 1 at i; fin_cases i
    change initial.mem "X" (inputView.address j.1.val)=Cell.mk .fp32 (rawVal j.1.val)
    simpa [inputView,SignedView.View.address,SignedView.View.signedAddress] using inputs_initial j.1.val
  · exact serialized Bool.false [0,1] (List.Perm.refl _)
  · exact serialized Bool.true [1,0] (List.Perm.swap 0 1 [])
  · rw [run_serial]
    exact Interface.schedule_safe Exact.back 2 Bool.false inputView outputView 513 [0,1] bounds
      (fun i hi=>by simpa [inputView,SignedView.View.address,SignedView.View.signedAddress,bounds] using hi)
      (fun i hi=>by simp [outputView,SignedView.View.address,SignedView.View.signedAddress,bounds]) initial
  · rw [run_serial]
    exact Interface.schedule_safe Exact.back 2 Bool.true inputView outputView 513 [1,0] bounds
      (fun i hi=>by simpa [inputView,SignedView.View.address,SignedView.View.signedAddress,bounds] using hi)
      (fun i hi=>by simp [outputView,SignedView.View.address,SignedView.View.signedAddress,bounds]) initial
  · obtain ⟨a,ha,va⟩ := run_pair Bool.false 0 1 (by decide) (by decide)
    obtain ⟨b,hb,vb⟩ := run_pair Bool.true 1 0 (by decide) (by decide)
    refine ⟨a,b,?_,?_,?_⟩
    · rw [run_serial]; exact ha
    · rw [run_serial]; exact hb
    · change mapCell id (a.mem "Y" 0)≠mapCell id (b.mem "Y" 0)
      rw [va,vb]; norm_num [mapCell,mapValue]
#axiomsClean order_obstruction
end
end VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
