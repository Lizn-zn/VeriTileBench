import bench.tritonbench_g.matmul_triton_autotune.Proofs.RoundedConditional
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole FPValue
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

theorem no_strong_refutation (g : Geometry) : ¬ ((original g).pair (candidate g)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩:=(serialization_launch _ _).mp hxs
  let ys:=ps.map fun pp=>(sourceKernel g.request,pp)
  have hy : Serialization ((candidate g).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,by
      simpa [KernelLaunch.ofInvocations,jobs,job,programOf,List.map_map,Function.comp_def] using perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    change runSchedule (ps.map (fun pp=>pp.on (source g.request.parameters .single) (actual r plans))) s=
      runSchedule (ps.map (fun pp=>pp.on (sourceKernel g.request) (actual r plans))) s
    have same (pp : LaunchProgram) (t : State Ext) : (pp.on (source g.request.parameters .single) (actual r plans)).run t=
        (pp.on (sourceKernel g.request) (actual r plans)).run t :=
      SourcePair.execution_equal (actual r plans) g.request.parameters _
    have eqmap : ∀ ps : List LaunchProgram, ∀ t : State Ext,
        runSchedule (ps.map (fun pp=>pp.on (source g.request.parameters .single) (actual r plans))) t=
        runSchedule (ps.map (fun pp=>pp.on (sourceKernel g.request) (actual r plans))) t := by
      intro ids t
      induction ids generalizing t with
      | nil=>rfl
      | cons pp ids ih=>
        simp only [List.map_cons,runSchedule,same]
        rw [show runSchedule (ids.map (fun pp=>pp.on (source g.request.parameters .single) (actual r plans)))=
          runSchedule (ids.map (fun pp=>pp.on (sourceKernel g.request) (actual r plans))) from funext ih]
    exact eqmap _ _
  rw [ar,br] at same
  cases same
  exact ne rfl

private def g : Geometry := ⟨"A","B","A",1,1,257,1,1,257,1,"",.cuda64⟩
private def vals : (IO.FP.io g).Inputs :=
  Fin.cases (fun _=>Ext.fin 1) (Fin.cases (fun _=>Ext.fin 1) (fun i=>i.elim0))
private def bounds (r : RegionName) : Nat := if r="A" ∨ r="B" then 257 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .fp32 (.fin 1)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
private def lane : FPValue.CIndex g.request.parameters := (⟨0,by decide⟩,⟨0,by decide⟩,())
private def aLane : FPValue.AIndex g.request.parameters := (⟨0,by decide⟩,⟨0,by decide⟩,())
private def plans : Plans where
  sums:=fun _ _ _ _ _=>FP.Equational.ReductionPlan.withSeed _
  dots:=fun k=>.fusedChain (List.finRange k) (.refl _)
  scans:=fun k=>FP.Equational.ReductionPlan.withSeed k

theorem legal_alias : AdmitsTable nearestExactSingle ∧ IO.FP.admissible g vals ∧ StandardInputs (IO.FP.io g) vals ∧
    (IO.FP.io g).InBounds bounds vals ∧ (IO.FP.io g).InputCells vals initial ∧
    programs g.request=2 ∧ g.A=g.C ∧
    FPValue.active g.request.parameters (instanceState g.request 0 initial) lane ∧
    FPValue.active g.request.parameters (instanceState g.request 1 initial) lane ∧
    FPValue.cOffset g.request.parameters (instanceState g.request 0 initial) lane =
      FPValue.aOffset g.request.parameters (instanceState g.request 1 initial) 0 aLane := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,by decide,rfl,by decide,by decide,by decide⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> exact ⟨1,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      change r∉(["A","B","A"]:List RegionName) at outside
      have ha : r≠"A" := fun e=>outside (by rw [e]; decide)
      have hb : r≠"B" := fun e=>outside (by rw [e]; decide)
      simp [bounds,ha,hb]
    · intro i j _
      change Fin 2 at i
      fin_cases i
      · have h1 : j.1.val<1:=j.1.isLt
        have h2 : j.2.1.val<1:=j.2.1.isLt
        change j.1.val*1+j.2.1.val*1<257
        omega
      · have h1 : j.1.val<1:=j.1.isLt
        have h2 : j.2.1.val<257:=j.2.1.isLt
        change j.1.val*257+j.2.1.val*1<257
        omega
    · intro i j _
      have eo : i=(0:Fin 1):=Fin.eq_zero i
      subst i
      have h1 : j.1.val<1:=j.1.isLt
      have h2 : j.2.1.val<257:=j.2.1.isLt
      change 257*j.1.val+j.2.1.val<257
      omega
    · intro i; exact i.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl
/-- A legal first CTA actually retags an A cell as FP16; the next CTA's
    genuine FP32 load observes the default zero rather than the admitted one. -/
theorem actual_read_changed (r : Rounding) (pl : Plans) : ∃ first,
    exec (actual r pl) (source g.request.parameters .single) (instanceState g.request 0 initial)=some first ∧
      aValue (actual r pl) g.request.parameters .single (instanceState g.request 1 initial) 0 aLane=.fin 1 ∧
      aValue (actual r pl) g.request.parameters .single (instanceState g.request 1 first) 0 aLane=.fin 0 := by
  obtain ⟨first,ran,_,post⟩:=local_actual r pl g 0 (by decide) initial
  have w:=post.1 lane (by decide)
  change first.mem "A" 0 = Cell.mk .fp16 _ at w
  refine ⟨first,ran,?_,?_⟩
  · rfl
  · unfold aValue
    rw [if_pos (by decide)]
    have offset : aOffset g.request.parameters (instanceState g.request 1 first) 0 aLane=0 := by
      simp [aOffset,aRow,BM,BN,BK,row,pidM,firstM,FPValue.groupSize,perGroup,blocksM,blocksN,instanceState,g,Geometry.request,Request.parameters,aLane,Config.bm,Config.bn,Config.bk,Config.gm]
    rw [offset]
    change (first.mem "A" 0).read .fp32 = Ext.fin 0
    rw [w]
    rfl

private abbrev witR := nearestExactSingle
private theorem tf_zero : witR.round (some .tf32) (some .fp32) .real 0 = .fin 0 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_zero ⟨11,127,-150⟩
private theorem mma_zero : witR.round (some .mma) (some .fp32) .real 0 = .fin 0 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_zero ⟨24,127,-150⟩
private theorem half_zero : witR.round none none .fp16 0 = .fin 0 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_zero ⟨11,15,-25⟩
private theorem tf_one : witR.round (some .tf32) (some .fp32) .real 1 = .fin 1 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_rep ⟨11,127,-150⟩ (by decide) 1 0 (by norm_num) (by decide) (by norm_num)
private theorem mma_one : witR.round (some .mma) (some .fp32) .real 1 = .fin 1 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_rep ⟨24,127,-150⟩ (by decide) 1 0 (by norm_num) (by decide) (by norm_num)
private theorem half_one : witR.round none none .fp16 1 = .fin 1 := by
  simpa [witR,nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format] using Single.nearestIn_rep ⟨11,15,-25⟩ (by decide) 1 0 (by norm_num) (by decide) (by norm_num)
private theorem zero_init : (numerics witR plans).zero=.fin 0 := by
  simp [numerics,actual,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith]

private theorem masked_dot (s : State Ext) (col : Nat) (x : ℝ) (hx : x=0 ∨ x=1)
    (ha : (s.mem "A" 0).read .fp32=.fin x) (hb : (s.mem "B" col).read .fp32=.fin 1) :
    reference (numerics witR plans) g.request s 0 col = .fin x := by
  have av (t : Fin 32) : (if (t.val < 1) then inputA g.request s 0 t.val else (numerics witR plans).zero) =
      if t.val=0 then .fin x else .fin 0 := by
    by_cases h:t.val=0
    · simp [h,inputA,g,Geometry.request,ha]
    · have n : ¬t.val<1 := by omega
      simp [n,h,zero_init]
  have bv (t : Fin 32) : (if (t.val < 1) then inputB g.request s t.val col else (numerics witR plans).zero) =
      if t.val=0 then .fin 1 else .fin 0 := by
    by_cases h:t.val=0
    · simp [h,inputB,g,Geometry.request,hb]
    · have n : ¬t.val<1 := by omega
      simp [n,h,zero_init]
  have fold_tail (ls : List (Fin 32)) (hn : ∀ t∈ls,t.val≠0) :
      ls.foldl (fun acc t=>witR.apply (some .mma) (some .fp32) .real (acc.add
        ((witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin x else .fin 0)).mul
          (witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin 1 else .fin 0))))) (.fin x)=.fin x := by
    induction ls with
    | nil=>rfl
    | cons t ls ih=>
      have h:=hn t (by simp)
      have step : witR.apply (some .mma) (some .fp32) .real ((Ext.fin x).add
        ((witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin x else .fin 0)).mul
          (witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin 1 else .fin 0))))=.fin x := by
        rcases hx with rfl|rfl <;> simp [h,Rounding.apply,tf_zero,Ext.mul,Ext.add,mma_zero,mma_one]
      simp only [List.foldl_cons,step]
      exact ih (fun j hj=>hn j (by simp [hj]))
  have step0 : witR.apply (some .mma) (some .fp32) .real ((Ext.fin 0).add
        ((witR.apply (some .tf32) (some .fp32) .real (.fin x)).mul
          (witR.apply (some .tf32) (some .fp32) .real (.fin 1))))=.fin x := by
    rcases hx with rfl|rfl <;> simp [Rounding.apply,tf_zero,tf_one,Ext.mul,Ext.add,mma_zero,mma_one]
  have hd : (numerics witR plans).dotAcc 32
      (fun t=>if t.val=0 then .fin x else .fin 0) (fun t=>if t.val=0 then .fin 1 else .fin 0) (.fin 0)=.fin x := by
    change (List.finRange 32).foldl (fun acc t=>witR.apply (some .mma) (some .fp32) .real (acc.add
      ((witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin x else .fin 0)).mul
       (witR.apply (some .tf32) (some .fp32) .real (if t.val=0 then .fin 1 else .fin 0))))) (Ext.fin 0)=Ext.fin x
    rw [show (32:Nat)=31+1 from rfl,List.finRange_succ,List.foldl_cons]
    simp only [Fin.val_zero,if_true,step0]
    apply fold_tail
    intro t ht
    obtain ⟨j,_,rfl⟩:=List.mem_map.mp ht
    exact Nat.succ_ne_zero _
  have hacc : accumulator (numerics witR plans) g.request s 0 col = .fin x := by
    unfold accumulator
    change ParallelAttention.FPStages.foldRange _ 0 1 1 _ = _
    rw [ParallelAttention.FPStages.foldRange]
    simp only [Nat.one_ne_zero,if_false,Nat.zero_lt_one,if_true]
    rw [ParallelAttention.FPStages.foldRange]
    simp only [Nat.one_ne_zero,if_false,Nat.lt_irrefl]
    unfold blockStep
    change (numerics witR plans).dotAcc 32
      (fun t=>if t.val<1 then inputA g.request s 0 t.val else (numerics witR plans).zero)
      (fun t=>if t.val<1 then inputB g.request s t.val col else (numerics witR plans).zero) (numerics witR plans).zero=_
    rw [funext av,funext bv,zero_init]
    exact hd
  unfold reference
  rw [hacc]
  change witR.apply none none .fp16 (.fin x) = .fin x
  rcases hx with rfl|rfl
  · exact half_zero
  · exact half_one

private theorem lane1_coord (s : State Ext) :
    row g.request.parameters (instanceState g.request 1 s) lane.1=0 ∧
    col g.request.parameters (instanceState g.request 1 s) lane.2.1=256 := by
  simp [row,col,pidM,pidN,firstM,FPValue.groupSize,perGroup,blocksM,blocksN,BM,BN,BK,instanceState,g,Geometry.request,
    Request.parameters,lane,Config.bm,Config.bn,Config.bk,Config.gm]
private theorem lane1_active (s : State Ext) : FPValue.active g.request.parameters (instanceState g.request 1 s) lane := by
  unfold FPValue.active
  rw [(lane1_coord s).1,(lane1_coord s).2]
  exact ⟨by decide,by decide⟩
private theorem lane1_offset (s : State Ext) : FPValue.cOffset g.request.parameters (instanceState g.request 1 s) lane=256 := by
  rw [source_offset,(lane1_coord s).1,(lane1_coord s).2]
  rfl
private theorem source_lane1_value (s : State Ext) (x : ℝ) (hx : x=0∨x=1)
    (ha : (s.mem "A" 0).read .fp32=.fin x) (hb : (s.mem "B" 256).read .fp32=.fin 1) :
    outputValue (actual witR plans) (roundedDot witR plans) g.request.parameters .single (instanceState g.request 1 s) lane=.fin x := by
  rw [Whole.source_reference (actual witR plans) (roundedDot witR plans) (numerics witR plans)
    (primitive_laws witR plans) g.request s (instanceState g.request 1 s) (fun _=>rfl) (fun _=>rfl) lane (lane1_active s),
    (lane1_coord s).1,(lane1_coord s).2]
  exact masked_dot s 256 x hx ha hb

private theorem runs_order (ids : List Nat) (k : ComputeKernel) :
    runs (ids.map (fun p=>(k,program g p))) witR plans=ids.map (invocation witR plans g k) := by
  simp [runs,List.map_map,Function.comp_def,invocation]
private theorem serial_order (k : ComputeKernel) (ids : List Nat) (perm : ids.Perm [0,1]) :
    Serialization [.ofInvocations k (jobs k g)] (ids.map (fun p=>(k,program g p))) := by
  apply (serialization_launch _ _).mpr
  refine ⟨ids.map (program g),?_,by simp [List.map_map,Function.comp_def,KernelLaunch.ofInvocations]⟩
  have pm := perm.map (program g)
  have eq : (KernelLaunch.ofInvocations k (jobs k g)).programs=[0,1].map (program g) := by
    simp [KernelLaunch.ofInvocations,jobs,job,programOf,List.map_map,Function.comp_def,program,axis0,show programs g.request=2 by decide]
    rfl
  rw [eq]
  exact pm

/-- Two allowed actual complete schedules disagree on the second CTA's
    FP16 output under the genuine whole-table nearest-exact-single model.
    This is an order-independence obstruction, not a strong comparator refutation. -/
theorem different_orders : ∃ xs ys a b,
    Serialization ((original g).launches vals) xs ∧ Serialization ((candidate g).launches vals) ys ∧
    ScheduleSafe bounds (runs xs witR plans) initial ∧ ScheduleSafe bounds (runs ys witR plans) initial ∧
    runSchedule (runs xs witR plans) initial=some a ∧ runSchedule (runs ys witR plans) initial=some b ∧
    a.mem "A" 256 = Cell.mk .fp16 (.fin 0) ∧ b.mem "A" 256=Cell.mk .fp16 (.fin 1) := by
  let k:=source g.request.parameters .single
  let kc:=sourceKernel g.request
  obtain ⟨first,frun,_,fpost⟩:=local_actual witR plans g 0 (by decide) initial
  have a0:=fpost.1 lane (by decide)
  change first.mem "A" 0=Cell.mk .fp16 _ at a0
  have ar : (first.mem "A" 0).read .fp32=.fin 0 := by rw [a0]; rfl
  have br : (first.mem "B" 256).read .fp32=.fin 1 := by
    rw [fpost.2 "B" 256 (Or.inl (by decide))]; rfl
  obtain ⟨a,aran,_,apost⟩:=local_actual witR plans g 1 (by decide) first
  have aout := apost.1 lane (lane1_active first)
  rw [lane1_offset first,source_lane1_value first 0 (.inl rfl) ar br] at aout
  obtain ⟨second,srun,_,spost⟩:=local_actual witR plans g 1 (by decide) initial
  have bout := spost.1 lane (lane1_active initial)
  rw [lane1_offset initial,source_lane1_value initial 1 (.inr rfl) rfl rfl] at bout
  obtain ⟨b,bran,_,bpost⟩:=local_actual witR plans g 0 (by decide) second
  have other : ∀ i, FPValue.active g.request.parameters (instanceState g.request 0 second) i → 256≠FPValue.cOffset g.request.parameters (instanceState g.request 0 second) i := by
    intro i hi eq
    have eq' := eq.symm.trans (lane1_offset second).symm
    exact Nat.zero_ne_one (source_store_unique g.request second 0 1 (by decide) (by decide) i lane hi (lane1_active second) eq').1
  have bfinal := bpost.2 "A" 256 (Or.inr other)
  change b.mem "A" 256=second.mem "A" 256 at bfinal
  change second.mem "A" 256=Cell.mk .fp16 (.fin 1) at bout
  rw [bout] at bfinal
  let xs := ([0,1]:List Nat).map (fun p=>(k,program g p))
  let ys := ([1,0]:List Nat).map (fun p=>(kc,program g p))
  have hx := serial_order k [0,1] (.refl _)
  have hy := serial_order kc [1,0] (List.Perm.swap 0 1 [])
  have bounded := legal_alias.2.2.2.1
  have sx : ScheduleSafe bounds (runs xs witR plans) initial := by
    rw [runs_order]
    exact source_schedule_safe witR plans g Bool.false [0,1] (by intro p hp; simp at hp; rcases hp with rfl|rfl <;> decide) vals bounds bounded initial
  have sy : ScheduleSafe bounds (runs ys witR plans) initial := by
    rw [runs_order]
    exact source_schedule_safe witR plans g Bool.true [1,0] (by intro p hp; simp at hp; rcases hp with rfl|rfl <;> decide) vals bounds bounded initial
  have inv_eq (kernel : ComputeKernel) (pid : Nat) (s : State Ext) :
      (invocation witR plans g kernel pid).run s = exec (actual witR plans) kernel (instanceState g.request pid s) := rfl
  refine ⟨xs,ys,a,b,hx,hy,sx,sy,?_,?_,aout,bfinal⟩
  · rw [runs_order]
    simp only [List.map_cons,List.map_nil,runSchedule,inv_eq,k,frun,Option.bind_some,aran]
  · rw [runs_order]
    simp only [List.map_cons,List.map_nil,runSchedule,inv_eq,kc,sourceKernel]
    rw [←SourcePair.execution_equal (actual witR plans) g.request.parameters,srun]
    simp only [Option.bind_some]
    rw [←SourcePair.execution_equal (actual witR plans) g.request.parameters,bran]
    rfl

#axiomsClean different_orders
#axiomsClean masked_dot
#axiomsClean actual_read_changed
#axiomsClean no_strong_refutation
#axiomsClean legal_alias
end
end VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
