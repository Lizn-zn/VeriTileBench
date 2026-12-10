import bench.tritonbench_g.logsumexp_fwd.FPEquiv
import bench.tritonbench_g.logsumexp_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LogsumexpFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ApplyPenalty
open MaxReduction.SourceGrid (flatten write_flat)
open scoped VeriTile.Spec
noncomputable section
open Classical
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private def compute (A : Algebra Ext) (a : RawKernel.Geometry) (scale : Ext) (input : Nat → Ext) (j : Nat) : Ext :=
  Source.rowValue A Ext.eq input scale (j/a.blocks) (j%a.blocks) a.columns a.block a.hasScale
private theorem program_exec (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (a : RawKernel.Geometry)
    (scale : Ext) (j : Nat) (s : State Ext) :
    ∃ t,FP.Structural.exec A (logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale)
        (RawKernel.programState a scale j s)=some t ∧
      flatten t=Scatter.write (flatten s) ("scratch",j)
        (.mk .real (compute A a scale (fun i => (s.mem "input" i).read .real) j)) := by
  obtain ⟨t,he,hm⟩ := Source.row_exec A Ext.eq hEq "input" "scratch" a.columns a.block a.hasScale scale
    (RawKernel.programState a scale j s) a.positive (by simp [RawKernel.programState])
  refine ⟨t,he,?_⟩
  have flat := congrArg (fun mem => fun q : RegionName × Nat => mem q.1 q.2) hm
  change flatten t=flatten ((RawKernel.programState a scale j s).write "scratch" _ _) at flat
  rw [flat,write_flat]
  simp [RawKernel.programState,MaxReduction.SourceGrid.positioned,State.setReg,compute,RawKernel.output_index]
  rfl

private def execGrid (A : Algebra Ext) (a : RawKernel.Geometry) (scale : Ext) : List Nat → State Ext → Option (State Ext)
  | [],s => some s
  | j::rest,s => do
      let t ← FP.Structural.exec A (logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale)
        (RawKernel.programState a scale j s)
      execGrid A a scale rest t

private theorem chain (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (a : RawKernel.Geometry) (scale : Ext)
    (jobs : List Nat) (s : State Ext) :
    ∃ t,execGrid A a scale jobs s=some t ∧
      flatten t=Scatter.run jobs (fun j => (("scratch" : RegionName),j))
        (fun j => FP.Structural.Cell.mk .real (compute A a scale (fun i => (s.mem "input" i).read .real) j))
        (flatten s) := by
  induction jobs generalizing s with
  | nil => exact ⟨s,rfl,rfl⟩
  | cons j rest ih =>
    obtain ⟨mid,hm,hmemory⟩ := program_exec A hEq a scale j s
    obtain ⟨t,ht,htmemory⟩ := ih mid
    have input : (fun i => (mid.mem "input" i).read .real)=(fun i => (s.mem "input" i).read .real) := by
      funext i
      have frame := congrArg (fun f => f ("input",i)) hmemory
      simp [Scatter.write] at frame
      exact congrArg (FP.Structural.Cell.read .real) frame
    refine ⟨t,by simp only [execGrid,hm]; exact ht,?_⟩
    rw [htmemory,input,hmemory]
    rfl

private theorem ordered (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (a : RawKernel.Geometry)
    (scale : Ext) (s : State Ext) (jobs : List Nat)
    (schedule : jobs.Perm (List.range (a.rows*a.blocks))) :
    ∃ t,execGrid A a scale jobs s=some t ∧
      (∀ j,j<a.rows*a.blocks → t.mem "scratch" j=.mk .real
        (compute A a scale (fun i => (s.mem "input" i).read .real) j)) ∧
      (∀ (r : RegionName) i,(r ≠ "scratch" ∨ a.rows*a.blocks ≤ i) → t.mem r i=s.mem r i) := by
  obtain ⟨t,he,hm⟩ := chain A hEq a scale jobs s
  refine ⟨t,he,?_,?_⟩
  · intro j hj
    have member : j∈jobs := schedule.mem_iff.mpr (List.mem_range.mpr hj)
    have value := Scatter.readback_injective jobs (fun j => (("scratch" : RegionName),j))
      (fun j => FP.Structural.Cell.mk .real
        (compute A a scale (fun i => (s.mem "input" i).read .real) j))
      (flatten s) j member (by intro i j h; exact (Prod.mk.inj h).2)
    rw [←hm] at value
    exact value
  · intro r i miss
    change flatten t (r,i)=flatten s (r,i)
    rw [hm]
    apply Scatter.frame
    intro j hj same
    have bound := List.mem_range.mp (schedule.mem_iff.mp hj)
    have region := congrArg Prod.fst same
    have index := congrArg Prod.snd same
    rcases miss with h|h
    · exact h region
    · simp only [Prod.fst,Prod.snd] at index
      omega

private theorem actual_block_traceSafe (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (x z : RegionName)
    (D B : Nat) (hasScale : Bool) (scale : Ext) (s : State Ext)
    (bounds : RegionName → Nat) (hB : 0 < B)
    (parameter : s.regs .real [] "scale" = some (fun _ => scale))
    (input : ∀ i : Fin B, s.pids 1 * B + i.val < D →
      Source.inputAddress (s.pids 0) (s.pids 1) D B i.val < bounds x)
    (output : Source.outputAddress (s.pids 0) (s.pids 1) D B < bounds z) :
    FP.Structural.TraceSafe A bounds (logsumexp_fwd_kernel x z D B hasScale) s := by
  have hsum : 1 ≤ D + B := by omega
  cases hasScale
  all_goals simp (maxSteps := 1800000) [FP.Structural.TraceSafe, logsumexp_fwd_kernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute,
    Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
    Safety.maskActive, run, step, FP.Structural.evalExpr, evalComputeOp, evalOp_unfold,
    store, Option.bind, ComputeDType.eraseDType, numeric, bop, natLt, numericLt,
    numericEq, Region.cast, hEq, State.setReg, parameter, TileShape.axisDim, hB]
  all_goals simp only [← Int.natCast_one, ← Int.natCast_sub hsum, ← Int.natCast_add,
    ← Int.natCast_mul, ← Int.natCast_ediv, Int.toNat_natCast, Int.ofNat_lt]
  all_goals exact ⟨input, output⟩

private theorem actual_candidate_traceSafe (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (x z : RegionName)
    (D B : Nat) (hasScale : Bool) (scale : Ext) (s : State Ext)
    (bounds : RegionName → Nat) (hB : 0 < B)
    (parameter : s.regs .real [] "scale" = some (fun _ => scale))
    (input : ∀ i : Fin B, s.pids 1 * B + i.val < D →
      Source.inputAddress (s.pids 0) (s.pids 1) D B i.val < bounds x)
    (output : Source.outputAddress (s.pids 0) (s.pids 1) D B < bounds z) :
    FP.Structural.TraceSafe A bounds (logsumexp_fwd_kernel_optimizedKernel x z D B hasScale) s := by
  have hsum : 1 ≤ D + B := by omega
  cases hasScale
  all_goals simp (maxSteps := 1800000) [FP.Structural.TraceSafe, logsumexp_fwd_kernel_optimizedKernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute,
    Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
    Safety.maskActive, run, step, FP.Structural.evalExpr, evalComputeOp, evalOp_unfold,
    store, Option.bind, ComputeDType.eraseDType, numeric, bop, natLt, numericLt,
    numericEq, Region.cast, hEq, State.setReg, parameter, TileShape.axisDim, hB]
  all_goals simp only [← Int.natCast_one, ← Int.natCast_sub hsum, ← Int.natCast_add,
    ← Int.natCast_mul, ← Int.natCast_ediv, Int.toNat_natCast, Int.ofNat_lt]
  all_goals exact ⟨input, output⟩

private theorem candidate_exact (A : Algebra Ext) (hl : A.fp32Load A.negInf=A.negInf) (x z : RegionName)
    (D B : Nat) (scaled : Bool) (s : State Ext) :
    exec A (logsumexp_fwd_kernel x z D B scaled) s =
      exec A (logsumexp_fwd_kernel_optimizedKernel x z D B scaled) s := by
  cases scaled
  · let src := logsumexp_fwd_kernel x z D B Bool.false
    let opt := logsumexp_fwd_kernel_optimizedKernel x z D B Bool.false
    have firstEq : run A (src.surfaceBody.take 6) s=run A (opt.surfaceBody.take 5) s := by
      simp +contextual (config := {unfoldPartialApp := Bool.true}) [src,opt,logsumexp_fwd_kernel,logsumexp_fwd_kernel_optimizedKernel,ComputeKernel.surfaceBody,
        run,step,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,Option.bind,hl,numeric,bop,
        State.setReg,natLt,numericLt,ComputeDType.eraseDType]
      funext dtype sh name
      by_cases hn : name="b_x"
      · subst name
        have v : (fun i : TileIndex [B] => if (s.pids 1 : Int)*B+i.1.val<D then
              A.fp32Load (if (s.pids 1 : Int)*B+i.1.val<D then (s.mem x ((s.pids 0 : Int)*D+((s.pids 1 : Int)*B+i.1.val)).toNat).read .real else A.negInf)
            else A.negInf) =
            (fun i : TileIndex [B] => A.fp32Load (if (s.pids 1 : Int)*B+i.1.val<D then
              (s.mem x ((s.pids 0 : Int)*D+((s.pids 1 : Int)*B+i.1.val)).toNat).read .real else A.negInf)) := by
          funext i
          split_ifs <;> simp_all
        simp [v]
      · simp [hn]
    have lastEq : src.surfaceBody.drop 6=opt.surfaceBody.drop 5 := rfl
    change run A src.surfaceBody s=run A opt.surfaceBody s
    rw [←List.take_append_drop 6 src.surfaceBody,←List.take_append_drop 5 opt.surfaceBody,run_append,run_append,firstEq,lastEq]
  · cases hp : s.regs .real [] "scale"
    all_goals simp +contextual (maxSteps := 1800000) [logsumexp_fwd_kernel,logsumexp_fwd_kernel_optimizedKernel,FP.Structural.exec,
      ComputeKernel.surfaceBody,run,step,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,numeric,bop,State.setReg,natLt,numericLt,numericEq,ComputeDType.eraseDType,hp]

private def invoke (A : Algebra Ext) (side : Bool) (a : RawKernel.Geometry) (scale : Ext) (j : Nat) : Invocation Ext :=
  {job a scale j with backend := A, kernel := if side then
    logsumexp_fwd_kernel_optimizedKernel "input" "scratch" a.columns a.block a.hasScale
    else logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale}
private def prog (a : RawKernel.Geometry) (scale : Ext) (j : Nat) : LaunchProgram := programOf (job a scale j) (job a scale j).arguments
private theorem serialized (a : RawKernel.Geometry) (scale : Ext) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k (jobs a scale)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (a.rows*a.blocks)) ∧ order=ids.map (fun j=>(k,prog a scale j)) := by
  exact serialization_mapped k (List.range (a.rows*a.blocks)) (prog a scale) (fun g=>g.pids 0*a.blocks+g.pids 1)
    (fun j=>by simpa [prog,programOf,job,Nat.mul_comm] using Nat.div_add_mod j a.blocks) order
    (by simpa [KernelLaunch.ofInvocations,jobs,prog,List.map_map] using h)
private theorem schedule_run (A : Algebra Ext) (hl : A.fp32Load A.negInf=A.negInf) (side : Bool) (a : RawKernel.Geometry)
    (scale : Ext) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (invoke A side a scale)) s=execGrid A a scale ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons j ids ih =>
    simp only [List.map_cons,runSchedule,execGrid]
    have eq : (invoke A side a scale j).run s=FP.Structural.exec A
        (logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale) (RawKernel.programState a scale j s) := by
      cases side
      · rfl
      · exact (candidate_exact A hl "input" "scratch" a.columns a.block a.hasScale _).symm
    rw [eq]
    cases FP.Structural.exec A (logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale) (RawKernel.programState a scale j s)
    · rfl
    · exact ih _
private theorem safe (A : Algebra Ext) (hEq : ∀ p d,A.compareEq p d=some Ext.eq) (side : Bool)
    (a : RawKernel.Geometry) (scale : Ext) (ids : List Nat) (valid : ∀ j∈ids,j<a.rows*a.blocks)
    (bounds : RegionName → Nat) (inp : ∀ i,i<a.rows*a.columns → i<bounds "input")
    (out : ∀ i,i<a.rows*a.blocks → i<bounds "scratch") (s : State Ext) :
    ScheduleSafe bounds (ids.map (invoke A side a scale)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons j ids ih =>
    refine ⟨?_,fun t _=>ih (fun k hk=>valid k (by simp [hk])) t⟩
    have hj := valid j (by simp)
    have blocks : 0<a.blocks := by nlinarith
    have row : j/a.blocks<a.rows := (Nat.div_lt_iff_lt_mul blocks).mpr hj
    have sid : (RawKernel.programState a scale j s).regs .real [] "scale"=some (fun _=>scale) := by simp [RawKernel.programState]
    have input (i : Fin a.block) (hi : (RawKernel.programState a scale j s).pids 1*a.block+i.val<a.columns) :
        Source.inputAddress ((RawKernel.programState a scale j s).pids 0) ((RawKernel.programState a scale j s).pids 1)
          a.columns a.block i.val<bounds "input" := by
      apply inp
      have hcol : j%a.blocks*a.block+i.val<a.columns := by simpa [RawKernel.programState,MaxReduction.SourceGrid.positioned] using hi
      change j/a.blocks*a.columns+(j%a.blocks*a.block+i.val)<a.rows*a.columns
      nlinarith
    have output : Source.outputAddress ((RawKernel.programState a scale j s).pids 0) ((RawKernel.programState a scale j s).pids 1)
          a.columns a.block<bounds "scratch" := by
      change Source.outputAddress (j/a.blocks) (j%a.blocks) a.columns a.block < bounds "scratch"
      rw [RawKernel.output_index]; exact out _ hj
    cases side
    · exact actual_block_traceSafe A hEq "input" "scratch" a.columns a.block a.hasScale scale _ bounds a.positive sid input output
    · exact actual_candidate_traceSafe A hEq "input" "scratch" a.columns a.block a.hasScale scale _ bounds a.positive sid input output

specification equivalence (a : RawKernel.Geometry) (scale : Ext) (R : Rules) : original a scale ≡[R] candidate a scale := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original a scale) (candidate a scale) rfl
    (fun A => (∀ p d,A.compareEq p d=some Ext.eq) ∧ A.fp32Load A.negInf=A.negInf)
  · intro round plans; exact ⟨fun _ _=>rfl,rfl⟩
  intro A good allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized a scale _ (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized a scale _ (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (invoke A Bool.false a scale) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job,invoke]
  have rs : runsOn (ys vals) A=r.map (invoke A Bool.true a scale) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,job,invoke]
  have bio : (IO.FP.io a scale).InBounds bounds vals := bounded
  have inp : ∀ i,i<a.rows*a.columns → i<bounds "input" := fun i hi=>bio.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  have out : ∀ i,i<a.rows*a.blocks → i<bounds "scratch" := fun i hi=>bio.2.2.1 (0 : Fin 1) (⟨i,hi⟩,()) trivial
  obtain ⟨x,xe,xv,xf⟩ := ordered A good.1 a scale initial l lp
  obtain ⟨y,ye,yv,yf⟩ := ordered A good.1 a scale initial r rp
  have frame (t : State Ext) (h : ∀ (region : RegionName) i,(region ≠ "scratch" ∨ a.rows*a.blocks ≤ i) → t.mem region i=initial.mem region i) :
      (IO.FP.io a scale).Frame vals initial t := by
    intro region i outside; apply h
    by_cases eq : region="scratch"
    · right; by_contra! lt
      exact (outside.1 (0 : Fin 1) (⟨i,lt⟩,()) trivial).elim (fun h=>h eq) (fun h=>h rfl)
    · exact Or.inl eq
  refine ⟨?_,?_,x,y,?_,?_,?_,frame x xf,frame y yf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]
    exact safe A good.1 Bool.false a scale l (fun j h=>List.mem_range.mp (lp.mem_iff.mp h)) bounds inp out initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]
    exact safe A good.1 Bool.true a scale r (fun j h=>List.mem_range.mp (rp.mem_iff.mp h)) bounds inp out initial
  · change runSchedule (runsOn (xs vals) A) initial=some x; rw [ls,schedule_run A good.2]; exact xe
  · change runSchedule (runsOn (ys vals) A) initial=some y; rw [rs,schedule_run A good.2]; exact ye
  · intro o j active; change Fin 1 at o; fin_cases o
    change mapCell id (x.mem "scratch" j.1.val)=mapCell id (y.mem "scratch" j.1.val)
    exact congrArg (mapCell id) ((xv _ j.1.isLt).trans (yv _ j.1.isLt).symm)

private def w : RawKernel.Geometry := ⟨1,1,1,Bool.false,by decide⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io w (.fin 1)).Inputs,
      IO.FP.admissible w (.fin 1) vals ∧ StandardInputs (IO.FP.io w (.fin 1)) vals ∧
      ∃ bounds s, (IO.FP.io w (.fin 1)).InBounds bounds vals ∧ (IO.FP.io w (.fin 1)).InputCells vals s := by
  classical
  let vals : (IO.FP.io w (.fin 1)).Inputs := fun i _ => defaultValue (IO.FP.io w (.fin 1)).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io w (.fin 1)).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 1 at i; fin_cases i; rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.LogsumexpFwd.RoundedFP
