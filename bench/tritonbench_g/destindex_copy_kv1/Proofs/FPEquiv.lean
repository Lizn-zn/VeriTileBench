import bench.tritonbench_g.destindex_copy_kv1.FPEquiv
import bench.tritonbench_g.destindex_copy_kv1.Proofs.LegacyFPEquiv
import bench.tritonbench_g.destindex_copy_kv1.Proofs.PublicIO
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.DestindexCopyKv1.ActualTile
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def inputOffset {α : Type} (p : Layout) (s : State α)
    (i : TileIndex [p.BLOCK_HEAD,p.BLOCK_DMODEL]) : Nat :=
  s.pids 0*p.stride_k_bs+p.stride_k_h*i.1.val+p.stride_k_d*i.2.1.val

def destination {α : Type} [Inhabited α] (p : Layout) (s : State α) : Int :=
  (s.mem p.Dest_loc.cast (s.pids 0)).read .int

def outputOffset {α : Type} [Inhabited α] (p : Layout) (s : State α)
    (i : TileIndex [p.BLOCK_HEAD,p.BLOCK_DMODEL]) : Nat :=
  (destination p s*(p.stride_o_bs : Int)+
    (p.stride_o_h*i.1.val : Nat)+(p.stride_o_d*i.2.1.val : Nat)).toNat

abbrev active (p : Layout) (i : TileIndex [p.BLOCK_HEAD,p.BLOCK_DMODEL]) : Prop :=
  i.1.val < p.head_num ∧ i.2.1.val < p.head_dim

def loaded {α : Type} [Inhabited α] (rest : Algebra α) (p : Layout) (s : State α)
    (i : TileIndex [p.BLOCK_HEAD,p.BLOCK_DMODEL]) : Cell α :=
  .mk .real (rest.fp32Load ((s.mem p.K (inputOffset p s i)).read .real))

def copied {α : Type} [Inhabited α] (rest : Algebra α) (p : Layout) (s : State α) : State α :=
  (TileShape.allIndices [p.BLOCK_HEAD,p.BLOCK_DMODEL]).foldl
    (fun t i => if active p i then t.write p.Out (outputOffset p s i) (loaded rest p s i) else t) s

/-- The complete selected original source executes for arbitrary opaque words,
registers and masked input values; no output/execution callback is assumed. -/
def execution {α : Type} [Inhabited α] (rest : Algebra α) (p : Layout) (s : State α) :
    {t : State α // FP.Structural.exec rest (kernel p) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [kernel, _fwd_kernel_destindex_copy_kvKernel,
    ComputeKernel.surfaceBody,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,evalOffsets,evalDeltas,Option.bind,natLt,
    ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,Region.cast,
    FP.Structural.store,TileShape.dropInsertedIndex]
  rfl

theorem execution_memory {α : Type} [Inhabited α] (rest : Algebra α)
    (p : Layout) (s : State α) : (execution rest p s).val.mem=(copied rest p s).mem := by
  simp (config := {contextual := Bool.true}) [execution,copied,masked_scatter_memory,
    loaded,active,inputOffset,outputOffset,destination,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Region.cast]

theorem readback {α : Type} [Inhabited α] (rest : Algebra α) (p : Layout) (s : State α)
    (i : TileIndex [p.BLOCK_HEAD,p.BLOCK_DMODEL]) (hi : active p i)
    (hinj : ∀ a b,active p a → active p b → outputOffset p s a=outputOffset p s b → a=b) :
    (execution rest p s).val.mem p.Out (outputOffset p s i)=loaded rest p s i := by
  rw [execution_memory]
  exact masked_readback_active _ _ _ _ _ i hi hinj

theorem frame {α : Type} [Inhabited α] (rest : Algebra α) (p : Layout) (s : State α)
    (r : RegionName) (o : Nat)
    (miss : r≠p.Out ∨ ∀ i,active p i → o≠outputOffset p s i) :
    (execution rest p s).val.mem r o=s.mem r o := by
  rw [execution_memory]
  unfold copied
  apply State.masked_scatter_frame
  exact miss.imp id (fun h i _ hi => h i hi)


end
end VeriTile.Bench.Repairs.DestindexCopyKv1.ActualTile
namespace VeriTile.Bench.Repairs.DestindexCopyKv1.ActualTile
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Actual source access safety includes the unconditional scalar destination
load as well as both masked payload dimensions. Output addresses retain the
source's signed integer expression and conversion to the regional offset. -/
theorem source_trace_safe {α : Type} [Inhabited α] (rest : Algebra α)
    (p : Layout) (s : State α) (bounds : RegionName → Nat)
    (metadata : s.pids 0<bounds p.Dest_loc.cast)
    (input : ∀ i,active p i → inputOffset p s i<bounds p.K)
    (output : ∀ i,active p i → outputOffset p s i<bounds p.Out) :
    TraceSafe rest bounds (kernel p) s := by
  simp [TraceSafe,kernel,_fwd_kernel_destindex_copy_kvKernel,
    ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
    natLt,ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,
    Region.cast,store,TileShape.dropInsertedIndex]
  constructor
  · exact metadata
  constructor
  · intro h d hh hd
    exact input (h,d,PUnit.unit) ⟨hh,hd⟩
  · intro h d hh hd
    exact output (h,d,PUnit.unit) ⟨hh,hd⟩

theorem candidate_trace_safe {α : Type} [Inhabited α] (rest : Algebra α)
    (p : Layout) (s : State α) (bounds : RegionName → Nat)
    (metadata : s.pids 0<bounds p.Dest_loc.cast)
    (input : ∀ i,active p i → inputOffset p s i<bounds p.K)
    (output : ∀ i,active p i → outputOffset p s i<bounds p.Out) :
    TraceSafe rest bounds (indexCommutedKernel p) s := by
  simp [TraceSafe,indexCommutedKernel,_fwd_kernel_destindex_copy_kv_index_commutedKernel,
    ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,Option.bind,
    natLt,ComputeDType.eraseDType,numeric,bop,ofFloat,toFloat,
    Region.cast,store,TileShape.dropInsertedIndex]
  constructor
  · exact metadata
  constructor
  · intro h d hh hd
    simpa [inputOffset,Nat.mul_comm] using input (h,d,PUnit.unit) ⟨hh,hd⟩
  · intro h d hh hd
    exact output (h,d,PUnit.unit) ⟨hh,hd⟩


end
end VeriTile.Bench.Repairs.DestindexCopyKv1.ActualTile
namespace VeriTile.Bench.Repairs.DestindexCopyKv1.ActualGrid
open VeriTile.Triton FP.Structural
noncomputable section
set_option maxHeartbeats 5000000
variable {α : Type} [Inhabited α]

/-- Finite active source reads, with signed metadata interpreted as the
nonnegative logical destination. No global typed-memory assumption is needed. -/
structure Bound (c : Config) (s : State α) (source : Nat → Nat → Nat → α)
    (dest : Nat → Nat) : Prop where
  input : ∀ row,row<c.count → ∀ head dim,head<c.heads → dim<c.dims →
    (s.mem inputRegion (flat c row head dim)).read .real=source row head dim
  metadata : ∀ row,row<c.count → (s.mem metadataRegion.cast row).read .int=(dest row : Int)

def launch (pid : Nat) (s : State α) : State α :=
  {s with pids := fun ax => if ax=0 then pid else 0}

def step (rest : Algebra α) (c : Config) (s : State α) (pid : Nat) : State α :=
  (ActualTile.execution rest (layout c) (launch pid s)).val

def run (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α) : State α :=
  ps.foldl (step rest c) s

theorem step_bound (rest : Algebra α) (c : Config) (s : State α) (pid : Nat)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest) :
    Bound c (step rest c s pid) source dest := by
  constructor
  · intro row hr head dim hh hd
    rw [step,ActualTile.frame _ _ _ _ _ (Or.inl (by change inputRegion≠outputRegion;decide))]
    exact h.input row hr head dim hh hd
  · intro row hr
    rw [step,ActualTile.frame _ _ _ _ _ (Or.inl (by change metadataRegion.cast≠outputRegion;decide))]
    exact h.metadata row hr

theorem offset (c : Config) (s : State α) (pid : Nat) (hp : pid<c.count)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (i : TileIndex [block c.heads,block c.dims]) :
    ActualTile.outputOffset (layout c) (launch pid s) i=flat c (dest pid) i.1.val i.2.1.val := by
  have metadata : ActualTile.destination (layout c) (launch pid s)=(dest pid : Int) := by
    simpa [ActualTile.destination,layout,launch] using h.metadata pid hp
  unfold ActualTile.outputOffset
  rw [metadata]
  simp only [layout,←Nat.cast_mul,←Nat.cast_add,Int.toNat_natCast]
  simp [flat,Nat.mul_comm]

theorem step_read (rest : Algebra α) (c : Config) (s : State α) (pid head dim : Nat)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (hp : pid<c.count) (hh : head<c.heads) (hd : dim<c.dims) :
    (step rest c s pid).mem outputRegion (flat c (dest pid) head dim)=
      .mk .real (rest.fp32Load (source pid head dim)) := by
  have hb := Nat.le_pow_clog (by decide : 1<2) c.heads
  have db := Nat.le_pow_clog (by decide : 1<2) c.dims
  let i : TileIndex [block c.heads,block c.dims] :=
    (⟨head,by unfold block;omega⟩,⟨dim,by unfold block;omega⟩,())
  have hi : ActualTile.active (layout c) i := ⟨hh,hd⟩
  have injective : ∀ a b,ActualTile.active (layout c) a → ActualTile.active (layout c) b →
      ActualTile.outputOffset (layout c) (launch pid s) a=ActualTile.outputOffset (layout c) (launch pid s) b → a=b := by
    intro a b ha hb same
    rw [offset c s pid hp source dest h a,offset c s pid hp source dest h b] at same
    have parts := VeriTile.Bench.Repairs.DestindexCopyKv1.Grid.flat_injective c _ _ _ _ _ _ ha.1 hb.1 ha.2 hb.2 same
    apply Prod.ext
    · exact Fin.ext parts.2.1
    · apply Prod.ext
      · exact Fin.ext parts.2.2
      · rfl
  have value := ActualTile.readback rest (layout c) (launch pid s) i hi injective
  rw [offset c s pid hp source dest h i] at value
  have input : (s.mem inputRegion (flat c pid head dim)).read .real=source pid head dim :=
    h.input pid hp head dim hh hd
  have value' : (step rest c s pid).mem outputRegion (flat c (dest pid) head dim)=
      .mk .real (rest.fp32Load ((s.mem inputRegion (flat c pid head dim)).read .real)) := by
    simpa [step,ActualTile.loaded,ActualTile.inputOffset,layout,launch,i,flat,Nat.mul_comm] using value
  exact value'.trans (congrArg (fun x : α => (Cell.mk .real (rest.fp32Load x) : Cell α)) input)

theorem step_frame (rest : Algebra α) (c : Config) (s : State α) (pid x : Nat)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (hp : pid<c.count)
    (miss : ∀ head dim,head<c.heads → dim<c.dims → x≠flat c (dest pid) head dim) :
    (step rest c s pid).mem outputRegion x=s.mem outputRegion x := by
  apply ActualTile.frame
  apply Or.inr
  intro i hi
  rw [offset c s pid hp source dest h i]
  exact miss _ _ hi.1 hi.2

theorem other_frame (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α)
    (r : RegionName) (o : Nat) (outside : r≠outputRegion) :
    (run rest c ps s).mem r o=s.mem r o := by
  induction ps generalizing s with
  | nil => rfl
  | cons p ps ih =>
    change (run rest c ps (step rest c s p)).mem r o=s.mem r o
    rw [ih]
    exact ActualTile.frame rest (layout c) (launch p s) r o (Or.inl outside)

theorem run_frame (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (members : ∀ p∈ps,p<c.count) (x : Nat)
    (miss : ∀ p∈ps,∀ head dim,head<c.heads → dim<c.dims → x≠flat c (dest p) head dim) :
    (run rest c ps s).mem outputRegion x=s.mem outputRegion x := by
  induction ps generalizing s with
  | nil => rfl
  | cons p tail ih =>
    change (run rest c tail (step rest c s p)).mem outputRegion x=s.mem outputRegion x
    rw [ih _ (step_bound rest c s p source dest h) (fun q hq => members q (by simp [hq]))
      (fun q hq => miss q (by simp [hq]))]
    exact step_frame rest c s p x source dest h (members p (by simp)) (miss p (by simp))

theorem stable (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (unique : ∀ p q,p<c.count → q<c.count → dest p=dest q → p=q)
    (members : ∀ p∈ps,p<c.count) (row head dim : Nat)
    (hr : row<c.count) (hh : head<c.heads) (hd : dim<c.dims)
    (initial : s.mem outputRegion (flat c (dest row) head dim)=.mk .real (rest.fp32Load (source row head dim))) :
    (run rest c ps s).mem outputRegion (flat c (dest row) head dim)=.mk .real (rest.fp32Load (source row head dim)) := by
  induction ps generalizing s with
  | nil => exact initial
  | cons p tail ih =>
    apply ih _ (step_bound rest c s p source dest h) (fun q hq => members q (by simp [hq]))
    by_cases eq : p=row
    · subst p;exact step_read rest c s row head dim source dest h hr hh hd
    · rw [step_frame rest c s p _ source dest h (members p (by simp))]
      · exact initial
      · intro a b ha hb same
        have parts := VeriTile.Bench.Repairs.DestindexCopyKv1.Grid.flat_injective c _ _ _ _ _ _ hh ha hd hb same
        exact eq (unique p row (members p (by simp)) hr parts.1.symm)

theorem run_read (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α)
    (source : Nat → Nat → Nat → α) (dest : Nat → Nat) (h : Bound c s source dest)
    (unique : ∀ p q,p<c.count → q<c.count → dest p=dest q → p=q)
    (members : ∀ p∈ps,p<c.count) (row head dim : Nat)
    (member : row∈ps) (hh : head<c.heads) (hd : dim<c.dims) :
    (run rest c ps s).mem outputRegion (flat c (dest row) head dim)=.mk .real (rest.fp32Load (source row head dim)) := by
  induction ps generalizing s with
  | nil => simp at member
  | cons p tail ih =>
    change (run rest c tail (step rest c s p)).mem outputRegion _=_
    rcases List.mem_cons.mp member with eq|hm
    · subst p
      exact stable rest c tail _ source dest (step_bound rest c s row source dest h)
        unique (fun q hq => members q (by simp [hq])) row head dim (members row (by simp)) hh hd
        (step_read rest c s row head dim source dest h (members row (by simp)) hh hd)
    · exact ih _ (step_bound rest c s p source dest h) (fun q hq => members q (by simp [hq])) hm


end
end VeriTile.Bench.Repairs.DestindexCopyKv1.ActualGrid
namespace VeriTile.Bench.Repairs.DestindexCopyKv1.ActualIO
open VeriTile.Triton FP.Structural CopyIO
noncomputable section
set_option maxHeartbeats 5000000
variable {α : Type} [Inhabited α]

/-- Finite logical IO bindings are exactly the reads needed by the CopyIO.source. -/
theorem reads (rest : Algebra α) (c : Config) (ps : List Nat) (values : CopyIO.Inputs α c)
    (admitted : CopyIO.Admissible c values) (s : State α)
    (input : (CopyIO.copyIO rest c ps).InputBinding values s) :
    ActualGrid.Bound c s (CopyIO.source c values) (CopyIO.destination c values) := by
  constructor
  · intro row hr head dim hh hd
    simpa [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels,CopyIO.source,hr,hh,hd,mapValue] using
      input ⟨0,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩
        (⟨row,hr⟩,⟨head,hh⟩,⟨dim,hd⟩,PUnit.unit) trivial
  · intro row hr
    have h := input ⟨1,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩ (⟨row,hr⟩,PUnit.unit) trivial
    change (s.mem metadataRegion.cast row).read .int=CopyIO.destinationWord c values ⟨row,hr⟩ at h
    rw [h]
    simp only [CopyIO.destination,dif_pos hr]
    exact (Int.toNat_of_nonneg (admitted.1 ⟨row,hr⟩)).symm

def invocation (rest : Algebra α) (c : Config) (pid : Nat) : Invocation α :=
  { CopyIO.invocation rest c pid with backend := rest }

theorem invocation_run (rest : Algebra α) (c : Config) (pid : Nat) (s : State α) :
    (invocation rest c pid).run s=some (ActualGrid.step rest c s pid) := by
  simpa only [invocation,CopyIO.invocation,Invocation.run,Invocation.initial,bindRegisters,List.foldl_nil,
    Option.getD_none,ActualGrid.launch,ActualGrid.step] using
    (ActualTile.execution rest (layout c) (ActualGrid.launch pid s)).property

theorem schedule_run (rest : Algebra α) (c : Config) (ps : List Nat) (s : State α) :
    runSchedule (ps.map (invocation rest c)) s=some (ActualGrid.run rest c ps s) := by
  induction ps generalizing s with
  | nil => rfl
  | cons p ps ih =>
    simp only [List.map_cons,runSchedule,invocation_run,Option.bind]
    exact ih _

theorem invocation_safe (rest : Algebra α) (c : Config) (ps : List Nat)
    (values : CopyIO.Inputs α c) (bounds : RegionName → Nat)
    (bounded : (CopyIO.copyIO rest c ps).InBounds bounds values) (s : State α)
    (read : ActualGrid.Bound c s (CopyIO.source c values) (CopyIO.destination c values))
    (pid : Nat) (hp : pid<c.count) : (invocation rest c pid).Safe bounds s := by
  apply ActualTile.source_trace_safe
  · exact bounded.2.1 ⟨1,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩ (⟨pid,hp⟩,PUnit.unit) trivial
  · intro i active
    have h := bounded.2.1 ⟨0,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩
      (⟨pid,hp⟩,⟨i.1.val,active.1⟩,⟨i.2.1.val,active.2⟩,PUnit.unit) trivial
    simpa [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels,invocation,CopyIO.invocation,Invocation.initial,bindRegisters,
      ActualTile.inputOffset,layout,flat,Nat.mul_comm] using h
  · intro i active
    have h := bounded.2.2.1 ⟨0,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.outputChannels]⟩
      (⟨pid,hp⟩,⟨i.1.val,active.1⟩,⟨i.2.1.val,active.2⟩,PUnit.unit) trivial
    change ActualTile.outputOffset (layout c) (ActualGrid.launch pid s) i<bounds outputRegion
    rw [ActualGrid.offset c s pid hp (CopyIO.source c values) (CopyIO.destination c values) read i]
    simpa [CopyIO.copyIO,CopyIO.memory,CopyIO.outputChannels,CopyIO.destination,hp] using h

theorem schedule_safe (rest : Algebra α) (c : Config) (ps : List Nat)
    (values : CopyIO.Inputs α c) (bounds : RegionName → Nat)
    (bounded : (CopyIO.copyIO rest c ps).InBounds bounds values) (s : State α)
    (read : ActualGrid.Bound c s (CopyIO.source c values) (CopyIO.destination c values))
    (members : ∀ p∈ps,p<c.count) : ScheduleSafe bounds (ps.map (invocation rest c)) s := by
  induction ps generalizing s with
  | nil => trivial
  | cons p ps ih =>
    constructor
    · exact invocation_safe rest c (p::ps) values bounds bounded s read p (members p (by simp))
    · intro next ran
      rw [invocation_run] at ran
      cases Option.some.inj ran
      apply ih
      · exact bounded
      · exact ActualGrid.step_bound rest c s p (CopyIO.source c values) (CopyIO.destination c values) read
      · intro q hq;exact members q (by simp [hq])

theorem candidate_safe (rest : Algebra α) (c : Config) (ps : List Nat)
    (values : CopyIO.Inputs α c) (bounds : RegionName → Nat)
    (bounded : (CopyIO.copyIO rest c ps).InBounds bounds values) (s : State α)
    (read : ActualGrid.Bound c s (CopyIO.source c values) (CopyIO.destination c values))
    (pid : Nat) (hp : pid<c.count) : ({invocation rest c pid with kernel := indexCommutedKernel (layout c)} : Invocation α).Safe bounds s := by
  apply ActualTile.candidate_trace_safe
  · exact bounded.2.1 ⟨1,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩ (⟨pid,hp⟩,PUnit.unit) trivial
  · intro i active
    have h := bounded.2.1 ⟨0,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels]⟩
      (⟨pid,hp⟩,⟨i.1.val,active.1⟩,⟨i.2.1.val,active.2⟩,PUnit.unit) trivial
    simpa [CopyIO.copyIO,CopyIO.memory,CopyIO.inputChannels,invocation,CopyIO.invocation,Invocation.initial,bindRegisters,
      ActualTile.inputOffset,layout,flat,Nat.mul_comm] using h
  · intro i active
    have h := bounded.2.2.1 ⟨0,by simp [CopyIO.copyIO,CopyIO.memory,CopyIO.outputChannels]⟩
      (⟨pid,hp⟩,⟨i.1.val,active.1⟩,⟨i.2.1.val,active.2⟩,PUnit.unit) trivial
    change ActualTile.outputOffset (layout c) (ActualGrid.launch pid s) i<bounds outputRegion
    rw [ActualGrid.offset c s pid hp (CopyIO.source c values) (CopyIO.destination c values) read i]
    simpa [CopyIO.copyIO,CopyIO.memory,CopyIO.outputChannels,CopyIO.destination,hp] using h


end
end VeriTile.Bench.Repairs.DestindexCopyKv1.ActualIO

namespace VeriTile.Bench.Repairs.DestindexCopyKv1.RoundedFP
open VeriTile Triton FP.Structural RoundedExt CopyIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
private def prog (c : Config) (pid : Nat) : LaunchProgram := programOf (CopyIO.invocation Exact.back c pid)
private def cand (M : Algebra Ext) (c : Config) (pid : Nat) : Invocation Ext :=
  {ActualIO.invocation M c pid with kernel := indexCommutedKernel (layout c)}
private theorem serialized (c : Config) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs c)] order) :
    ∃ ids : List Nat, ids.Perm (List.range c.count) ∧ order=ids.map (fun i => (k,prog c i)) := by
  exact serialization_mapped k (List.range c.count) (prog c) (fun g => g.pids 0)
    (fun i => by simp [prog,programOf,CopyIO.invocation]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)
private theorem cand_run (M : Algebra Ext) (c : Config) (pid : Nat) (s : State Ext) :
    (cand M c pid).run s = (ActualIO.invocation M c pid).run s := by
  exact (Rewrite.exec_eq M (layout c) (ActualGrid.launch pid s)).symm
private theorem candidate_safe_schedule (M : Algebra Ext) (c : Config) (ps : List Nat)
    (values : CopyIO.Inputs Ext c) (bounds : RegionName → Nat)
    (bounded : (IO.FP.io c).InBounds bounds values) (s : State Ext)
    (read : ActualGrid.Bound c s (CopyIO.source c values) (CopyIO.destination c values))
    (members : ∀ p∈ps,p<c.count) : ScheduleSafe bounds (ps.map (cand M c)) s := by
  induction ps generalizing s with
  | nil => trivial
  | cons p ps ih =>
    constructor
    · exact ActualIO.candidate_safe M c (p::ps) values bounds bounded s read p (members p (by simp))
    · intro next ran
      rw [cand_run,ActualIO.invocation_run] at ran
      cases Option.some.inj ran
      apply ih
      · exact ActualGrid.step_bound M c s p (CopyIO.source c values) (CopyIO.destination c values) read
      · intro q hq; exact members q (by simp [hq])
private theorem candidate_run (M : Algebra Ext) (c : Config) (ps : List Nat) (s : State Ext) :
    runSchedule (ps.map (cand M c)) s = some (ActualGrid.run M c ps s) := by
  induction ps generalizing s with
  | nil => rfl
  | cons p ps ih => simp only [List.map_cons,runSchedule,cand_run,ActualIO.invocation_run,Option.bind]; exact ih _

specification equivalence (c : Config) (R : Rules) : original c ≡[R] candidate c := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c) (candidate c) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized c (kernel (layout c)) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized c (indexCommutedKernel (layout c)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (ActualIO.invocation M c) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,ActualIO.invocation,CopyIO.invocation]
  have rs : runsOn (ys vals) M=r.map (cand M c) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,cand,ActualIO.invocation,CopyIO.invocation]
  have read := ActualIO.reads M c l vals dom.1 initial (ProgramIO.InputCells.toInputBinding cells)
  have unique := CopyIO.destination_unique c vals dom.1
  have lm : ∀ p∈l,p<c.count := fun p hp => List.mem_range.mp (lp.subset hp)
  have rm : ∀ p∈r,p<c.count := fun p hp => List.mem_range.mp (rp.subset hp)
  let a := ActualGrid.run M c l initial
  let b := ActualGrid.run M c r initial
  have frame (ps : List Nat) (pm : ∀ p∈ps,p<c.count) : (IO.FP.io c).Frame vals initial (ActualGrid.run M c ps initial) := by
    intro reg off outside
    by_cases hr : reg=outputRegion
    · subst reg
      apply ActualGrid.run_frame M c ps initial (CopyIO.source c vals) (CopyIO.destination c vals) read pm
      intro pid hp head dim hh hd
      have row := pm pid hp
      have h := outside.1 (0 : Fin 1) (⟨pid,row⟩,⟨head,hh⟩,⟨dim,hd⟩,()) trivial
      simpa [IO.FP.io,windows,CopyIO.copyIO,CopyIO.memory,CopyIO.outputChannels,CopyIO.destination,row] using h
    · exact ActualGrid.other_frame M c ps initial reg off hr
  refine ⟨?_,?_,a,b,?_,?_,?_,frame l lm,frame r rm⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]
    exact ActualIO.schedule_safe M c l vals bounds bounded initial read lm
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact candidate_safe_schedule M c r vals bounds bounded initial read rm
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ActualIO.schedule_run M c l initial
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact candidate_run M c r initial
  · intro o j _; change Fin 1 at o; fin_cases o
    rcases j with ⟨row,head,dim,⟨⟩⟩
    change mapCell id (a.mem outputRegion (flat c (CopyIO.destinationWord c vals row).toNat head.val dim.val)) = mapCell id (b.mem outputRegion (flat c (CopyIO.destinationWord c vals row).toNat head.val dim.val))
    have eq : (CopyIO.destinationWord c vals row).toNat = CopyIO.destination c vals row.val := by simp [CopyIO.destination,row.isLt]
    dsimp [a,b]
    rw [eq]
    rw [ActualGrid.run_read M c l initial (CopyIO.source c vals) (CopyIO.destination c vals) read unique lm row.val head.val dim.val (lp.mem_iff.mpr (List.mem_range.mpr row.isLt)) head.isLt dim.isLt]
    rw [ActualGrid.run_read M c r initial (CopyIO.source c vals) (CopyIO.destination c vals) read unique rm row.val head.val dim.val (rp.mem_iff.mpr (List.mem_range.mpr row.isLt)) head.isLt dim.isLt]

private def witnessConfig : Config := ⟨1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessConfig).Inputs,
      IO.FP.admissible witnessConfig vals ∧ StandardInputs (IO.FP.io witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io witnessConfig).InBounds bounds vals ∧ (IO.FP.io witnessConfig).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessConfig).Inputs := fun i _ => defaultValue (IO.FP.io witnessConfig).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r=metadataRegion.cast then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessConfig).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · exact ⟨fun _=>by exact Int.le_refl 0,fun p q _ => by
      change Fin 1 at p q
      apply Fin.ext
      omega⟩
  · intro i j _; change Fin 2 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.DestindexCopyKv1.RoundedFP
