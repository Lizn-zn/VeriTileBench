import bench.tritonbench_g.adam_update_triton.FPEquiv
import bench.tritonbench_g.adam_update_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.SwigluBackward.Whole (writeCell scatter_mem fold_written fold_frame)
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 24000

open Tile (Semantics)
def actualBackend (sem : Semantics α) : Algebra α := { sem.algebra with compareLt := fun _ _ => some sem.less, compareEq := fun _ _ => some sem.equal }

def programState {α : Type} [Inhabited α] (params : Scalars α) (pid : Nat)
    (s : State α) : State α :=
  bindArguments params {s with pids := fun ax => if ax=0 then pid else 0}

/-- Constructive execution of all 19 source statements with the actual four
runtime scalar registers. No numerical equality is needed for progress. -/
def sourceRun {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (total chunk block pid : Nat) (s : State α) :
    {t : State α // run (actualBackend sem) (source total chunk block).surfaceBody
      (programState params pid s)=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp (maxSteps := 1400000) [source,sourceWithArgumentDeclarations,update_fn_kernel,ComputeKernel.surfaceBody,
    run,step,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
    store,Option.bind,ComputeDType.eraseDType,numeric,bop,natLt,numericLt,numericEq,
    programState,bindArguments,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    actualBackend]
  rfl

def outputRegion : Output → RegionName
  | .parameter => "P" | .momentum => "M"

/-- Source expression order, including the comparison and bool-to-FP32
multiplication. Floating negation here is a source node, not a sign-XOR law. -/
def scalar (sem : Semantics α) (params : Scalars α) (output : Output) (p g m : α) : α :=
  let p := sem.algebra.fp32Load p
  let g := sem.algebra.fp32Load g
  let m := sem.algebra.fp32Load m
  let bin := sem.algebra.binary (some .fp32) .real
  let lit := sem.algebra.literal (some .fp32) .real
  let diff := bin .sub m g
  let update := bin .add (bin .mul diff params.beta1) g
  match output with
  | .parameter =>
    bin .add (bin .mul p (bin .sub (lit 1) (bin .mul params.lr params.wd)))
      (bin .mul (if sem.less (lit 0) update then
        sem.algebra.unary (some .fp32) (.neg .real) params.lr else params.lr)
        (if sem.equal update (sem.algebra.literal none .real 0)=Bool.false then lit 1 else lit 0))
  | .momentum => bin .add (bin .mul diff params.beta2) g

def raw {α : Type} [Inhabited α] (chunk block pid : Nat)
    (s : State α) (region : RegionName) (i : TileIndex [block]) : α :=
  if pid*block+i.1.val<chunk then (s.mem region (pid*block+i.1.val)).read .real
  else s.undef .real region (pid*block+i.1.val)

def scatter {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (chunk block pid : Nat) (s : State α) (output : Output) (mem : RegionName → Nat → Cell α) :=
  (TileShape.allIndices [block]).foldl (fun mem i =>
    if pid*block+i.1.val<chunk then
      writeCell mem (outputRegion output) (pid*block+i.1.val)
        (.mk .real (scalar sem params output (raw chunk block pid s "P" i)
          (raw chunk block pid s "G" i) (raw chunk block pid s "M" i)))
    else mem) mem

def memory {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (chunk block pid : Nat) (s : State α) : RegionName → Nat → Cell α :=
  scatter sem params chunk block pid s .momentum
    (scatter sem params chunk block pid s .parameter s.mem)

theorem sourceRun_mem {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (total chunk block pid : Nat) (s : State α) :
    (sourceRun sem params total chunk block pid s).val.mem=memory sem params chunk block pid s := by
  simp only [sourceRun,scatter_mem,show (1.0 : ℝ) = 1 by norm_num,
    show (0.0 : ℝ) = 0 by norm_num]
  rfl

theorem scatter_readback {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (chunk block pid : Nat) (s : State α) (output : Output) (mem : RegionName → Nat → Cell α)
    (target : TileIndex [block]) (active : pid*block+target.1.val<chunk) :
    scatter sem params chunk block pid s output mem (outputRegion output) (pid*block+target.1.val)=
      .mk .real (scalar sem params output
        ((s.mem "P" (pid*block+target.1.val)).read .real)
        ((s.mem "G" (pid*block+target.1.val)).read .real)
        ((s.mem "M" (pid*block+target.1.val)).read .real)) := by
  have unique : ∀ i : TileIndex [block], pid*block+i.1.val<chunk →
      pid*block+i.1.val=pid*block+target.1.val → i=target := by
    intro i _ h
    apply Prod.ext
    · apply Fin.ext; omega
    · exact Subsingleton.elim _ _
  obtain ⟨before,after,hall⟩ := List.append_of_mem (TileShape.mem_allIndices [block] target)
  unfold scatter
  rw [hall,List.foldl_append,List.foldl_cons]
  simp only [active,if_true]
  suffices h : _=Cell.mk .real (scalar sem params output (raw chunk block pid s "P" target)
      (raw chunk block pid s "G" target) (raw chunk block pid s "M" target)) by
    simpa only [raw,active,if_true] using h
  apply fold_written _ _ _ _ target unique
  simp [writeCell,raw,active]

theorem scatter_frame {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (chunk block pid : Nat) (s : State α) (output : Output) (mem : RegionName → Nat → Cell α)
    (region : RegionName) (address : Nat)
    (outside : region≠outputRegion output ∨ ∀ i : TileIndex [block],
      pid*block+i.1.val<chunk → address≠pid*block+i.1.val) :
    scatter sem params chunk block pid s output mem region address=mem region address :=
  fold_frame _ _ _ _ _ _ _ _ outside

def Outside (chunk block pid : Nat) (region : RegionName) (address : Nat) : Prop :=
  ∀ output,region≠outputRegion output ∨ ∀ i : TileIndex [block],
    pid*block+i.1.val<chunk → address≠pid*block+i.1.val

theorem frame {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (total chunk block pid : Nat) (s : State α) (region : RegionName) (address : Nat)
    (outside : Outside chunk block pid region address) :
    (sourceRun sem params total chunk block pid s).val.mem region address=s.mem region address := by
  rw [sourceRun_mem]
  unfold memory
  rw [scatter_frame _ _ _ _ _ _ _ _ _ _ (outside .momentum)]
  exact scatter_frame _ _ _ _ _ _ _ _ _ _ (outside .parameter)

theorem readback {α : Type} [Inhabited α] (sem : Semantics α) (params : Scalars α)
    (total chunk block pid : Nat) (s : State α) (output : Output)
    (target : TileIndex [block]) (active : pid*block+target.1.val<chunk) :
    (sourceRun sem params total chunk block pid s).val.mem (outputRegion output) (pid*block+target.1.val)=
      .mk .real (scalar sem params output
        ((s.mem "P" (pid*block+target.1.val)).read .real)
        ((s.mem "G" (pid*block+target.1.val)).read .real)
        ((s.mem "M" (pid*block+target.1.val)).read .real)) := by
  rw [sourceRun_mem]
  cases output <;> unfold memory
  · rw [scatter_frame _ _ _ _ _ _ _ _ _ _ (Or.inl (by decide))]
    exact scatter_readback _ _ _ _ _ _ _ _ _ active
  · exact scatter_readback _ _ _ _ _ _ _ _ _ active


end
end VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile
namespace VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile
open VeriTile.Triton FP.Structural
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

open Tile (Semantics)
theorem source_traceSafe {α : Type} [Inhabited α]
    (sem : Semantics α) (params : Scalars α) (total n B pid : Nat)
    (bounds : RegionName → Nat) (s : State α)
    (hp : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "P")
    (hg : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "G")
    (hm : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "M") :
    FP.Structural.TraceSafe (actualBackend sem) bounds (source total n B)
      (programState params pid s) := by
  simp (maxSteps := 1400000) [FP.Structural.TraceSafe, source,
    sourceWithArgumentDeclarations,update_fn_kernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
    Safety.safeOp_unfold, Safety.safeCompute_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
    Safety.addressSafe_unfold, Safety.maskActive_unfold,
    step, FP.Structural.evalExpr, evalComputeOp, ComputeDType.eraseDType, evalOp_unfold,
    store, Option.bind, numeric, bop, natLt, numericLt, numericEq,
    programState, bindArguments, ofFloat, toFloat, Region.cast, State.setReg,
    actualBackend]
  exact ⟨hp, hg, hm, hp, hm⟩


end
end VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile

namespace VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile
open VeriTile Triton FP.Structural
open Tile (Semantics)
noncomputable section
theorem candidate_traceSafe {α : Type} [Inhabited α]
    (sem : Semantics α) (params : Scalars α) (total n B pid : Nat)
    (bounds : RegionName → Nat) (s : State α)
    (hp : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "P")
    (hg : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "G")
    (hm : ∀ j : Fin B, pid * B + j.val < n → pid * B + j.val < bounds "M") :
    FP.Structural.TraceSafe (actualBackend sem) bounds (commutedSource total n B)
      (programState params pid s) := by
  simp (maxSteps := 1400000) [FP.Structural.TraceSafe, commutedSource,
    commutedWithArguments,commuted_updateKernel, ComputeKernel.surfaceBody,
    Safety.traceSafeList_unfold, Safety.stepSafe_unfold, Safety.safeExpr_unfold,
    Safety.safeOp_unfold, Safety.safeCompute_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
    Safety.addressSafe_unfold, Safety.maskActive_unfold,
    step, FP.Structural.evalExpr, evalComputeOp, ComputeDType.eraseDType, evalOp_unfold,
    store, Option.bind, numeric, bop, natLt, numericLt, numericEq,
    programState, bindArguments, ofFloat, toFloat, Region.cast, State.setReg,
    actualBackend]
  exact ⟨hp, hg, hm, hp, hm⟩


end
end VeriTile.Bench.Repairs.AdamUpdateTriton.ActualTile
namespace VeriTile.Bench.Repairs.AdamUpdateTriton.ActualGrid
open VeriTile.Triton FP.Structural
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 20000

def runPrograms {α : Type} [Inhabited α] (sem : Tile.Semantics α) (params : Scalars α)
    (total chunk block : Nat) : List Nat → State α → Option (State α)
  | [],s => some s
  | pid::rest,s =>
    (run (ActualTile.actualBackend sem) (source total chunk block).surfaceBody (ActualTile.programState params pid s)).bind
      (runPrograms sem params total chunk block rest)

theorem program_frame {α : Type} [Inhabited α] (sem : Tile.Semantics α) (params : Scalars α)
    (total chunk block written observed col : Nat) (s : State α) (region : RegionName)
    (lane : col<block) (different : observed≠written) :
    (ActualTile.sourceRun sem params total chunk block written s).val.mem region (observed*block+col)=
      s.mem region (observed*block+col) := by
  apply ActualTile.frame
  intro output
  right
  intro i _ equal
  exact different (VeriTile.Bench.Lemmas.IndexBounds.row_major_injective (n := block) (a := observed) (x := col) (b := written) (y := i.1.val) lane i.1.isLt equal).1

/-- The programs may run in any permutation. Every program loads all three
entry words before either store, and distinct programs have disjoint windows. -/
theorem programs_result {α : Type} [Inhabited α] (sem : Tile.Semantics α) (params : Scalars α)
    (total chunk block : Nat) (pids : List Nat) (unique : pids.Nodup) (s : State α) :
    ∃ final,runPrograms sem params total chunk block pids s=some final ∧
      (∀ output pid col,pid∈pids → col<block → pid*block+col<chunk →
        final.mem (ActualTile.outputRegion output) (pid*block+col)=Cell.mk .real
          (ActualTile.scalar sem params output ((s.mem "P" (pid*block+col)).read .real)
            ((s.mem "G" (pid*block+col)).read .real) ((s.mem "M" (pid*block+col)).read .real))) ∧
      (∀ region address,(∀ pid∈pids,ActualTile.Outside chunk block pid region address) →
        final.mem region address=s.mem region address) := by
  induction pids generalizing s with
  | nil =>
    refine ⟨s,rfl,?_,?_⟩
    · intro output pid col member; simp at member
    · intro region address outside; rfl
  | cons head rest ih =>
    obtain ⟨notMember,uniqueRest⟩ := List.nodup_cons.mp unique
    let middle := (ActualTile.sourceRun sem params total chunk block head s).val
    obtain ⟨final,ran,values,frame⟩ := ih uniqueRest middle
    refine ⟨final,?_,?_,?_⟩
    · simp only [runPrograms,(ActualTile.sourceRun sem params total chunk block head s).property,Option.bind_some]
      exact ran
    · intro output pid col member lane active
      rcases List.mem_cons.mp member with same | tail
      · subst pid
        have keep : final.mem (ActualTile.outputRegion output) (head*block+col)=
            middle.mem (ActualTile.outputRegion output) (head*block+col) := by
          apply frame
          intro other member otherOutput
          right
          intro i _ equal
          have same := (VeriTile.Bench.Lemmas.IndexBounds.row_major_injective (n := block) (a := head) (x := col) (b := other) (y := i.1.val) lane i.1.isLt equal).1
          exact notMember (same ▸ member)
        rw [keep]
        exact ActualTile.readback sem params total chunk block head s output ⟨⟨col,lane⟩,PUnit.unit⟩ active
      · have different : pid≠head := fun same => notMember (same ▸ tail)
        rw [values output pid col tail lane active]
        rw [program_frame sem params total chunk block head pid col s "P" lane different,
          program_frame sem params total chunk block head pid col s "G" lane different,
          program_frame sem params total chunk block head pid col s "M" lane different]
    · intro region address outside
      rw [frame region address (fun pid member => outside pid (List.mem_cons_of_mem head member))]
      exact ActualTile.frame sem params total chunk block head s region address
        (outside head List.mem_cons_self)

def Outside (chunk : Nat) (region : RegionName) (address : Nat) : Prop :=
  (region≠"P" ∧ region≠"M") ∨ chunk≤address

theorem whole {α : Type} [Inhabited α] (sem : Tile.Semantics α) (params : Scalars α)
    (total chunk block : Nat) (positive : 0<block) (schedule : List Nat)
    (complete : schedule.Perm (List.range ((chunk+block-1)/block))) (s : State α) :
    ∃ final,runPrograms sem params total chunk block schedule s=some final ∧
      (∀ output i,i<chunk → final.mem (ActualTile.outputRegion output) i=Cell.mk .real
        (ActualTile.scalar sem params output ((s.mem "P" i).read .real)
          ((s.mem "G" i).read .real) ((s.mem "M" i).read .real))) ∧
      (∀ region address,Outside chunk region address → final.mem region address=s.mem region address) := by
  obtain ⟨final,ran,values,frame⟩ := programs_result sem params total chunk block schedule
    (complete.nodup_iff.mpr List.nodup_range) s
  refine ⟨final,ran,?_,?_⟩
  · intro output i active
    have member : i/block∈schedule := by
      apply complete.mem_iff.mpr
      apply List.mem_range.mpr
      have h := Nat.mod_lt i positive
      have div : i/block*block+i%block=i := by simpa only [Nat.mul_comm] using Nat.div_add_mod i block
      apply (Nat.lt_div_iff_mul_lt (by omega)).mpr
      omega
    have lane := Nat.mod_lt i positive
    have split : i/block*block+i%block=i := by simpa only [Nat.mul_comm] using Nat.div_add_mod i block
    simpa only [split] using values output (i/block) (i%block) member lane (by omega)
  · intro region address outside
    apply frame
    intro pid member output
    rcases outside with ⟨p,m⟩ | above
    · left
      cases output <;> assumption
    · right
      intro i active
      omega


end
end VeriTile.Bench.Repairs.AdamUpdateTriton.ActualGrid
namespace VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
private theorem add_swap (a b : Ext) : a.add b=b.add a := by
  cases a <;> cases b <;> simp [Ext.add,add_comm]
private theorem actual_backend (r : Rounding) (plans : Plans) :
    ActualTile.actualBackend ⟨RoundedKernelPair.backend r plans,Ext.lt,Ext.eq⟩ = RoundedKernelPair.backend r plans := rfl
private theorem add_backend (r : Rounding) (plans : Plans) (a b : Ext) :
    (RoundedKernelPair.backend r plans).binary (some .fp32) .real .add a b = (RoundedKernelPair.backend r plans).binary (some .fp32) .real .add b a := by
  change r.apply none (some .fp32) .real (a.add b)=r.apply none (some .fp32) .real (b.add a)
  rw [add_swap]
private theorem source_eq (sem : Tile.Semantics Ext) (h : ∀ a b,sem.algebra.binary (some .fp32) .real .add a b=sem.algebra.binary (some .fp32) .real .add b a)
    (params : Scalars Ext) (total n B pid : Nat) (s : State Ext) :
    run (ActualTile.actualBackend sem) (commutedSource total n B).surfaceBody (ActualTile.programState params pid s)=
      run (ActualTile.actualBackend sem) (source total n B).surfaceBody (ActualTile.programState params pid s) := by
  have middle (t : State Ext) : run (ActualTile.actualBackend sem)
      (((commutedSource total n B).surfaceBody.drop 16).take 1) t =
      run (ActualTile.actualBackend sem) (((source total n B).surfaceBody.drop 16).take 1) t := by
    simp (config := { unfoldPartialApp := Bool.true }) [source,sourceWithArgumentDeclarations,update_fn_kernel,
      commutedSource,commutedWithArguments,commuted_updateKernel,ComputeKernel.surfaceBody,
      run,step,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,
      store,Option.bind,ComputeDType.eraseDType,numeric,bop,natLt,numericLt,numericEq,
      ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,ActualTile.actualBackend,
      Broadcast.leftIndex,Broadcast.rightIndex]
    cases hd : t.regs .real [B] "diff" <;>
      cases hb : t.regs .real [] "beta2" <;>
      cases hg : t.regs .real [B] "grad" <;>
      simp [hd,hb,hg,h]
  have pEq : (commutedSource total n B).surfaceBody.take 16=(source total n B).surfaceBody.take 16 := rfl
  have sEq : (commutedSource total n B).surfaceBody.drop 17=(source total n B).surfaceBody.drop 17 := rfl
  have partition (k : ComputeKernel) : k.surfaceBody=k.surfaceBody.take 16 ++
      (((k.surfaceBody.drop 16).take 1) ++ k.surfaceBody.drop 17) := by
    have hd : (k.surfaceBody.drop 16).drop 1 = k.surfaceBody.drop 17 := by rw [List.drop_drop]
    rw [←hd,List.take_append_drop 1,List.take_append_drop 16]
  rw [partition (commutedSource total n B),partition (source total n B),pEq,sEq]
  simp only [run_append,funext middle]
private def kernelFor (side : Bool) (total n B : Nat) : ComputeKernel := if side then commutedSource total n B else source total n B
private def prog (params : Scalars Ext) (pid : Nat) : LaunchProgram := {arguments := arguments params,pids:=axis0 pid}
private def inv (side : Bool) (sem : Tile.Semantics Ext) (params : Scalars Ext) (total n B pid : Nat) : Invocation Ext :=
  (prog params pid).on (kernelFor side total n B) (ActualTile.actualBackend sem)
private theorem serialized (params : Scalars Ext) (k : ComputeKernel) (n B : Nat) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k ((n+B-1)/B) (arguments params)] order) :
    ∃ ids : List Nat, ids.Perm (List.range ((n+B-1)/B)) ∧ order=ids.map (fun i=>(k,prog params i)) := by
  exact serialization_mapped k (List.range ((n+B-1)/B)) (prog params) (fun g=>g.pids 0) (fun i=>by simp [prog,axis0]) order h
private theorem schedule_run (side : Bool) (sem : Tile.Semantics Ext) (h : ∀ a b,sem.algebra.binary (some .fp32) .real .add a b=sem.algebra.binary (some .fp32) .real .add b a)
    (params : Scalars Ext) (total n B : Nat) (ids : List Nat) (s : State Ext) :
    runSchedule (ids.map (inv side sem params total n B)) s=ActualGrid.runPrograms sem params total n B ids s := by
  induction ids generalizing s with
  | nil => rfl
  | cons pid ids ih =>
    have ran : (inv side sem params total n B pid).run s=run (ActualTile.actualBackend sem) (source total n B).surfaceBody (ActualTile.programState params pid s) := by
      cases side
      · rfl
      · exact source_eq sem h params total n B pid s
    simp only [List.map_cons,runSchedule,ran,ActualGrid.runPrograms]
    congr 1; funext t; exact ih t
private theorem schedule_safe (side : Bool) (sem : Tile.Semantics Ext) (params : Scalars Ext) (total n B : Nat) (bounds : RegionName → Nat)
    (hp : ∀ i,i<n → i<bounds "P") (hg : ∀ i,i<n → i<bounds "G") (hm : ∀ i,i<n → i<bounds "M") (ids : List Nat) (s : State Ext) :
    ScheduleSafe bounds (ids.map (inv side sem params total n B)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons pid ids ih =>
    refine ⟨?_,fun t _=>ih t⟩
    cases side
    · exact ActualTile.source_traceSafe sem params total n B pid bounds s (fun j h=>hp _ h) (fun j h=>hg _ h) (fun j h=>hm _ h)
    · exact ActualTile.candidate_traceSafe sem params total n B pid bounds s (fun j h=>hp _ h) (fun j h=>hg _ h) (fun j h=>hm _ h)

specification equivalence (params : Scalars Ext) (total n B : Nat) (R : Rules) : original params total n B ≡[R] candidate params total n B := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original params total n B) (candidate params total n B) rfl
    (fun M=>ActualTile.actualBackend ⟨M,Ext.lt,Ext.eq⟩=M ∧ ∀ a b, M.binary (some .fp32) .real .add a b=M.binary (some .fp32) .real .add b a)
    (fun r plans=>⟨actual_backend r plans,add_backend r plans⟩)
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  let sem : Tile.Semantics Ext := ⟨M,Ext.lt,Ext.eq⟩
  obtain ⟨l,lp,le⟩ := serialized params (source total n B) n B (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized params (commutedSource total n B) n B (ys vals) (hys vals)
  have mEq : ActualTile.actualBackend sem=M := good.1
  have ls : runsOn (xs vals) M=l.map (inv Bool.false sem params total n B) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,inv,kernelFor,mEq]
  have rs : runsOn (ys vals) M=r.map (inv Bool.true sem params total n B) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,inv,kernelFor,mEq]
  by_cases zero : B=0
  · subst B
    have lnil : l=[] := List.perm_nil.mp (by simpa using lp)
    have rnil : r=[] := List.perm_nil.mp (by simpa using rp)
    rw [lnil] at ls; rw [rnil] at rs
    refine ⟨?_,?_,initial,initial,?_,?_,?_,?_,?_⟩
    · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; trivial
    · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; trivial
    · change runSchedule (runsOn (xs vals) M) initial=some initial; rw [ls]; rfl
    · change runSchedule (runsOn (ys vals) M) initial=some initial; rw [rs]; rfl
    · intro o j active; rfl
    · intro r off outside; rfl
    · intro r off outside; rfl
  have positive : 0<B := Nat.pos_of_ne_zero zero
  have bio : (IO.FP.io n).InBounds bounds vals := bounded
  have hp : ∀ i,i<n → i<bounds "P" := by
    intro i hi
    simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using bio.2.1 (0 : Fin 3) (⟨i,hi⟩,()) (by simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using hi)
  have hg : ∀ i,i<n → i<bounds "G" := by
    intro i hi
    simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using bio.2.1 (1 : Fin 3) (⟨i,hi⟩,()) (by simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using hi)
  have hm : ∀ i,i<n → i<bounds "M" := by
    intro i hi
    simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using bio.2.1 (2 : Fin 3) (⟨i,hi⟩,()) (by simpa [IO.FP.io,Interface.memory,Interface.inputs,Interface.inputLane] using hi)
  obtain ⟨a,ha,va,fa⟩ := ActualGrid.whole sem params total n B positive l lp initial
  obtain ⟨b,hb,vb,fb⟩ := ActualGrid.whole sem params total n B positive r rp initial
  have frame (t : State Ext) (h : ∀ reg o,ActualGrid.Outside n reg o → t.mem reg o=initial.mem reg o) : (IO.FP.io n).Frame vals initial t := by
    intro reg off outside
    apply h
    by_cases active : off<n
    · left; constructor
      · intro same
        have miss := outside.1 (0 : Fin 2) (⟨off,active⟩,()) (by simpa [IO.FP.io,Interface.memory,Interface.outputLane] using active)
        exact miss.elim (fun h=>h same) (fun h=>h (by simp [IO.FP.io,Interface.memory,Interface.outputLane]) )
      · intro same
        have miss := outside.1 (1 : Fin 2) (⟨off,active⟩,()) (by simpa [IO.FP.io,Interface.memory,Interface.outputLane] using active)
        exact miss.elim (fun h=>h same) (fun h=>h (by simp [IO.FP.io,Interface.memory,Interface.outputLane]) )
    · exact Or.inr (by omega)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a fa,frame b fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact schedule_safe Bool.false sem params total n B bounds hp hg hm l initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact schedule_safe Bool.true sem params total n B bounds hp hg hm r initial
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,schedule_run Bool.false sem good.2]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,schedule_run Bool.true sem good.2]; exact hb
  · intro o j active; change Fin 2 at o; fin_cases o
    · change mapCell id (a.mem "P" ((IO.FP.io n).write (0 : Fin 2) vals j))=
        mapCell id (b.mem "P" ((IO.FP.io n).write (0 : Fin 2) vals j))
      simp only [IO.FP.io,Interface.memory,Interface.outputLane,Nat.zero_mul,Nat.zero_add]
      exact congrArg (mapCell id) ((va .parameter _ j.1.isLt).trans (vb .parameter _ j.1.isLt).symm)
    · change mapCell id (a.mem "M" ((IO.FP.io n).write (1 : Fin 2) vals j))=
        mapCell id (b.mem "M" ((IO.FP.io n).write (1 : Fin 2) vals j))
      simp only [IO.FP.io,Interface.memory,Interface.outputLane,Nat.zero_mul,Nat.zero_add]
      exact congrArg (mapCell id) ((va .momentum _ j.1.isLt).trans (vb .momentum _ j.1.isLt).symm)

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io 1).Inputs,
      IO.FP.admissible 1 vals ∧ StandardInputs (IO.FP.io 1) vals ∧
      ∃ bounds s, (IO.FP.io 1).InBounds bounds vals ∧ (IO.FP.io 1).InputCells vals s := by
  classical
  let vals : (IO.FP.io 1).Inputs := fun i _ => defaultValue (IO.FP.io 1).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io 1).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 3 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _; change Fin 2 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP
