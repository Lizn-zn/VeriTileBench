import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedFrame
import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedKernel
import bench.support.FP.Rounded.LaunchPermutation
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001 SharedStep
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def sourceFor (which : Bool) (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) : ComputeKernel :=
  if which then Pair.kernel c scale storeFlag ifcond else Program.kernel c scale storeFlag ifcond

def prog (c : Shape) (scale : ℝ) (flag ifcond : Bool) (head : Nat) : LaunchProgram :=
  programOf (KernelIO.invocation Ext c scale flag ifcond head)

def job (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool) (head : Nat) :
    Invocation Ext := (prog c scale flag ifcond head).on (sourceFor which c scale flag ifcond) (model r p)

def target (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (flag ifcond : Bool) (before : State Ext) (head : Nat) :=
  S r p (SharedLoop.state c scale head flag ifcond (mapState Term.input before) c.chunks)

def readSame (before after : State Ext) : Prop :=
  ∀ rg : RegionName, rg∈(["q","k","v"] : List RegionName) → after.mem rg=before.mem rg

theorem local_run (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (head : Nat) (s : State Ext) :
    (job r p which c scale flag ifcond head).run s =
      some (target r p c scale flag ifcond ((job r p which c scale flag ifcond head).initial s) head) := by
  let init := (job r p which c scale flag ifcond head).initial s
  have hp : (mapState Term.input init).pids 0=head := by
    simp [mapState,init,job,prog,programOf,KernelIO.invocation,LaunchProgram.on,Invocation.initial,bindRegisters]
  have hs := SharedLoop.kernel_run c scale head flag ifcond (mapState Term.input init) hp
  have hm := kernel_map r p c scale flag ifcond (mapState Term.input init)
  have lift : S r p (mapState Term.input init)=init := eval_lift r p init
  rw [hs,Option.map_some,lift] at hm
  change FP.Structural.exec (model r p) (sourceFor which c scale flag ifcond) init=_
  cases which
  · exact hm.symm
  · rw [sourceFor,if_pos rfl,←Pair.kernel_run]
    exact hm.symm

theorem target_frame (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (s : State Ext) (head : Nat) (rg : RegionName) (off : Nat) (no : ¬writes c flag head rg off) :
    (target r p c scale flag ifcond s head).mem rg off=s.mem rg off := by
  have h := loop_frame c scale head flag ifcond (mapState Term.input s) c.chunks (le_refl _) rg off no
  have e := congrArg (mapCell (evalTerm r p)) h
  change (target r p c scale flag ifcond s head).mem rg off=
    (S r p (mapState Term.input s)).mem rg off at e
  simpa only [eval_lift] using e

theorem target_write_eq (r : Rounding) (p : Plans) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (before after : State Ext) (same : readSame before after) (head : Nat) (rg : RegionName) (off : Nat)
    (hit : writes c flag head rg off) :
    (target r p c scale flag ifcond after head).mem rg off=(target r p c scale flag ifcond before head).mem rg off := by
  have readsEq : ∀ g : RegionName, g∈(["q","k","v"] : List RegionName) →
      read (mapState Term.input after) g=read (mapState Term.input before) g := by
    intro g member
    funext o
    unfold SharedStep.read
    simp only [mapState_mem,same g member]
  have q := readsEq "q" (by simp)
  have k := readsEq "k" (by simp)
  have v := readsEq "v" (by simp)
  rcases hit with ⟨rfl,chunk,hc,i,j,active,rfl⟩|⟨rfl,rfl,chunk,hc,i,j,rfl⟩
  · simp only [target,mapState_mem,SharedLoop.output c scale head flag ifcond _ c.chunks chunk hc i j active,q,k,v]
  · simp only [target,mapState_mem,SharedLoop.history c scale head ifcond _ c.chunks chunk hc i j,k,v]

theorem local_post (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (before s : State Ext) (same : readSame before s) (head : Nat) :
    ∃ t, (job r p which c scale flag ifcond head).run s=some t ∧ readSame before t ∧
      (∀ rg off, writes c flag head rg off→t.mem rg off=(target r p c scale flag ifcond before head).mem rg off) ∧
      (∀ rg off, ¬writes c flag head rg off→ t.mem rg off=s.mem rg off) := by
  let init := (job r p which c scale flag ifcond head).initial s
  have memEq : init.mem=s.mem := by rfl
  have sameInit : readSame before init := by intro rg member;rw [memEq];exact same rg member
  let t := target r p c scale flag ifcond init head
  have frame (rg : RegionName) (o : Nat) (h : ¬writes c flag head rg o) : t.mem rg o=s.mem rg o := by
    rw [show t.mem rg o=init.mem rg o from target_frame r p c scale flag ifcond init head rg o h,memEq]
  refine ⟨t,local_run r p which c scale flag ifcond head s,?_,?_,frame⟩
  · intro rg member
    funext off
    rw [frame rg off]
    · exact congrFun (same rg member) off
    · rcases List.mem_cons.mp member with h|h
      · subst rg; simp [writes]
      · rcases List.mem_cons.mp h with h|h
        · subst rg;simp [writes]
        · have : rg="v" := by simpa using h
          subst rg;simp [writes]
  · exact fun rg off h=>target_write_eq r p c scale flag ifcond before init sameInit head rg off h

theorem local_safe (r : Rounding) (p : Plans) (which : Bool) (c : Shape) (scale : ℝ) (flag ifcond : Bool)
    (head : Nat) (hh : head<c.heads) (s : State Ext) (bounds : RegionName→Nat)
    (bounded : KernelIO.SourceSafety.Bounds c flag bounds) :
    TraceSafe (model r p) bounds (sourceFor which c scale flag ifcond) ((job r p which c scale flag ifcond head).initial s) := by
  let init := (job r p which c scale flag ifcond head).initial s
  have hp : (mapState Term.input init).pids 0=head := by
    simp [mapState,init,job,prog,programOf,KernelIO.invocation,LaunchProgram.on,Invocation.initial,bindRegisters]
  have hs := KernelIO.SourceSafety.kernel_safe c scale head flag ifcond (mapState Term.input init) hp bounds bounded hh
  have hm := kernel_safe_map r p c scale flag ifcond (mapState Term.input init) bounds hs
  have lift : S r p (mapState Term.input init)=init := eval_lift r p init
  rw [lift] at hm
  cases which
  · exact hm
  · apply (Pair.kernel_safe (model r p) bounds c scale flag ifcond init).mp
    exact hm
#axiomsClean local_run
#axiomsClean local_post
#axiomsClean local_safe
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
