import bench.bug_detection.tasks.ben_col_parallel_tp2.Proofs.FP.SourceGraph
import bench.support.FP.Lemmas.PackedLinear.EntryDot
/-! The proof of `SourceGraph`, for any algebra whose default bf16 matrix
product is computed entry by entry (`EntryDot.model`). -/
namespace VeriTile.Bench.BugDetection.ben_col_parallel_tp2.Generic
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas
open VeriTile.Bench.BugDetection.ben_col_parallel_tp2.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

def originalExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) :
    {t : State α // run (EntryDot.model M E) (originalSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  rfl

def setup (n : Nat) : List ComputeStmt := (candidateSource n).surfaceBody.take 3

def body (n : Nat) : List ComputeStmt :=
  match (candidateSource n).surfaceBody.drop 3 with
  | [.forRangeDyn _ _ _ _ code] => code
  | _ => []

theorem source_decomposition (n : Nat) : (candidateSource n).surfaceBody = setup n ++
    [.forRangeDyn "shard" (.constNat 0) (.constNat 2) (.constNat 1) (body n)] := by rfl

def Regs {α : Type} (n : Nat) (s : State α) : Prop :=
  s.regs .nat [n] "r" = some (fun i => i.1.val) ∧
  s.regs .nat [2048] "k" = some (fun i => i.1.val) ∧
  s.regs .nat [1024] "j" = some (fun i => i.1.val)

def setupExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) :
    {t : State α // run (EntryDot.model M E) (setup n) initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [setup,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_regs {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) :
    Regs n (setupExecution M E n initial).val := by
  simp [Regs,setupExecution,State.setReg]

def bodyExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) :
    {t : State α // run (EntryDot.model M E) (body n)
      (initial.setReg "shard" .nat [] (fun _ => head)) = some t} := by
  rcases regs with ⟨hrow,hk,hcol⟩
  refine ⟨?_, ?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model,hrow,hk,hcol]
  rfl

theorem body_regs {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) :
    Regs n (bodyExecution M E n head initial regs).val := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp [Regs,bodyExecution,State.scatter_regs,State.setReg,hrow,hk,hcol]


theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (originalExecution M E n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame n 2048 _ _ _ q offset outside

theorem body_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ ∀ i : TileIndex [n,1024], VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (head*1024) i ≠ offset) :
    (bodyExecution M E n head initial regs).val.mem q offset = initial.mem q offset := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp only [bodyExecution]
  exact VeriTile.Bench.BugDetection.Shared.StridedDenseTile.frame n 1024 2048 (head*1024) _ _ _ q offset outside

theorem body_same_original {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (left right : State α) (regs : Regs n right)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "weight" offset = right.mem "weight" offset)
    (i : Fin (n*2048))
    (low : head*1024 ≤ i.val%2048) (high : i.val%2048 < head*1024+1024) :
    (originalExecution M E n left).val.mem "out" i.val =
      (bodyExecution M E n head right regs).val.mem "out" i.val := by
  rcases regs with ⟨hrow,hk,hcol⟩
  have rowBound : i.val/2048 < n := (Nat.div_lt_iff_lt_mul (by decide : 0<2048)).mpr i.isLt
  simp only [originalExecution,bodyExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt,
    VeriTile.Bench.BugDetection.Shared.StridedDenseTile.cell_at_explicit n 1024 2048 (head*1024) (by decide) "out" _ _ i.val rowBound low high]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply EntryDot.cell_ext
  · intro t
    simp only [FP.DenseTile.matrixIndex, VeriTile.Bench.BugDetection.Shared.StridedDenseTile.index]
    rw [h0]
  · intro t
    simp only [FP.DenseTile.matrixIndex, VeriTile.Bench.BugDetection.Shared.StridedDenseTile.index, Nat.sub_add_cancel low]
    rw [h1]


theorem body_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (a b : State α) (regs : Regs n a)
    (executed : run (EntryDot.model M E) (body n) (a.setReg "shard" .nat [] (fun _ => head)) = some b)
    (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ ∀ i : TileIndex [n,1024], VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (head*1024) i ≠ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (bodyExecution M E n head a regs).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M E n head a regs).property)
  rw [eq]
  exact body_frame M E n head a regs q offset outside

theorem setup_mem_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (a b : State α) (executed : run (EntryDot.model M E) (setup n) a = some b)
    (q : RegionName) (offset : Nat) : b.mem q offset = a.mem q offset := by
  have eq : b = (setupExecution M E n a).val :=
    Option.some.inj (executed.symm.trans (setupExecution M E n a).property)
  rw [eq]
  rfl

theorem body_same_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (left right rout : State α) (regs : Regs n right)
    (executed : run (EntryDot.model M E) (body n) (right.setReg "shard" .nat [] (fun _ => head)) = some rout)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "weight" offset = right.mem "weight" offset)
    (i : Fin (n*2048)) (low : head*1024 ≤ i.val%2048) (high : i.val%2048 < head*1024+1024) :
    (originalExecution M E n left).val.mem "out" i.val = rout.mem "out" i.val := by
  have eq : rout = (bodyExecution M E n head right regs).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M E n head right regs).property)
  rw [eq]
  exact body_same_original M E n head left right regs h0 h1 i low high

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  h0 : run (EntryDot.model M E) (setup n) initial = some s0
  h1 : run (EntryDot.model M E) (body n) (s0.setReg "shard" .nat [] (fun _ => 0)) = some s1
  h2 : run (EntryDot.model M E) (body n) (s1.setReg "shard" .nat [] (fun _ => 1)) = some s2
  r0 : Regs n s0
  r1 : Regs n s1

def trace {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) : Trace M E n initial := by
  let setup := setupExecution M E n initial
  let g0 := setup_regs M E n initial
  let b1 := bodyExecution M E n 0 setup.val g0
  let g1 := body_regs M E n 0 setup.val g0
  let b2 := bodyExecution M E n 1 b1.val g1
  exact ⟨setup.val,b1.val,b2.val,setup.property,b1.property,b2.property,g0,g1⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) :
    run (EntryDot.model M E) (candidateSource n).surfaceBody initial = some t.s2 := by
  rw [source_decomposition, run_append, t.h0]
  simp only [Option.bind_some,run,step,evalOp_unfold,Option.bind_some]
  change (range (EntryDot.model M E) "shard" 0 2 1 (body n) t.s0 >>= fun z => some z) = some t.s2
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h1,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h2,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp

alias second_band_frame := VeriTile.Bench.BugDetection.ben_col_parallel_tp2.SourceGraph.second_band_frame

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) (i : Fin (n*2048)) :
    (originalExecution M E n initial).val.mem "out" i.val = t.s2.mem "out" i.val := by
  have d0 : ∀ offset, initial.mem "x" offset = t.s0.mem "x" offset := by
    intro offset; rw [setup_mem_run M E n initial t.s0 t.h0]
  have d1 : ∀ offset, initial.mem "weight" offset = t.s0.mem "weight" offset := by
    intro offset; rw [setup_mem_run M E n initial t.s0 t.h0]
  by_cases first : i.val%2048 < 1024
  · rw [body_frame_run M E n 1 t.s1 t.s2 t.r1 t.h2 "out" i.val (Or.inr (second_band_frame n i first))]
    exact body_same_run M E n 0 initial t.s0 t.s1 t.r0 t.h1 d0 d1 i (by omega) (by omega)
  · have d2 : ∀ offset, initial.mem "x" offset = t.s1.mem "x" offset := by
      intro offset
      rw [body_frame_run M E n 0 t.s0 t.s1 t.r0 t.h1 "x" offset (Or.inl (by decide))]
      exact d0 offset
    have d3 : ∀ offset, initial.mem "weight" offset = t.s1.mem "weight" offset := by
      intro offset
      rw [body_frame_run M E n 0 t.s0 t.s1 t.r0 t.h1 "weight" offset (Or.inl (by decide))]
      exact d1 offset
    have bound := Nat.mod_lt i.val (by decide : 0<2048)
    exact body_same_run M E n 1 initial t.s1 t.s2 t.r1 t.h2 d2 d3 i (by omega) (by omega)

alias address_bounded := VeriTile.Bench.BugDetection.ben_col_parallel_tp2.SourceGraph.address_bounded

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n*2048 ≤ offset) : t.s2.mem q offset = initial.mem q offset := by
  rw [body_frame_run M E n 1 t.s1 t.s2 t.r1 t.h2 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · right; intro a eq; have b := address_bounded n 1 (by decide) a; omega)]
  rw [body_frame_run M E n 0 t.s0 t.s1 t.r0 t.h1 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · right; intro a eq; have b := address_bounded n 0 (by decide) a; omega)]
  exact setup_mem_run M E n initial t.s0 t.h0 q offset


theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (EntryDot.model M E) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem body_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat) (bounded : n≤16) (active : head<2)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) (regs : Regs n initial) :
    Safety.traceSafeList (EntryDot.model M E) bounds (body n) (initial.setReg "shard" .nat [] (fun _ => head)) := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp [body,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model,hrow,hk,hcol]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem setup_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (bounds : RegionName → Nat) (initial : State α) :
    Safety.traceSafeList (EntryDot.model M E) bounds (setup n) initial := by
  simp [setup,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,Option.bind]

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) (t : Trace M E n initial) :
    Safety.traceSafeList (EntryDot.model M E) bounds (candidateSource n).surfaceBody initial := by
  rw [source_decomposition, Safety.traceSafeList_append]
  refine ⟨setup_safe M E n bounds initial, ?_⟩
  intro z hz
  have eq : z=t.s0 := Option.some.inj (hz.symm.trans t.h0)
  subst z
  have safeRange : Safety.rangeSafe (EntryDot.model M E) bounds "shard" 0 2 1 (body n) t.s0 := by
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M E n 0 bounded (by decide) bounds hx hw hy t.s0 t.r0, ?_⟩
    rw [t.h1]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M E n 1 bounded (by decide) bounds hx hw hy t.s1 t.r1, ?_⟩
    rw [t.h2]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp
  apply Safety.traceSafeList_cons_intro
  · simpa [Safety.stepSafe,Safety.safeOp,evalOp_unfold] using safeRange
  · intro u _; simp only [Safety.traceSafeList]


theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial left : State α) (executed : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some left)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : left.mem q offset = initial.mem q offset := by
  have eq : left = (originalExecution M E n initial).val := Option.some.inj (executed.symm.trans (originalExecution M E n initial).property)
  rw [eq]
  exact original_frame M E n initial q offset outside

theorem trace_same_output_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial left : State α) (executed : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some left)
    (t : Trace M E n initial) (i : Fin (n*2048)) : left.mem "out" i.val = t.s2.mem "out" i.val := by
  have eq : left = (originalExecution M E n initial).val := Option.some.inj (executed.symm.trans (originalExecution M E n initial).property)
  rw [eq]
  exact trace_same_output M E n initial t i


end
end VeriTile.Bench.BugDetection.ben_col_parallel_tp2.Generic
