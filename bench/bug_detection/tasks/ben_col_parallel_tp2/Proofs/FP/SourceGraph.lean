import bench.support.FP.Lemmas.ColumnLocalDot.ColumnLocalDot
import bench.bug_detection.tasks.ben_col_parallel_tp2.Proofs.FP.StridedDenseTile

namespace VeriTile.Bench.BugDetection.ben_col_parallel_tp2.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section

abbrev model {α : Type} (M : FP.Structural.Algebra α) := VeriTile.Bench.Lemmas.ColumnLocalDot.model M
set_option maxRecDepth 50000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def originalSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    k = tl.arange($(2048))
    j = tl.arange($(2048))
    x = tl.load($(x_ptr) + r[:, None] * $(2048) + (k)[None, :], dtype=tl.bfloat16)
    w = tl.load($(weight_ptr) + (j)[None, :] * $(2048) + (k)[:, None], dtype=tl.bfloat16)
    y = tl.dot(x, w).to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + (j)[None, :], y)
  }

def candidateSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    k = tl.arange($(2048))
    j = tl.arange($(1024))
    for shard in range($(2)) {
      x = tl.load($(x_ptr) + r[:, None] * $(2048) + (k)[None, :], dtype=tl.bfloat16)
      w = tl.load($(weight_ptr) + (j + shard * $(1024))[None, :] * $(2048) + (k)[:, None], dtype=tl.bfloat16)
      y = tl.dot(x, w).to(tl.bfloat16)
      tl.store($(out_ptr) + r[:, None] * $(2048) + (j + shard * $(1024))[None, :], y)
    }
  }

def originalExecution {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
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

def setupExecution {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (setup n) initial = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [setup,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,Option.bind]
  rfl

theorem setup_regs {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) :
    Regs n (setupExecution M n initial).val := by
  simp [Regs,setupExecution,State.setReg]

def bodyExecution {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) :
    {t : State α // run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n)
      (initial.setReg "shard" .nat [] (fun _ => head)) = some t} := by
  rcases regs with ⟨hrow,hk,hcol⟩
  refine ⟨?_, ?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model,hrow,hk,hcol]
  rfl

theorem body_regs {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) :
    Regs n (bodyExecution M n head initial regs).val := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp [Regs,bodyExecution,State.scatter_regs,State.setReg,hrow,hk,hcol]

theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) :
    (originalExecution M n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame n 2048 _ _ _ q offset outside

theorem body_frame {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (initial : State α) (regs : Regs n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ ∀ i : TileIndex [n,1024], VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (head*1024) i ≠ offset) :
    (bodyExecution M n head initial regs).val.mem q offset = initial.mem q offset := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp only [bodyExecution]
  exact VeriTile.Bench.BugDetection.Shared.StridedDenseTile.frame n 1024 2048 (head*1024) _ _ _ q offset outside

theorem body_same_original {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (left right : State α) (regs : Regs n right)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "weight" offset = right.mem "weight" offset)
    (i : Fin (n*2048))
    (low : head*1024 ≤ i.val%2048) (high : i.val%2048 < head*1024+1024) :
    (originalExecution M n left).val.mem "out" i.val =
      (bodyExecution M n head right regs).val.mem "out" i.val := by
  rcases regs with ⟨hrow,hk,hcol⟩
  have rowBound : i.val/2048 < n := (Nat.div_lt_iff_lt_mul (by decide : 0<2048)).mpr i.isLt
  simp only [originalExecution,bodyExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ i.val i.isLt,
    VeriTile.Bench.BugDetection.Shared.StridedDenseTile.cell_at_explicit n 1024 2048 (head*1024) (by decide) "out" _ _ i.val rowBound low high]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply VeriTile.Bench.Lemmas.ColumnLocalDot.cell_ext
  · intro t
    simp only [FP.DenseTile.matrixIndex, VeriTile.Bench.BugDetection.Shared.StridedDenseTile.index]
    rw [h0]
  · intro t
    simp only [FP.DenseTile.matrixIndex, VeriTile.Bench.BugDetection.Shared.StridedDenseTile.index, Nat.sub_add_cancel low]
    rw [h1]

theorem body_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (a b : State α) (regs : Regs n a)
    (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (a.setReg "shard" .nat [] (fun _ => head)) = some b)
    (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ ∀ i : TileIndex [n,1024], VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (head*1024) i ≠ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (bodyExecution M n head a regs).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M n head a regs).property)
  rw [eq]
  exact body_frame M n head a regs q offset outside

theorem setup_mem_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (a b : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (setup n) a = some b)
    (q : RegionName) (offset : Nat) : b.mem q offset = a.mem q offset := by
  have eq : b = (setupExecution M n a).val :=
    Option.some.inj (executed.symm.trans (setupExecution M n a).property)
  rw [eq]
  rfl

theorem body_same_run {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat)
    (left right rout : State α) (regs : Regs n right)
    (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (right.setReg "shard" .nat [] (fun _ => head)) = some rout)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "weight" offset = right.mem "weight" offset)
    (i : Fin (n*2048)) (low : head*1024 ≤ i.val%2048) (high : i.val%2048 < head*1024+1024) :
    (originalExecution M n left).val.mem "out" i.val = rout.mem "out" i.val := by
  have eq : rout = (bodyExecution M n head right regs).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M n head right regs).property)
  rw [eq]
  exact body_same_original M n head left right regs h0 h1 i low high

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) where
  s0 : State α
  s1 : State α
  s2 : State α
  h0 : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (setup n) initial = some s0
  h1 : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (s0.setReg "shard" .nat [] (fun _ => 0)) = some s1
  h2 : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (body n) (s1.setReg "shard" .nat [] (fun _ => 1)) = some s2
  r0 : Regs n s0
  r1 : Regs n s1

def trace {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (initial : State α) : Trace M n initial := by
  let setup := setupExecution M n initial
  let g0 := setup_regs M n initial
  let b1 := bodyExecution M n 0 setup.val g0
  let g1 := body_regs M n 0 setup.val g0
  let b2 := bodyExecution M n 1 b1.val g1
  exact ⟨setup.val,b1.val,b2.val,setup.property,b1.property,b2.property,g0,g1⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) :
    run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (candidateSource n).surfaceBody initial = some t.s2 := by
  rw [source_decomposition, run_append, t.h0]
  simp only [Option.bind_some,run,step,evalOp_unfold,Option.bind_some]
  change (range (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) "shard" 0 2 1 (body n) t.s0 >>= fun z => some z) = some t.s2
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h1,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h2,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp

theorem second_band_frame (n : Nat) (i : Fin (n*2048)) (first : i.val%2048 < 1024) :
    ∀ a : TileIndex [n,1024], VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (1*1024) a ≠ i.val := by
  intro a eq
  have hc := a.2.1.isLt
  have hm := congrArg (fun x => x%2048) eq
  dsimp only [VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address] at hm
  rw [Nat.add_mod,Nat.mul_mod_left,Nat.zero_add,Nat.mod_mod,Nat.mod_eq_of_lt (by omega)] at hm
  omega

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) (i : Fin (n*2048)) :
    (originalExecution M n initial).val.mem "out" i.val = t.s2.mem "out" i.val := by
  have d0 : ∀ offset, initial.mem "x" offset = t.s0.mem "x" offset := by
    intro offset; rw [setup_mem_run M n initial t.s0 t.h0]
  have d1 : ∀ offset, initial.mem "weight" offset = t.s0.mem "weight" offset := by
    intro offset; rw [setup_mem_run M n initial t.s0 t.h0]
  by_cases first : i.val%2048 < 1024
  · rw [body_frame_run M n 1 t.s1 t.s2 t.r1 t.h2 "out" i.val (Or.inr (second_band_frame n i first))]
    exact body_same_run M n 0 initial t.s0 t.s1 t.r0 t.h1 d0 d1 i (by omega) (by omega)
  · have d2 : ∀ offset, initial.mem "x" offset = t.s1.mem "x" offset := by
      intro offset
      rw [body_frame_run M n 0 t.s0 t.s1 t.r0 t.h1 "x" offset (Or.inl (by decide))]
      exact d0 offset
    have d3 : ∀ offset, initial.mem "weight" offset = t.s1.mem "weight" offset := by
      intro offset
      rw [body_frame_run M n 0 t.s0 t.s1 t.r0 t.h1 "weight" offset (Or.inl (by decide))]
      exact d1 offset
    have bound := Nat.mod_lt i.val (by decide : 0<2048)
    exact body_same_run M n 1 initial t.s1 t.s2 t.r1 t.h2 d2 d3 i (by omega) (by omega)

theorem address_bounded (n head : Nat) (active : head<2) (a : TileIndex [n,1024]) :
    VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address 1024 2048 (head*1024) a < n*2048 := by
  have hr := a.1.isLt
  have hc := a.2.1.isLt
  dsimp [VeriTile.Bench.BugDetection.Shared.StridedDenseTile.address]
  omega

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial : State α) (t : Trace M n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ n*2048 ≤ offset) : t.s2.mem q offset = initial.mem q offset := by
  rw [body_frame_run M n 1 t.s1 t.s2 t.r1 t.h2 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · right; intro a eq; have b := address_bounded n 1 (by decide) a; omega)]
  rw [body_frame_run M n 0 t.s0 t.s1 t.r0 t.h1 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · right; intro a eq; have b := address_bounded n 0 (by decide) a; omega)]
  exact setup_mem_run M n initial t.s0 t.h0 q offset

theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem body_safe {α : Type} [Inhabited α] (M : Algebra α) (n head : Nat) (bounded : n≤16) (active : head<2)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) (regs : Regs n initial) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (body n) (initial.setReg "shard" .nat [] (fun _ => head)) := by
  rcases regs with ⟨hrow,hk,hcol⟩
  simp [body,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    VeriTile.Bench.Lemmas.ColumnLocalDot.model,hrow,hk,hcol]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hw; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem setup_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (bounds : RegionName → Nat) (initial : State α) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (setup n) initial := by
  simp [setup,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,Option.bind]

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (n : Nat) (bounded : n≤16)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight")
    (hy : n*2048 ≤ bounds "out") (initial : State α) (t : Trace M n initial) :
    Safety.traceSafeList (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds (candidateSource n).surfaceBody initial := by
  rw [source_decomposition, Safety.traceSafeList_append]
  refine ⟨setup_safe M n bounds initial, ?_⟩
  intro z hz
  have eq : z=t.s0 := Option.some.inj (hz.symm.trans t.h0)
  subst z
  have safeRange : Safety.rangeSafe (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) bounds "shard" 0 2 1 (body n) t.s0 := by
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M n 0 bounded (by decide) bounds hx hw hy t.s0 t.r0, ?_⟩
    rw [t.h1]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M n 1 bounded (by decide) bounds hx hw hy t.s1 t.r1, ?_⟩
    rw [t.h2]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp
  apply Safety.traceSafeList_cons_intro
  · simpa [Safety.stepSafe,Safety.safeOp,evalOp_unfold] using safeRange
  · intro u _; simp only [Safety.traceSafeList]

theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial left : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some left)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ n*2048 ≤ offset) : left.mem q offset = initial.mem q offset := by
  have eq : left = (originalExecution M n initial).val := Option.some.inj (executed.symm.trans (originalExecution M n initial).property)
  rw [eq]
  exact original_frame M n initial q offset outside

theorem trace_same_output_run {α : Type} [Inhabited α] (M : Algebra α) (n : Nat)
    (initial left : State α) (executed : run (VeriTile.Bench.Lemmas.ColumnLocalDot.model M) (originalSource n).surfaceBody initial = some left)
    (t : Trace M n initial) (i : Fin (n*2048)) : left.mem "out" i.val = t.s2.mem "out" i.val := by
  have eq : left = (originalExecution M n initial).val := Option.some.inj (executed.symm.trans (originalExecution M n initial).property)
  rw [eq]
  exact trace_same_output M n initial t i

def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource 16 else originalSource 16

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[32768],"x"⟩,⟨.bf16,[4194304],"weight"⟩]
  outputs := [⟨.bf16,[32768],"out"⟩]
  scratch := []
  buffers := ["x","weight","out"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

open scoped VeriTile.Spec
#axiomsClean trace_same_output
#axiomsClean trace_frame
#axiomsClean original_safe
#axiomsClean trace_safe
end
end VeriTile.Bench.BugDetection.ben_col_parallel_tp2.SourceGraph
