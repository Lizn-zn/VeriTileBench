import bench.bug_detection.tasks.ben_chunked_tokens.Proofs.FP.SourceGraph
import bench.support.FP.Lemmas.PackedLinear.EntryDot
/-! The proof of `SourceGraph`, for any algebra whose default bf16 matrix
product is computed entry by entry (`EntryDot.model`). -/
namespace VeriTile.Bench.BugDetection.ben_chunked_tokens.Generic
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Bench.Lemmas
open VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph (originalSource candidateSource body source_decomposition)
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

def bodyExecution {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat) (initial : State α) :
    {t : State α // run (EntryDot.model M E) (body n)
      (initial.setReg "chunk" .nat [] (fun _ => head)) = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  rfl


alias write_address := VeriTile.Bench.BugDetection.ben_chunked_tokens.SourceGraph.write_address

theorem original_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) :
    (originalExecution M E n initial).val.mem q offset = initial.mem q offset := by
  simp only [originalExecution]
  exact FP.DenseTile.matrix_frame (2*n) 2048 _ _ _ q offset outside

theorem body_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (initial : State α) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ offset < head*(n*2048) ∨ head*(n*2048)+n*2048 ≤ offset) :
    (bodyExecution M E n head initial).val.mem q offset = initial.mem q offset := by
  simp only [bodyExecution,write_address]
  exact SourceGraph.ShiftedDenseTile.matrix_frame n 2048 (head*(n*2048)) _ _ _ q offset outside

theorem row_dot {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) {p : Option ComputeDType} (n head : Nat)
    (left right : State α) (region : RegionName)
    (hx : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (hw : ∀ offset, left.mem region offset = right.mem region offset)
    (globalRow : Fin (2*n)) (localRow : Fin n) (sameRow : globalRow.val = localRow.val+head*n)
    (col : Fin 1024) :
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [2*n,2048] => Cell.read .bf16 (left.mem "x" (a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,1024] => Cell.read .bf16 (left.mem region (b.2.1.val*2048+b.1.val)))
      (globalRow,col,PUnit.unit) =
    EntryDot.values E p .bf16 .bf16 .fp32 []
      (fun a : TileIndex [n,2048] => Cell.read .bf16 (right.mem "x" (head*(n*2048)+a.1.val*2048+a.2.1.val)))
      (fun b : TileIndex [2048,1024] => Cell.read .bf16 (right.mem region (b.2.1.val*2048+b.1.val)))
      (localRow,col,PUnit.unit) := by
  apply EntryDot.cell_ext
  · intro t
    simp only
    rw [hx]
    congr 2
    rw [sameRow,Nat.add_mul]
    simp only [Nat.mul_assoc]
    omega
  · intro t
    exact congrArg (Cell.read .bf16) (hw _)

theorem body_same_original {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (left right : State α)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "gate" offset = right.mem "gate" offset)
    (h2 : ∀ offset, left.mem "up" offset = right.mem "up" offset)
    (h3 : ∀ offset, left.mem "down" offset = right.mem "down" offset)
    (i : Fin ((2*n)*2048))
    (low : head*(n*2048) ≤ i.val) (high : i.val < head*(n*2048)+n*2048) :
    (originalExecution M E n left).val.mem "out" i.val = (bodyExecution M E n head right).val.mem "out" i.val := by
  have normalizedLow : (head*n)*2048 ≤ i.val := by simpa only [Nat.mul_assoc] using low
  have normalizedHigh : i.val < (head*n)*2048+n*2048 := by simpa only [Nat.mul_assoc] using high
  have rowSame : i.val/2048 = (i.val-head*(n*2048))/2048 + head*n := by
    rw [←Nat.mul_assoc]
    omega
  have colSame : i.val%2048 = (i.val-head*(n*2048))%2048 := by
    rw [←Nat.mul_assoc]
    omega
  simp only [originalExecution,bodyExecution,write_address]
  rw [FP.DenseTile.matrix_at_explicit (2*n) 2048 "out" _ _ i.val i.isLt,
    SourceGraph.ShiftedDenseTile.matrix_at n 2048 (head*(n*2048)) "out" _ _ i.val low high]
  simp only [ofFloat,toFloat]
  apply congrArg (Cell.mk .bf16)
  apply congrArg (M.cast none .fp32 .bf16)
  apply EntryDot.cell_ext
  · intro t
    have gate := fun p => row_dot (p := p) M E n head left right "gate" h0 h1
      (FP.DenseTile.matrixIndex (2*n) 2048 i.val i.isLt).1
      (FP.DenseTile.matrixIndex n 2048 (i.val-head*(n*2048)) (by omega)).1 rowSame t
    have up := fun p => row_dot (p := p) M E n head left right "up" h0 h2
      (FP.DenseTile.matrixIndex (2*n) 2048 i.val i.isLt).1
      (FP.DenseTile.matrixIndex n 2048 (i.val-head*(n*2048)) (by omega)).1 rowSame t
    dsimp only [FP.DenseTile.matrixIndex] at gate up
    simp only [id_eq,gate,up]
  · intro t
    simp only [FP.DenseTile.matrixIndex,colSame]
    rw [h3]


theorem body_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (a b : State α) (executed : run (EntryDot.model M E) (body n) (a.setReg "chunk" .nat [] (fun _ => head)) = some b)
    (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ offset < head*(n*2048) ∨ head*(n*2048)+n*2048 ≤ offset) :
    b.mem q offset = a.mem q offset := by
  have eq : b = (bodyExecution M E n head a).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M E n head a).property)
  rw [eq]
  exact body_frame M E n head a q offset outside

theorem body_same_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n head : Nat)
    (left right rout : State α)
    (executed : run (EntryDot.model M E) (body n) (right.setReg "chunk" .nat [] (fun _ => head)) = some rout)
    (h0 : ∀ offset, left.mem "x" offset = right.mem "x" offset)
    (h1 : ∀ offset, left.mem "gate" offset = right.mem "gate" offset)
    (h2 : ∀ offset, left.mem "up" offset = right.mem "up" offset)
    (h3 : ∀ offset, left.mem "down" offset = right.mem "down" offset)
    (i : Fin ((2*n)*2048)) (low : head*(n*2048) ≤ i.val) (high : i.val < head*(n*2048)+n*2048) :
    (originalExecution M E n left).val.mem "out" i.val = rout.mem "out" i.val := by
  have eq : rout = (bodyExecution M E n head right).val :=
    Option.some.inj (executed.symm.trans (bodyExecution M E n head right).property)
  rw [eq]
  exact body_same_original M E n head left right h0 h1 h2 h3 i low high

structure Trace {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) where
  s1 : State α
  s2 : State α
  h1 : run (EntryDot.model M E) (body n) (initial.setReg "chunk" .nat [] (fun _ => 0)) = some s1
  h2 : run (EntryDot.model M E) (body n) (s1.setReg "chunk" .nat [] (fun _ => 1)) = some s2

def trace {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (initial : State α) : Trace M E n initial := by
  obtain ⟨s1,h1⟩ := bodyExecution M E n 0 initial
  obtain ⟨s2,h2⟩ := bodyExecution M E n 1 s1
  exact ⟨s1,s2,h1,h2⟩

theorem trace_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) :
    run (EntryDot.model M E) (candidateSource n).surfaceBody initial = some t.s2 := by
  rw [source_decomposition]
  simp only [run,step,evalOp_unfold,Option.bind_some]
  change (range (EntryDot.model M E) "chunk" 0 2 1 (body n) initial >>= fun z => some z) = some t.s2
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h1,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte,t.h2,Option.bind_eq_bind,Option.bind_some]
  rw [range]
  simp

theorem trace_same_output {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) (i : Fin ((2*n)*2048)) :
    (originalExecution M E n initial).val.mem "out" i.val = t.s2.mem "out" i.val := by
  by_cases first : i.val < n*2048
  · rw [body_frame_run M E n 1 t.s1 t.s2 t.h2 "out" i.val (Or.inr (Or.inl (by simpa using first)))]
    exact body_same_run M E n 0 initial initial t.s1 t.h1 (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) i (by omega) (by simpa using first)
  · have dx : ∀ offset, initial.mem "x" offset = t.s1.mem "x" offset := by
      intro offset; rw [body_frame_run M E n 0 initial t.s1 t.h1 "x" offset (Or.inl (by decide))]
    have dg : ∀ offset, initial.mem "gate" offset = t.s1.mem "gate" offset := by
      intro offset; rw [body_frame_run M E n 0 initial t.s1 t.h1 "gate" offset (Or.inl (by decide))]
    have du : ∀ offset, initial.mem "up" offset = t.s1.mem "up" offset := by
      intro offset; rw [body_frame_run M E n 0 initial t.s1 t.h1 "up" offset (Or.inl (by decide))]
    have dd : ∀ offset, initial.mem "down" offset = t.s1.mem "down" offset := by
      intro offset; rw [body_frame_run M E n 0 initial t.s1 t.h1 "down" offset (Or.inl (by decide))]
    have bound := i.isLt
    exact body_same_run M E n 1 initial t.s1 t.s2 t.h2 dx dg du dd i (by omega) (by omega)

theorem trace_frame {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial : State α) (t : Trace M E n initial) (q : RegionName) (offset : Nat)
    (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) : t.s2.mem q offset = initial.mem q offset := by
  rw [body_frame_run M E n 1 t.s1 t.s2 t.h2 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · exact Or.inr (Or.inr (by omega)))]
  exact body_frame_run M E n 0 initial t.s1 t.h1 q offset (by
    rcases outside with h|h
    · exact Or.inl h
    · exact Or.inr (Or.inr (by omega)))


theorem original_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) :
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
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem body_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (head : Nat) (active : head<2) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) :
    Safety.traceSafeList (EntryDot.model M E) bounds (body n) (initial.setReg "chunk" .nat [] (fun _ => head)) := by
  have groupBound : head*n ≤ n := by
    have h := Nat.mul_le_mul_right n (show head≤1 by omega)
    simpa using h
  simp [body,candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,evalExpr,
    evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    EntryDot.model]
  try simp only [Safety.safeOp.eq_def]
  repeat' apply And.intro
  all_goals first
  | exact True.intro
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hx; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hg; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hu; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hd; have hi := i.isLt; have hk := k.isLt; omega
  | intro i k; refine Nat.lt_of_lt_of_le ?_ hy; have hi := i.isLt; have hk := k.isLt; omega

theorem trace_safe {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat) (bounded : n≤8)
    (bounds : RegionName → Nat) (hx : 32768 ≤ bounds "x") (hg : 2097152 ≤ bounds "gate")
    (hu : 2097152 ≤ bounds "up") (hd : 2097152 ≤ bounds "down")
    (hy : (2*n)*2048 ≤ bounds "out") (initial : State α) (t : Trace M E n initial) :
    Safety.traceSafeList (EntryDot.model M E) bounds (candidateSource n).surfaceBody initial := by
  rw [source_decomposition]
  have safeRange : Safety.rangeSafe (EntryDot.model M E) bounds "chunk" 0 2 1 (body n) initial := by
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M E n 0 (by decide) bounded bounds hx hg hu hd hy initial, ?_⟩
    rw [t.h1]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp only [Nat.reduceLT,Nat.reduceAdd,Nat.one_ne_zero,↓reduceIte]
    refine ⟨body_safe M E n 1 (by decide) bounded bounds hx hg hu hd hy t.s1, ?_⟩
    rw [t.h2]
    dsimp only
    rw [Safety.rangeSafe_unfold]
    simp
  apply Safety.traceSafeList_cons_intro
  · simpa [Safety.stepSafe,Safety.safeOp,evalOp_unfold] using safeRange
  · intro u _; simp only [Safety.traceSafeList]

theorem original_frame_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial left : State α) (executed : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some left)
    (q : RegionName) (offset : Nat) (outside : q ≠ "out" ∨ (2*n)*2048 ≤ offset) : left.mem q offset = initial.mem q offset := by
  have eq : left = (originalExecution M E n initial).val := Option.some.inj (executed.symm.trans (originalExecution M E n initial).property)
  rw [eq]
  exact original_frame M E n initial q offset outside

theorem trace_same_output_run {α : Type} [Inhabited α] (M : Algebra α) (E : EntryDot.Entry α) (n : Nat)
    (initial left : State α) (executed : run (EntryDot.model M E) (originalSource n).surfaceBody initial = some left)
    (t : Trace M E n initial) (i : Fin ((2*n)*2048)) : left.mem "out" i.val = t.s2.mem "out" i.val := by
  have eq : left = (originalExecution M E n initial).val := Option.some.inj (executed.symm.trans (originalExecution M E n initial).property)
  rw [eq]
  exact trace_same_output M E n initial t i


end
end VeriTile.Bench.BugDetection.ben_chunked_tokens.Generic
