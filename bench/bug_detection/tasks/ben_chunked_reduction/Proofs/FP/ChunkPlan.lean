import VeriTile.Triton.Float.ReductionSchedule
import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Graph

namespace VeriTile.Bench.BugDetection.ben_chunked_reduction.ChunkPlan
open VeriTile Triton FP.Structural FP.Equational FP.ReductionSchedule
open _root_.VeriTile.Triton.FP.ScalarArithmetic (Rules zero)
open _root_.VeriTile.Triton.FP.ScalarReduction (value)
open FP.ChunkedReduction
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (sumSquares widenedInput)

noncomputable section
variable {α : Type} [Inhabited α]
set_option maxRecDepth 10000

def rowPlan (plans : Schedules) (width : Nat) (row : Fin 16) : ReductionPlan width :=
  plans (some .fp32) [16,width] 1 Bool.true (row, (0 : Fin 1), PUnit.unit)

def column (block : Fin 8) (lane : Fin 256) : Fin 2048 :=
  ⟨block.val * 256 + lane.val, by omega⟩

def liftChunk (block : Fin 8) : ReductionTree 256 → ReductionTree 2048
  | .input j => .input (column block j)
  | .zero => .zero
  | .add a b => .add (liftChunk block a) (liftChunk block b)

def chunks := (List.finRange 8).reverse

/-- The accumulator starts at the explicit FP32 zero. Each loop iteration
adds one 256-lane tree, visiting block seven first and block zero last. -/
def chunkTree (small : ReductionPlan 256) : ReductionTree 2048 :=
  chunks.foldl (fun acc k => .add acc (liftChunk k small.tree)) .zero

private theorem lift_lanes (block : Fin 8) (t : ReductionTree 256) :
    lanes (liftChunk block t) = (lanes t).map (column block) := by
  induction t with
  | input => rfl
  | zero => rfl
  | add a b ha hb => simp [liftChunk, lanes, ha, hb]

private theorem append_lanes (small : ReductionPlan 256) (ks : List (Fin 8))
    (acc : ReductionTree 2048) :
    (lanes (ks.foldl (fun a k => .add a (liftChunk k small.tree)) acc)).Perm
      (lanes acc ++ ks.flatMap (fun k => (List.finRange 256).map (column k))) := by
  induction ks generalizing acc with
  | nil => simp
  | cons k ks ih =>
    simp only [List.foldl_cons, List.flatMap_cons, ← List.append_assoc]
    apply (ih _).trans
    apply List.Perm.append_right
    rw [lanes, lift_lanes]
    exact List.Perm.append_left _ ((plan_lanes small).map _)

private theorem all_columns :
    ((List.finRange 8).flatMap fun k => (List.finRange 256).map (column k))
      = List.finRange 2048 := by decide +kernel

theorem chunk_lanes (small : ReductionPlan 256) :
    (lanes (chunkTree small)).Perm (List.finRange 2048) := by
  rw [← all_columns]
  apply (append_lanes small chunks .zero).trans
  simpa only [lanes, List.nil_append] using
    (List.reverse_perm (l := List.finRange 8)).flatMap (fun _ _ => List.Perm.refl _)

def path (whole : ReductionPlan 2048) (small : ReductionPlan 256) :
    Rewrite whole.tree (chunkTree small) := by
  have same := List.Perm.eq_of_pairwise'
    (List.pairwise_insertionSort (· ≤ ·) (lanes whole.tree))
    (List.pairwise_insertionSort (· ≤ ·) (lanes (chunkTree small)))
    ((List.perm_insertionSort _ _).trans
      (((plan_lanes whole).trans (chunk_lanes small).symm).trans (List.perm_insertionSort _ _).symm))
  exact (normalize whole.tree).trans (same ▸ (normalize (chunkTree small)).symm)

def squares (M : Algebra α) (s : State α) (r : Fin 16) (j : Fin 2048) : α :=
  let x := widenedInput M 16 2048 s (r,j,PUnit.unit)
  FP.ScalarArithmetic.mul M x x

omit [Inhabited α] in
private theorem lift_value (M : Algebra α) (xs : Fin 2048 → α)
    (block : Fin 8) (t : ReductionTree 256) :
    value M xs (zero M) (liftChunk block t) = value M (xs ∘ column block) (zero M) t := by
  induction t with
  | input => rfl
  | zero => rfl
  | add a b ha hb => simp only [liftChunk, value, ha, hb]

private theorem piece_value (M : Algebra α) (plans : Schedules) (s : State α)
    (r : Fin 16) (block : Fin 8) :
    value M (squares M s r) (zero M) (liftChunk block (rowPlan plans 256 r).tree) =
      pieceSum (FP.ScalarReduction.algebra M plans) 16 2048 256 block.val s (r,0,PUnit.unit) := by
  rw [lift_value]
  apply FP.ScalarReduction.value_congr _ _ _ _ _ _ rfl
  intro j
  exact congrArg (fun address =>
    let x := M.cast (some .fp32) .bf16 .real ((s.mem "x" address).read .bf16)
    FP.ScalarArithmetic.mul M x x)
    (Nat.add_assoc (r.val * 2048) (block.val * 256) j.val).symm

private theorem chunk_value (M : Algebra α) (plans : Schedules) (s : State α)
    (r : Fin 16) :
    value M (squares M s r) (zero M) (chunkTree (rowPlan plans 256 r)) =
      candidateTotals (FP.ScalarReduction.algebra M plans) 16 2048 256 8 s (r,0,PUnit.unit) := by
  let step := fun (acc : α) (block : Fin 8) => FP.ScalarArithmetic.add M acc
    (pieceSum (FP.ScalarReduction.algebra M plans) 16 2048 256 block.val s (r,0,PUnit.unit))
  have fold (ks : List (Fin 8)) (acc : ReductionTree 2048) :
      value M (squares M s r) (zero M) (ks.foldl
        (fun a block => .add a (liftChunk block (rowPlan plans 256 r).tree)) acc) =
      ks.foldl step (value M (squares M s r) (zero M) acc) := by
    induction ks generalizing acc with
    | nil => rfl
    | cons k ks ih =>
      simp only [List.foldl_cons, ih, value, piece_value, step]
  exact (fold chunks .zero).trans (by rfl)

omit [Inhabited α] in
private theorem rows_ext {a b : Values α .real [16,1]}
    (same : ∀ r : Fin 16, a (r,0,PUnit.unit) = b (r,0,PUnit.unit)) : a = b := by
  funext i
  obtain ⟨r, k, u⟩ := i
  have hk : k = 0 := Subsingleton.elim _ _
  subst k
  cases u
  exact same r

end
end VeriTile.Bench.BugDetection.ben_chunked_reduction.ChunkPlan
