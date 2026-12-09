import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.CRoute

/-! The candidate's weights: the selected scores are summed, normalised and
scaled in bf16, every step rounded to 8 significant bits. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back f8 f24 N In near_in)
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (rep)
open VeriTile.Triton.FP.MoERouterBF16 (candidateCode scoringCode routeStmt routeCode weightsCode)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false

/-- The typed bf16 sum of the six selected scores of every token. -/
def total16 (xs : Values Ext .bf16 [16,6]) : Values Ext .bf16 [16,1] :=
  (back.reduceSumTyped none .bf16 (shape := [16,6]) 1 Bool.true xs).getD fun _ => Ext.nan

theorem total_available (rest : Algebra Ext) (xs : Values Ext .bf16 [16,6]) :
    (profile rest).reduceSumTyped none .bf16 (shape := [16,6]) 1 Bool.true xs = some (total16 xs) := rfl

/-- Number of inputs of an addition tree. -/
def ones {n : Nat} : FP.Equational.ReductionTree n → Nat
  | .input _ => 1
  | .zero => 0
  | .add a b => ones a + ones b

theorem ones_ofList {n : Nat} (l : List (Fin n)) : ones (FP.Equational.ReductionTree.ofList l) = l.length := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    show 1 + ones (FP.Equational.ReductionTree.ofList xs) = _
    rw [ih, List.length_cons]; omega

alias round16_zero := VeriTile.Bench.RoundedExt.Single.bf16_zero

theorem add16 (a b : ℝ) : N.apply none none .bf16 ((Ext.fin a).add (Ext.fin b)) = nearestIn f8 (a + b) := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format, Ext.add]

/-- A bf16 sum of halves is exact while the count fits in the significand. -/
theorem tree_half {n : Nat} (xs : Fin n → Ext) (h : ∀ k, xs k = Ext.fin (1 / 2))
    (t : FP.Equational.ReductionTree n) (small : ones t ≤ 256) :
    treeSum N none .bf16 none xs t = Ext.fin ((ones t : ℝ) / 2) := by
  induction t with
  | input i => simp [treeSum, ones, h]
  | zero => simp [treeSum, ones, round16_zero]
  | add a b iha ihb =>
    have la : ones a ≤ 256 := by simp only [ones] at small; omega
    have lb : ones b ≤ 256 := by simp only [ones] at small; omega
    simp only [treeSum, iha la, ihb lb, add16, ones]
    have e1 : (ones a : ℝ) / 2 + (ones b : ℝ) / 2 = ((ones a + ones b : ℕ) : ℝ) / 2 := by push_cast; ring
    have c : ((ones a + ones b : ℕ) : ℝ) ≤ 256 := by exact_mod_cast (by simpa only [ones] using small)
    have nn : (0 : ℝ) ≤ ((ones a + ones b : ℕ) : ℝ) := by positivity
    have half : (2 : ℝ) ^ (-1 : ℤ) = 1 / 2 := by norm_num
    rw [e1]
    refine VeriTile.Bench.RoundedExt.Single.near8 ((ones a + ones b : ℕ) : ℤ) (-1) ?_ (by norm_num) ?_ _ ?_
    · rw [abs_of_nonneg (by positivity)]
      have : ((ones a + ones b : ℕ) : ℤ) ≤ 256 := by exact_mod_cast (by simpa only [ones] using small)
      norm_num; exact this
    · rw [half, abs_of_nonneg (by positivity)]
      have big : (512 : ℝ) < (2 : ℝ) ^ (128 : ℤ) := by norm_num
      have cast : (((ones a + ones b : ℕ) : ℤ) : ℝ) = ((ones a + ones b : ℕ) : ℝ) := by push_cast; ring
      rw [cast]; linarith
    · rw [half]; push_cast; ring

theorem total_half (xs : Values Ext .bf16 [16,6]) (h : ∀ j, xs j = Ext.fin (1 / 2)) (i : TileIndex [16,1]) :
    total16 xs i = Ext.fin 3 := by
  have six : ones (n := 6) (FP.Equational.ReductionTree.ofList (List.finRange 6)) = 6 :=
    (ones_ofList _).trans (List.length_finRange)
  have value := tree_half (n := 6) (fun k => toFloat .bf16 (axisLanes [16,6] 1 Bool.true xs i k)) (fun k => h _)
    (FP.Equational.ReductionTree.ofList (List.finRange 6)) ((le_of_eq six).trans (by norm_num))
  rw [six] at value
  have three : ((6 : ℕ) : ℝ) / 2 = 3 := by norm_num
  rw [three] at value
  exact value

attribute [irreducible] total16

theorem literal16 (p : Option ComputeDType) (x : ℝ) : back.literal p .bf16 x = nearestIn f8 x := by
  rcases p with _ | c
  · simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
      format, nearest, kindFormat]
  · cases c <;> simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
      format, nearest, kindFormat]

/-- The guard `1e-20` as a bf16 literal is a tiny positive number. -/
theorem tiny : In ((2 : ℝ) ^ (-70 : ℤ)) ((2 : ℝ) ^ (-60 : ℤ)) (nearestIn f8 1e-20) :=
  near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    (rep 8 (by norm_num) 1 (-70) (by norm_num) _ (by norm_num))
    (rep 8 (by norm_num) 1 (-60) (by norm_num) _ (by norm_num))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)

/-- Adding the guard to the bf16 total changes nothing. -/
theorem guarded {e : ℝ} (lo : 0 ≤ e) (hi : e ≤ (2 : ℝ) ^ (-60 : ℤ)) : nearestIn f8 (3 + e) = Ext.fin 3 := by
  have small : e ≤ 1 / 1000 := le_trans hi (by norm_num)
  have two : (2 : ℝ) ^ (-6 : ℤ) = 1 / 64 := by norm_num
  have h := near8_at 1 192 (x := 3 + e) (by norm_num) (by norm_num) (by norm_num; linarith) (by norm_num; linarith)
    (by rw [show ((1 : ℤ) - 7) = -6 by norm_num, two, abs_lt]; constructor <;> push_cast <;> linarith)
  rw [h, show ((1 : ℤ) - 7) = -6 by norm_num, two]; norm_num

theorem three8 : nearestIn f8 3 = Ext.fin 3 :=
  VeriTile.Bench.RoundedExt.Single.near8 3 0 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-- The quotient `1/2 / 3`, rounded to bf16. -/
theorem sixth : nearestIn f8 (1 / 2 / 3) = Ext.fin (171 / 1024) := by
  have two : (2 : ℝ) ^ (-10 : ℤ) = 1 / 1024 := by norm_num
  have h := near8_at (-3) 171 (x := 1 / 2 / 3) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by rw [show ((-3 : ℤ) - 7) = -10 by norm_num, two, abs_lt]; constructor <;> norm_num)
  rw [h, show ((-3 : ℤ) - 7) = -10 by norm_num, two]; norm_num

/-- The scale `2.826` as a bf16 literal. -/
theorem scale8 : nearestIn f8 2.826 = Ext.fin (181 / 64) := by
  have two : (2 : ℝ) ^ (-6 : ℤ) = 1 / 64 := by norm_num
  have h := near8_at 1 181 (x := 2.826) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by rw [show ((1 : ℤ) - 7) = -6 by norm_num, two, abs_lt]; constructor <;> norm_num)
  rw [h, show ((1 : ℤ) - 7) = -6 by norm_num, two]; norm_num

/-- The scaled weight, rounded once more. -/
theorem scaled8 : nearestIn f8 (171 / 1024 * (181 / 64)) = Ext.fin (121 / 256) := by
  have two : (2 : ℝ) ^ (-9 : ℤ) = 1 / 512 := by norm_num
  have h := near8_at (-2) 242 (x := 171 / 1024 * (181 / 64)) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (by rw [show ((-2 : ℤ) - 7) = -9 by norm_num, two, abs_lt]; constructor <;> norm_num)
  rw [h, show ((-2 : ℤ) - 7) = -9 by norm_num, two]; norm_num

theorem weight8 : nearestIn f8 (121 / 256) = Ext.fin (121 / 256) :=
  VeriTile.Bench.RoundedExt.Single.near8 121 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

def topValues (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,6] :=
  fun i => (mem "route_score" (i.1.val*6+i.2.1.val)).read .bf16

/-- The candidate's routing weights. -/
def weights (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,6] :=
  let M := profile rest
  fun i => M.cast none .bf16 .bf16 (M.binary none .bf16 .mul
    (M.cast none .real .bf16 (M.binary p32 .real .div
      (M.cast p32 .bf16 .real (topValues mem i))
      (M.cast p32 .bf16 .real (M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add
        (total16 (topValues mem) (i.1, 0, PUnit.unit)) (M.literal p32 .bf16 1e-20))))))
    (M.literal none .bf16 2.826))

theorem weight_word (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (routed : Routed mem 6)
    (i : TileIndex [16,6]) : weights rest mem i = weight16 Bool.true := by
  have top (j : TileIndex [16,6]) : topValues mem j = Ext.fin (1 / 2) := by
    unfold topValues
    rw [routed.score j.1 j.2.1.val j.2.1.isLt, read_word]
  obtain ⟨e, he, e1, e2⟩ := tiny
  have epos : 0 ≤ e := le_trans (by positivity) e1
  have three : (3 : ℝ) ≠ 0 := by norm_num
  show back.cast none .bf16 .bf16 (back.binary none .bf16 .mul
    (back.cast none .real .bf16 (back.binary p32 .real .div
      (back.cast p32 .bf16 .real (topValues mem i))
      (back.cast p32 .bf16 .real (back.cast none .bf16 .bf16 (back.binary p32 .bf16 .add
        (total16 (topValues mem) (i.1, 0, PUnit.unit)) (back.literal p32 .bf16 1e-20))))))
    (back.literal none .bf16 2.826)) = _
  rw [top, total_half _ top, literal16, he, VeriTile.Bench.RoundedExt.Single.back_add16s, guarded epos e2,
    VeriTile.Bench.RoundedExt.Single.back_cast16, three8, VeriTile.Bench.RoundedExt.Single.back_widen,
    VeriTile.Bench.RoundedExt.Single.back_widen, VeriTile.Bench.RoundedExt.Single.back_div _ _ three,
    VeriTile.Bench.RoundedExt.Single.back_cast16, sixth, literal16, scale8,
    VeriTile.Bench.RoundedExt.Single.back_mul16, scaled8, VeriTile.Bench.RoundedExt.Single.back_cast16, weight8]
  simp [weight16, weightReal]

def weightStage (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    {t : State Ext // run (profile rest) weightsCode s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [weightsCode,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind,numeric,natLt,natLe,numericEq,
    bop,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    State.scatter_regs,store,ready.tokens,ready.hidden,ready.slots,total_available]
  erw [total_available]
  simp [State.setReg,Option.bind,bop,Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,store,
    ready.tokens,ready.hidden,ready.slots]
  rfl


theorem weight_memory (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (weightStage rest s ready).val.mem=
      (matrixScatter "out" (fun i=>Cell.mk .bf16 (zerosTile rest i))
        (matrixScatter "route_prob" (fun i=>Cell.mk .bf16 (weights rest s.mem i)) s)).mem := by
  simp [weightStage,matrixScatter,FP.SiluExpansion.scatter_memory,State.setReg,State.scatter_regs,
    weights,topValues,zerosTile,zerosWith,bop,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,
    Function.comp_apply,TileShape.insertAxisIndex]
  rfl

theorem weight_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hs : 96≤bounds "route_score") (hp : 96≤bounds "route_prob") (hy : 32768≤bounds "out")
    (s : State Ext) (ready : Axes s) :
    Safety.traceSafeList (profile rest) bounds weightsCode s := by
  simp [weightsCode,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokens,ready.hidden,ready.slots,total_available]
  all_goals try erw [total_available]
  all_goals try simp [State.setReg,Option.bind,bop,Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,store,
    ready.tokens,ready.hidden,ready.slots,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    numeric,natLt,natLe,numericEq,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,
    step,run,evalExpr,evalComputeOp,evalOp_unfold,Region.cast,ComputeDType.eraseDType,TileShape.axisDim]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hs)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)

theorem weight_axes (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    Axes (weightStage rest s ready).val := by
  constructor <;>
    simp [weightStage,State.setReg,State.scatter_regs,ready.tokens,ready.hidden,ready.experts,ready.slots,ready.intermediate]

theorem weight_x (rest : Algebra Ext) (s : State Ext) (ready : Axes s) :
    (weightStage rest s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [weightStage,State.setReg,State.scatter_regs]

section
attribute [local irreducible] weightStage matrixScatter weights zerosTile weight16 List.finRange TileShape.allIndices

theorem weight_frame (rest : Algebra Ext) (s : State Ext) (ready : Axes s)
    (r : RegionName) (i : Nat) (hout : r ≠ "out") (hprob : r ≠ "route_prob") :
    (weightStage rest s ready).val.mem r i=s.mem r i := by
  rw [weight_memory, matrixScatter_frame _ _ i hout, matrixScatter_frame _ _ i hprob]

theorem weight_written (rest : Algebra Ext) (s : State Ext) (ready : Axes s) (routed : Routed s.mem 6)
    (row : Fin 16) (slot : Fin 6) :
    (weightStage rest s ready).val.mem "route_prob" (row.val * 6 + slot.val) =
      Cell.mk .bf16 (value16 (weight16 Bool.true)) := by
  rw [weight_memory, matrixScatter_frame _ _ _ (by decide), matrixScatter_at "route_prob" _ s row slot,
    weight_word rest s.mem routed]

theorem zero_written (rest : Algebra Ext) (s : State Ext) (ready : Axes s) (row : Fin 16) (i : Fin 2048) :
    (weightStage rest s ready).val.mem "out" (row.val * 2048 + i.val) = Cell.mk .bf16 (value16 zero16) := by
  rw [weight_memory, matrixScatter_at "out" _ _ row i, zero_tile rest]
end

theorem after_weights (rest : Algebra Ext) (s : State Ext)
    (ready : Registers s (remaining 6)) (sample : SampleMemory s.mem) (routed : Routed s.mem 6) :
    DispatchReady Bool.true (weightStage rest s ready.axes).val := by
  have frame := weight_frame rest s ready.axes
  have memoryX : xValues (weightStage rest s ready.axes).val.mem=xValues s.mem := by
    funext i
    exact congrArg (fun c : Cell Ext => c.read .bf16)
      (frame "x" (i.1.val * 2048 + i.2.1.val) (by decide) (by decide))
  constructor
  · exact ⟨weight_axes rest s ready.axes,
      (weight_x rest s ready.axes).trans (ready.x.trans (congrArg some memoryX.symm))⟩
  · exact preserve_sample s.mem _ sample (fun r i out _ _ prob=>frame r i out prob)
  · intro i j h
    rw [frame "route_index" _ (by decide) (by decide)]
    exact routed.index i j h
  · exact weight_written rest s ready.axes routed

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
