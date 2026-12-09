import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.bug_detection.tasks.mlp_tf32_matmul.Proofs.FP.Stages
import bench.bug_detection.tasks.mlp_tf32_matmul.IO
import bench.bug_detection.tasks.mlp_tf32_matmul.FPEquiv
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.Numerics.Constants

/-! `mlp_tf32_matmul` is inequivalent under the rule table. The counterexample
keeps fp32 arithmetic exact and rounds everything else to nearest. The only
nonzero cells are `x[0,0] = 1 + 2^-12` and `weight[0,0] = 1`. The original's
IEEE product stores `1 + 2^-12`; the candidate's TF32 product first rounds its
operands to 11 significant bits, which turns `1 + 2^-12` into `1`. -/
namespace VeriTile.Bench.BugDetection.mlp_tf32_matmul.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-- `1 + 2^-12`: an fp32 value with 13 significant bits. -/
def X : ℝ := 4097 / 4096

/-! ### Scalar rounding facts -/

theorem single_keep (y : Ext) : N.apply none (some .fp32) .real y = y := by
  cases y <;> simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith]

alias single_zero := VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.single_zero

theorem tf32_fin (x : ℝ) :
    N.apply (some .tf32) (some .fp32) .real (Ext.fin x) = nearestIn ⟨11, 127, -150⟩ x := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format, tf32Of]

theorem mma_fin (x : ℝ) :
    N.apply (some .mma) (some .fp32) .real (Ext.fin x) = nearestIn ⟨24, 127, -150⟩ x := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]

theorem near_one (p : ℕ) (hp : 1 ≤ p) (j : ℤ) (hj : j + 1 + (p : ℤ) ≤ 0) :
    nearestIn ⟨p, 127, j⟩ 1 = Ext.fin 1 := by
  rw [nearestIn_small _ _ (by norm_num) (by norm_num) (by norm_num) (by simp [Format.jmin]; omega)]
  have one : roundP p (1 : ℝ) = 1 := by simpa using roundP_zpow (p := p) hp 0
  simp [one]

theorem near_X_single : nearestIn ⟨24, 127, -150⟩ X = Ext.fin X := by
  rw [nearestIn_small _ _ (by rw [abs_of_pos] <;> norm_num [X]) (by rw [abs_of_pos] <;> norm_num [X])
    (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_of_int_mul (p := 24) (by norm_num) 4097 (-12) (by norm_num)
  have e : ((4097 : ℤ) : ℝ) * (2 : ℝ) ^ (-12 : ℤ) = X := by norm_num [X]
  rw [e] at h; rw [h]

/-- Eleven significant bits cannot hold `1 + 2^-12`. -/
theorem near_X_tf32 : nearestIn ⟨11, 127, -150⟩ X = Ext.fin 1 := by
  rw [nearestIn_small _ _ (by rw [abs_of_pos] <;> norm_num [X]) (by rw [abs_of_pos] <;> norm_num [X])
    (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_unit (p := 11) (by norm_num) (x := X) (by norm_num [X]) (by norm_num [X]) 1024
    (rne_unique _ _ (Or.inl (by norm_num [X, abs_lt])))
  rw [h]; norm_num

/-! ### The two products -/

/-- The product with the given input precision, as the backend computes it. -/
def dotOf (tf : Bool) {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    Values Ext .real [m,n] :=
  (back.dotWithOptions (some .fp32) {inputPrecision := some (if tf then "tf32" else "ieee")}
    (batch := []) a b).getD fun _ => Ext.nan

theorem supported (tf : Bool) {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    back.dotWithOptions (some .fp32) {inputPrecision := some (if tf then "tf32" else "ieee")}
      (batch := []) a b = some (dotOf tf a b) := by
  have present : (back.dotWithOptions (some .fp32)
      {inputPrecision := some (if tf then "tf32" else "ieee")} (batch := []) a b).isSome = Bool.true := by
    cases tf <;> simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [dotOf, hv]

theorem ieee_supported {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    back.dotWithOptions (some .fp32) {inputPrecision := some "ieee"} (batch := []) a b =
      some (dotOf Bool.false a b) := supported Bool.false a b

theorem tf32_supported {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    back.dotWithOptions (some .fp32) {inputPrecision := some "tf32"} (batch := []) a b =
      some (dotOf Bool.true a b) := supported Bool.true a b

/-- The IEEE product of finite tiles is the exact finite sum. -/
theorem ieee_value {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) :
    dotOf Bool.false a b (i,j,PUnit.unit) = Ext.fin (∑ t, f t * g t) := by
  have h := VeriTile.Bench.RoundedExt.Exact.plain_chain_fin
    (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit)) f g ha hb (List.finRange k) 0
  rw [zero_add, ← Fin.sum_univ_def] at h
  simpa [dotOf, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, floatOf, dotValues,
    dotEntry, plans, single_keep, single_zero] using h

/-- One accumulation step of the TF32 product. -/
def fuse (x y : Ext) (acc : Ext) : Ext :=
  N.apply (some .mma) (some .fp32) .real
    (acc.add ((N.apply (some .tf32) (some .fp32) .real x).mul (N.apply (some .tf32) (some .fp32) .real y)))

theorem fuse_first : fuse (Ext.fin X) (Ext.fin 1) (Ext.fin 0) = Ext.fin 1 := by
  simp only [fuse, tf32_fin, near_X_tf32, near_one 11 (by norm_num) (-150) (by norm_num), Ext.mul, Ext.add]
  rw [mma_fin]
  norm_num
  exact near_one 24 (by norm_num) (-150) (by norm_num)

theorem fuse_rest : fuse (Ext.fin 0) (Ext.fin 0) (Ext.fin 1) = Ext.fin 1 := by
  simp only [fuse, tf32_fin, nearestIn_zero, Ext.mul, Ext.add]
  rw [mma_fin]
  norm_num
  exact near_one 24 (by norm_num) (-150) (by norm_num)

/-- The TF32 product of the two sparse rows: the first term gives `1`, every
later term adds `0`. -/
theorem tf32_value {m n k : Nat} (a : Values Ext .real [m,k+1]) (b : Values Ext .real [k+1,n])
    (i : Fin m) (j : Fin n)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (if t.val = 0 then X else 0))
    (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (if t.val = 0 then 1 else 0)) :
    dotOf Bool.true a b (i,j,PUnit.unit) = Ext.fin 1 := by
  have chain : (List.finRange (k+1)).foldl
      (fun acc t => fuse (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)) acc) (Ext.fin 0) = Ext.fin 1 := by
    rw [List.finRange_succ, List.foldl_cons, ha, hb]
    simp only [Fin.val_zero, if_true, fuse_first, List.foldl_map]
    have fixed : ∀ l : List (Fin k), l.foldl
        (fun acc t => fuse (a (i,t.succ,PUnit.unit)) (b (t.succ,j,PUnit.unit)) acc) (Ext.fin 1) = Ext.fin 1 := by
      intro l
      induction l with
      | nil => rfl
      | cons t ts ih =>
        rw [List.foldl_cons, ha, hb]
        simp only [Fin.val_succ, Nat.succ_ne_zero, if_false, fuse_rest]
        exact ih
    exact fixed _
  simpa [dotOf, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, floatOf, dotValues,
    dotEntry, plans, single_zero, fuse] using chain

/-! ### Execution

Stated for arbitrary product functions that the backend is known to compute, so
that no proof below looks inside the products. -/

open VeriTile.Bench.BugDetection.mlp_tf32_matmul.SourceGraph (originalSource candidateSource)

/-- The two kernels with symbolic dimensions. -/
def source (tf : Bool) (rows cols width : Nat) : ComputeKernel :=
  if tf then candidateSource rows cols width else originalSource rows cols width

abbrev Product := {m k n : Nat} → Values Ext .real [m,k] → Values Ext .real [k,n] → Values Ext .real [m,n]

section Generic
variable (M : Algebra Ext) (dotI dotT : Product)
  (okI : ∀ {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]),
    M.dotWithOptions (some .fp32) {inputPrecision := some "ieee"} (batch := []) a b = some (dotI a b))
  (okT : ∀ {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]),
    M.dotWithOptions (some .fp32) {inputPrecision := some "tf32"} (batch := []) a b = some (dotT a b))

def execution (tf : Bool) (rows cols width : Nat) (initial : State Ext) :
    {final : State Ext // run M (source tf rows cols width).surfaceBody initial = some final} := by
  cases tf
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody, run, step, evalExpr,
      evalComputeOp, evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast,
      ComputeDType.eraseDType, Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs,
      okI, okT]
    rfl

def aValues (mem : RegionName → Nat → Cell Ext) (rows width : Nat) : Values Ext .real [rows,width] :=
  fun i => M.fp32Load (Cell.read .real (mem "x" (i.1.val*width+i.2.1.val)))
def bValues (mem : RegionName → Nat → Cell Ext) (cols width : Nat) : Values Ext .real [width,cols] :=
  fun i => M.fp32Load (Cell.read .real (mem "weight" (i.2.1.val*width+i.1.val)))

theorem at_zero_ieee (rows cols width : Nat) (positive : 0 < rows*cols) (initial : State Ext) :
    (execution M dotI dotT okI okT Bool.false rows cols width initial).val.mem "out" 0 = Cell.mk .real
      (M.cast (some .fp32) .real .real
        (dotI (aValues M initial.mem rows width) (bValues M initial.mem cols width)
          (FP.DenseTile.matrixIndex rows cols 0 positive))) := by
  simp only [execution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [aValues, bValues, FP.DenseTile.matrixIndex, TileShape.insertAxisIndex, ofFloat, toFloat,
    Nat.zero_div, Nat.zero_mod, Nat.zero_mul, Nat.zero_add, Nat.add_zero]
  all_goals rfl

theorem at_zero_tf32 (rows cols width : Nat) (positive : 0 < rows*cols) (initial : State Ext) :
    (execution M dotI dotT okI okT Bool.true rows cols width initial).val.mem "out" 0 = Cell.mk .real
      (M.cast (some .fp32) .real .real
        (dotT (aValues M initial.mem rows width) (bValues M initial.mem cols width)
          (FP.DenseTile.matrixIndex rows cols 0 positive))) := by
  simp only [execution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [aValues, bValues, FP.DenseTile.matrixIndex, TileShape.insertAxisIndex, ofFloat, toFloat,
    Nat.zero_div, Nat.zero_mod, Nat.zero_mul, Nat.zero_add, Nat.add_zero]
  all_goals rfl

theorem matrixIndex_zero (rows cols : Nat) (h : 0 < rows*cols) (hr : 0 < rows) (hc : 0 < cols) :
    FP.DenseTile.matrixIndex rows cols 0 h = ((⟨0,hr⟩ : Fin rows),(⟨0,hc⟩ : Fin cols),PUnit.unit) := by
  simp [FP.DenseTile.matrixIndex]

theorem first_ieee (rows cols width : Nat) (hr : 0 < rows) (hc : 0 < cols) (initial : State Ext) :
    (execution M dotI dotT okI okT Bool.false rows cols width initial).val.mem "out" 0 = Cell.mk .real
      (M.cast (some .fp32) .real .real
        (dotI (aValues M initial.mem rows width) (bValues M initial.mem cols width)
          ((⟨0,hr⟩ : Fin rows),(⟨0,hc⟩ : Fin cols),PUnit.unit))) := by
  rw [at_zero_ieee M dotI dotT okI okT rows cols width (Nat.mul_pos hr hc) initial, matrixIndex_zero]

theorem first_tf32 (rows cols width : Nat) (hr : 0 < rows) (hc : 0 < cols) (initial : State Ext) :
    (execution M dotI dotT okI okT Bool.true rows cols width initial).val.mem "out" 0 = Cell.mk .real
      (M.cast (some .fp32) .real .real
        (dotT (aValues M initial.mem rows width) (bValues M initial.mem cols width)
          ((⟨0,hr⟩ : Fin rows),(⟨0,hc⟩ : Fin cols),PUnit.unit))) := by
  rw [at_zero_tf32 M dotI dotT okI okT rows cols width (Nat.mul_pos hr hc) initial, matrixIndex_zero]

include okI okT in
theorem safe (tf : Bool) (bounds : RegionName → Nat)
    (hx : 131072 ≤ bounds "x") (hw : 4194304 ≤ bounds "weight") (ho : 131072 ≤ bounds "out")
    (initial : State Ext) :
    Safety.traceSafeList M bounds (source tf 64 2048 2048).surfaceBody initial := by
  cases tf <;>
    simp [source, originalSource, candidateSource, ComputeKernel.surfaceBody, Safety.traceSafeList,
      Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, numeric,
      natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType, Broadcast.leftIndex,
      Broadcast.rightIndex, Option.bind, State.scatter_regs, okI, okT]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress, Safety.safeMask, Safety.addressSafe, Safety.maskActive,
    evalOp_unfold, State.setReg, numeric, natLt, natLe, numericEq, bop, Region.cast, Option.bind,
    Broadcast.leftIndex, Broadcast.rightIndex, State.scatter_regs]
  all_goals
    refine ⟨?_, ?_, ?_⟩
    · intro i j
      change i.val*2048+j.val < bounds "x"
      have hi := i.isLt
      have hj := j.isLt
      omega
    · intro i j
      change j.val*2048+i.val < bounds "weight"
      have hi := i.isLt
      have hj := j.isLt
      omega
    · intro i j
      change i.val*2048+j.val < bounds "out"
      have hi := i.isLt
      have hj := j.isLt
      omega

end Generic

/-! ### The witness -/

def start : State Ext where
  mem := fun q a => Cell.mk .real (Ext.fin (if a = 0 then (if q = "x" then X else 1) else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun j => Ext.fin (if j.1.val = 0 then X else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 4194304 else 0

theorem x_bound : bounds "x" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 4194304 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [131072] at j
      change TileShape.linearIndex [131072] j < bounds "x"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [4194304] at j
      change TileShape.linearIndex [4194304] j < bounds "weight"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [131072] at j
    change TileShape.linearIndex [131072] j < bounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound]
    exact Nat.lt_trans j.1.isLt (by decide)
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i <;> refine ⟨_, rfl, ?_⟩ <;> split_ifs <;> norm_num [standardBound, X]

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [131072] at j
    show Cell.mk .real (Ext.fin (if TileShape.linearIndex [131072] j = 0 then
      (if ("x" : RegionName) = "x" then X else 1) else 0)) = Cell.mk .real (Ext.fin (if j.1.val = 0 then X else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, if_true]
  · change TileIndex [4194304] at j
    show Cell.mk .real (Ext.fin (if TileShape.linearIndex [4194304] j = 0 then
      (if ("weight" : RegionName) = "x" then X else 1) else 0)) = Cell.mk .real (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero,
      show ¬ (("weight" : RegionName) = "x") by decide, if_false]

theorem read_mem (q : RegionName) (a : Nat) :
    Cell.read .real (start.mem q a) = Ext.fin (if a = 0 then (if q = "x" then X else 1) else 0) := by
  simp [start, Cell.read]

/-- The loaded first row of `x`. -/
theorem a_row (i : Fin 64) (hi : i.val = 0) (t : Fin 2048) :
    aValues back start.mem 64 2048 (i,t,PUnit.unit) = Ext.fin (if t.val = 0 then X else 0) := by
  simp only [aValues, read_mem, hi, Nat.zero_mul, Nat.zero_add, if_true, back_load]
  by_cases h : t.val = 0
  · simp only [h, if_true]; exact near_X_single
  · simp only [h, if_false]; exact nearestIn_zero _

/-- The loaded first column of `weight`. -/
theorem b_col (j : Fin 2048) (hj : j.val = 0) (t : Fin 2048) :
    bValues back start.mem 2048 2048 (t,j,PUnit.unit) = Ext.fin (if t.val = 0 then 1 else 0) := by
  simp only [bValues, read_mem, hj, Nat.zero_mul, Nat.zero_add,
    show ¬ (("weight" : RegionName) = "x") by decide, if_false, back_load]
  by_cases h : t.val = 0
  · simp only [h, if_true]; exact near_one 24 (by norm_num) (-150) (by norm_num)
  · simp only [h, if_false]; exact nearestIn_zero _

alias rowsPositive := VeriTile.Bench.Lemmas.Numerics.pos_64
theorem colsPositive : 0 < 2048 := by decide

def left : State Ext :=
  (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported Bool.false 64 2048 2048 start).val
def right : State Ext :=
  (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported Bool.true 64 2048 2048 start).val

theorem ieee_first :
    dotOf Bool.false (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
      ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit) = Ext.fin X := by
  have v := ieee_value (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
    (⟨0,rowsPositive⟩ : Fin 64) (⟨0,colsPositive⟩ : Fin 2048)
    (fun t => if t.val = 0 then X else 0) (fun t => if t.val = 0 then 1 else 0)
    (a_row _ rfl) (b_col _ rfl)
  have total : (∑ t : Fin 2048, (if t.val = 0 then X else 0) * (if t.val = 0 then (1:ℝ) else 0)) = X := by
    rw [Finset.sum_eq_single (⟨0,colsPositive⟩ : Fin 2048)]
    · simp
    · intro t _ ht
      have : t.val ≠ 0 := fun e => ht (Fin.ext e)
      simp [this]
    · intro h; exact absurd (Finset.mem_univ _) h
  rw [total] at v
  exact v

theorem tf32_first :
    dotOf Bool.true (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
      ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit) = Ext.fin 1 :=
  tf32_value (k := 2047) (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
    (⟨0,rowsPositive⟩ : Fin 64) (⟨0,colsPositive⟩ : Fin 2048) (a_row _ rfl) (b_col _ rfl)

theorem left_raw :
    (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
      Bool.false 64 2048 2048 start).val.mem "out" 0 = Cell.mk .real
      (back.cast (some .fp32) .real .real
        (dotOf Bool.false (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
          ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit))) :=
  first_ieee back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
    64 2048 2048 rowsPositive colsPositive start

theorem right_raw :
    (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
      Bool.true 64 2048 2048 start).val.mem "out" 0 = Cell.mk .real
      (back.cast (some .fp32) .real .real
        (dotOf Bool.true (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
          ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit))) :=
  first_tf32 back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
    64 2048 2048 rowsPositive colsPositive start

theorem left_value :
    back.cast (some .fp32) .real .real
      (dotOf Bool.false (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
        ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit)) = Ext.fin X :=
  (congrArg (back.cast (some .fp32) .real .real) ieee_first).trans (back_widen _ _)

theorem right_value :
    back.cast (some .fp32) .real .real
      (dotOf Bool.true (aValues back start.mem 64 2048) (bValues back start.mem 2048 2048)
        ((⟨0,rowsPositive⟩ : Fin 64),(⟨0,colsPositive⟩ : Fin 2048),PUnit.unit)) = Ext.fin 1 :=
  (congrArg (back.cast (some .fp32) .real .real) tf32_first).trans (back_widen _ _)

theorem left_cell : left.mem "out" 0 = Cell.mk .real (Ext.fin X) := by
  unfold left
  rw [left_raw, left_value]

theorem right_cell : right.mem "out" 0 = Cell.mk .real (Ext.fin 1) := by
  unfold right
  rw [right_raw, right_value]

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 64 2048 2048 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 64 2048 2048 := by rfl

theorem safe_side (tf : Bool) : Safety.traceSafeList back bounds (source tf 64 2048 2048).surfaceBody start :=
  safe back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported tf bounds
    (by rw [x_bound]; decide) (by rw [w_bound]) (by rw [out_bound]; decide) start

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]; exact safe_side _

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]; exact safe_side _

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
    Bool.false 64 2048 2048 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (execution back (dotOf Bool.false) (dotOf Bool.true) ieee_supported tf32_supported
    Bool.true 64 2048 2048 start).property

def spot : TileIndex [131072] := (⟨0, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext) (hl : a.mem "out" 0 = Cell.mk .real (Ext.fin X))
    (hr : b.mem "out" 0 = Cell.mk .real (Ext.fin 1)) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .real) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num [X] at values

/-- Headline: enabling TF32 on the product is inequivalent under the rule table. -/
theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.mlp_tf32_matmul.Rounded
