import bench.support.FP.Rounded.Single
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Stages
set_option autoImplicit false
/-! `ben_bias_addmm` is inequivalent under the rule table. The counterexample
keeps fp32 arithmetic exact and rounds everything else to nearest. Every `x`
is `65/64`, every weight `9/8` and every bias `-2336`; all three are bf16
values. Each output's matrix product is `2048 · 585/512 = 2340`. The original
rounds it to bf16 first (`2336`) and then adds the bias, storing `0`. The
candidate accumulates the products onto the bias and rounds once, storing `4`. -/
namespace VeriTile.Bench.Lemmas.BiasAddmm.Rounded
open VeriTile Triton FP.Structural FP.DenseRoundtrip FP.PointwiseScratch
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-! ### Matrix products on this backend -/

def dotT (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    Values Ext .fp32 [m,n] :=
  (back.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b).getD fun _ => Ext.nan

theorem dot_supported (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    back.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b = some (dotT p a b) := by
  have present : (back.dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b).isSome = Bool.true := by
    simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, floatOf, format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [dotT, hv]

def accT (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (c : Values Ext .real [m,n]) : Values Ext .real [m,n] :=
  (back.dotAcc p .bf16 .bf16 .real {} (batch := []) a b c).getD fun _ => Ext.nan

theorem acc_supported (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) (c : Values Ext .real [m,n]) :
    back.dotAcc p .bf16 .bf16 .real {} (batch := []) a b c = some (accT p a b c) := by
  have present : (back.dotAcc p .bf16 .bf16 .real {} (batch := []) a b c).isSome = Bool.true := by
    simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, floatOf, format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [accT, hv]

/-! ### Execution -/

def originalExecution (rows cols width : Nat) (initial : State Ext) :
    {final : State Ext // run back (originalSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,acc_supported]
  rfl

def candidateExecution (rows cols width : Nat) (initial : State Ext) :
    {final : State Ext // run back (candidateSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,acc_supported]
  rfl

def aValues (initial : State Ext) (rows width : Nat) : Values Ext .bf16 [rows,width] :=
  fun i=>Cell.read .bf16 (initial.mem "x" (i.1.val*width+i.2.1.val))
def bValues (initial : State Ext) (cols width : Nat) : Values Ext .bf16 [width,cols] :=
  fun i=>Cell.read .bf16 (initial.mem "weight" (i.2.1.val*width+i.1.val))

theorem original_at_zero (rows cols width : Nat) (positive : 0<rows*cols) (initial : State Ext) :
    (originalExecution rows cols width initial).val.mem "out" 0 = Cell.mk .bf16
      (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .add
        (back.cast none .fp32 .bf16
          (dotT (some .fp32) (aValues initial rows width) (bValues initial cols width)
            (FP.DenseTile.matrixIndex rows cols 0 positive)))
        (Cell.read .bf16 (initial.mem "bias" 0)))) := by
  simp only [originalExecution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  rfl

def biasValues (initial : State Ext) (rows cols : Nat) : Values Ext .real [rows,cols] :=
  fun i=>back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (initial.mem "bias" i.2.1.val))

theorem candidate_at_zero (rows cols width : Nat) (positive : 0<rows*cols) (initial : State Ext) :
    (candidateExecution rows cols width initial).val.mem "out" 0 = Cell.mk .bf16
      (back.cast none .real .bf16
        (accT (some .fp32) (aValues initial rows width) (bValues initial cols width) (biasValues initial rows cols)
          (FP.DenseTile.matrixIndex rows cols 0 positive))) := by
  simp only [candidateExecution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  rfl

/-! ### Matrix-product entries as accumulation chains -/

theorem dotT_entry (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k])
    (b : Values Ext .bf16 [k,n]) (i : Fin m) (j : Fin n) :
    dotT p a b (i,j,PUnit.unit) = (List.finRange k).foldl (fun acc t =>
      N.apply (some .mma) p .fp32 (acc.add ((a (i,t,PUnit.unit)).mul (b (t,j,PUnit.unit)))))
      (N.round none p .fp32 0) := by
  have f8 : ∀ p, (format p .bf16).prec = 8 := by
    intro p; rcases p with _ | c <;> first | rfl | (cases c <;> rfl)
  simp [dotT, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, f8, floatOf, dotValues, dotEntry,
    plans, toFloat, ofFloat]

theorem accT_entry (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k])
    (b : Values Ext .bf16 [k,n]) (c : Values Ext .real [m,n]) (i : Fin m) (j : Fin n) :
    accT p a b c (i,j,PUnit.unit) = (List.finRange k).foldl (fun acc t =>
      N.apply (some .mma) p .real (acc.add ((a (i,t,PUnit.unit)).mul (b (t,j,PUnit.unit)))))
      (c (i,j,PUnit.unit)) := by
  have f8 : ∀ p, (format p .bf16).prec = 8 := by
    intro p; rcases p with _ | c <;> first | rfl | (cases c <;> rfl)
  simp [accT, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, f8, floatOf, dotValues, dotEntry,
    plans, toFloat, ofFloat]

theorem mma_round (p : Option ComputeDType) (d : FloatDType) (x : ℝ) :
    N.apply (some .mma) p d (.fin x) = nearestIn (format p d) x := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat]

/-- Accumulating a constant product along any list, every partial sum kept. -/
theorem chain_const {k : Nat} (p : Option ComputeDType) (d : FloatDType) (x y : Fin k → Ext) (A B s : ℝ)
    (hx : ∀ t, x t = .fin A) (hy : ∀ t, y t = .fin B)
    (rep : ∀ m : ℕ, m ≤ k → nearestIn (format p d) (s + m * (A * B)) = .fin (s + m * (A * B))) :
    ∀ (L : List (Fin k)) (m0 : ℕ), m0 + L.length ≤ k →
      L.foldl (fun acc t => N.apply (some .mma) p d (acc.add ((x t).mul (y t)))) (.fin (s + m0 * (A * B))) =
        .fin (s + ((m0 + L.length : ℕ) : ℝ) * (A * B)) := by
  intro L
  induction L with
  | nil => intro m0 _; simp
  | cons t ts ih =>
    intro m0 hlen
    rw [List.foldl_cons, hx, hy]
    have step : N.apply (some .mma) p d ((Ext.fin (s + m0 * (A * B))).add ((Ext.fin A).mul (Ext.fin B))) =
        .fin (s + ((m0 + 1 : ℕ) : ℝ) * (A * B)) := by
      have e : s + m0 * (A * B) + A * B = s + ((m0 + 1 : ℕ) : ℝ) * (A * B) := by push_cast; ring
      show N.apply (some .mma) p d (.fin (s + m0 * (A * B) + A * B)) = _
      rw [e, mma_round, rep (m0 + 1) (by simp at hlen; omega)]
    rw [step]
    have := ih (m0 + 1) (by simp at hlen; omega)
    rw [this, show m0 + 1 + ts.length = m0 + (t :: ts).length by simp; omega]

/-! ### The witness -/

def A : ℝ := 65 / 64
def B : ℝ := 9 / 8
def C : ℝ := -2336

def start : State Ext where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (Ext.fin A)
    else if q = "weight" then Cell.mk .bf16 (Ext.fin B)
    else if q = "bias" then Cell.mk .bf16 (Ext.fin C)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

/-! ### Real facts -/

theorem rep32 (s : ℤ) (m : ℕ) (hm : m ≤ 2048) (hs : |s| ≤ 2336) :
    nearestIn (format (some .fp32) .fp32) ((s : ℝ) + m * (A * B)) =
      .fin ((s : ℝ) + m * (A * B)) := by
  have e : (s : ℝ) + m * (A * B) = ((512 * s + 585 * (m : ℤ) : ℤ) : ℝ) * (2 : ℝ) ^ (-9 : ℤ) := by
    push_cast; norm_num [A, B]; ring
  have hz : |512 * s + 585 * (m : ℤ)| ≤ 2 ^ 24 := by
    rw [abs_le] at hs ⊢; constructor <;> omega
  rw [e]
  refine nearestIn_rep _ (by norm_num [format]) _ _ (by simpa [format] using hz) (by norm_num [format, Format.jmin]) ?_
  rw [abs_mul, abs_of_pos (two_zpow_pos _)]
  have hz' : (|((512 * s + 585 * (m : ℤ) : ℤ) : ℝ)|) ≤ 2 ^ 24 := by exact_mod_cast hz
  have : (2 : ℝ) ^ (24 : ℕ) * (2 : ℝ) ^ (-9 : ℤ) < (2 : ℝ) ^ ((format (some .fp32) .fp32).emax + 1) := by
    norm_num [format]
  calc _ ≤ (2 : ℝ) ^ (24 : ℕ) * (2 : ℝ) ^ (-9 : ℤ) := by gcongr
    _ < _ := this

theorem rep32r (s : ℤ) (m : ℕ) (hm : m ≤ 2048) (hs : |s| ≤ 2336) :
    nearestIn (format (some .fp32) .real) ((s : ℝ) + m * (A * B)) =
      .fin ((s : ℝ) + m * (A * B)) := rep32 s m hm hs

theorem read_x (n : Nat) : Cell.read .bf16 (start.mem "x" n) = Ext.fin A := by simp [start, Cell.read]
theorem read_w (n : Nat) : Cell.read .bf16 (start.mem "weight" n) = Ext.fin B := by simp [start, Cell.read]
theorem read_b (n : Nat) : Cell.read .bf16 (start.mem "bias" n) = Ext.fin C := by simp [start, Cell.read]

theorem product_value (i : Fin 16) (j : Fin 2048) :
    dotT (some .fp32) (aValues start 16 2048) (bValues start 2048 2048) (i,j,PUnit.unit) = .fin 2340 := by
  rw [dotT_entry]
  have z : N.round none (some .fp32) .fp32 0 = Ext.fin ((0 : ℤ) + (0 : ℕ) * (A * B)) := by
    have h : N.round none (some .fp32) .fp32 0 = nearestIn (format (some .fp32) .fp32) 0 := by
      simp [N, nearestExactSingle, exactSingle, arith, nearest, kindFormat]
    rw [h, nearestIn_zero]; simp
  rw [z, chain_const (some .fp32) .fp32 (fun t => aValues start 16 2048 (i,t,PUnit.unit))
    (fun t => bValues start 2048 2048 (t,j,PUnit.unit)) A B ((0 : ℤ) : ℝ) (fun t => read_x _) (fun t => read_w _)
    (fun m hm => rep32 0 m hm (by norm_num)) _ 0 (by simp)]
  congr 1
  simp [A, B]; norm_num

theorem acc_value (i : Fin 16) (j : Fin 2048) :
    accT (some .fp32) (aValues start 16 2048) (bValues start 2048 2048) (biasValues start 16 2048)
      (i,j,PUnit.unit) = .fin 4 := by
  rw [accT_entry]
  have seed : biasValues start 16 2048 (i,j,PUnit.unit) = Ext.fin (((-2336 : ℤ) : ℝ) + (0 : ℕ) * (A * B)) := by
    simp only [biasValues, read_b, back_widen]; simp [C]
  rw [seed, chain_const (some .fp32) .real (fun t => aValues start 16 2048 (i,t,PUnit.unit))
    (fun t => bValues start 2048 2048 (t,j,PUnit.unit)) A B ((-2336 : ℤ) : ℝ) (fun t => read_x _) (fun t => read_w _)
    (fun m hm => rep32r (-2336) m hm (by norm_num)) _ 0 (by simp)]
  congr 1
  simp [A, B]; norm_num

theorem roundP_at {p : ℕ} (e : ℤ) {x : ℝ} (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1)) (m : ℤ)
    (hm : rne (x / (2 : ℝ) ^ (e - ((p : ℤ) - 1))) = m) :
    roundP p x = (m : ℝ) * (2 : ℝ) ^ (e - ((p : ℤ) - 1)) := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos e) h1
  have lg : Int.log 2 |x| = e := by
    rw [abs_of_pos pos]
    have lo : e ≤ Int.log 2 x := by rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; exact_mod_cast h1
    have hi : Int.log 2 x < e + 1 := by rw [← Int.lt_zpow_iff_log_lt (by norm_num) pos]; exact_mod_cast h2
    omega
  unfold roundP lastBit
  rw [lg, hm]

theorem round_2340 : nearestIn ⟨8, 127, -134⟩ 2340 = .fin 2336 := by
  rw [nearestIn_mid _ _ (by rw [abs_of_pos (by norm_num)]; norm_num) (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_at (p := 8) 11 (x := 2340) (by norm_num) (by norm_num) 146
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  rw [h]; norm_num

theorem keep_4 : nearestIn ⟨8, 127, -134⟩ 4 = .fin 4 := by
  have h := nearestIn_rep ⟨8, 127, -134⟩ (by norm_num) 1 2 (by norm_num) (by norm_num [Format.jmin])
    (by norm_num)
  norm_num at h; exact h

/-! ### The two stored values -/

theorem original_value :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .add
        (back.cast none .fp32 .bf16
          (dotT (some .fp32) (aValues start 16 2048) (bValues start 2048 2048)
            (FP.DenseTile.matrixIndex 16 2048 0 (by decide))))
        (Cell.read .bf16 (start.mem "bias" 0))) = .fin 0 := by
  simp only [FP.DenseTile.matrixIndex]
  rw [product_value, read_b, back_cast16, round_2340, back_add16s]
  rw [show (2336 : ℝ) + C = 0 by norm_num [C], nearestIn_zero, back_cast16, nearestIn_zero]

theorem candidate_value :
    back.cast none .real .bf16
        (accT (some .fp32) (aValues start 16 2048) (bValues start 2048 2048) (biasValues start 16 2048)
          (FP.DenseTile.matrixIndex 16 2048 0 (by decide))) = .fin 4 := by
  simp only [FP.DenseTile.matrixIndex]
  rw [acc_value, back_store, keep_4]

/-! ### Assembly -/

def left : State Ext := (originalExecution 16 2048 2048 start).val
def right : State Ext := (candidateExecution 16 2048 2048 start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0) := by
  unfold left
  rw [original_at_zero 16 2048 2048 (by decide), original_value]

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin 4) := by
  unfold right
  rw [candidate_at_zero 16 2048 2048 (by decide), candidate_value]

end
end VeriTile.Bench.Lemmas.BiasAddmm.Rounded

