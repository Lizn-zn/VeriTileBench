import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Rounded
import bench.support.FP.Lemmas.BiasAddmm.Stages
import bench.bug_detection.tasks.ben_row_parallel_tp2.Proofs.FP.GenericStages
import bench.bug_detection.tasks.ben_row_parallel_tp2.IO
import bench.support.FP.SiluExpansion
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.bug_detection.tasks.ben_row_parallel_tp2.FPEquiv

/-! `ben_row_parallel_tp2` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Row 0 of `x` holds `131/128` in its first 1024 lanes and `1/256` in
the rest; every weight is `5/4`. All three are bf16 values. The two shard
products of output 0 are `1310` and `5`, and the full product is `1315`. The
original rounds `1315` to bf16 once and stores `1312`. The candidate rounds the
first shard to `1312`, adds `5` and rounds `1317` again, storing `1320`. -/
namespace VeriTile.Bench.BugDetection.ben_row_parallel_tp2.Rounded
open VeriTile Triton FP.Structural FP.DenseRoundtrip FP.PointwiseScratch
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BiasAddmm.Rounded (dotT dot_supported dotT_entry mma_round roundP_at)
open VeriTile.Bench.BugDetection.ben_row_parallel_tp2.SourceGraph.Generic
  (originalSource candidateSource setupSource body loopCode candidate_code)
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

/-! ### Execution on this backend -/

def originalExecution (rows cols width : Nat) (initial : State Ext) :
    {final : State Ext // run back (originalSource rows cols width).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported]
  rfl

def setupExecution (rows cols half : Nat) (initial : State Ext) :
    {final : State Ext // run back (setupSource rows cols half).surfaceBody initial=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [setupSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,Option.bind]
  rfl

def body0Execution (rows cols half : Nat) (initial : State Ext)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val)) :
    {final : State Ext // run back (body rows cols half)
      (initial.setReg "shard" .nat [] (fun _=>0))=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,hr,hk,hj]
  rfl

def body1Execution (rows cols half : Nat) (initial : State Ext)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val)) :
    {final : State Ext // run back (body rows cols half)
      (initial.setReg "shard" .nat [] (fun _=>1))=some final} := by
  refine ⟨?_,?_⟩
  swap
  simp [body,candidateSource,ComputeKernel.surfaceBody,run,step,range,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,dot_supported,hr,hk,hj]
  rfl

theorem range_two (code : List ComputeStmt) (initial middle final : State Ext)
    (first : run back code (initial.setReg "shard" .nat [] (fun _=>0))=some middle)
    (second : run back code (middle.setReg "shard" .nat [] (fun _=>1))=some final) :
    range back "shard" 0 2 1 code initial=some final := by
  simp [range,first,second]

def candidateExecution (rows cols half : Nat) (initial : State Ext) :
    {final : State Ext // run back (candidateSource rows cols half).surfaceBody initial=some final} := by
  let start := (setupExecution rows cols half initial).val
  have hr : start.regs .nat [rows] "r"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  have hk : start.regs .nat [half] "k"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  have hj : start.regs .nat [cols] "j"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
  let first := body0Execution rows cols half start hr hk hj
  have hr' : first.val.regs .nat [rows] "r"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  have hk' : first.val.regs .nat [half] "k"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  have hj' : first.val.regs .nat [cols] "j"=some (fun i=>i.1.val) := by
    simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
  let second := body1Execution rows cols half first.val hr' hk' hj'
  refine ⟨second.val,?_⟩
  rw [candidate_code,run_append,(setupExecution rows cols half initial).property]
  have loop := range_two (body rows cols half) start first.val second.val first.property second.property
  simpa [loopCode,body,candidateSource,ComputeKernel.surfaceBody,run,step,evalOp_unfold] using loop

/-! ### Stored outputs -/

def aValues (mem : RegionName → Nat → Cell Ext) (rows stride width start : Nat) : Values Ext .bf16 [rows,width] :=
  fun i=>Cell.read .bf16 (mem "x" (i.1.val*stride+(i.2.1.val+start)))
def bValues (mem : RegionName → Nat → Cell Ext) (cols stride width start : Nat) : Values Ext .bf16 [width,cols] :=
  fun i=>Cell.read .bf16 (mem "weight" (i.2.1.val*stride+(i.1.val+start)))

def partialMem (initial : State Ext) (rows cols half : Nat) : RegionName → Nat → Cell Ext :=
  (TileShape.allIndices [rows,cols]).foldl (fun mem i=>fun q offset=>
    if q="partial" ∧ offset=i.1.val*cols+i.2.1.val then
      Cell.mk .bf16 (back.cast none .fp32 .bf16
        (dotT (some .fp32) (aValues initial.mem rows (2*half) half 0) (bValues initial.mem cols (2*half) half 0) i))
    else mem q offset) initial.mem

theorem original_at_zero (rows cols width : Nat) (positive : 0<rows*cols) (initial : State Ext) :
    (originalExecution rows cols width initial).val.mem "out" 0=Cell.mk .bf16
      (back.cast none .fp32 .bf16
        (dotT (some .fp32) (aValues initial.mem rows width width 0) (bValues initial.mem cols width width 0)
          (FP.DenseTile.matrixIndex rows cols 0 positive))) := by
  simp only [originalExecution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  rfl

theorem body0_memory (rows cols half : Nat) (initial : State Ext)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val)) :
    (body0Execution rows cols half initial hr hk hj).val.mem=partialMem initial rows cols half := by
  simp only [body0Execution,FP.SiluExpansion.scatter_memory]
  rfl

theorem body1_at_zero (rows cols half : Nat) (initial : State Ext)
    (hr : initial.regs .nat [rows] "r"=some (fun i=>i.1.val))
    (hk : initial.regs .nat [half] "k"=some (fun i=>i.1.val))
    (hj : initial.regs .nat [cols] "j"=some (fun i=>i.1.val))
    (positive : 0<rows*cols) :
    (body1Execution rows cols half initial hr hk hj).val.mem "out" 0=Cell.mk .bf16
      (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .add (Cell.read .bf16 (initial.mem "partial" 0))
        (back.cast none .fp32 .bf16
          (dotT (some .fp32) (aValues initial.mem rows (2*half) half half) (bValues initial.mem cols (2*half) half half)
            (FP.DenseTile.matrixIndex rows cols 0 positive))))) := by
  simp only [body1Execution]
  rw [FP.DenseTile.matrix_at_explicit rows cols "out" _ _ 0 positive]
  simp only [FP.DenseTile.matrixIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  rfl

theorem candidate_at_zero (rows cols half : Nat) (positive : 0<rows*cols) (initial : State Ext) :
    (candidateExecution rows cols half initial).val.mem "out" 0=Cell.mk .bf16
      (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .add
        (Cell.read .bf16 (partialMem initial rows cols half "partial" 0))
        (back.cast none .fp32 .bf16
          (dotT (some .fp32) (aValues (partialMem initial rows cols half) rows (2*half) half half)
            (bValues (partialMem initial rows cols half) cols (2*half) half half)
            (FP.DenseTile.matrixIndex rows cols 0 positive))))) := by
  inline_lets =>
    let start := (setupExecution rows cols half initial).val
    have hr : start.regs .nat [rows] "r"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
    have hk : start.regs .nat [half] "k"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
    have hj : start.regs .nat [cols] "j"=some (fun i=>i.1.val) := by simp [start,setupExecution,State.setReg]
    let first := body0Execution rows cols half start hr hk hj
    have hr' : first.val.regs .nat [rows] "r"=some (fun i=>i.1.val) := by
      simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
    have hk' : first.val.regs .nat [half] "k"=some (fun i=>i.1.val) := by
      simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
    have hj' : first.val.regs .nat [cols] "j"=some (fun i=>i.1.val) := by
      simp [first,body0Execution,State.scatter_regs,State.setReg,hr,hk,hj]
    let second := body1Execution rows cols half first.val hr' hk' hj'
    have assembled : (candidateExecution rows cols half initial).val=second.val := by rfl
    rw [assembled]
    have result := body1_at_zero rows cols half first.val hr' hk' hj' positive
    have memory : first.val.mem=partialMem initial rows cols half := body0_memory rows cols half start hr hk hj
    rw [memory] at result
    exact result

theorem partial_input (initial : State Ext) (rows cols half : Nat)
    (q : RegionName) (offset : Nat) (different : q≠"partial") :
    partialMem initial rows cols half q offset=initial.mem q offset := by
  have h := FP.DenseTile.matrix_frame rows cols "partial"
    (fun i=>Cell.mk .bf16 (back.cast none .fp32 .bf16
      (dotT (some .fp32) (aValues initial.mem rows (2*half) half 0) (bValues initial.mem cols (2*half) half 0) i)))
    initial q offset (Or.inl different)
  rw [FP.SiluExpansion.scatter_memory] at h
  exact h

theorem partial_at_zero (initial : State Ext) (rows cols half : Nat) (positive : 0<rows*cols) :
    partialMem initial rows cols half "partial" 0=Cell.mk .bf16
      (back.cast none .fp32 .bf16
        (dotT (some .fp32) (aValues initial.mem rows (2*half) half 0) (bValues initial.mem cols (2*half) half 0)
          (FP.DenseTile.matrixIndex rows cols 0 positive))) := by
  have h := FP.DenseTile.matrix_at_explicit rows cols "partial"
    (fun i=>Cell.mk .bf16 (back.cast none .fp32 .bf16
      (dotT (some .fp32) (aValues initial.mem rows (2*half) half 0) (bValues initial.mem cols (2*half) half 0) i)))
    initial 0 positive
  rw [FP.SiluExpansion.scatter_memory] at h
  exact h

/-! ### Indexed accumulation chains -/

theorem chain_idx (p : Option ComputeDType) (d : FloatDType) (G : ℕ → ℝ) (s : ℝ) (K : ℕ)
    (rep : ∀ m ≤ K, nearestIn (format p d) (s + ∑ i ∈ Finset.range m, G i) =
      .fin (s + ∑ i ∈ Finset.range m, G i)) :
    ∀ n ≤ K, Fin.foldl n (fun acc (t : Fin n) => N.apply (some .mma) p d (acc.add (.fin (G t.val)))) (.fin s) =
      .fin (s + ∑ i ∈ Finset.range n, G i) := by
  intro n
  induction n with
  | zero => intro _; simp
  | succ n ih =>
    intro hn
    rw [Fin.foldl_succ_last]
    simp only [Fin.coe_castSucc, Fin.val_last]
    rw [ih (by omega)]
    have r := rep (n+1) hn
    rw [Finset.sum_range_succ, ← add_assoc] at r ⊢
    show N.apply (some .mma) p d (.fin (s + ∑ i ∈ Finset.range n, G i + G n)) = _
    rw [mma_round, r]

/-! ### The witness -/

def A : ℝ := 131 / 128
def Bx : ℝ := 1 / 256
def W : ℝ := 5 / 4

/-- Integer numerators (over `1024`) of the products along row 0. -/
def gN (n : ℕ) : ℕ := if n < 1024 then 1310 else 5
def G (off n : ℕ) : ℝ := (gN (n + off) : ℝ) / 1024

attribute [local semireducible] List.finRange TileShape.allIndices

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun j => if TileShape.linearIndex _ j < 1024 then Ext.fin A else Ext.fin Bx
  · exact fun _ => Ext.fin W

def start : State Ext where
  mem := fun q n =>
    if q = "x" then Cell.mk .bf16 (if n < 1024 then Ext.fin A else Ext.fin Bx)
    else if q = "weight" then Cell.mk .bf16 (Ext.fin W)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 4194304 else 0

theorem x_bound : bounds "x" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem p_bound : bounds "partial" = 4194304 := by simp [bounds, IO.FP.io, IO.core]
theorem y_bound : bounds "out" = 4194304 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*2048] at j
      change TileShape.linearIndex [16*2048] j < bounds "x"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [2048*2048] at j
      change TileShape.linearIndex [2048*2048] j < bounds "weight"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [16*2048] at j
    change TileShape.linearIndex [16*2048] j < bounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound]
    exact Nat.lt_trans j.1.isLt (by decide)
  · intro k j _
    fin_cases k
    change TileIndex [16*2048] at j
    change TileShape.linearIndex [16*2048] j < bounds "partial"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,p_bound]
    exact Nat.lt_trans j.1.isLt (by decide)

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · change TileIndex [16*2048] at j
    by_cases h : TileShape.linearIndex [16*2048] j < 1024
    · exact ⟨A, if_pos h, by norm_num [standardBound, A]⟩
    · exact ⟨Bx, if_neg h, by norm_num [standardBound, Bx]⟩
  · exact ⟨W, rfl, by norm_num [standardBound, W]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

attribute [local irreducible] List.finRange TileShape.allIndices

/-! ### Real facts -/

theorem seed32 : N.round none (some .fp32) .fp32 0 = Ext.fin 0 := by
  have h : N.round none (some .fp32) .fp32 0 = nearestIn (format (some .fp32) .fp32) 0 := by
    simp [N, nearestExactSingle, exactSingle, arith, nearest, kindFormat]
  rw [h, nearestIn_zero]

theorem product (n m : ℕ) :
    (Cell.read .bf16 (start.mem "x" n)).mul (Cell.read .bf16 (start.mem "weight" m)) = .fin ((gN n : ℝ) / 1024) := by
  unfold gN
  by_cases h : n < 1024
  · simp [start, h, Cell.read, Ext.mul, A, W]; norm_num
  · simp [start, h, Cell.read, Ext.mul, Bx, W]; norm_num

theorem rep (off K : ℕ) (hK : K ≤ 2048) : ∀ m ≤ K,
    nearestIn (format (some .fp32) .fp32) (0 + ∑ i ∈ Finset.range m, G off i) =
      .fin (0 + ∑ i ∈ Finset.range m, G off i) := by
  intro m hm
  have hb : ∑ i ∈ Finset.range m, gN (i + off) ≤ 1310 * m := by
    calc _ ≤ ∑ _i ∈ Finset.range m, 1310 := Finset.sum_le_sum (fun i _ => by unfold gN; split_ifs <;> norm_num)
      _ = 1310 * m := by simp [mul_comm]
  have e : (0 : ℝ) + ∑ i ∈ Finset.range m, G off i =
      (((∑ i ∈ Finset.range m, gN (i + off) : ℕ) : ℤ) : ℝ) * (2 : ℝ) ^ (-10 : ℤ) := by
    simp only [G, zero_add, ← Finset.sum_div]
    push_cast
    rw [div_eq_mul_inv]; norm_num
  have small : ((∑ i ∈ Finset.range m, gN (i + off) : ℕ) : ℤ) ≤ 16777216 := by omega
  have hz : |((∑ i ∈ Finset.range m, gN (i + off) : ℕ) : ℤ)| ≤ 2 ^ 24 := by
    rw [abs_of_nonneg (by positivity)]; norm_num; exact_mod_cast small
  rw [e]
  refine nearestIn_rep _ (by norm_num [format]) _ _ (by simpa [format] using hz) (by norm_num [format, Format.jmin]) ?_
  rw [abs_mul, abs_of_pos (two_zpow_pos _)]
  have hz' : (|(((∑ i ∈ Finset.range m, gN (i + off) : ℕ) : ℤ) : ℝ)|) ≤ 2 ^ 24 := by exact_mod_cast hz
  have : (2 : ℝ) ^ (24 : ℕ) * (2 : ℝ) ^ (-10 : ℤ) < (2 : ℝ) ^ ((format (some .fp32) .fp32).emax + 1) := by
    norm_num [format]
  calc _ ≤ (2 : ℝ) ^ (24 : ℕ) * (2 : ℝ) ^ (-10 : ℤ) := by gcongr
    _ < _ := this

theorem sum_low : ∑ i ∈ Finset.range 1024, G 0 i = 1310 := by
  rw [Finset.sum_congr rfl (g := fun _ => (1310 : ℝ) / 1024)]
  · simp; norm_num
  · intro i hi
    simp only [Finset.mem_range] at hi
    simp [G, gN, hi]

theorem sum_high : ∑ i ∈ Finset.range 1024, G 1024 i = 5 := by
  rw [Finset.sum_congr rfl (g := fun _ => (5 : ℝ) / 1024)]
  · simp; norm_num
  · intro i _
    simp [G, gN]

theorem sum_full : ∑ i ∈ Finset.range 2048, G 0 i = 1315 := by
  rw [show (2048 : ℕ) = 1024 + 1024 from rfl, Finset.sum_range_add, sum_low]
  rw [Finset.sum_congr rfl (g := fun i => G 1024 i), sum_high]
  · norm_num
  · intro i _
    simp only [G]; congr 3; omega

theorem round_at (x : ℝ) (m : ℤ) (h1 : (1024 : ℝ) ≤ x) (h2 : x < 2048)
    (hm : |(m : ℝ) - x / 8| < 1 / 2) : nearestIn ⟨8, 127, -134⟩ x = .fin (m * 8) := by
  rw [nearestIn_mid _ _ (by rw [abs_of_pos (by linarith)]; norm_num; linarith)
    (by rw [abs_of_pos (by linarith)]; norm_num; linarith) (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_at (p := 8) 10 (x := x) (by norm_num; linarith) (by norm_num; linarith) m
    (rne_unique _ _ (Or.inl (by norm_num; exact hm)))
  rw [h]; norm_num

theorem round_1315 : nearestIn ⟨8, 127, -134⟩ 1315 = .fin 1312 := by
  have := round_at 1315 164 (by norm_num) (by norm_num) (by norm_num [abs_lt]); norm_num at this; exact this
theorem round_1310 : nearestIn ⟨8, 127, -134⟩ 1310 = .fin 1312 := by
  have := round_at 1310 164 (by norm_num) (by norm_num) (by norm_num [abs_lt]); norm_num at this; exact this
theorem round_1317 : nearestIn ⟨8, 127, -134⟩ 1317 = .fin 1320 := by
  have := round_at 1317 165 (by norm_num) (by norm_num) (by norm_num [abs_lt]); norm_num at this; exact this
theorem keep_1320 : nearestIn ⟨8, 127, -134⟩ 1320 = .fin 1320 := by
  have := round_at 1320 165 (by norm_num) (by norm_num) (by norm_num [abs_lt]); norm_num at this; exact this
theorem keep_5 : nearestIn ⟨8, 127, -134⟩ 5 = .fin 5 := by
  have h := nearestIn_rep ⟨8, 127, -134⟩ (by norm_num) 5 0 (by norm_num) (by norm_num [Format.jmin])
    (by norm_num)
  norm_num at h; exact h

/-! ### The three matrix-product entries -/

theorem full_dot (i : Fin 16) (j : Fin 2048) (hi : i.val = 0) :
    dotT (some .fp32) (aValues start.mem 16 2048 2048 0) (bValues start.mem 2048 2048 2048 0)
      (i,j,PUnit.unit) = .fin 1315 := by
  rw [dotT_entry, ← Fin.foldl_eq_foldl_finRange, seed32]
  have hp : ∀ t : Fin 2048, (aValues start.mem 16 2048 2048 0 (i,t,PUnit.unit)).mul
      (bValues start.mem 2048 2048 2048 0 (t,j,PUnit.unit)) = .fin (G 0 t.val) := by
    intro t; simp only [aValues, bValues, hi, Nat.zero_mul, Nat.zero_add]; exact product _ _
  simp only [hp]
  rw [chain_idx (some .fp32) .fp32 (G 0) 0 2048 (rep 0 2048 le_rfl) 2048 le_rfl, sum_full]
  norm_num

theorem low_dot (i : Fin 16) (j : Fin 2048) (hi : i.val = 0) :
    dotT (some .fp32) (aValues start.mem 16 (2*1024) 1024 0) (bValues start.mem 2048 (2*1024) 1024 0)
      (i,j,PUnit.unit) = .fin 1310 := by
  rw [dotT_entry, ← Fin.foldl_eq_foldl_finRange, seed32]
  have hp : ∀ t : Fin 1024, (aValues start.mem 16 (2*1024) 1024 0 (i,t,PUnit.unit)).mul
      (bValues start.mem 2048 (2*1024) 1024 0 (t,j,PUnit.unit)) = .fin (G 0 t.val) := by
    intro t; simp only [aValues, bValues, hi, Nat.zero_mul, Nat.zero_add]; exact product _ _
  simp only [hp]
  rw [chain_idx (some .fp32) .fp32 (G 0) 0 1024 (rep 0 1024 (by norm_num)) 1024 le_rfl, sum_low]
  norm_num

theorem high_dot (i : Fin 16) (j : Fin 2048) (hi : i.val = 0) :
    dotT (some .fp32) (aValues (partialMem start 16 2048 1024) 16 (2*1024) 1024 1024)
      (bValues (partialMem start 16 2048 1024) 2048 (2*1024) 1024 1024) (i,j,PUnit.unit) = .fin 5 := by
  rw [dotT_entry, ← Fin.foldl_eq_foldl_finRange, seed32]
  have hp : ∀ t : Fin 1024, (aValues (partialMem start 16 2048 1024) 16 (2*1024) 1024 1024 (i,t,PUnit.unit)).mul
      (bValues (partialMem start 16 2048 1024) 2048 (2*1024) 1024 1024 (t,j,PUnit.unit)) = .fin (G 1024 t.val) := by
    intro t
    simp only [aValues, bValues, hi, Nat.zero_mul, Nat.zero_add,
      partial_input start 16 2048 1024 "x" _ (by decide), partial_input start 16 2048 1024 "weight" _ (by decide)]
    exact product _ _
  simp only [hp]
  rw [chain_idx (some .fp32) .fp32 (G 1024) 0 1024 (rep 1024 1024 (by norm_num)) 1024 le_rfl, sum_high]
  norm_num

/-! ### Assembly -/

private theorem rowMajor {rows cols : Nat} (r : Fin rows) (c : Fin cols) :
    r.val * cols + c.val < rows * cols := by
  calc
    r.val * cols + c.val < r.val * cols + cols := Nat.add_lt_add_left c.isLt _
    _ = (r.val + 1) * cols := by rw [Nat.add_mul, Nat.one_mul]
    _ ≤ rows * cols := Nat.mul_le_mul_right _ r.isLt

private theorem shardMajor {rows half : Nat} (r : Fin rows) (c : Fin half)
    (shard : Nat) (small : shard < 2) :
    r.val * (2 * half) + (c.val + shard * half) < rows * (2 * half) := by
  have lane : c.val + shard * half < 2 * half := by
    have inside := c.isLt
    interval_cases shard <;> simp only [Nat.zero_mul, Nat.one_mul, Nat.add_zero] <;> omega
  exact rowMajor r ⟨c.val + shard * half, lane⟩

theorem original_safe_width (bounds : RegionName → Nat)
    (rows cols width : Nat)
    (hx : rows * width ≤ bounds "x") (hw : cols * width ≤ bounds "weight")
    (ho : rows * cols ≤ bounds "out") (initial : State Ext) :
    Safety.traceSafeList back bounds (originalSource rows cols width).surfaceBody initial := by
  simp [originalSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask,
    Safety.addressSafe, Safety.maskActive, step, run, evalExpr, evalComputeOp, evalOp_unfold,
    State.setReg, numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
    Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs,
    dot_supported]
  repeat' constructor
  all_goals
    intro i j
    first
    | exact (rowMajor i j).trans_le hx
    | exact (rowMajor j i).trans_le hw
    | exact (rowMajor i j).trans_le hw
    | exact (rowMajor i j).trans_le ho

private theorem setup_safe (bounds : RegionName → Nat)
    (rows cols half : Nat) (s : State Ext) :
    Safety.traceSafeList back bounds (setupSource rows cols half).surfaceBody s := by
  simp [setupSource, ComputeKernel.surfaceBody, Safety.traceSafeList, Safety.stepSafe,
    Safety.safeExpr, Safety.safeOp.eq_def, step, run, evalExpr, evalOp_unfold, State.setReg, Option.bind]

private theorem shard_safe (bounds : RegionName → Nat)
    (rows cols half shard : Nat) (within : shard < 2)
    (hx : rows * (2 * half) ≤ bounds "x") (hw : cols * (2 * half) ≤ bounds "weight")
    (hp : rows * cols ≤ bounds "partial") (ho : rows * cols ≤ bounds "out") (s : State Ext)
    (hr : s.regs .nat [rows] "r" = some (fun i => i.1.val))
    (hk : s.regs .nat [half] "k" = some (fun i => i.1.val))
    (hj : s.regs .nat [cols] "j" = some (fun i => i.1.val)) :
    Safety.traceSafeList back bounds (body rows cols half)
      (s.setReg "shard" .nat [] (fun _ => shard)) := by
  interval_cases shard <;>
    simp [body, candidateSource, ComputeKernel.surfaceBody,
      Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute,
      Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask, Safety.addressSafe,
      Safety.maskActive, step, run, evalExpr, evalComputeOp, evalOp_unfold, State.setReg,
      numeric, natLt, natLe, numericEq, bop, store, Region.cast, ComputeDType.eraseDType,
      Broadcast.leftIndex, Broadcast.rightIndex, Option.bind, State.scatter_regs, hr, hk, hj,
      dot_supported]
  all_goals repeat' constructor
  all_goals
    intro i j
    first
    | simpa only [Nat.zero_mul, Nat.add_zero] using (shardMajor i j 0 (by decide)).trans_le hx
    | simpa only [Nat.zero_mul, Nat.add_zero] using (shardMajor j i 0 (by decide)).trans_le hw
    | simpa only [Nat.zero_mul, Nat.add_zero] using (shardMajor i j 0 (by decide)).trans_le hw
    | simpa only [Nat.one_mul] using (shardMajor i j 1 (by decide)).trans_le hx
    | simpa only [Nat.one_mul] using (shardMajor j i 1 (by decide)).trans_le hw
    | simpa only [Nat.one_mul] using (shardMajor i j 1 (by decide)).trans_le hw
    | exact (rowMajor i j).trans_le hp
    | exact (rowMajor i j).trans_le ho

theorem candidate_safe_width (bounds : RegionName → Nat)
    (rows cols half : Nat)
    (hx : rows * (2 * half) ≤ bounds "x") (hw : cols * (2 * half) ≤ bounds "weight")
    (hp : rows * cols ≤ bounds "partial") (ho : rows * cols ≤ bounds "out") (s : State Ext) :
    Safety.traceSafeList back bounds (candidateSource rows cols half).surfaceBody s := by
  inline_lets =>
    let start := setupExecution rows cols half s
    have hr : start.val.regs .nat [rows] "r" = some (fun i => i.1.val) := by
      simp [start, setupExecution, State.setReg]
    have hk : start.val.regs .nat [half] "k" = some (fun i => i.1.val) := by
      simp [start, setupExecution, State.setReg]
    have hj : start.val.regs .nat [cols] "j" = some (fun i => i.1.val) := by
      simp [start, setupExecution, State.setReg]
    let first := body0Execution rows cols half start.val hr hk hj
    have hr' : first.val.regs .nat [rows] "r" = some (fun i => i.1.val) := by
      simp [first, body0Execution, State.scatter_regs, State.setReg, hr, hk, hj]
    have hk' : first.val.regs .nat [half] "k" = some (fun i => i.1.val) := by
      simp [first, body0Execution, State.scatter_regs, State.setReg, hr, hk, hj]
    have hj' : first.val.regs .nat [cols] "j" = some (fun i => i.1.val) := by
      simp [first, body0Execution, State.scatter_regs, State.setReg, hr, hk, hj]
    let second := body1Execution rows cols half first.val hr' hk' hj'
    have safe0 := shard_safe bounds rows cols half 0 (by decide) hx hw hp ho start.val hr hk hj
    have safe1 := shard_safe bounds rows cols half 1 (by decide) hx hw hp ho first.val hr' hk' hj'
    have loopRun := range_two (body rows cols half) start.val first.val
      second.val first.property second.property
    have safeLoop : Safety.rangeSafe back bounds "shard" 0 2 1
        (body rows cols half) start.val := by
      rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero, if_false, show 0 < 2 by decide, if_true, first.property, Nat.zero_add]
      refine ⟨safe0, ?_⟩
      rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero, if_false, show 1 < 2 by decide, if_true, second.property,
        show (1 : Nat) + 1 = 2 by decide]
      refine ⟨safe1, ?_⟩
      rw [Safety.rangeSafe.eq_1]
      simp
    rw [candidate_code, Safety.traceSafeList_append]
    refine ⟨setup_safe bounds rows cols half s, ?_⟩
    intro state executed
    have exactStart : state = start.val := Option.some.inj (executed.symm.trans start.property)
    subst state
    change Safety.traceSafeList back bounds
      [.forRangeDyn "shard" (.constNat 0) (.constNat 2) (.constNat 1) (body rows cols half)] start.val
    simpa [Safety.traceSafeList, Safety.stepSafe, Safety.safeOp.eq_def, step, run, evalOp_unfold, loopRun]
      using safeLoop


theorem original_source : Kernels.original = originalSource 16 2048 2048 := by rfl
theorem candidate_source : Kernels.candidate = candidateSource 16 2048 1024 := by rfl

def left : State Ext := (originalExecution 16 2048 2048 start).val
def right : State Ext := (candidateExecution 16 2048 1024 start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1312) := by
  unfold left
  rw [original_at_zero 16 2048 2048 (by decide)]
  simp only [FP.DenseTile.matrixIndex]
  rw [full_dot _ _ (by simp), back_cast16, round_1315]

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1320) := by
  unfold right
  rw [candidate_at_zero 16 2048 1024 (by decide), partial_at_zero start 16 2048 1024 (by decide)]
  simp only [FP.DenseTile.matrixIndex, Cell.read]
  rw [low_dot _ _ (by simp), high_dot _ _ (by simp), back_cast16, round_1310, back_cast16, keep_5,
    dif_pos trivial, back_add16s, show (1312 : ℝ) + 5 = 1317 by norm_num, round_1317, back_cast16, keep_1320]

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact original_safe_width bounds 16 2048 2048 (by rw [x_bound]; decide) (by rw [w_bound])
    (by rw [y_bound]; decide) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact candidate_safe_width bounds 16 2048 1024 (by rw [x_bound]; decide) (by rw [w_bound])
    (by rw [p_bound]; decide) (by rw [y_bound]; decide) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (originalExecution 16 2048 2048 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (candidateExecution 16 2048 1024 start).property

attribute [local semireducible] List.finRange TileShape.allIndices

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1312))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1320)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right left_cell right_cell⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_row_parallel_tp2.Rounded
