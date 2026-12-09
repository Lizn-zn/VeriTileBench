import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.Kernels
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared

/-! The GELU kernel pair on the rounded-real carrier: staged execution, memory
safety and the final memory. The definitions and proofs are those of the
task's `Source`, `Rectangular`, `Inputs`, `Compute` and `Run` files (and the
matrix-store lemmas they use) with the carrier replaced; nothing in them
depends on the carrier. -/
namespace VeriTile.Triton.FP.GeluComparison.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.BugDetection.mlp_gelu_exact_vs_tanh
open VeriTile.Bench.RoundedExt (Ext)
noncomputable section
set_option maxRecDepth 18500
set_option maxHeartbeats 7800000
set_option linter.unusedSimpArgs false

abbrev DotOracle := {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n]
def DotSupport (M : Algebra Ext) (dot : DotOracle) : Prop :=
  ∀ (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]),
    M.dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot a b)

abbrev p32 : Option ComputeDType := some .fp32

def matrixScatter {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext) : State Ext :=
  (TileShape.allIndices [rows, cols]).foldl
    (fun t i => t.write r (i.1.val * cols + i.2.1.val) (values i)) s

theorem matrixScatter_frame {rows cols : Nat} {r q : RegionName}
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext)
    (off : Nat) (different : q ≠ r) :
    (matrixScatter r values s).mem q off = s.mem q off :=
  DenseTile.matrix_frame rows cols r values s q off (Or.inl different)

theorem matrixScatter_at {rows cols : Nat} (r : RegionName)
    (values : TileIndex [rows, cols] → Cell Ext) (s : State Ext)
    (row : Fin rows) (col : Fin cols) :
    (matrixScatter r values s).mem r (row.val * cols + col.val) =
      values (row, col, PUnit.unit) := by
  simpa only [matrixScatter, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using
    DenseTile.read [rows, cols] r values s (row, col, PUnit.unit)

theorem safe_pure_list {α : Type} [Inhabited α] {M : Algebra α}
    {bounds : RegionName → Nat} {code : List ComputeStmt} {s : State α}
    (safe : ∀ stmt ∈ code, ∀ state : State α, Safety.stepSafe M bounds stmt state) :
    Safety.traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact Safety.traceSafeList_nil M bounds s
  | cons stmt rest ih =>
    refine Safety.traceSafeList_cons_intro (safe stmt List.mem_cons_self s) ?_
    intro next _
    apply ih
    intro member seen
    exact safe member (List.mem_cons_of_mem _ seen)


def projected (M : Algebra Ext) (dot : DotOracle) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) : Values Ext .bf16 [m,n] :=
  fun i=>M.cast none .fp32 .bf16 (dot a b i)

def sourceArg (M : Algebra Ext) (candidate : Bool) (g : Ext) : Ext :=
  let mul := M.binary p32 .bf16 .mul
  let coeff := M.literal p32 .bf16
  M.cast p32 .bf16 .real
    (if candidate then mul g (coeff 0.7071067811865476)
     else mul (coeff 0.7978845608028654) (M.binary p32 .bf16 .add g (mul (mul (mul (coeff 0.044715) g) g) g)))

def gelu (M : Algebra Ext) (candidate : Bool) (g : Ext) : Ext :=
  let half := M.binary p32 .bf16 .mul (M.literal p32 .bf16 0.5) g
  let a := M.unary p32 (if candidate then .erf else .tanh) (sourceArg M candidate g)
  M.binary none .real .mul (M.cast p32 .bf16 .real half)
    (M.binary p32 .real .add (M.literal p32 .real 1) a)

def gated (M : Algebra Ext) (candidate : Bool)
    (g u : Values Ext .bf16 [16,1024]) : Values Ext .bf16 [16,1024] :=
  fun i=>M.cast none .bf16 .bf16
    (M.binary p32 .bf16 .mul (M.cast none .real .bf16 (gelu M candidate (g i))) (u i))


def source (candidate : Bool) := if candidate then Kernels.candidate else Kernels.original
def program (candidate : Bool) := (source candidate).surfaceBody
def setupCode := (program Bool.false).take 3
def loadCode := ((program Bool.false).drop 3).take 3
def dotCode := ((program Bool.false).drop 6).take 2
def gateCode (candidate : Bool) := ((program candidate).drop 8).take 3
def downLoadCode := ((program Bool.false).drop 11).take 1
def outCode := (program Bool.false).drop 12

theorem source_code (candidate : Bool) :
    program candidate=setupCode++(loadCode++(dotCode++(gateCode candidate++(downLoadCode++outCode)))) := by
  cases candidate <;> rfl

structure Axes (s : State Ext) : Prop where
  row : s.regs .nat [16] "r"=some (fun i=>i.1.val)
  hidden : s.regs .nat [2048] "h"=some (fun i=>i.1.val)
  col : s.regs .nat [1024] "j"=some (fun i=>i.1.val)

structure Bounds (b : RegionName → Nat) : Prop where
  input : 32768≤b "x"
  gate : 2097152≤b "gate"
  up : 2097152≤b "up"
  down : 2097152≤b "down"
  output : 32768≤b "out"

def inputTile (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [16,2048] :=
  fun i=>(mem "x" (i.1.val*2048+i.2.1.val)).read .bf16

def firstWeight (mem : RegionName → Nat → Cell Ext) (r : RegionName) :
    Values Ext .bf16 [2048,1024] :=
  fun i=>(mem r (i.2.1.val*2048+i.1.val)).read .bf16

def downWeight (mem : RegionName → Nat → Cell Ext) : Values Ext .bf16 [1024,2048] :=
  fun i=>(mem "down" (i.2.1.val*1024+i.1.val)).read .bf16

alias append_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.run_append_state

theorem append_safe {M : Algebra Ext} {b : RegionName → Nat} {a c : List ComputeStmt} {s t : State Ext}
    (ran : run M a s=some t) (first : Safety.traceSafeList M b a s) (last : Safety.traceSafeList M b c t) :
    Safety.traceSafeList M b (a++c) s := by
  rw [Safety.traceSafeList_append]
  refine ⟨first,?_⟩
  intro r yes
  exact (Option.some.inj (yes.symm.trans ran)).symm ▸ last


/-- The same rectangular store expressed through its address inverse. -/
def rectangularWrite {rows cols : Nat} (region : RegionName)
    (values : TileIndex [rows,cols] → Cell Ext) (s : State Ext) : State Ext :=
  {s with mem := fun q off=>
    if present : q=region ∧ off<rows*cols then values (DenseTile.matrixIndex rows cols off present.2)
    else s.mem q off}

private theorem register_and_grid (xs : List ι) (r : RegionName) (off : ι → Nat)
    (value : ι → Cell Ext) (s : State Ext) :
    let d := xs.foldl (fun t i=>t.write r (off i) (value i)) s
    d.numPids=s.numPids ∧ d.undef=s.undef := by
  induction xs generalizing s with
  | nil => exact ⟨rfl,rfl⟩
  | cons i xs ih => exact ih (s.write r (off i) (value i))

private theorem state_eq (a b : State Ext) (mem : a.mem=b.mem) (regs : a.regs=b.regs)
    (pids : a.pids=b.pids) (grid : a.numPids=b.numPids) (undef : a.undef=b.undef) : a=b := by
  cases a
  cases b
  simp_all

theorem rectangular_eq {rows cols : Nat} (r : RegionName) (vs : TileIndex [rows,cols] → Cell Ext)
    (s : State Ext) : matrixScatter r vs s=rectangularWrite r vs s := by
  refine state_eq _ _ ?_ ?_ ?_ ?_ ?_
  · funext q off
    change (matrixScatter r vs s).mem q off =
      (if present : q=r ∧ off<rows*cols then vs (DenseTile.matrixIndex rows cols off present.2) else s.mem q off)
    by_cases inside : off<rows*cols
    · by_cases same : q=r
      · subst q
        rw [dif_pos (show r=r ∧ off<rows*cols from ⟨rfl,inside⟩)]
        exact DenseTile.matrix_at_explicit rows cols r vs s off inside
      · rw [dif_neg (fun (h : q=r ∧ off<rows*cols)=>same h.1)]
        exact DenseTile.matrix_frame rows cols r vs s q off (Or.inl same)
    · rw [dif_neg (fun (h : q=r ∧ off<rows*cols)=>inside h.2)]
      exact DenseTile.matrix_frame rows cols r vs s q off (Or.inr (Nat.le_of_not_gt inside))
  · exact State.scatter_regs r (fun (i : TileIndex [rows,cols])=>i.1.val*cols+i.2.1.val) vs _ s
  · exact State.scatter_pids r (fun (i : TileIndex [rows,cols])=>i.1.val*cols+i.2.1.val) vs _ s
  · exact (register_and_grid _ r (fun (i : TileIndex [rows,cols])=>i.1.val*cols+i.2.1.val) vs s).1
  · exact (register_and_grid _ r (fun (i : TileIndex [rows,cols])=>i.1.val*cols+i.2.1.val) vs s).2


def axisState (s : State Ext) : State Ext :=
  ((s.setReg "r" .nat [16] (fun i=>i.1.val)).setReg "h" .nat [2048] (fun i=>i.1.val)).setReg
    "j" .nat [1024] (fun i=>i.1.val)

theorem setup_run (M : Algebra Ext) (s : State Ext) : run M setupCode s=some (axisState s) := by
  simp [setupCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalOp_unfold,Option.bind,axisState] <;> rfl

theorem setup_regs (s : State Ext) : Axes (axisState s) := by
  constructor <;> simp [axisState,State.setReg]

theorem setup_safe (M : Algebra Ext) (b : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M b setupCode s := by
  simp [setupCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeOp.eq_def,
    step,evalExpr,evalOp_unfold,Option.bind]

def loadState (s : State Ext) : State Ext :=
  ((s.setReg "x" .bf16 [16,2048] (inputTile s.mem)).setReg "wg" .bf16 [2048,1024]
    (firstWeight s.mem "gate")).setReg "wu" .bf16 [2048,1024] (firstWeight s.mem "up")

theorem load_run (M : Algebra Ext) (s : State Ext) (known : Axes s) :
    run M loadCode s=some (loadState s) := by
  simp [loadCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    numeric,natLt,natLe,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    known.row,known.hidden,known.col,loadState,inputTile,firstWeight] <;> rfl

structure Loaded (s : State Ext) : Prop where
  axes : Axes s
  x : s.regs .bf16 [16,2048] "x"=some (inputTile s.mem)
  g : s.regs .bf16 [2048,1024] "wg"=some (firstWeight s.mem "gate")
  u : s.regs .bf16 [2048,1024] "wu"=some (firstWeight s.mem "up")

theorem loaded (s : State Ext) (known : Axes s) : Loaded (loadState s) := by
  constructor
  · constructor <;> simp [loadState,State.setReg,known.row,known.hidden,known.col]
  · rfl
  · rfl
  · rfl

theorem input_safe (M : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (known : Axes s) : Safety.traceSafeList M b loadCode s := by
  simp [loadCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    step,run,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    numeric,natLt,natLe,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    known.row,known.hidden,known.col]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi:=i.isLt; have hj:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) valid.input)
    | (intro i j; have hi:=i.isLt; have hj:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) valid.gate)
    | (intro i j; have hi:=i.isLt; have hj:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) valid.up)

def loadDown (s : State Ext) : State Ext :=
  s.setReg "wd" .bf16 [1024,2048] (downWeight s.mem)

theorem down_run (M : Algebra Ext) (s : State Ext) (known : Axes s) :
    run M downLoadCode s=some (loadDown s) := by
  simp [downLoadCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    numeric,natLt,natLe,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    known.hidden,known.col,loadDown,downWeight] <;> rfl

theorem down_safe (M : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (known : Axes s) : Safety.traceSafeList M b downLoadCode s := by
  simp [downLoadCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    step,run,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    numeric,natLt,natLe,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,
    known.hidden,known.col]
  intro i j
  have hi:=i.isLt
  have hj:=j.isLt
  exact Nat.lt_of_lt_of_le (by omega) valid.down


def firstDots (M : Algebra Ext) (dot : DotOracle) (s : State Ext) : State Ext :=
  let x := inputTile s.mem
  let a := projected M dot x (firstWeight s.mem "gate")
  let b := projected M dot x (firstWeight s.mem "up")
  (s.setReg "g" .bf16 [16,1024] a).setReg "u" .bf16 [16,1024] b

theorem dot_run (M : Algebra Ext) (dot : DotOracle) (available : DotSupport M dot)
    (s : State Ext) (ready : Loaded s) : run M dotCode s=some (firstDots M dot s) := by
  have gate := available p32 (inputTile s.mem) (firstWeight s.mem "gate")
  have up := available p32 (inputTile s.mem) (firstWeight s.mem "up")
  simp [dotCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,
    ready.x,ready.g,ready.u,gate,up,firstDots,projected,toFloat,ofFloat,Function.comp_apply] <;> rfl

theorem dot_safe (M : Algebra Ext) (b : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M b dotCode s := by
  apply safe_pure_list
  intro stmt member
  simp [dotCode,program,source,Kernels.original,ComputeKernel.surfaceBody,List.mem_cons] at member
  rcases member with eq | eq <;> intro initial <;>
    simp [eq,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def]

def actState (M : Algebra Ext) (candidate : Bool) (s : State Ext)
    (g u : Values Ext .bf16 [16,1024]) : State Ext :=
  let a := fun i=>gelu M candidate (g i)
  let narrowed := fun i=>M.cast none .real .bf16 (a i)
  ((s.setReg "a" .real [16,1024] a).setReg "a" .bf16 [16,1024] narrowed).setReg
    "a" .bf16 [16,1024] (gated M candidate g u)

theorem gate_run (M : Algebra Ext) (candidate : Bool) (s : State Ext)
    (g u : Values Ext .bf16 [16,1024])
    (hg : s.regs .bf16 [16,1024] "g"=some g) (hu : s.regs .bf16 [16,1024] "u"=some u) :
    run M (gateCode candidate) s=some (actState M candidate s g u) := by
  cases candidate <;>
    simp [gateCode,program,source,Kernels.original,Kernels.candidate,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,
      Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,ComputeDType.eraseDType,
      hg,hu,actState,gelu,sourceArg,gated,toFloat,ofFloat,Function.comp_apply,
      show (1.0:ℝ)=1 by norm_num]
  all_goals first
    | rfl
    | simp [gated,gelu,sourceArg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Function.comp_apply,
        show (1.0:ℝ)=1 by norm_num] <;> rfl

theorem gate_safe (M : Algebra Ext) (candidate : Bool) (b : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList M b (gateCode candidate) s := by
  apply safe_pure_list
  intro stmt member
  cases candidate <;>
    simp [gateCode,program,source,Kernels.original,Kernels.candidate,ComputeKernel.surfaceBody,List.mem_cons] at member
  all_goals
    rcases member with eq | eq | eq <;> intro initial <;>
      simp [eq,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def]

def outState (M : Algebra Ext) (dot : DotOracle) (s : State Ext)
    (a : Values Ext .bf16 [16,1024]) (d : Values Ext .bf16 [1024,2048]) : State Ext :=
  let y := projected M dot a d
  rectangularWrite "out" (fun i=>Cell.mk .bf16 (y i)) (s.setReg "y" .bf16 [16,2048] y)

theorem out_run (M : Algebra Ext) (dot : DotOracle) (available : DotSupport M dot)
    (s : State Ext) (axes : Axes s) (a : Values Ext .bf16 [16,1024]) (d : Values Ext .bf16 [1024,2048])
    (ha : s.regs .bf16 [16,1024] "a"=some a) (hd : s.regs .bf16 [1024,2048] "wd"=some d) :
    run M outCode s=some (outState M dot s a d) := by
  have dotDone := available p32 a d
  unfold outState
  rw [←rectangular_eq]
  simp [outCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,ComputeDType.eraseDType,Region.cast,
    store,State.scatter_regs,axes.row,axes.hidden,ha,hd,dotDone,projected,matrixScatter,
    toFloat,ofFloat,Function.comp_apply] <;> rfl

theorem out_safe (M : Algebra Ext) (dot : DotOracle) (available : DotSupport M dot)
    (b : RegionName → Nat) (valid : Bounds b) (s : State Ext) (axes : Axes s)
    (a : Values Ext .bf16 [16,1024]) (d : Values Ext .bf16 [1024,2048])
    (ha : s.regs .bf16 [16,1024] "a"=some a) (hd : s.regs .bf16 [1024,2048] "wd"=some d) :
    Safety.traceSafeList M b outCode s := by
  have dotDone := available p32 a d
  simp [outCode,program,source,Kernels.original,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    step,run,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.axisDim,ComputeDType.eraseDType,
    axes.row,axes.hidden,ha,hd,dotDone,store,State.scatter_regs]
  intro r c
  have hr:=r.isLt
  have hc:=c.isLt
  exact Nat.lt_of_lt_of_le (by omega) valid.output


def dotState (M : Algebra Ext) (dot : DotOracle) (s : State Ext) : State Ext :=
  firstDots M dot (loadState (axisState s))

def projectedGate (M : Algebra Ext) (dot : DotOracle) (s : State Ext) :
    Values Ext .bf16 [16,1024] :=
  projected M dot (inputTile s.mem) (firstWeight s.mem "gate")

def projectedUp (M : Algebra Ext) (dot : DotOracle) (s : State Ext) :
    Values Ext .bf16 [16,1024] :=
  projected M dot (inputTile s.mem) (firstWeight s.mem "up")

def gateState (M : Algebra Ext) (dot : DotOracle) (candidate : Bool) (s : State Ext) : State Ext :=
  actState M candidate (dotState M dot s) (projectedGate M dot s) (projectedUp M dot s)

def downState (M : Algebra Ext) (dot : DotOracle) (candidate : Bool) (s : State Ext) : State Ext :=
  loadDown (gateState M dot candidate s)

def finalState (M : Algebra Ext) (dot : DotOracle) (candidate : Bool) (s : State Ext) : State Ext :=
  let g := gated M candidate (projectedGate M dot s) (projectedUp M dot s)
  outState M dot (downState M dot candidate s) g (downWeight s.mem)

theorem gate_regs (M : Algebra Ext) (dot : DotOracle) (candidate : Bool) (s : State Ext) :
    Axes (gateState M dot candidate s) := by
  constructor <;> simp [gateState,dotState,actState,firstDots,loadState,axisState,State.setReg]

theorem down_regs (M : Algebra Ext) (dot : DotOracle) (candidate : Bool) (s : State Ext) :
    Axes (downState M dot candidate s) := by
  let actual := gate_regs M dot candidate s
  constructor <;> simp [downState,loadDown,State.setReg,actual.row,actual.hidden,actual.col]

attribute [local irreducible] matrixScatter outState in
theorem trace (M : Algebra Ext) (dot : DotOracle) (ok : DotSupport M dot) (candidate : Bool)
    (b : RegionName → Nat) (valid : Bounds b) (s : State Ext) :
    run M (program candidate) s=some (finalState M dot candidate s) ∧
      Safety.traceSafeList M b (program candidate) s := by
  let axes := axisState s
  let loadedState := loadState axes
  let dots := dotState M dot s
  let gate := gateState M dot candidate s
  let down := downState M dot candidate s
  have knownAxes := setup_regs s
  have loading := load_run M axes knownAxes
  have projecting := dot_run M dot ok loadedState (loaded axes knownAxes)
  have g : dots.regs .bf16 [16,1024] "g"=some (projectedGate M dot s) := rfl
  have u : dots.regs .bf16 [16,1024] "u"=some (projectedUp M dot s) := rfl
  have applyGate := gate_run M candidate dots _ _ g u
  have loadLast := down_run M gate (gate_regs M dot candidate s)
  have d : down.regs .bf16 [1024,2048] "wd"=some (downWeight s.mem) := rfl
  have a : down.regs .bf16 [16,1024] "a"=
      some (gated M candidate (projectedGate M dot s) (projectedUp M dot s)) := rfl
  have stores := out_run M dot ok down (down_regs M dot candidate s) _ _ a d
  have bounded := out_safe M dot ok b valid down (down_regs M dot candidate s) _ _ a d
  rw [source_code]
  refine ⟨?_,?_⟩
  · exact append_run (setup_run M s) (append_run loading (append_run projecting
      (append_run applyGate (append_run loadLast stores))))
  · exact append_safe (setup_run M s) (setup_safe M b s)
      (append_safe loading (input_safe M b valid axes knownAxes)
        (append_safe projecting (dot_safe M b loadedState)
          (append_safe applyGate (gate_safe M candidate b dots)
            (append_safe loadLast (down_safe M b valid gate (gate_regs M dot candidate s)) bounded))))

theorem outState_first (M : Algebra Ext) (dot : DotOracle)
    (s : State Ext) (a : Values Ext .bf16 [16,1024]) (d : Values Ext .bf16 [1024,2048]) :
    (outState M dot s a d).mem "out" 0 =
      Cell.mk .bf16 (projected M dot a d (0, 0, PUnit.unit)) := rfl


end
end VeriTile.Triton.FP.GeluComparison.OnExt
