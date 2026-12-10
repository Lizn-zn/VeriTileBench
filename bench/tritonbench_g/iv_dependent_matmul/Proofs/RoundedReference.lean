import bench.tritonbench_g.iv_dependent_matmul.FPEquiv
import bench.tritonbench_g.iv_dependent_matmul.Proofs.LegacyFPEquiv
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (foldRange range_values)
noncomputable section
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def columnsGrid (p : Parameters) := (p.columns+p.blockColumns-1)/p.blockColumns
def rowBlock (p : Parameters) (s : State Ext) := s.pids 0/columnsGrid p
def colBlock (p : Parameters) (s : State Ext) := s.pids 0%columnsGrid p
def row (p : Parameters) (s : State Ext) (i : Fin p.blockRows) := rowBlock p s*p.blockRows+i.val
def col (p : Parameters) (s : State Ext) (j : Fin p.blockColumns) := colBlock p s*p.blockColumns+j.val

def aBase (p : Parameters) (s : State Ext) (i : TileIndex [p.blockRows,p.blockInner]) :=
  (row p s i.1%p.rows)*p.inputRowStride+i.2.1.val*p.inputInnerStride
def bBase (p : Parameters) (s : State Ext) (i : TileIndex [p.blockInner,p.blockColumns]) :=
  i.1.val*p.weightInnerStride+(col p s i.2.1%p.columns)*p.weightColumnStride
def aOffset (p : Parameters) (s : State Ext) (cur : Nat) (i : TileIndex [p.blockRows,p.blockInner]) :=
  aBase p s i+cur*p.blockInner*p.inputInnerStride
def bOffset (p : Parameters) (s : State Ext) (cur : Nat) (i : TileIndex [p.blockInner,p.blockColumns]) :=
  bBase p s i+cur*p.blockInner*p.weightInnerStride
def outputOffset (p : Parameters) (s : State Ext) (i : TileIndex [p.blockRows,p.blockColumns]) :=
  p.outputRowStride*row p s i.1+p.outputColumnStride*col p s i.2.1
def active (p : Parameters) (s : State Ext) (i : TileIndex [p.blockRows,p.blockColumns]) : Bool :=
  (row p s i.1<p.rows)&&(col p s i.2.1<p.columns)
def count (p : Parameters) := (p.inner+p.blockInner-1)/p.blockInner
abbrev Accumulator (p : Parameters) := TileIndex [p.blockRows,p.blockColumns] → Ext

def aValues (p : Parameters) (s : State Ext) (cur : Nat) :
    TileIndex [p.blockRows,p.blockInner] → Ext := fun i =>
  if i.2.1.val<p.inner-cur*p.blockInner then (s.mem p.input (aOffset p s cur i)).read .fp32
  else .fin 0

def bValues (p : Parameters) (s : State Ext) (cur : Nat) :
    TileIndex [p.blockInner,p.blockColumns] → Ext := fun i =>
  if i.1.val<p.inner-cur*p.blockInner then (s.mem p.weight (bOffset p s cur i)).read .fp32
  else .fin 0


def update (r : Rounding) (plans : Plans) (g : Graph)
    (p : Parameters) (s : State Ext) (cur : Nat) (a : Accumulator p) : Accumulator p :=
  match g with
  | .source => fun i => (model r plans).binary (some .fp32) .real .add (a i)
      ((model r plans).cast (some .fp32) .fp32 .real (((model r plans).dotTyped (some .fp32) .fp32 .fp32 .fp32 {} (batch := [])
        (aValues p s cur) (bValues p s cur)).getD (fun _=>.nan) i))
  | .accumulator => ((model r plans).dotAcc (some .fp32) .fp32 .fp32 .real {} (batch := [])
      (aValues p s cur) (bValues p s cur) a).getD (fun _=>.nan)
def accumulated (r : Rounding) (plans : Plans) (g : Graph)
    (p : Parameters) (s : State Ext) : Accumulator p :=
  foldRange (update r plans g p s) 0 (count p) 1 (fun _ => .fin 0)

/-- Both physical conversions are required: accumulator -> half register ->
fp32 output tensor. The intermediate half bits are not fp32 bit encodings. -/
def outputValues (r : Rounding) (plans : Plans) (p : Parameters) (a : Accumulator p) : Accumulator p :=
  fun i => (model r plans).cast none .fp16 .fp32 ((model r plans).cast none .real .fp16 (a i))

def written (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (a : Accumulator p) : State Ext :=
  (TileShape.allIndices [p.blockRows,p.blockColumns]).foldl
    (fun t i => if active p s i then t.write p.output (outputOffset p s i)
      (.mk .fp32 (outputValues r plans p a i)) else t) s
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
