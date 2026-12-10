import bench.tritonbench_g.rotary_transform.FPEquiv
import bench.tritonbench_g.rotary_transform.Proofs.TypedExecution
import bench.tritonbench_g.rotary_transform.Proofs.ProgramScatter

namespace VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
open VeriTile.Bench.Repairs.RotaryTransform
open VeriTile.Triton FP.Structural TypedExecution
open ProgramModel (sequenceLength shift dataBase row dataOffset coefficientOffset active hasCoefficient swapped scatter)
open VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits (fold_writes_regs fold_writes_mem)
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

variable {α : Type} [Inhabited α]
def lit (M : Algebra α) (x : ℝ) := M.literal (some .fp32) .real x
def loadCast (M : Algebra α) (x : α) := M.cast (some .fp32) .real .real (M.fp32Load x)

def cosine (s : Shape) (M : Algebra α) (u : State α) (lane pair : Nat) : α :=
  loadCast M (if hasCoefficient s u lane pair then
    (u.mem "cos" (coefficientOffset s u lane pair)).read .real else lit M 1)

def sine (s : Shape) (M : Algebra α) (u : State α) (lane pair : Nat) : α :=
  let value := loadCast M (if hasCoefficient s u lane pair then
    (u.mem "sin" (coefficientOffset s u lane pair)).read .real else lit M 0)
  if s.conjugate then (M.unary (some .fp32) (.neg .real)) value else value

def splitValue (s : Shape) (M : Algebra α) (u : State α) (lane pair : Nat) (second : Bool) : α :=
  let a := loadCast M (if active s u lane pair Bool.false then
    (u.mem "x" (dataOffset s u lane pair)).read .real else lit M 0)
  let b := loadCast M (if active s u lane pair Bool.false then
    (u.mem "x" (dataOffset s u lane pair+s.half)).read .real else lit M 0)
  let co := cosine s M u lane pair
  let sn := sine s M u lane pair
  if second then (M.binary (some .fp32) .real .add) ((M.binary (some .fp32) .real .mul) a sn) ((M.binary (some .fp32) .real .mul) b co) else (M.binary (some .fp32) .real .sub) ((M.binary (some .fp32) .real .mul) a co) ((M.binary (some .fp32) .real .mul) b sn)

def interleavedValue (s : Shape) (M : Algebra α) (u : State α) (lane col : Nat) : α :=
  let a := loadCast M (if active s u lane col Bool.true then
    (u.mem "x" (dataOffset s u lane col)).read .real else lit M 0)
  let b := loadCast M (if active s u lane (swapped col) Bool.true then
    (u.mem "x" (dataOffset s u lane (swapped col))).read .real else lit M 0)
  let co := cosine s M u lane (col/2)
  let sn := sine s M u lane (col/2)
  if col%2=0 then (M.binary (some .fp32) .real .sub) ((M.binary (some .fp32) .real .mul) a co) ((M.binary (some .fp32) .real .mul) b sn) else (M.binary (some .fp32) .real .add) ((M.binary (some .fp32) .real .mul) a co) ((M.binary (some .fp32) .real .mul) b sn)

def result (s : Shape) (M : Algebra α) (u : State α) : State α :=
  if ((u.pids 0*s.blockM : Nat) : Int) ≥ sequenceLength s u then u
  else if s.interleaved then
    scatter s u u s.blockK Bool.true 0 (interleavedValue s M u)
  else
    let low := scatter s u u (s.blockK/2) Bool.false 0 (fun lane pair => splitValue s M u lane pair Bool.false)
    scatter s u low (s.blockK/2) Bool.false s.half (fun lane pair => splitValue s M u lane pair Bool.true)


/-- The complete quotation has exactly the independent matrix-load/store
memory result. Register contents are internal to a source program. -/
theorem memory_result (M : Algebra α) (s : Shape)
    (cumulative64 offsets64 : Bool) (initial : State α) :
    (FP.Structural.exec M
      (kernel s cumulative64 offsets64) initial).map State.mem =
      some (result s M initial).mem := by
  have hzero : (0.0 : ℝ)=0 := by norm_num
  have hone : (1.0 : ℝ)=1 := by norm_num
  rw [execution_result,Option.map_some]
  apply congrArg some
  by_cases early : ProgramModel.sequenceLength s initial ≤
      (((initial.pids 0*s.blockM) : Nat) : Int)
  · simp only [resultState,not_lt_of_ge early,if_false,setup_mem,
      result,early,if_true]
  have active := lt_of_not_ge early
  simp only [resultState,active,if_true,result,early,if_false]
  by_cases hv : s.varlen = Bool.true <;> by_cases ht : s.offsetTensor = Bool.true <;>
    by_cases hi : s.interleaved = Bool.true <;> by_cases hc : s.conjugate = Bool.true
  all_goals
    simp (config := { maxSteps := 100000 }) [finish,loads,indices,setup,hv,ht,hi,hc,
      numeric,bop,Region.cast,ComputeDType.eraseDType,
      TileShape.axisDim,TileShape.eraseAxis,TileShape.insertAxisIndex,
      TileShape.insertAxis,TileShape.dropInsertedIndex,
      Broadcast.leftIndex,Broadcast.rightIndex,integralFloorDiv,integralMod,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,↓fold_writes_mem,hzero,hone,
      ProgramModel.scatter,ProgramModel.sequenceLength,
      interleavedValue,splitValue,cosine,
      sine,ProgramModel.hasCoefficient,ProgramModel.active,
      ProgramModel.dataOffset,ProgramModel.dataBase,ProgramModel.row,
      ProgramModel.coefficientOffset,ProgramModel.shift,ProgramModel.swapped,
      lit,loadCast,KernelAlgebra.regionName,Shape.output,outputRegion,
      Int.natCast_mul,Int.natCast_add]

  all_goals cases inplace : s.inplace <;> simp [inplace]

#axiomsClean memory_result
end
end VeriTile.Bench.Repairs.RotaryTransformTileChecked.Actual
