import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtStages

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 11000000
set_option linter.unusedSimpArgs false

theorem head_initial_regs (rest : Algebra Ext) (head : Nat) (s : State Ext) (setup : ready rest s) :
    BlockRegisters rest head (initialAccumulator rest) (initialStage rest head s setup).val := by
  constructor
  · constructor <;> simp [initialStage,State.setReg,setup.r,setup.j,setup.h,setup.scale]
  all_goals
    simp [initialStage,initialAccumulator,State.setReg,OnExt.qValues,bop,ofFloat,toFloat,
      Broadcast.leftIndex,Broadcast.rightIndex,setup.r,setup.j,setup.h,setup.scale]
  case query => rfl
  case kv =>
    funext i
    change head/1=head
    exact Nat.div_one head


theorem head_init_memory (rest : Algebra Ext) (head : Nat) (s : State Ext) (setup : ready rest s) :
    (initialStage rest head s setup).val.mem=s.mem := by
  simp only [initialStage]

theorem block_memory (rest : Algebra Ext) (head block : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) : (blockStage rest head block acc s given).val.mem=s.mem := by
  simp only [blockStage]

def readRegister (s : State Ext) (shape : TileShape) (reg : RegName) : Values Ext .real shape :=
  (s.regs .real shape reg).getD (fun _=>default)

def nextAccumulator (rest : Algebra Ext) (head block : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) : Accumulator :=
  let next := (blockStage rest head block acc s given).val
  {max:=readRegister next [64,1] "m",
   sum:=readRegister next [64,1] "l",
   numerator:=readRegister next [64,128] "acc"}

theorem block_registers (rest : Algebra Ext) (head block : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) :
    BlockRegisters rest head (nextAccumulator rest head block acc s given) (blockStage rest head block acc s given).val := by
  constructor
  · constructor <;> simp [blockStage,State.setReg,given.setup.r,given.setup.j,given.setup.h,given.setup.scale]
  all_goals
    simp [nextAccumulator,readRegister,blockStage,State.setReg,OnExt.qValues,given.query,
      given.keyLane,given.kv,given.headIndex, given.setup.r,given.setup.h]

theorem finish_ready (rest : Algebra Ext) (head : Nat) (acc : Accumulator) (s : State Ext)
    (given : BlockRegisters rest head acc s) : ready rest (finishStage rest head acc s given).val := by
  constructor <;>
    simp [finishStage,State.setReg, State.scatter_regs,given.setup.r,given.setup.j,given.setup.h,given.setup.scale]

end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
