import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtBlockStateGraph

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

theorem block_max_source (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) (row : Fin 64) :
    (nextAccumulator rest head block acc s given).max (row,0,PUnit.unit)=
      blockNextMax rest s.mem head block acc (row,0,PUnit.unit) := by
  simp [nextAccumulator,readRegister,block_exact_state,resultState,State.setReg]

theorem block_sum_source (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) (row : Fin 64) :
    (nextAccumulator rest head block acc s given).sum (row,0,PUnit.unit)=
      blockNextSum rest s.mem head block acc (row,0,PUnit.unit) := by
  simp [nextAccumulator,readRegister,block_exact_state,resultState,State.setReg]

theorem block_numerator_source (rest : Algebra Ext) (head block : Nat) (acc : Accumulator)
    (s : State Ext) (given : BlockRegisters rest head acc s) (row : Fin 64) (j : Fin 128) :
    (nextAccumulator rest head block acc s given).numerator (row,j,PUnit.unit)=
      blockNextNumerator rest s.mem head block acc (row,j,PUnit.unit) := by
  simp [nextAccumulator,readRegister,block_exact_state,resultState,State.setReg]

#axiomsClean block_max_source
#axiomsClean block_sum_source
#axiomsClean block_numerator_source
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
