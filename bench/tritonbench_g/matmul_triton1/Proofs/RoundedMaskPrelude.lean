import bench.tritonbench_g.matmul_triton1.Proofs.RoundedModel
namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
open VeriTile Triton FP.Structural RoundedExt Revision001
open MaskRuntime (prelude loopBody loopStatement epilogue source_decomposition loopStatement_eq)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory masked_readback_active)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def preludeExecution (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext) :
    {after : State Ext //
      run (model rnd plans) (prelude p) s=some after} := by
  refine ⟨?_,?_⟩
  swap
  simp [prelude,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,
    ComputeKernel.withScalarArguments,ScalarArgument.integer,ScalarArgument.statement,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,store,numeric,bop,natLt,numericEq,
    ComputeDType.eraseDType,ofFloat,toFloat,FloatDType.numericDType,
    FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,integralMod,
    seed]
  rfl


theorem prelude_rows (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext) :
    (preludeExecution rnd plans p s).val.regs .nat [] "m_size" =
      some (fun _ => p.rows % 2^64) := by
  simp only [preludeExecution,State.setReg_ne_name,State.setReg_same]
  simp [preludeExecution,Int.toNat_emod (Int.natCast_nonneg p.rows)
    (by norm_num : (0 : Int) ≤ 18446744073709551616)]


theorem prelude_memory (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext) :
    (preludeExecution rnd plans p s).val.mem = s.mem := by simp [preludeExecution]


theorem prelude_pids (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext) :
    (preludeExecution rnd plans p s).val.pids = s.pids := by simp [preludeExecution]


theorem prelude_metadata (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext) (name : RegName) (n : Nat)
    (member : (name,n) ∈ VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters p) :
    (preludeExecution rnd plans p s).val.regs .nat [] name = some (fun _ => n % 2^64) := by
  simp only [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with h | h | h | h | h | h | h | h | h
  all_goals cases h
  all_goals simp [preludeExecution,Int.toNat_emod]

#axiomsClean prelude_metadata


#axiomsClean prelude_memory
#axiomsClean prelude_pids
#axiomsClean preludeExecution
structure RuntimeInvariant (rnd : Rounding) (plans : Plans) (p : Core.Parameters) (initial : State Ext)
    (block : Nat) (current : State Ext) : Prop where
  memory : current.mem = initial.mem
  pids : current.pids = initial.pids
  metadata : ∀ name n, (name,n) ∈ VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters p →
    current.regs .nat [] name = some (fun _ => n)
  offm : current.regs .nat [p.blockRows] "m_offsets" = some (fun i => Core.row p initial i.1)
  offn : current.regs .nat [p.blockColumns] "n_offsets" = some (fun i => Core.column p initial i.1)
  offk : current.regs .nat [p.blockInner] "k_offsets" = some (fun i => i.1.val)
  aptrs : current.regs .ptr [p.blockRows,p.blockInner] "x_ptrs" =
    some (fun i => (p.input,Core.aOffset p initial block i))
  bptrs : current.regs .ptr [p.blockInner,p.blockColumns] "y_ptrs" =
    some (fun i => (p.weight,Core.bOffset p initial block i))
  cptrs : current.regs .ptr [p.blockRows,p.blockColumns] "z_ptrs" =
    some (fun i => (p.output,Core.cOffset p initial i))
  rowMask : current.regs .bool [p.blockRows] "row_mask" = some (fun i => decide (Core.row p initial i.1 < p.rows))
  columnMask : current.regs .bool [p.blockColumns] "column_mask" = some (fun i => decide (Core.column p initial i.1 < p.columns))
  acc : current.regs .real [p.blockRows,p.blockColumns] "z" =
    some (accumulation rnd plans p initial block)

theorem preludeInvariant (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (s : State Ext)
    (small : ∀ name n, (name,n) ∈ VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters p → n < 2^64)
    (pidSmall : s.pids 0 < 2^64)
    (bmSmall : p.blockRows ≤ 2^64) (bnSmall : p.blockColumns ≤ 2^64)
    (bkSmall : p.blockInner ≤ 2^64) :
    RuntimeInvariant rnd plans p s 0 (preludeExecution rnd plans p s).val := by
  have mod0 : p.rows % 2^64 = p.rows :=
    Nat.mod_eq_of_lt (small "m_size" p.rows (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod1 : p.innerSize % 2^64 = p.innerSize :=
    Nat.mod_eq_of_lt (small "k_size" p.innerSize (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod2 : p.columns % 2^64 = p.columns :=
    Nat.mod_eq_of_lt (small "n_size" p.columns (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod3 : p.inputRow % 2^64 = p.inputRow :=
    Nat.mod_eq_of_lt (small "stride_xm" p.inputRow (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod4 : p.inputInner % 2^64 = p.inputInner :=
    Nat.mod_eq_of_lt (small "stride_xk" p.inputInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod5 : p.weightInner % 2^64 = p.weightInner :=
    Nat.mod_eq_of_lt (small "stride_yk" p.weightInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod6 : p.weightColumn % 2^64 = p.weightColumn :=
    Nat.mod_eq_of_lt (small "stride_yn" p.weightColumn (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod7 : p.outputRow % 2^64 = p.outputRow :=
    Nat.mod_eq_of_lt (small "stride_zm" p.outputRow (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  have mod8 : p.outputColumn % 2^64 = p.outputColumn :=
    Nat.mod_eq_of_lt (small "stride_zn" p.outputColumn (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters]))
  norm_num only [Nat.reducePow] at mod0 mod1 mod2 mod3 mod4 mod5 mod6 mod7 mod8
  have modPid : s.pids 0 % 18446744073709551616 = s.pids 0 := Nat.mod_eq_of_lt pidSmall
  have laneM (i : Fin p.blockRows) : i.val % 18446744073709551616 = i.val :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le i.isLt bmSmall)
  have laneN (i : Fin p.blockColumns) : i.val % 18446744073709551616 = i.val :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le i.isLt bnSmall)
  have laneK (i : Fin p.blockInner) : i.val % 18446744073709551616 = i.val :=
    Nat.mod_eq_of_lt (lt_of_lt_of_le i.isLt bkSmall)
  constructor
  · exact prelude_memory rnd plans p s
  · exact prelude_pids rnd plans p s
  · intro name n member
    simpa only [Nat.mod_eq_of_lt (small name n member)] using prelude_metadata rnd plans p s name n member
  all_goals simp [preludeExecution,accumulation,seed,
    Core.aOffset,Core.bOffset,Core.cOffset,Core.row,Core.column,
    Core.rowBlock,Core.columnBlock,Core.blocksN,
    FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
    Int.toNat_emod,modPid,laneM,laneN,laneK,mod0,mod1,mod2,mod3,mod4,mod5,mod6,mod7,mod8,Nat.add_comm]
  all_goals funext i
  all_goals simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,modPid,laneM,laneN,laneK,mod0,mod1,mod2,mod3,mod4,mod5,mod6,mod7,mod8,Nat.add_comm]

#axiomsClean preludeInvariant

end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
