import bench.tritonbench_g.matmul_triton1.Proofs.RoundedMaskPrelude
namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
open VeriTile Triton FP.Structural RoundedExt Revision001
open MaskRuntime (prelude loopBody loopStatement epilogue source_decomposition loopStatement_eq)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory masked_readback_active)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem actual_dot (rnd : Rounding) (plans : Plans) {m k n : Nat}
    (a : TileIndex [m,k]→Ext) (b : TileIndex [k,n]→Ext) :
    (model rnd plans).dotWithOptions (some .fp32) {allowTF32:=some Bool.false} (batch:=[]) a b =
      some (dotValues rnd (some .fp32) ⟨id,none,none,.real⟩ plans.dots [] a b none) := rfl

def bodyResult (rnd : Rounding) (plans : Plans) (p : Core.Parameters) (initial current : State Ext) (block : Nat) : State Ext :=
  let s1 := current.setReg "k" .nat [] (fun _ => block)
  let s2 := s1.setReg "x_sub" .real [p.blockRows,p.blockInner]
    (aValues rnd plans p initial block)
  let s3 := s2.setReg "y_sub" .real [p.blockInner,p.blockColumns]
    (bValues rnd plans p initial block)
  let s4 := s3.setReg "z" .real [p.blockRows,p.blockColumns]
    (accumulation rnd plans p initial (block+1))
  let s5 := s4.setReg "x_ptrs" .ptr [p.blockRows,p.blockInner]
    (fun i => (p.input,Core.aOffset p initial block i+p.blockInner*p.inputInner))
  s5.setReg "y_ptrs" .ptr [p.blockInner,p.blockColumns]
    (fun i => (p.weight,Core.bOffset p initial block i+p.blockInner*p.weightInner))

def bodyExecution (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (block : Nat)
    (h : RuntimeInvariant rnd plans p initial block current) :
    {after : State Ext //
      run (model rnd plans) (loopBody p)
        (current.setReg "k" .nat [] (fun _ => block)) = some after} := by
  have hm := h.metadata "m_size" p.rows (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hn := h.metadata "n_size" p.columns (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hk := h.metadata "k_size" p.innerSize (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hsx := h.metadata "stride_xk" p.inputInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hsy := h.metadata "stride_yk" p.weightInner (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  refine ⟨bodyResult rnd plans p initial current block,?_⟩
  simp [loopBody,loopStatement,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,
    ScalarArgument.integer,ScalarArgument.statement,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,
    ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,
    integralFloorDiv,integralMod,hm,hn,hk,hsx,hsy,h.aptrs,h.bptrs,h.offm,h.offn,h.rowMask,h.columnMask,h.offk,h.acc,h.memory,
    actual_dot,dotValues,
    bodyResult,accumulation,aValues,bValues,
    Broadcast.leftIndex,Broadcast.rightIndex,show (0.0 : ℝ)=0 by norm_num]
  simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
    aValues,bValues,Core.inner]
  rfl

#axiomsClean bodyExecution
theorem metadata_unchanged (rnd : Rounding) (plans : Plans) (p : Core.Parameters) (initial current : State Ext)
    (block : Nat) (name : RegName) (n : Nat)
    (member : (name,n) ∈ VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters p) :
    (bodyResult rnd plans p initial current block).regs .nat [] name = current.regs .nat [] name := by
  simp only [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters,List.mem_cons,List.not_mem_nil,or_false] at member
  rcases member with h | h | h | h | h | h | h | h | h
  all_goals cases h
  all_goals simp [bodyResult]

theorem bodyInvariant (rnd : Rounding) (plans : Plans) (p : Core.Parameters) (initial current : State Ext) (block : Nat)
    (h : RuntimeInvariant rnd plans p initial block current) :
    RuntimeInvariant rnd plans p initial (block+1) (bodyResult rnd plans p initial current block) := by
  constructor
  · simpa [bodyResult] using h.memory
  · simpa [bodyResult] using h.pids
  · intro name n member
    rw [metadata_unchanged rnd plans p initial current block name n member]
    exact h.metadata name n member
  all_goals simp [bodyResult,h.offm,h.offn,h.rowMask,h.columnMask,h.offk,h.cptrs,Core.aOffset,Core.bOffset,
    Nat.add_mul,Nat.add_assoc]
  all_goals funext i
  all_goals simp [Core.aOffset,Core.bOffset,Nat.add_mul,Nat.add_assoc]

#axiomsClean metadata_unchanged
#axiomsClean bodyInvariant

end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
