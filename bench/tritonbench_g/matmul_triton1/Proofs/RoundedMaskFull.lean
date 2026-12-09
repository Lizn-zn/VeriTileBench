import bench.tritonbench_g.matmul_triton1.Proofs.RoundedMaskBody
namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
open VeriTile Triton FP.Structural RoundedExt Revision001
open MaskRuntime (prelude loopBody loopStatement epilogue source_decomposition loopStatement_eq)
open VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy (masked_scatter_memory masked_readback_active)
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem dynamicLoop (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (block : Nat) (h : RuntimeInvariant rnd plans p initial block current) :
    step (model rnd plans) (loopStatement p) current =
      FP.Structural.range (model rnd plans) "k" 0
        (Core.steps p) 1 (loopBody p) current := by
  have hk := h.metadata "k_size" p.innerSize (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  rw [loopStatement_eq]
  simp [step,evalOp_unfold,numeric,bop,Option.bind,Core.steps,Core.inner,hk]

theorem loopExecution (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (block : Nat) (hk : block ≤ Core.steps p)
    (h : RuntimeInvariant rnd plans p initial block current) :
    ∃ final, FP.Structural.range (model rnd plans) "k" block
        (Core.steps p) 1 (loopBody p) current = some final ∧
      RuntimeInvariant rnd plans p initial (Core.steps p) final := by
  have aux : ∀ fuel block (current : State Ext), Core.steps p-block=fuel → block≤Core.steps p →
      RuntimeInvariant rnd plans p initial block current →
      ∃ final, FP.Structural.range (model rnd plans) "k" block
          (Core.steps p) 1 (loopBody p) current=some final ∧
        RuntimeInvariant rnd plans p initial (Core.steps p) final := by
    intro fuel
    induction fuel using Nat.strong_induction_on with
    | h fuel ih =>
      intro block current he hk h
      by_cases hb : block < Core.steps p
      · let next := bodyExecution rnd plans p initial current block h
        obtain ⟨final,hr,hf⟩ := ih (Core.steps p-(block+1)) (by omega) (block+1) next.val rfl
          (by omega) (bodyInvariant rnd plans p initial current block h)
        refine ⟨final,?_,hf⟩
        rw [FP.Structural.range,if_neg (by decide),if_pos hb,next.property]
        exact hr
      · have hb : block=Core.steps p := by omega
        subst block
        refine ⟨current,?_,h⟩
        rw [FP.Structural.range,if_neg (by decide),if_neg (by omega)]
  exact aux _ block current rfl hk h

#axiomsClean dynamicLoop
#axiomsClean loopExecution
def epilogueExecution (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (h : RuntimeInvariant rnd plans p initial (Core.steps p) current) :
    {after : State Ext // run (model rnd plans) (epilogue p) current=some after} := by
  have hm := h.metadata "m_size" p.rows (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  have hn := h.metadata "n_size" p.columns (by simp [VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters])
  refine ⟨?_,?_⟩
  swap
  simp [epilogue,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,VeriTile.Bench.Repairs.MatmulTriton1.Kernel.arguments,
    VeriTile.Bench.Repairs.MatmulTriton1.Kernel.matmul_kernel_mask_hoistedKernel,ComputeKernel.surfaceBody,ComputeKernel.withScalarArguments,
    ScalarArgument.integer,ScalarArgument.statement,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,
    ofFloat,toFloat,FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,
    hm,hn,h.offm,h.offn,h.rowMask,h.columnMask,h.cptrs,h.acc]
  rfl

theorem epilogueMemory (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial current : State Ext) (h : RuntimeInvariant rnd plans p initial (Core.steps p) current) :
    (epilogueExecution rnd plans p initial current h).val.mem =
      (written rnd plans p initial).mem := by
  simp [epilogueExecution,written,masked_scatter_memory,h.memory,Core.active,Core.cOffset,
    FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex]

theorem source_execution_memory (rnd : Rounding) (plans : Plans) (p : Core.Parameters)
    (initial : State Ext)
    (small : ∀ name n, (name,n) ∈ VeriTile.Bench.Repairs.MatmulTriton1.Kernel.scalarParameters p → n < 2^64)
    (pidSmall : initial.pids 0 < 2^64)
    (bmSmall : p.blockRows ≤ 2^64) (bnSmall : p.blockColumns ≤ 2^64)
    (bkSmall : p.blockInner ≤ 2^64) :
    ∃ final, FP.Structural.exec (model rnd plans)
        (VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted p) initial = some final ∧
      final.mem = (written rnd plans p initial).mem := by
  inline_lets =>
    let start := preludeExecution rnd plans p initial
    have startInvariant := preludeInvariant rnd plans p initial small pidSmall bmSmall bnSmall bkSmall
    obtain ⟨middle,hm,hi⟩ := loopExecution rnd plans p initial start.val 0 (by omega) startInvariant
    let finish := epilogueExecution rnd plans p initial middle hi
    refine ⟨finish.val,?_,epilogueMemory rnd plans p initial middle hi⟩
    change run _ (VeriTile.Bench.Repairs.MatmulTriton1.Kernel.maskHoisted p).surfaceBody initial = some finish.val
    rw [source_decomposition,run_append,start.property]
    simp only [Option.bind_some,run,dynamicLoop rnd plans p initial start.val 0 startInvariant,hm]
    exact finish.property

#axiomsClean epilogueExecution
#axiomsClean epilogueMemory
#axiomsClean source_execution_memory

end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP.ActualMask
