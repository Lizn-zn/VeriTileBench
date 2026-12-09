import bench.tritonbench_g.rbe_triton_transform.FPEquiv
import bench.tritonbench_g.rbe_triton_transform.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.ScheduleWrites
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.RbeTritonTransform.Actual
open VeriTile.Triton FP.Structural Selected
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem complete {α : Type} [Inhabited α] (M : Algebra α) (p : Source.Parameters) (s : State α) :
    ∃ t, exec M (source p) s=some t ∧
      t.mem=(Source.written M p s).mem := by
  refine ⟨(execution M p s).val,(execution M p s).property,?_⟩
  simp +contextual [execution,Source.written,Source.halfScatter,
    VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy.masked_scatter_memory,
    Source.value,Source.component,Source.phase,Source.active,Source.inputOffset,
    Source.outputOffset,Source.row,Source.column,Source.parts,
    VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy.masked_scatter_regs,
    FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast,
    integralFloorDiv,integralMod,and_assoc,and_left_comm,and_comm]
  simp only [← Int.natCast_ediv,← Int.natCast_emod,← Int.natCast_mul,← Int.natCast_add,
    SignedIndex.twice_nat,SignedIndex.one_add_nat,SignedIndex.mod128_nat,
    SignedIndex.mod128_nat_pulled,SignedIndex.emod128_nat,
    Int.toNat_natCast,SignedIndex.nat_not_negative,↓reduceIte,
    SignedIndex.mod_nat,SignedIndex.mod_nat_pulled,SignedIndex.lt_nat]

#axiomsClean complete
end
end VeriTile.Bench.Repairs.RbeTritonTransform.Actual
