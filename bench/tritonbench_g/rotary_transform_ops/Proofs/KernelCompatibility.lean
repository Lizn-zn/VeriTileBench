import bench.tritonbench_g.rotary_transform_ops.Proofs.KernelEndpoints

/-! Kernel-only public mathematical endpoints. The complete typed quotation
executes from arbitrary Real inputs and original signed metadata. Every
logical output coordinate satisfies the independent rotation formula, with a
complete tagged-memory frame. The ordinary suffix-copy state is an entry
invariant; allocator and returned-Tensor semantics remain historical. -/
namespace VeriTile.Bench.Repairs.RotaryTransformOps
open VeriTile.Triton FP.Structural
noncomputable section

alias rotary_transform_ops_correct_real := VeriTile.Bench.Repairs.RotaryTransformOps.KernelEndpoints.real
abbrev rotary_transform_ops_reference := realFormula
abbrev rotary_transform_ops_grid_order := @TypedGrid.complete_order
abbrev rotary_transform_ops_output_coverage := KernelEndpoints.every_token

#axiomsClean rotary_transform_ops_correct_real
#axiomsClean rotary_transform_ops_grid_order
#specNonCircular rotary_transform_ops_reference avoiding
  [FP.Structural.exec,TypedGrid.run,ProgramModel.result,source,sourcePair,pairValues]
#auditModuleAxioms
end
end VeriTile.Bench.Repairs.RotaryTransformOps


/-! Kernel-only exact raw-FP32 output under the explicitly selected primitive
and compiler graph. All bit patterns are retained. The four primitive
callbacks and fixed default FMA pattern are model boundaries, with no
whole-output equality, numerical experiment, or deferred scalar equation as
a premise of this public endpoint. -/
namespace VeriTile.Bench.Repairs.RotaryTransformOps
open VeriTile.Triton FP.Structural
noncomputable section

alias rotary_transform_ops_kernel_fp32 := VeriTile.Bench.Repairs.RotaryTransformOps.KernelEndpoints.native
abbrev rotary_transform_ops_native_reference := nativeFormula
abbrev rotary_transform_ops_native_graph := Native.source_graph_lowering
abbrev rotary_transform_ops_padded_integer := KernelIndex.padded_coefficient
abbrev rotary_transform_ops_native_coverage := KernelEndpoints.every_token

#axiomsClean rotary_transform_ops_kernel_fp32
#axiomsClean rotary_transform_ops_native_graph
#specNonCircular rotary_transform_ops_native_reference avoiding
  [FP.Structural.exec,TypedGrid.run,ProgramModel.result,Native.graph,Native.pairWord,Native.ops]
#auditModuleAxioms
end
end VeriTile.Bench.Repairs.RotaryTransformOps
