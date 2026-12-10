import bench.tritonbench_g.layer_norm_fwd.FPEquiv
import bench.tritonbench_g.layer_norm_fwd.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FP.ProfiledRewrite
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.TypedSource
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def cmp (r : Rounding) (plans : Plans) : Comparisons (model r plans) := ⟨fun _ _=>Ext.lt,fun _ _=>rfl⟩

private theorem compare_slot (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : FloatDType) :
    (model r plans).compareLt p d = some Ext.lt := rfl

theorem prefix_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (stagePrefix f reg stride M N eps p block hb) s =
      run (engine (model r plans)) (stagePrefix f reg stride M N eps p block hb) s := by
  cases res : f.residual <;> cases resout : f.residualOut <;> cases x1 : f.x1 <;> cases w1 : f.w1
  all_goals simp [stagePrefix,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    engine,Algebra.withDefaultPrecision,resolvePrecision,res,resout,x1,w1,Rounding.round_none_zero,compare_slot]

theorem norm_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (normalization f reg stride M N eps p block hb) s =
      run (engine (model r plans)) (normalization f reg stride M N eps p block hb) s := by
  cases hrms : f.rms
  all_goals simp [normalization,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,store,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    engine,Algebra.withDefaultPrecision,resolvePrecision,hrms,Rounding.round_none_zero,compare_slot]

theorem first_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (firstStream f reg stride M N eps p block hb) s =
      run (engine (model r plans)) (firstStream f reg stride M N eps p block hb) s := by
  cases hsc : f.rowscale <;> cases hd : f.dropout <;> cases hm : f.dropoutMask
  all_goals simp [firstStream,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,store,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    engine,Algebra.withDefaultPrecision,resolvePrecision,hsc,hd,hm,Rounding.round_none_zero,compare_slot]


theorem second_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (secondInput f reg stride M N eps p block hb) s =
      run (engine (model r plans)) (secondInput f reg stride M N eps p block hb) s := by
  cases hx : f.x1 <;> cases hsc : f.rowscale <;> cases hd : f.dropout <;> cases hm : f.dropoutMask
  all_goals simp [secondInput,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,store,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    engine,Algebra.withDefaultPrecision,resolvePrecision,hx,hsc,hd,hm,Rounding.round_none_zero,compare_slot]


theorem residual_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (residual f reg stride M N eps p block hb) s =
      run (engine (model r plans)) (residual f reg stride M N eps p block hb) s := by
  cases hr : f.residual <;> cases ho : f.residualOut
  all_goals simp [TypedSource.residual,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,store,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    engine,Algebra.withDefaultPrecision,resolvePrecision,hr,ho,Rounding.round_none_zero,compare_slot]



def affineModel (r : Rounding) (plans : Plans) : Algebra Ext :=
  { model r plans with binary := fun _ d op x y => (model r plans).binary none d op x y }

theorem affine_run (r : Rounding) (plans : Plans)
    (f : Flags) (reg : Regions) (stride : Strides) (M N : Nat) (eps p : ℝ) (block : Nat)
    (hb : Random.ArangeSizeDomain block) (s : State Ext) :
    run (model r plans) (affine f reg stride M N eps p block hb) s =
      run (engine (affineModel r plans)) (affine f reg stride M N eps p block hb) s := by
  cases hrms : f.rms <;> cases hbias : f.bias <;> cases hw : f.w1 <;> cases hb : f.b1
  all_goals simp [affine,repaired,VeriTile.Bench.TritonBenchG.LayerNormFwd.original,ComputeKernel.surfaceBody,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,
    VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
    run,step,store,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,numeric,
    integralMod,FP.Structural.bop,natLt,numericLt,numericEq,Region.cast,Random.i32ArangeSize,
    affineModel,engine,Algebra.withDefaultPrecision,resolvePrecision,hrms,hbias,hw,hb,Rounding.round_none_zero,compare_slot]


#axiomsClean prefix_run
#axiomsClean norm_run
#axiomsClean first_run
#axiomsClean second_run
#axiomsClean residual_run
#axiomsClean affine_run
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
