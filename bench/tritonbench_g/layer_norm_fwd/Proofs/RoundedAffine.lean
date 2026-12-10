import bench.tritonbench_g.layer_norm_fwd.Proofs.TypedAffineValues

namespace VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
open TypedSource
open VeriTile.Bench.Repairs.LayerNormFwd
open VeriTile.Triton FP.Structural FP.ProfiledRewrite
open VeriTile.Bench.TritonBenchG.LayerNormFwd
open VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.TypedSupport
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 10000
set_option linter.unusedSimpArgs false


/-- Affine consumes the actual stored mean/rstd registers without re-evaluating
the statistics under the affine phase's precision adapter. -/
def normalizedWith {α : Type} (A : Algebra α) (rms : Bool) (mean std x : α) : α :=
  defaultOp A .mul (if rms then x else defaultOp A .sub x mean) std

/-- The first affine output is read from its actual masked store. Later Y1
stores preserve it because the wrapper supplies distinct output allocations. -/
theorem affine_y_general {α : Type} [Inhabited α] (A : Algebra α)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat)
    (eps p : ℝ) (block : Nat) (hb : Random.ArangeSizeDomain block) (row : Nat)
    (s t : State α) (hs : Ready f r stride block row s)
    (v : Values α .real [block]) (hx : s.regs .real [block] "x"=some v)
    (std mean : α)
    (hstd : s.regs .real [] "rstd"=some (fun _ => std))
    (hm : f.rms=Bool.false → s.regs .real [] "mean"=some (fun _ => mean))
    (hysep : r.y ≠ r.y1)
    (ht : run (engine A) (affine f r stride M N eps p block hb) s=some t)
    (j : TileIndex [block]) (hj : j.1.val<N) :
    t.mem r.y (row*stride.y+j.1.val)=Cell.mk .real
      (affineValue A f.bias (normalizedWith A f.rms mean std (v j))
        (raw A s r.weight 0 N j.1.val) (raw A s r.bias 0 N j.1.val)) := by
  rcases hs with ⟨hrow,hcols,hy,hx1,hres,hresout,hy1,_⟩
  cases hrms : f.rms
  · have hmean := hm hrms
    cases hbias : f.bias <;> cases hw1 : f.w1 <;> cases hb1 : f.b1
    all_goals simp [affine,repaired,original,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
      run,step,store,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,ComputeDType.eraseDType,numeric,FP.Structural.bop,natLt,
      numericLt,numericEq,Region.cast,Random.i32ArangeSize,hcols,hy,hy1,hx,hstd,hmean,hrms,hbias,hw1,hb1] at ht
    all_goals subst t
    all_goals try rw [vector_frame r.y1 r.y _ _ _ _ _ _ (by simp [hysep])]
    all_goals try simp only [State.setReg_mem]
    all_goals rw [vector_readback _ _ _ _ _ _ j hj]
    all_goals simp [affineValue,normalizedWith,raw,TypedSource.cast,op,defaultOp,hrms,hbias,hj,ofFloat,toFloat]
    all_goals try rfl
  · cases hbias : f.bias <;> cases hw1 : f.w1 <;> cases hb1 : f.b1
    all_goals simp [affine,repaired,original,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
      run,step,store,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,ComputeDType.eraseDType,numeric,FP.Structural.bop,natLt,
      numericLt,numericEq,Region.cast,Random.i32ArangeSize,hcols,hy,hy1,hx,hstd,hrms,hbias,hw1,hb1] at ht
    all_goals subst t
    all_goals try rw [vector_frame r.y1 r.y _ _ _ _ _ _ (by simp [hysep])]
    all_goals try simp only [State.setReg_mem]
    all_goals rw [vector_readback _ _ _ _ _ _ j hj]
    all_goals simp [affineValue,normalizedWith,raw,TypedSource.cast,op,defaultOp,hrms,hbias,hj,ofFloat,toFloat]
    all_goals try rfl

/-- The optional second affine store uses its own weight and bias from the
incoming input memory, even though the first output has already been stored. -/
theorem affine_y1_general {α : Type} [Inhabited α] (A : Algebra α)
    (f : Flags) (r : Regions) (stride : Strides) (M N : Nat)
    (eps p : ℝ) (block : Nat) (hb : Random.ArangeSizeDomain block) (row : Nat)
    (s t : State α) (hs : Ready f r stride block row s)
    (v : Values α .real [block]) (hx : s.regs .real [block] "x"=some v)
    (std mean : α)
    (hstd : s.regs .real [] "rstd"=some (fun _ => std))
    (hm : f.rms=Bool.false → s.regs .real [] "mean"=some (fun _ => mean))
    (hsep : Domain.ReadWriteSeparated f r) (hw1 : f.w1=Bool.true)
    (ht : run (engine A) (affine f r stride M N eps p block hb) s=some t)
    (j : TileIndex [block]) (hj : j.1.val<N) :
    t.mem r.y1 (row*stride.y1+j.1.val)=Cell.mk .real
      (affineValue A f.b1 (normalizedWith A f.rms mean std (v j))
        (raw A s r.weight1 0 N j.1.val) (raw A s r.bias1 0 N j.1.val)) := by
  have hwsep : r.weight1 ≠ r.y :=
    hsep r.weight1 (by simp [Domain.readRegion,hw1]) r.y (by simp [Domain.writeRegion])
  have hbsep : f.b1=Bool.true → r.bias1 ≠ r.y := by
    intro hb1
    exact hsep r.bias1 (by simp [Domain.readRegion,hw1,hb1]) r.y (by simp [Domain.writeRegion])
  rcases hs with ⟨hrow,hcols,hy,hx1,hres,hresout,hy1,_⟩
  cases hrms : f.rms
  · have hmean := hm hrms
    cases hbias : f.bias <;> cases hb1 : f.b1
    all_goals simp [affine,repaired,original,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
      run,step,store,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,ComputeDType.eraseDType,numeric,FP.Structural.bop,natLt,
      numericLt,numericEq,Region.cast,Random.i32ArangeSize,hcols,hy,hy1,hx,hstd,hmean,hrms,hbias,hw1,hb1] at ht
    all_goals subst t
    all_goals rw [vector_readback _ _ _ _ _ _ j hj]
    all_goals simp [affineValue,normalizedWith,raw,TypedSource.cast,op,defaultOp,hrms,hb1,hj,ofFloat,toFloat]
    all_goals try rfl
    all_goals rw [vector_frame r.y r.weight1 _ _ _ _ _ _ (by simp [hwsep])]
    all_goals try rw [vector_frame r.y r.bias1 _ _ _ _ _ _ (by simp [hbsep hb1])]
    all_goals simp only [State.setReg_mem]
    all_goals rfl
  · cases hbias : f.bias <;> cases hb1 : f.b1
    all_goals simp [affine,repaired,original,ComputeKernel.surfaceBody,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawOriginal,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource.rawIndexCommuted,VeriTile.Bench.Repairs.LayerNormFwdSelectedSource._layer_norm_fwd_1pass_kernel_index_commutedKernel,
      run,step,store,FP.Structural.evalExpr,evalComputeOp,evalOp_unfold,
      Option.bind,ComputeDType.eraseDType,numeric,FP.Structural.bop,natLt,
      numericLt,numericEq,Region.cast,Random.i32ArangeSize,hcols,hy,hy1,hx,hstd,hrms,hbias,hw1,hb1] at ht
    all_goals subst t
    all_goals rw [vector_readback _ _ _ _ _ _ j hj]
    all_goals simp [affineValue,normalizedWith,raw,TypedSource.cast,op,defaultOp,hrms,hb1,hj,ofFloat,toFloat]
    all_goals try rfl
    all_goals rw [vector_frame r.y r.weight1 _ _ _ _ _ _ (by simp [hwsep])]
    all_goals try rw [vector_frame r.y r.bias1 _ _ _ _ _ _ (by simp [hbsep hb1])]
    all_goals simp only [State.setReg_mem]
    all_goals rfl

#axiomsClean affine_y_general
#axiomsClean affine_y1_general
end
end VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP
