import bench.tritonbench_g.fast_layernorm.Proofs.RoundedAffineCandidate
import VeriTile.Triton.Float.StructuralSafety
namespace VeriTile.Bench.Repairs.FastLayernorm.RoundedFP.AffineCandidateSafety
open VeriTile Triton FP.Structural RoundedExt Safety
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

open AffineCandidate in
theorem affine_iteration (r : Rounding) (plans : Plans) (rows N wc bc pid row : Nat) (bias : Bool)
    (u : State Ext) (a b : Values Ext .real [128]) (bounds : RegionName → Nat)
    (hc : u.regs .int [128] "columns"=some (columns pid))
    (hm : u.regs .bool [128] "active"=some (mask N pid))
    (ha : u.regs .real [128] "dw"=some a) (hb : u.regs .real [128] "dbias"=some b)
    (nc : u.regs .int [] "n_cols"=some (fun _=>(N : Int)))
    (hx : ∀ j : Fin 128,pid*128+j.val<N → row*N+(pid*128+j.val)<bounds "x")
    (hdy : ∀ j : Fin 128,pid*128+j.val<N → row*N+(pid*128+j.val)<bounds "dy")
    (hr : row<bounds "r") (hmu : row<bounds "mu") :
    traceSafeList (RoundedKernelPair.backend r plans) bounds (body rows N wc bc bias)
      (u.setReg "row" .int [] (fun _ => (row : Int))) := by
  simp [body,kernel,affineDirectOffsets,layernorm_affine_backward_direct_offsetsKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ComputeKernel.surfaceBody,
    traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
    safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    ComputeDType.eraseDType,
    numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,
    columns,mask,hc,hm,ha,hb,nc,hr,hmu,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex]
  constructor
  · intro j hj; simpa [hj] using hdy j hj
  · intro j hj; simpa [hj] using hx j hj

open AffineCandidate in
theorem affine_range (r : Rounding) (plans : Plans) (rows N wc bc pid : Nat) (bias : Bool)
    (initial : State Ext) (initialN : initial.regs .int [] "n_cols"=some (fun _=>(N : Int)))
    (n : Nat) (u : State Ext) (inv : Holds r plans rows N pid initial n u)
    (bounds : RegionName → Nat)
    (hx : ∀ row,row<rows → ∀ j : Fin 128,pid*128+j.val<N → row*N+(pid*128+j.val)<bounds "x")
    (hdy : ∀ row,row<rows → ∀ j : Fin 128,pid*128+j.val<N → row*N+(pid*128+j.val)<bounds "dy")
    (hr : ∀ row,row<rows → row<bounds "r") (hm : ∀ row,row<rows → row<bounds "mu") :
    rangeIntSafe (RoundedKernelPair.backend r plans) bounds "row" (n : Int) (rows : Int) 1 (body rows N wc bc bias) u := by
  rw [rangeIntSafe_unfold]
  simp only [one_ne_zero,if_false]
  by_cases hn : n<rows
  · rw [if_pos (show (n : Int)<(rows : Int) by exact_mod_cast hn)]
    have nc := (inv.args "n_cols" (by simp)).trans initialN
    refine ⟨affine_iteration r plans rows N wc bc pid n bias u _ _ bounds
      inv.col inv.mask inv.dw inv.db nc (hx n hn) (hdy n hn) (hr n hn) (hm n hn),?_⟩
    obtain ⟨v,he,hmem,hcol,hmask,ha,hb,hargs,hcounter⟩ := iteration r plans rows N wc bc pid n bias u
      (fun i => (carry r plans N pid initial n i).1) (fun i => (carry r plans N pid initial n i).2)
      inv.col inv.mask inv.dw inv.db nc
    rw [he]
    have changeCarry : next r plans N pid n u
        (fun i => (carry r plans N pid initial n i).1) (fun i => (carry r plans N pid initial n i).2)=
        carry r plans N pid initial (n+1) := by
      funext i
      simp [next,carry,KernelReference.affineCarry,raw,saved,inv.mem]
    have nextInv : Holds r plans rows N pid initial (n+1) v :=
      ⟨Nat.succ_le_of_lt hn,hcol,hmask,by rw [changeCarry] at ha; exact ha,
        by rw [changeCarry] at hb; exact hb,hmem.trans inv.mem,
        fun name member=>(hargs name member).trans (inv.args name member),hcounter⟩
    simpa only [Int.natCast_add,Int.natCast_one] using
      affine_range r plans rows N wc bc pid bias initial initialN (n+1) v nextInv bounds hx hdy hr hm
  · simp [show ¬(n : Int)<(rows : Int) by exact_mod_cast hn]
termination_by rows-n

open AffineCandidate in
theorem affine_tail (r : Rounding) (plans : Plans) (rows N wc bc pid : Nat) (bias : Bool)
    (initial u : State Ext) (inv : Holds r plans rows N pid initial rows u)
    (bounds : RegionName → Nat)
    (weight : initial.regs .int [] "weight_count"=some (fun _=>(wc : Int)))
    (biasCount : initial.regs .int [] "bias_count"=some (fun _=>(bc : Int)))
    (hw : ∀ j : Fin 128,pid*128+j.val<wc → pid*128+j.val<bounds "dw")
    (hb : bias=Bool.true → ∀ j : Fin 128,pid*128+j.val<bc → pid*128+j.val<bounds "db") :
    traceSafeList (RoundedKernelPair.backend r plans) bounds (tail rows N wc bc bias) u := by
  have weightRead := (inv.args "weight_count" (by simp)).trans weight
  have biasRead := (inv.args "bias_count" (by simp)).trans biasCount
  cases bias
  all_goals
    simp [tail,kernel,affineDirectOffsets,layernorm_affine_backward_direct_offsetsKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      ComputeDType.eraseDType,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,
      FP.Structural.store,inv.col,inv.dw,inv.db,weightRead,biasRead,columns,
      ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex]
  · exact hw
  · exact ⟨hw,hb rfl⟩

open AffineCandidate in
theorem affine (r : Rounding) (plans : Plans) (rows N wc bc : Nat) (bias : Bool)
    (u : State Ext) (bounds : RegionName → Nat)
    (hx : ∀ row,row<rows → ∀ j : Fin 128,u.pids 0*128+j.val<N → row*N+(u.pids 0*128+j.val)<bounds "x")
    (hdy : ∀ row,row<rows → ∀ j : Fin 128,u.pids 0*128+j.val<N → row*N+(u.pids 0*128+j.val)<bounds "dy")
    (hr : ∀ row,row<rows → row<bounds "r") (hm : ∀ row,row<rows → row<bounds "mu")
    (hw : ∀ j : Fin 128,u.pids 0*128+j.val<wc → u.pids 0*128+j.val<bounds "dw")
    (hb : bias=Bool.true → ∀ j : Fin 128,u.pids 0*128+j.val<bc → u.pids 0*128+j.val<bounds "db") :
    TraceSafe (RoundedKernelPair.backend r plans) bounds (kernel rows N wc bc bias) u := by
  obtain ⟨first,hfirst,initialized⟩ := prefix_executes r plans rows N wc bc bias u
  have nc : (arguments rows N wc bc u).regs .int [] "n_cols"=some (fun _=>(N : Int)) := by
    simp [arguments,State.setReg]
  have weight : (arguments rows N wc bc u).regs .int [] "weight_count"=some (fun _=>(wc : Int)) := by
    simp [arguments,State.setReg]
  have biasCount : (arguments rows N wc bc u).regs .int [] "bias_count"=some (fun _=>(bc : Int)) := by
    simp [arguments,State.setReg]
  have hrows : first.regs .int [] "n_rows"=some (fun _=>(rows : Int)) := by
    rw [initialized.args "n_rows" (by simp)]
    simp [arguments,State.setReg]
  have hrow : first.regs .int [] "row"=some (fun _=>0) := by
    conv_lhs => rw [← initialized.counter]
    exact State.setReg_same _ _ _ _ _
  unfold TraceSafe
  rw [source_body,List.append_assoc,traceSafeList_append]
  refine ⟨?_,?_⟩
  · simp [prefixCode,kernel,affineDirectOffsets,layernorm_affine_backward_direct_offsetsKernel,ComputeKernel.withScalarArguments,
      ScalarArgument.statement,ScalarArgument.integer,ComputeKernel.surfaceBody,
      traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,safeOp_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,natLt,numericLt,State.setReg]
  · intro ready he
    rw [hfirst] at he
    cases he
    rw [traceSafeList_append]
    refine ⟨?_,?_⟩
    · rw [traceSafeList_unfold]
      refine ⟨?_,?_⟩
      · simpa only [stepSafe_unfold,safeOp_unfold,evalOp_unfold,hrows,hrow,
          bind,pure,Option.bind,Option.pure_def,Int.ofNat_eq_natCast,Int.toNat_natCast,and_self,true_and] using
          affine_range r plans rows N wc bc (u.pids 0) bias (arguments rows N wc bc u) nc
            0 first initialized bounds hx hdy hr hm
      · cases step (RoundedKernelPair.backend r plans) (.forRangeInt "row" (.ref .int [] "row")
          (.ref .int [] "n_rows") (.castIntToNat (.castNatToInt (.constNat 1)))
          (body rows N wc bc bias)) first <;> simp only [traceSafeList_nil]
    · intro loopState ran
      obtain ⟨v,he,inv,_⟩ := loop_executes r plans rows N wc bc (u.pids 0) bias
        (arguments rows N wc bc u) nc 0 first initialized
      simp only [run,step,evalOp_unfold,hrows,hrow,bind,pure,Option.bind,Option.pure_def,Int.ofNat_eq_natCast,Int.toNat_natCast] at ran
      norm_num only at he
      rw [he] at ran
      simp only at ran
      cases ran
      exact affine_tail r plans rows N wc bc (u.pids 0) bias
        (arguments rows N wc bc u) loopState inv bounds weight biasCount hw hb

#axiomsClean affine
end
end VeriTile.Bench.Repairs.FastLayernorm.RoundedFP.AffineCandidateSafety
