import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.RoundedStep
namespace VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

theorem address_eq (strides : Strides) (H row q BT t : Nat) :
    Int.toNat ((if (row:Int)<0 then -(integralFloorDiv (α:=Ext) .int (-(row:Int)) (H:Int) * (strides.batch:Int))
      else integralFloorDiv (α:=Ext) .int (row:Int) (H:Int) * (strides.batch:Int)) +
        ((row:Int)-(if (row:Int)<0 then -((H:Int)*integralFloorDiv (α:=Ext) .int (-(row:Int)) (H:Int))
          else (H:Int)*integralFloorDiv (α:=Ext) .int (row:Int) (H:Int)))*(strides.head:Int)+
      ((q:Int)*(BT:Int)+(t:Int))*(strides.time:Int)) =
      strides.address H row (q*BT+t) := by
  have pos : ¬ (row:Int)<0 := by omega
  have remainder : (row:Int)-(H:Int)*((row/H:Nat):Int) = ((row%H:Nat):Int) := by
    have ee:=congrArg (fun n:Nat=>(n:Int)) (Nat.mod_add_div row H)
    simp only [Int.natCast_add,Int.natCast_mul] at ee
    omega
  simp only [pos,if_false,integralFloorDiv,Strides.address,Strides.base,←Int.natCast_ediv,remainder,
    ←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast]
  have rem2 : (row:Int)-((H*(row/H):Nat):Int) = ((row%H:Nat):Int) := by
    simpa only [Int.natCast_mul] using remainder
  rw [rem2,←Int.natCast_mul,←Int.natCast_add,←Int.natCast_add,Int.toNat_natCast]

theorem iteration_safe (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row q : Nat) (s : State Ext) (acc : Ext)
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (ha : s.regs .real [] "b_z"=some (fun _=>acc))
    (start : q*c.BT<h.T) (bounds : RegionBounds)
    (read : ∀ t, t<h.T → h.inputStrides.address h.H row t<bounds h.input)
    (write : ∀ t,t<h.T → h.outputStrides.address h.H row t<bounds h.output) :
    Safety.traceSafeList (model r plans) bounds (loopBody h c) (s.setReg "__rev_i_t" .int [] (fun _=> -(q:Int))) := by
  have scan : ∀ p {shape} op ax dir xs, (model r plans).scan p (shape:=shape) op ax dir xs=some (scanValues r p plans.scans op ax dir xs) := by intros; rfl
  simp [loopBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,Safety.precisionContext,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,bind,pure,Option.pure_def,hr,ha,
    startOp,activeOp,timeOp,pointerOp,baseOp,inputLoadOp,loadOp,outputOp,storeOp,
    Op.tritonMod,Op.tritonDiv,Op.truncMod,Op.truncDiv,numeric,numericLt,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,scan,State.setReg,FP.Structural.store,State.masked_scatter_eq_filter,
    State.setReg_same,State.setReg_ne_name,ComputeDType.eraseDType]
  constructor
  · intro j hj
    have hl : (j.val:Int)<(h.T:Int)-(q:Int)*c.BT := hj
    have htime : q*c.BT+j.val<h.T := by
      rw [←Int.natCast_mul,←Int.natCast_sub (Nat.le_of_lt start)] at hl
      have hh : j.val<h.T-q*c.BT := by exact_mod_cast hl
      omega
    simp only [hj,if_true]
    rw [address_eq]
    exact read _ htime
  · intro j hj
    have hl : (j.val:Int)<(h.T:Int)-(q:Int)*c.BT := hj
    have htime : q*c.BT+j.val<h.T := by
      rw [←Int.natCast_mul,←Int.natCast_sub (Nat.le_of_lt start)] at hl
      have hh : j.val<h.T-q*c.BT := by exact_mod_cast hl
      omega
    simp only [hj,if_true]
    rw [address_eq]
    exact write _ htime

#axiomsClean iteration_safe
end
end VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
