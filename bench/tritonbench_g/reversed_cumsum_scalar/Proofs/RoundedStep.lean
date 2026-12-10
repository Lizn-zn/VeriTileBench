import bench.tritonbench_g.reversed_cumsum_scalar.FPEquiv
import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.FPStep
import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.Rewrite
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FPProgram
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend

/-- Actual loop executes from its source-defined row and carry registers. No
output layout/separation is assumed; the current memory is used at each load. -/
theorem iteration (r : Rounding) (plans : Plans) (h : Call) (c : Config)
    (row q : Nat) (s : State Ext) (acc : Ext)
    (hr : s.regs .int [] "i_bh"=some (fun _=>(row:Int)))
    (ha : s.regs .real [] "b_z"=some (fun _=>acc))
    (start : q*c.BT<h.T) :
    ∃ t, run (model r plans) (loopBody h c) (s.setReg "__rev_i_t" .int [] (fun _=> -(q:Int)))=some t ∧
      t.regs .int [] "i_bh"=some (fun _=>(row:Int)) ∧
      (∃ v, t.regs .real [] "b_z"=some (fun _=>v)) ∧ FPMemory.Frame h row s t := by
  -- Preserve all actual backend operations as opaque except the total scan callback
  have scan : ∀ p {shape} op ax dir xs, (model r plans).scan p (shape:=shape) op ax dir xs=some (scanValues r p plans.scans op ax dir xs) := by intros; rfl
  simp [loopBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,bind,pure,Option.pure_def,hr,ha,
    startOp,activeOp,timeOp,pointerOp,baseOp,inputLoadOp,loadOp,outputOp,storeOp,
    Op.tritonMod,Op.tritonDiv,Op.truncMod,Op.truncDiv,numeric,numericLt,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,scan,State.setReg,FP.Structural.store,State.masked_scatter_eq_filter,State.setReg_same,State.setReg_ne_name,ComputeDType.eraseDType]
  have scalar (f : TileIndex [] → Ext) : ∃ v, f = fun _=>v := ⟨f PUnit.unit,by funext x;cases x;rfl⟩
  refine ⟨scalar _,?_⟩
  · intro rg off outside
    symm
    apply State.scatter_frame
    by_cases same : rg=h.output
    · right
      intro i hi eq
      simp only [List.mem_filter,decide_eq_true_eq] at hi
      have hactive : i.1.val<h.T-q*c.BT := by
        have hh : (i.1.val:Int)<(h.T:Int)-(q:Int)*c.BT := hi.2
        rw [←Int.natCast_mul,←Int.natCast_sub (Nat.le_of_lt start)] at hh
        exact_mod_cast hh
      have timeLt := (Geometry.active_iff h c q i.1 start).mp hactive
      apply outside
      refine ⟨same,q*c.BT+i.1.val,timeLt,?_⟩
      rw [eq]
      have pos : ¬ (row:Int)<0 := by omega
      have lane : (i.1.val:Int)<(h.T:Int)-(q:Int)*c.BT := hi.2
      simp only [pos,if_false,lane,if_true,integralFloorDiv,Int.ofNat_lt]
      have remainder : (row:Int)-(h.H:Int)*((row/h.H:Nat):Int) = ((row%h.H:Nat):Int) := by
        have ee:=congrArg (fun n:Nat=>(n:Int)) (Nat.mod_add_div row h.H)
        simp only [Int.natCast_add,Int.natCast_mul] at ee
        omega
      simp only [Strides.address,Strides.base,←Int.natCast_ediv,←Int.natCast_mul,
        ←Int.natCast_add]
      have rem2 : (row:Int)-((h.H*(row/h.H):Nat):Int) = ((row%h.H:Nat):Int) := by
        simpa only [Int.natCast_mul] using remainder
      rw [rem2,←Int.natCast_mul,←Int.natCast_add,←Int.natCast_add,Int.toNat_natCast]
    · exact Or.inl same

#axiomsClean iteration
end
end VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
