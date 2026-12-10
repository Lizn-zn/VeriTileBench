import bench.tritonbench_g.token_softmax_llama.FPEquiv
import bench.tritonbench_g.token_softmax_bloom.FPEquiv
import bench.tritonbench_g.token_softmax_bloom.Proofs.KernelRewrite
import VeriTile.Triton.Float.StructuralSafety

/-! Actual signed metadata-address source pair, including failure behavior and TraceSafe. -/

namespace VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedPair
open VeriTile Triton FP.Structural Strided
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

def indexOp (p : Parameters) (v : Bool) : Op .nat [] :=
  .castIntToNat (if v then .mul .int .nil (.castNatToInt (.constNat p.lengthStride)) (.ref .int [] "cur_batch")
    else .mul .int .nil (.ref .int [] "cur_batch") (.castNatToInt (.constNat p.lengthStride)))

def lengthStmt (p : Parameters) (v : Bool) : ComputeStmt :=
  .assign .int [] "cur_batch_seq_len" (.alg (.load .int (.region p.length (indexOp p v)) .none))

theorem index_eq (M : Algebra α) (p : Parameters) (s : State α) (pr : Option ComputeDType) :
    evalOp M pr (indexOp p Bool.false) s=evalOp M pr (indexOp p Bool.true) s := by
  have product :
      evalOp M pr (.mul .int .nil (.ref .int [] "cur_batch") (.castNatToInt (.constNat p.lengthStride))) s =
      evalOp M pr (.mul .int .nil (.castNatToInt (.constNat p.lengthStride)) (.ref .int [] "cur_batch")) s := by
    change (s.regs .int [] "cur_batch" >>= fun x =>
        some (bop Int.mul .nil x (fun _ => (p.lengthStride : Int)))) =
      (s.regs .int [] "cur_batch" >>= fun x =>
        some (bop Int.mul .nil (fun _ => (p.lengthStride : Int)) x))
    cases s.regs .int [] "cur_batch" with
    | none => rfl
    | some x =>
      apply congrArg some
      funext i
      exact Int.mul_comm _ _
  change (evalOp M pr (.mul .int .nil (.ref .int [] "cur_batch") (.castNatToInt (.constNat p.lengthStride))) s >>= fun y =>
      some (fun i => (y i).toNat)) =
    (evalOp M pr (.mul .int .nil (.castNatToInt (.constNat p.lengthStride)) (.ref .int [] "cur_batch")) s >>= fun y =>
      some (fun i => (y i).toNat))
  rw [product]

theorem step_eq (M : Algebra α) (p : Parameters) (s : State α) :
    step M (lengthStmt p Bool.false) s=step M (lengthStmt p Bool.true) s := by
  cases h : s.regs .int [] "cur_batch" <;>
    simp [lengthStmt,indexOp,step,evalExpr,evalOp_unfold,h,Option.bind,numeric,bop,Int.mul_comm,Broadcast.leftIndex,Broadcast.rightIndex]

theorem safe_eq (M : Algebra α) (p : Parameters) (bounds : RegionName→Nat) (s : State α) :
    Safety.stepSafe M bounds (lengthStmt p Bool.false) s ↔ Safety.stepSafe M bounds (lengthStmt p Bool.true) s := by
  cases h : s.regs .int [] "cur_batch" <;>
    simp [lengthStmt,indexOp,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,
      Safety.safeAddress_unfold,Safety.addressSafe_unfold,evalOp_unfold,h,Option.bind,numeric,bop,Int.mul_comm,Broadcast.leftIndex,Broadcast.rightIndex]

theorem split_code (p : Parameters) (v : Bool) :
    (if v then KernelSource.candidateKernel p else kernel .fp32 p).surfaceBody =
    (kernel .fp32 p).surfaceBody.take 3 ++ [lengthStmt p v] ++ (kernel .fp32 p).surfaceBody.drop 4 := by
  rcases p with ⟨x,o,st,len,ss,ls,xh,xt,oh,ot,w⟩
  cases v <;> rfl

theorem congr (M : Algebra α) (p : Parameters) (s : State α) :
    FP.Structural.exec M (kernel .fp32 p) s=FP.Structural.exec M (KernelSource.candidateKernel p) s ∧
    ∀ bounds, TraceSafe M bounds (kernel .fp32 p) s ↔ TraceSafe M bounds (KernelSource.candidateKernel p) s := by
  let before := (kernel .fp32 p).surfaceBody.take 3
  let after := (kernel .fp32 p).surfaceBody.drop 4
  have hl : (kernel .fp32 p).surfaceBody=before++[lengthStmt p Bool.false]++after := split_code p Bool.false
  have hr : (KernelSource.candidateKernel p).surfaceBody=before++[lengthStmt p Bool.true]++after := split_code p Bool.true
  constructor
  · change run M (kernel .fp32 p).surfaceBody s=run M (KernelSource.candidateKernel p).surfaceBody s
    rw [hl,hr,List.append_assoc,List.append_assoc,run_append,run_append]
    congr 1
    funext t
    simp only [List.singleton_append,run,step_eq]
  · intro bounds
    unfold TraceSafe
    rw [hl,hr,List.append_assoc,List.append_assoc,Safety.traceSafeList_append,Safety.traceSafeList_append]
    apply and_congr_right
    intro _
    apply forall_congr'
    intro t
    apply imp_congr_right
    intro _
    simp only [List.singleton_append,Safety.traceSafeList_cons,safe_eq,step_eq]

#axiomsClean congr
end
end VeriTile.Bench.Repairs.TokenSoftmaxLlama.RoundedPair
