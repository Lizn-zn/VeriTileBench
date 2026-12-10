import bench.tritonbench_g.softmax_triton1.Proofs.RoundedBindingGap
import bench.support.FP.Rounded.Representable
namespace VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

def model := RoundedKernelPair.backend
def actualOriginal (M : Algebra Ext)
    (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) (hB : 0 < B) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M
      (softmax_kernel out inp ib ob ir ic orow oc n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [FP.Structural.exec,softmax_kernel,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,bop,
    TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType]
  rfl

/-- The reciprocal source also succeeds independently of the numerical law. -/
def actualReciprocal (M : Algebra Ext)
    (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) (hB : 0 < B) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M
      (reciprocal_kernel out inp ib ob ir ic orow oc n B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [FP.Structural.exec,reciprocal_kernel,ComputeKernel.surfaceBody,run,step,
    evalExpr,evalComputeOp,evalOp_unfold,store,State.setReg,numeric,numericLt,numericLe,numericEq,natLt,bop,
    TileShape.axisDim,hB,Option.bind,Function.comp_def,ComputeDType.eraseDType]
  rfl

/-- Exact source arithmetic equality conditional on the guards at all actual
active divisions, not on an alternate hardware model or the public IO. -/
theorem conditional_memory (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) (hB : 0<B) (s : State Ext)
    (fa : ∀ i : TileIndex [B],i.1.val<n → guards r .finite (Rewrite.numeratorValue (model r plans) inp ib ir ic n B s i))
    (fb : guards r .finite (Rewrite.denominatorValue (model r plans) inp ib ir ic n B s))
    (nz : guards r .nonzero (Rewrite.denominatorValue (model r plans) inp ib ir ic n B s)) :
    (actualOriginal (model r plans) out inp ib ob ir ic orow oc n B hB s).val.mem =
    (actualReciprocal (model r plans) out inp ib ob ir ic orow oc n B hB s).val.mem := by
  let M:=model r plans
  have values (i : TileIndex [B]) (hi : i.1.val < n) :
      M.binary (some .fp32) .real .div (Rewrite.numeratorValue M inp ib ir ic n B s i)
        (Rewrite.denominatorValue M inp ib ir ic n B s) =
      M.binary (some .fp32) .real .mul (Rewrite.numeratorValue M inp ib ir ic n B s i)
        (M.binary (some .fp32) .real .div (M.literal (some .fp32) .real 1)
          (Rewrite.denominatorValue M inp ib ir ic n B s)) :=
    rewrite_at r plans ok _ _ (fa i hi) fb nz
  simp only [actualOriginal, actualReciprocal, bop, Broadcast.leftIndex,
    Broadcast.rightIndex, decide_eq_true_eq,
    VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
    State.setReg_mem]
  congr 1
  funext mem i
  by_cases hi : i.1.val < n
  · simp only [hi, ↓reduceIte]
    have eq := values i hi
    simp only [M,Rewrite.numeratorValue, Rewrite.denominatorValue, hi, ↓reduceIte] at eq
    exact congrArg (fun value => fun r o =>
      if r = out ∧ o = ob+s.pids 0*orow+i.1.val*oc
      then Cell.mk .real value else mem r o) eq
  · simp only [hi, ↓reduceIte]

#axiomsClean conditional_memory
end
end VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP
