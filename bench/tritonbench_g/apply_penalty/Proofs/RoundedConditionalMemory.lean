import bench.tritonbench_g.apply_penalty.FPEquiv
import bench.support.FP.Rounded.Representable
namespace VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Rewrite
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 8000000

def model := RoundedKernelPair.backend

def actualOriginal (M : Algebra Ext)
    (lt : Ext → Ext → Bool) (hlt : ∀ p d, M.compareLt p d = some lt)
    (stride B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (originalSource stride B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource, _fwd_kernel_apply_penalty_repairedKernel, callSignature, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, ComputeDType.eraseDType, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, hlt]
  rfl

def actualReciprocal (M : Algebra Ext)
    (lt : Ext → Ext → Bool) (hlt : ∀ p d, M.compareLt p d = some lt)
    (stride B : Nat) (s : State Ext) :
    {t : State Ext // FP.Structural.exec M (reciprocalSource stride B) s = some t} := by
  refine ⟨?_, ?_⟩
  swap
  simp [reciprocalSource, _fwd_kernel_apply_penalty_reciprocalKernel, callSignature, FP.Structural.exec, run, step, evalExpr,
    evalComputeOp, evalOp_unfold, ComputeDType.eraseDType, Option.bind, numeric, numericLt, natLt, bop,
    store, Region.cast, hlt]
  rfl


theorem conditional_memory (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (stride B : Nat) (s : State Ext)
    (domain : ∀ i : TileIndex [B],active s i →
      Ext.lt ((model r plans).literal (some .fp32) .real 0) (loadedLogit (model r plans) stride s i)=Bool.true →
      guards r .finite (loadedLogit (model r plans) stride s i) ∧
      guards r .finite (loadedRepetition (model r plans) s) ∧
      guards r .nonzero (loadedRepetition (model r plans) s)) :
    (actualOriginal (model r plans) Ext.lt (fun _ _=>rfl) stride B s).val.mem =
    (actualReciprocal (model r plans) Ext.lt (fun _ _=>rfl) stride B s).val.mem := by
  let M:=model r plans
  have values (i : TileIndex [B]) (hi : active s i) :
      (if Ext.lt (M.literal (some .fp32) .real 0) (loadedLogit M stride s i) then
        M.binary (some .fp32) .real .div (loadedLogit M stride s i) (loadedRepetition M s)
      else M.binary (some .fp32) .real .mul (loadedLogit M stride s i) (loadedRepetition M s)) =
      (if Ext.lt (M.literal (some .fp32) .real 0) (loadedLogit M stride s i) then
        M.binary (some .fp32) .real .mul (loadedLogit M stride s i)
          (M.binary (some .fp32) .real .div (M.literal (some .fp32) .real 1)
            (loadedRepetition M s))
      else M.binary (some .fp32) .real .mul (loadedLogit M stride s i) (loadedRepetition M s)) := by
    by_cases positive : Ext.lt (M.literal (some .fp32) .real 0) (loadedLogit M stride s i)=Bool.true
    · simp only [positive,↓reduceIte]
      obtain ⟨hx,hr,hn⟩ := domain i hi positive
      exact rewrite_at r plans ok _ _ hx hr hn
    · simp [positive]
  simp only [actualOriginal, actualReciprocal,
    VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
    State.setReg_mem]
  simp only [M,loadedLogit, loadedRepetition, address, active, start, stop] at values
  congr 1
  funext mem i
  by_cases hi : active s i
  · have value := values i hi
    simp only [active, start, stop] at hi
    simp only [hi, ↓reduceIte] at value ⊢
    rw [value]
  · simp only [active, start, stop] at hi
    simp only [hi, ↓reduceIte]

#axiomsClean conditional_memory
end
end VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP
