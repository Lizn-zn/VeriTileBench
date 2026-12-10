import bench.tritonbench_g.softmax_triton3.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.SoftmaxTriton2.GuardedReciprocal
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem row_memory (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (out inp mask : RegionName) (stride n B : Nat) (hasMask : Bool) (hB : 0 < B) (hcount : B < 2^32) (s : State Ext) :
    (actualOriginal (model r plans) out inp mask stride n B hasMask hB s).val.mem =
    (actualCandidate r plans out inp mask stride n B hasMask hB s).val.mem := by
  classical
  let M:=model r plans
  let num := Pair.numeratorValue M inp mask stride n B hasMask s
  let den := Pair.denominatorValue M inp mask stride n B hasMask s
  by_cases hc : TileShape.discreteBoolSum ⟨0,by simp⟩ Bool.false (fun i=>(num i).isFin) PUnit.unit=B
  all_goals by_cases hf : den.isFin=Bool.true
  all_goals by_cases hz : (M.literal none .real 1).le den=Bool.true
  all_goals dsimp [num,den,M,Pair.numeratorValue,Pair.denominatorValue] at hc hf hz
  · have count : TileShape.boolCount32 (fun i => (num (i,PUnit.unit)).isFin)=B := hc
    have all := count_all _ hcount count
    have fa (i : TileIndex [B]) : guards r .finite (num i) := by
      apply finite_guard r _ (numerator_grid r plans inp mask stride n B hasMask s i)
      rcases i with ⟨i,⟨⟩⟩
      exact all i
    have fb : guards r .finite den := finite_guard r den (denominator_grid r plans inp mask stride n B hasMask s) hf
    have nz : guards r .nonzero den := den_nonzero r den hz
    have values (i : TileIndex [B]) :
        M.binary (some .fp32) .real .div (num i) den =
        M.binary (some .fp32) .real .mul (num i)
          (M.binary (some .fp32) .real .div (M.literal (some .fp32) .real 1) den) :=
      rewrite_at r plans ok _ _ (fa i) fb nz
    cases hasMask
    all_goals
      dsimp at hc hf hz
      simp [actualOriginal,
        actualCandidate,Pair.numeratorValue,
        Pair.denominatorValue,dif_pos,dif_neg,hc,hf,hz,
        Bool.false_eq_true,Bool.true_eq_false,bop,Broadcast.leftIndex,
        Broadcast.rightIndex,decide_eq_true_eq,
        VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
        State.setReg_mem,ofFloat,toFloat]
      congr 1
      funext mem i
      by_cases hi : i.1.val < n
      · simp only [hi,↓reduceIte]
        have eq := values i
        dsimp [num,den,M,Pair.numeratorValue,
          Pair.denominatorValue] at eq
        simp only [hi,↓reduceIte] at eq
        exact congrArg (fun value => fun r o =>
          if r = out ∧ o = s.pids 0*stride+i.1.val
          then Cell.mk .real value else mem r o) eq
      · simp only [hi,↓reduceIte]
  all_goals cases hasMask
  all_goals
    dsimp at hc hf hz
    simp [actualOriginal,
      actualCandidate,Pair.numeratorValue,
      Pair.denominatorValue,dif_pos,dif_neg,hc,hf,hz,
      Bool.false_eq_true,Bool.true_eq_false,
      bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,
      VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
      State.setReg_mem,ofFloat,toFloat]
    all_goals rfl

#axiomsClean row_memory
end
end VeriTile.Bench.Repairs.SoftmaxTriton3.RoundedFP
