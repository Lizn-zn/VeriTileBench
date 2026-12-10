import bench.tritonbench_g.softmax_triton2.Proofs.RoundedExecution
namespace VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt GuardedReciprocal
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem row_memory (r : Rounding) (plans : Plans) (ok : AdmitsTable r)
    (out inp : RegionName) (ib ob ir ic orow oc n B : Nat) (hB : 0 < B) (hcount : B < 2^32) (s : State Ext) :
    (actualOriginal (model r plans) out inp ib ob ir ic orow oc n B hB s).val.mem =
    (actualCandidate r plans out inp ib ob ir ic orow oc n B hB s).val.mem := by
  classical
  let M:=model r plans
  let num := SoftmaxTriton1.Rewrite.numeratorValue M inp ib ir ic n B s
  let den := SoftmaxTriton1.Rewrite.denominatorValue M inp ib ir ic n B s
  by_cases hc : TileShape.discreteBoolSum ⟨0,by simp⟩ Bool.false (fun i=>(num i).isFin) PUnit.unit=B
  all_goals by_cases hf : den.isFin=Bool.true
  all_goals by_cases hz : (M.literal none .real 1).le den=Bool.true
  all_goals dsimp [num,den,M,SoftmaxTriton1.Rewrite.numeratorValue,SoftmaxTriton1.Rewrite.denominatorValue] at hc hf hz
  · have count : TileShape.boolCount32 (fun i => (num (i,PUnit.unit)).isFin)=B := hc
    have all := count_all _ hcount count
    have fa (i : TileIndex [B]) : guards r .finite (num i) := by
      apply finite_guard r _ (numerator_grid r plans inp ib ir ic n B s i)
      rcases i with ⟨i,⟨⟩⟩
      exact all i
    have fb : guards r .finite den := finite_guard r den (denominator_grid r plans inp ib ir ic n B s) hf
    have nz : guards r .nonzero den := den_nonzero r den hz
    have values (i : TileIndex [B]) :
        M.binary (some .fp32) .real .div (num i) den =
        M.binary (some .fp32) .real .mul (num i)
          (M.binary (some .fp32) .real .div (M.literal (some .fp32) .real 1) den) :=
      rewrite_at r plans ok _ _ (fa i) fb nz
    simp [actualOriginal,
      actualCandidate,SoftmaxTriton1.Rewrite.numeratorValue,
      SoftmaxTriton1.Rewrite.denominatorValue,dif_pos,dif_neg,hc,hf,hz,
      Bool.false_eq_true,Bool.true_eq_false,bop,Broadcast.leftIndex,
      Broadcast.rightIndex,decide_eq_true_eq,
      VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
      State.setReg_mem]
    congr 1
    funext mem i
    by_cases hi : i.1.val < n
    · simp only [hi,↓reduceIte]
      have eq := values i
      dsimp [num,den,M,SoftmaxTriton1.Rewrite.numeratorValue,
        SoftmaxTriton1.Rewrite.denominatorValue] at eq
      simp only [hi,↓reduceIte] at eq
      exact congrArg (fun value => fun r o =>
        if r = out ∧ o = ob+s.pids 0*orow+i.1.val*oc
        then Cell.mk .real value else mem r o) eq
    · simp only [hi,↓reduceIte]
  all_goals
    simp [actualOriginal,
      actualCandidate,SoftmaxTriton1.Rewrite.numeratorValue,
      SoftmaxTriton1.Rewrite.denominatorValue,dif_pos,dif_neg,hc,hf,hz,
      Bool.false_eq_true,Bool.true_eq_false,
      bop,Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq,
      VeriTile.Bench.TritonBenchG.VectorAddition.ValueProofs.masked_scatter_memory,
      State.setReg_mem]
    all_goals rfl

#axiomsClean row_memory
end
end VeriTile.Bench.Repairs.SoftmaxTriton2.RoundedFP
