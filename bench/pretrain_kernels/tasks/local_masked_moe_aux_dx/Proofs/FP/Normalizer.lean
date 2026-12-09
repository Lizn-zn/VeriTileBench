import bench.pretrain_kernels.tasks.local_masked_moe_aux_dx.Proofs.FP.TokenCount
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.KernelReplay

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_aux_dx.Normalizer

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open StageSources
open VeriTile.Bench.Lemmas.GradNorm.SourceGraph (singleton_scatter_zero)
open VeriTile.Triton.FP.StableTopKScratch (Trace)

noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

inductive Operation
  | half
  | clampAtOne

structure Names where
  source : RegionName
  destination : RegionName
  index : RegName
  value : RegName
  distinct : index ≠ value

def word : Operation → Int → Int
  | .half, x => x / 2
  | .clampAtOne, x => if 1 < x then x else 1

def expression (op : Operation) (src : RegionName) : Op .int [] :=
  let load := Op.load .int (.region (Region.cast src) (.constNat 0)) .none
  match op with
  | .half => .div .int .nil load (.full [] (.constInt 2))
  | .clampAtOne =>
    let one : Op .int [] := .full [] (.constInt 1)
    (.gt .int .nil load one : Op .bool []).where load one

def code (op : Operation) (names : Names) : List ComputeStmt :=
  [.assign .nat [1] names.index (.alg (.arange 1)),
   .assign .int [] names.value (.alg (expression op names.source)),
   .assign .int [1] names.value (.alg ((Op.ref .int [] names.value).broadcast [1])),
   .store .int [1] (.region (Region.cast names.destination) (.ref .nat [1] names.index))
     (.alg (.ref .int [1] names.value)) .none]

def execute {α : Type} [Inhabited α] (op : Operation) (names : Names) (M : Algebra α) (s : State α) :
    {t : State α // run M (code op names) s = some t} := by
  cases op
  all_goals
    refine ⟨?_, ?_⟩
    swap
    simp [code, expression, run, step, evalExpr, evalOp_unfold, State.setReg,
      Option.bind, numeric, numericLt, bop, Broadcast.leftIndex, Broadcast.rightIndex,
      names.distinct, Ne.symm names.distinct, store, State.scatter_regs]
    rfl

theorem readback {α : Type} [Inhabited α] (op : Operation) (names : Names) (M : Algebra α) (s : State α) :
    (execute op names M s).val.mem names.destination 0 =
      Cell.mk .int (word op ((s.mem names.source 0).read .int)) := by
  cases op <;> simp only [execute] <;>
    rw [singleton_scatter_zero, dense_at 1 names.destination _ _ 0 Nat.zero_lt_one] <;>
    (simp only [word] <;> rfl)

theorem frame {α : Type} [Inhabited α] (op : Operation) (names : Names) (M : Algebra α) (s : State α)
    (r : RegionName) (i : Nat) (outside : r ≠ names.destination ∨ 1 ≤ i) :
    (execute op names M s).val.mem r i = s.mem r i := by
  cases op <;> simp only [execute] <;>
    rw [singleton_scatter_zero] <;>
    exact dense_frame 1 names.destination _ _ r i outside

theorem safe {α : Type} [Inhabited α] (op : Operation) (names : Names) (M : Algebra α)
    (bounds : RegionName → Nat) (input : 1 ≤ bounds names.source) (output : 1 ≤ bounds names.destination)
    (s : State α) : Safety.traceSafeList M bounds (code op names) s := by
  cases op <;>
    simp [code, expression, Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr,
      Safety.safeCompute, Safety.safeOp.eq_def, Safety.safeAddress, Safety.safeMask,
      Safety.addressSafe, Safety.maskActive, run, step, evalExpr, evalOp_unfold,
      State.setReg, Option.bind, numeric, numericLt, bop, Broadcast.leftIndex,
      Broadcast.rightIndex, names.distinct, Ne.symm names.distinct, store, State.scatter_regs,
      show 0 < bounds names.source from input, show 0 < bounds names.destination from output]

def originalHalf : Names := ⟨"vsum_3", "vfloor_divide", "r19_z", "r19_value", by decide⟩
def originalClamp : Names := ⟨"vfloor_divide", "vclamp_min", "r20_z", "r20_value", by decide⟩
def candidateHalf : Names := ⟨"candidate_vsum_3", "candidate_vfloor_divide", "r19_z", "r19_value", by decide⟩
def candidateClamp : Names := ⟨"candidate_vfloor_divide", "candidate_vclamp_min", "r20_z", "r20_value", by decide⟩
def duplicateHalf : Names := ⟨"candidate_vsum_4", "candidate_vfloor_divide_1", "r22_z", "r22_value", by decide⟩
def duplicateClamp : Names := ⟨"candidate_vfloor_divide_1", "candidate_vclamp_min_1", "r23_z", "r23_value", by decide⟩

theorem original_half_source : originalStages[19]! = code .half originalHalf := rfl
theorem original_clamp_source : originalStages[20]! = code .clampAtOne originalClamp := rfl
theorem candidate_half_source : candidateStages[19]! = code .half candidateHalf := rfl
theorem candidate_clamp_source : candidateStages[20]! = code .clampAtOne candidateClamp := rfl
theorem duplicate_half_source : candidateStages[22]! = code .half duplicateHalf := rfl
theorem duplicate_clamp_source : candidateStages[23]! = code .clampAtOne duplicateClamp := rfl

structure Plan where
  count : TokenCount.Names
  half : Names
  clamp : Names
  halfReadsCount : half.source = count.destination
  clampReadsHalf : clamp.source = half.destination

def Plan.code (plan : Plan) : List ComputeStmt :=
  TokenCount.code plan.count ++ Normalizer.code .half plan.half ++ Normalizer.code .clampAtOne plan.clamp

theorem Plan.execute {α : Type} [Inhabited α] (plan : Plan) (M : Algebra α)
    (bounds : RegionName → Nat) (input : 16 ≤ bounds plan.count.source)
    (countSpace : 1 ≤ bounds plan.count.destination) (halfSpace : 1 ≤ bounds plan.half.destination)
    (clampSpace : 1 ≤ bounds plan.clamp.destination) (s : State α) :
    ∃ t, Trace M bounds plan.code s t ∧
      t.mem plan.clamp.destination 0 =
        Cell.mk .int (word .clampAtOne (word .half (TokenCount.total plan.count s 16))) ∧
      ∀ r i, (r ≠ plan.count.destination ∨ 1 ≤ i) →
        (r ≠ plan.half.destination ∨ 1 ≤ i) →
        (r ≠ plan.clamp.destination ∨ 1 ≤ i) → t.mem r i = s.mem r i := by
  inline_lets =>
    obtain ⟨counted, countRun, countSafe, countCell, countFrame⟩ :=
      TokenCount.execute plan.count M bounds input countSpace s
    let halved := Normalizer.execute .half plan.half M counted
    let clamped := Normalizer.execute .clampAtOne plan.clamp M halved.val
    have traceCount : Trace M bounds (TokenCount.code plan.count) s counted := ⟨countRun, countSafe⟩
    have traceHalf : Trace M bounds (Normalizer.code .half plan.half) counted halved.val :=
      ⟨halved.property, safe .half plan.half M bounds (by rw [plan.halfReadsCount]; exact countSpace)
        halfSpace counted⟩
    have traceClamp : Trace M bounds (Normalizer.code .clampAtOne plan.clamp) halved.val clamped.val :=
      ⟨clamped.property, safe .clampAtOne plan.clamp M bounds (by rw [plan.clampReadsHalf]; exact halfSpace)
        clampSpace halved.val⟩
    refine ⟨clamped.val, (traceCount.concat traceHalf).concat traceClamp, ?_, ?_⟩
    · have halfValue : halved.val.mem plan.half.destination 0 =
          Cell.mk .int (word .half (TokenCount.total plan.count s 16)) := by
        have countedCell : counted.mem plan.count.destination 0 =
            Cell.mk .int (TokenCount.total plan.count s 16) := countCell 0
        have observed := readback .half plan.half M counted
        rw [plan.halfReadsCount, countedCell, Cell.read_same] at observed
        exact observed
      have observed := readback .clampAtOne plan.clamp M halved.val
      rwa [plan.clampReadsHalf, halfValue, Cell.read_same] at observed
    · intro r i countUntouched halfUntouched clampUntouched
      exact (frame .clampAtOne plan.clamp M halved.val r i clampUntouched).trans
        ((frame .half plan.half M counted r i halfUntouched).trans (countFrame r i countUntouched))

def originalPlan : Plan :=
  ⟨TokenCount.originalNames, originalHalf, originalClamp, rfl, rfl⟩

def candidatePlan : Plan :=
  ⟨TokenCount.candidateNames, candidateHalf, candidateClamp, rfl, rfl⟩

def duplicatePlan : Plan :=
  ⟨TokenCount.duplicateNames, duplicateHalf, duplicateClamp, rfl, rfl⟩

theorem original_plan_source : ((originalStages.drop 18).take 3).flatten = originalPlan.code := rfl
theorem candidate_plan_source : ((candidateStages.drop 18).take 3).flatten = candidatePlan.code := rfl
theorem duplicate_plan_source : ((candidateStages.drop 21).take 3).flatten = duplicatePlan.code := rfl

#axiomsClean readback
#axiomsClean frame
#axiomsClean safe
#axiomsClean original_half_source
#axiomsClean original_clamp_source
#axiomsClean candidate_half_source
#axiomsClean candidate_clamp_source
#axiomsClean duplicate_half_source
#axiomsClean duplicate_clamp_source
#axiomsClean Plan.execute
#axiomsClean original_plan_source
#axiomsClean candidate_plan_source
#axiomsClean duplicate_plan_source

end
end VeriTile.Bench.PretrainKernels.local_masked_moe_aux_dx.Normalizer
