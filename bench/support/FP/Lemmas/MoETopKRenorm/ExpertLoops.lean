import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Choice
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Probability
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.RouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.RouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false

def holdsWord (candidate : Bool) (mem : RegionName → Nat → Cell Carrier) (token : Nat) : Prop :=
  mem "out" (token*2048)=Cell.mk .bf16 (value16 (weight16 candidate))

abbrev cleared (mem : RegionName → Nat → Cell Carrier) (row : Fin 16) : Prop :=
  ∀ col : Fin 2048, mem "out" (row.val * 2048 + col.val) = Cell.mk .bf16 (value16 zero16)

theorem cleared_first (mem : RegionName → Nat → Cell Carrier) (row : Fin 16)
    (h : cleared mem row) : mem "out" (row.val * 2048) = Cell.mk .bf16 (value16 zero16) := by
  let first : Fin 2048 := ⟨0, by decide⟩
  exact (congrArg (mem "out") (Nat.add_zero (row.val * 2048))).symm.trans (h first)

theorem token_dispatch (candidate : Bool) (s : State Carrier) (ready : DispatchReady candidate s) (token : Nat) :
    DispatchReady candidate (s.setReg "token" .nat [] (fun _=>token)) := by
  constructor
  · constructor
    · constructor <;> simp [State.setReg,ready.shared.axes.tokens,ready.shared.axes.hidden,
        ready.shared.axes.experts,ready.shared.axes.slots,ready.shared.axes.intermediate]
    · simp [State.setReg,ready.shared.input]
  · exact ready.sample
  · exact ready.routed
  · exact ready.probability

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7000000
set_option linter.unusedSimpArgs false

theorem slot_loop (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (token slot : Nat) (tokenInside : token<16) (limit : slot≤6)
    (s : State Carrier) (ready : DispatchReady candidate s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    ∃ t, range (profile rest) "slot" slot 6 1 expertCode s=some t ∧
      Safety.rangeSafe (profile rest) bounds "slot" slot 6 1 expertCode s ∧
      DispatchReady candidate t ∧ holdsWord candidate t.mem token ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  by_cases inside : slot<6
  · obtain ⟨mid,step,safe,retained,tokenRetained,more,frame⟩ := expert_step rest candidate bounds valid
      token slot tokenInside inside s ready tokenReg previous
    obtain ⟨last,runTail,safeTail,result,word,tailFrame⟩ := slot_loop rest candidate bounds valid
      token (slot+1) tokenInside (by omega) mid retained tokenRetained more
    refine ⟨last,?_,?_,result,word,fun r i h=>(tailFrame r i h).trans (frame r i h)⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,bind,Option.bind,step,runTail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step]
      exact ⟨safe,safeTail⟩
  · have eq : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,previous,fun _ _ _=>rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem token_loop (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (token : Nat) (limit : token≤16) (s : State Carrier) (ready : DispatchReady candidate s)
    (untouched : ∀ j : Fin 16, token ≤ j.val → cleared s.mem j)
    (earlier : 0<token → holdsWord candidate s.mem 0) :
    ∃ t, range (profile rest) "token" token 16 1 tokenCode s=some t ∧
      Safety.rangeSafe (profile rest) bounds "token" token 16 1 tokenCode s ∧
      DispatchReady candidate t ∧ holdsWord candidate t.mem 0 := by
  by_cases active : token<16
  · let seed := s.setReg "token" .nat [] (fun _=>token)
    have tokenReg : seed.regs .nat [] "token"=some (fun _=>token) := by simp [seed,State.setReg]
    obtain ⟨mid,ran,safe,surviving,word,frame⟩ := slot_loop rest candidate bounds valid
      token 0 active (by decide) seed (token_dispatch candidate s ready token) tokenReg
      (cleared_first s.mem ⟨token, active⟩ (untouched ⟨token, active⟩ (Nat.le_refl _)))
    have noOther (j : Fin 16) (next : token + 1 ≤ j.val) : cleared mid.mem j := by
      intro col
      have outside (p : Fin 2048) : j.val * 2048 + col.val ≠ token * 2048 + p.val := by
        have h := p.isLt
        omega
      exact (frame "out" _ (Or.inr outside)).trans (untouched j (by omega) col)
    have first : holdsWord candidate mid.mem 0 := by
      by_cases zero : token=0
      · subst token
        exact word
      · have outside (p : Fin 2048) : 0*2048≠token*2048+p.val := by omega
        exact (frame "out" _ (Or.inr outside)).trans (earlier (by omega))
    have oneToken : run (profile rest) tokenCode seed=some mid := by
      rw [token_code]
      simp only [run,step,evalOp_unfold,bind,Option.bind,ran]
    have oneSafe : Safety.traceSafeList (profile rest) bounds tokenCode seed := by
      rw [token_code,Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro _ _
        simp [Safety.traceSafeList]
    obtain ⟨t,remaining,safeTail,result,output⟩ := token_loop rest candidate bounds valid
      (token+1) (by omega) mid surviving noOther (fun _=>first)
    have oneTokenRun :
        run (profile rest) tokenCode (s.setReg "token" .nat [] (fun _ => token)) = some mid :=
      oneToken
    refine ⟨t,?_,?_,result,output⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,bind,Option.bind,oneTokenRun,remaining]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,oneTokenRun]
      exact ⟨oneSafe,safeTail⟩
  · have eq : token=16 := by omega
    subst token
    refine ⟨s,?_,?_,ready,earlier (by decide)⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 16-token
decreasing_by omega

theorem run_experts (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (s : State Carrier) (ready : DispatchReady candidate s) (zeros : ∀ j : Fin 16, cleared s.mem j) :
    ∃ t, run (profile rest) [expertStmt] s=some t ∧
      Safety.traceSafeList (profile rest) bounds [expertStmt] s ∧
      DispatchReady candidate t ∧ holdsWord candidate t.mem 0 := by
  obtain ⟨t,ran,safe,retained,word⟩ := token_loop rest candidate bounds valid 0 (by decide) s ready
    (fun j _ => zeros j) (fun impossible=>False.elim (Nat.lt_irrefl _ impossible))
  refine ⟨t,?_,?_,retained,word⟩
  · rw [expert_stmt]
    simp only [run,step,evalOp_unfold,bind,Option.bind,ran]
  · rw [expert_stmt,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]

#axiomsClean run_experts
end
end VeriTile.Triton.FP.MoETopKRenorm

