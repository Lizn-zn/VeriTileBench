import bench.support.FP.SiluExpansion
import bench.support.FP.Rounded.Model
import bench.support.FP.Rounded.Single
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.BF16AttentionSoftmax.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.BF16AttentionSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.FiniteMaskAttention
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 3500000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 2600

def loop (rest : Bundle) (candidate : Bool) (heads seq depth start count : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // range rest.M "head" start (start+count) 1 (body candidate heads seq depth) initial=some final ∧
      Ready rest seq depth final} := by
  induction count generalizing start initial with
  | zero => exact ⟨initial,by simp [range],ready⟩
  | succ n ih =>
    let next := runBody rest candidate heads seq depth start positive initial ready
    let tail := ih (start+1) next.val (body_ready rest candidate heads seq depth start positive initial ready)
    refine ⟨tail.val,?_,tail.property.2⟩
    have active : start<start+(n+1) := by omega
    have sameStop : start+(n+1)=(start+1)+n := by omega
    rw [range.eq_1]
    simp only [show (1:Nat)≠0 by decide,active,↓reduceIte,next.property,Option.bind_some]
    simpa only [sameStop] using tail.property.1

def execution (rest : Bundle) (candidate : Bool) (heads seq depth : Nat) (positive : 0<seq) (initial : State Ext) :
    {final : State Ext // run rest.M (source candidate heads seq depth).surfaceBody initial=some final} := by
  let started := setup rest seq depth initial
  let finish := loop rest candidate heads seq depth 0 heads positive started.val (setup_ready rest seq depth initial)
  refine ⟨finish.val,?_⟩
  rw [source_split,run_append]
  simp only [started.property,Option.bind_some]
  simpa [run,step,evalOp_unfold] using finish.property.1

def candidateScores (rest : Bundle) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,seq] :=
  let M := rest.M
  let projected := rest.dot (OnExt.qValues mem seq depth head) (OnExt.kValues mem seq depth (head/2))
  fun i =>
    let scaled := M.cast none .bf16 .bf16 (M.binary (some .fp32) .bf16 .mul
      (M.cast none .fp32 .bf16 (projected (i.1,i.2.1,PUnit.unit)))
      (M.cast (some .fp32) .real .bf16 (OnExt.scale M rest.dot rest.ok)))
    M.cast none .bf16 .bf16
      (if i.1 < i.2.1 then M.cast (some .fp32) .real .bf16 M.negInf else scaled)

def candidateExp (rest : Bundle) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,seq] :=
  let M := rest.M
  let scores := candidateScores rest mem seq depth head
  let maximum := M.reduceMax (some .fp32) (shape:=[seq,seq]) 1 Bool.true
    (fun i => M.cast (some .fp32) .bf16 .real (scores i))
  fun i =>
    let top := M.cast none .real .bf16 (maximum (i.1,(0 : Fin 1),PUnit.unit))
    let centered := M.cast none .bf16 .bf16 (M.binary (some .fp32) .bf16 .sub (scores i) top)
    M.cast none .real .bf16 (M.unary (some .fp32) .exp (M.cast (some .fp32) .bf16 .real centered))

def candidateProbabilities (rest : Bundle) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,seq] :=
  let M := rest.M
  let e := candidateExp rest mem seq depth head
  let total := sumBF (shape:=[seq,seq]) 1 Bool.true e
  fun i => M.cast none .bf16 .bf16 (M.cast none .real .bf16
    (M.binary (some .fp32) .real .div (M.cast (some .fp32) .bf16 .real (e i))
      (M.cast (some .fp32) .bf16 .real (total (i.1,(0 : Fin 1),PUnit.unit)))))

def resultValues (rest : Bundle) (candidate : Bool)
    (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  if candidate then
    fun i => rest.M.cast none .fp32 .bf16
      (rest.dot (candidateProbabilities rest mem seq depth head) (OnExt.vValues mem seq depth (head/2)) i)
  else OnExt.resultValues rest.M rest.dot rest.ok Bool.false mem seq depth head

theorem body_memory (rest : Bundle) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    (runBody rest candidate heads seq depth head positive initial ready).val.mem =
      ((TileShape.allIndices [seq,depth]).foldl (fun s i=>s.write "out" (OnExt.headOffset heads depth head i)
        (Cell.mk .bf16 (resultValues rest candidate initial.mem seq depth head i))) initial).mem := by
  cases candidate
  · exact OnExt.body_memory rest.M rest.dot rest.ok
      Bool.false heads seq depth head positive initial ready
  · simp only [runBody,candidateStage]
    rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
    simp only [resultValues,candidateProbabilities,candidateExp,candidateScores,OnExt.qValues,OnExt.kValues,
      OnExt.vValues,OnExt.headOffset,integralFloorDiv,Nat.div_one,ofFloat,toFloat,Broadcast.leftIndex,
      Broadcast.rightIndex,TileShape.insertAxisIndex,bop,Function.comp_apply,id_eq,if_true,Nat.add_zero]
    rfl

#axiomsClean loop
#axiomsClean execution
#axiomsClean body_memory
end
end VeriTile.Triton.FP.BF16AttentionSoftmax.Ported

