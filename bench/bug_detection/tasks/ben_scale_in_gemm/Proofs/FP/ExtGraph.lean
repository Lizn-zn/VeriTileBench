import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.ExtStages
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages


import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.BiasAddmm.Model


import bench.support.FP.SiluExpansion

namespace VeriTile.Triton.FP.ScaleInGemm.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 1700000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 2600

def loop (rest : Algebra Ext) (candidate : Bool) (heads seq depth start count : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    {final : State Ext // range (model rest) "head" start (start+count) 1 (body candidate heads seq depth) initial=some final ∧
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

def execution (rest : Algebra Ext) (candidate : Bool) (heads seq depth : Nat) (positive : 0<seq) (initial : State Ext) :
    {final : State Ext // run (model rest) (source candidate heads seq depth).surfaceBody initial=some final} := by
  let started := setup rest seq depth initial
  let finish := loop rest candidate heads seq depth 0 heads positive started.val (setup_ready rest seq depth initial)
  refine ⟨finish.val,?_⟩
  rw [source_split,run_append]
  simp only [started.property,Option.bind_some]
  simpa [run,step,evalOp_unfold] using finish.property.1

def scaledQuery (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,depth] :=
  let M := model rest
  let scale := M.cast (some .fp32) .real .bf16 (OnExt.scale M (dotOracle rest) (dot_support rest))
  fun i => M.cast none .bf16 .bf16
    (M.binary (some .fp32) .bf16 .mul (OnExt.qValues mem seq depth head i) scale)

def candidateScores (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .real [seq,seq] :=
  let M := model rest
  let dot := dotOracle rest (scaledQuery rest mem seq depth head) (OnExt.kValues mem seq depth head)
  fun i =>
    let score := M.cast (some .fp32) .bf16 .real (M.cast none .fp32 .bf16 (dot (i.1,i.2.1,PUnit.unit)))
    let mask := if i.1 < i.2.1 then M.negInf else M.literal (some .fp32) .real 0.0
    M.cast (some .fp32) .real .real (M.binary (some .fp32) .real .add score mask)

def candidateExp (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .real [seq,seq] :=
  let M := model rest
  let s := candidateScores rest mem seq depth head
  let maxima := M.reduceMax (some .fp32) (shape:=[seq,seq]) 1 Bool.true s
  fun i => M.unary (some .fp32) .exp
    (M.binary (some .fp32) .real .sub (s i) (maxima (i.1,(0 : Fin 1),PUnit.unit)))

def candidateProbabilities (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,seq] :=
  let M := model rest
  let e := candidateExp rest mem seq depth head
  let total := M.reduceSum (some .fp32) (shape:=[seq,seq]) 1 Bool.true e
  fun i => M.cast none .real .bf16
    (M.binary (some .fp32) .real .div (e i) (total (i.1,(0 : Fin 1),PUnit.unit)))

def resultValues (rest : Algebra Ext) (candidate : Bool)
    (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  if candidate then
    fun i => (model rest).cast none .fp32 .bf16
      (dotOracle rest (candidateProbabilities rest mem seq depth head) (OnExt.vValues mem seq depth head) i)
  else OnExt.resultValues (model rest) (dotOracle rest) (dot_support rest) Bool.false mem seq depth head

theorem body_memory (rest : Algebra Ext) (candidate : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest seq depth initial) :
    (runBody rest candidate heads seq depth head positive initial ready).val.mem =
      ((TileShape.allIndices [seq,depth]).foldl (fun s i=>s.write "out" (OnExt.headOffset heads depth head i)
        (Cell.mk .bf16 (resultValues rest candidate initial.mem seq depth head i))) initial).mem := by
  cases candidate
  · exact OnExt.body_memory (model rest) (dotOracle rest) (dot_support rest)
      Bool.false heads seq depth head positive initial ready
  · simp only [runBody,candidateStage]
    rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
    simp only [resultValues,candidateProbabilities,candidateExp,candidateScores,scaledQuery,OnExt.qValues,OnExt.kValues,
      OnExt.vValues,OnExt.headOffset,integralFloorDiv,Nat.div_one,ofFloat,toFloat,Broadcast.leftIndex,
      Broadcast.rightIndex,TileShape.insertAxisIndex,bop,Function.comp_apply,id_eq,if_true,Nat.add_zero]
    rfl

#axiomsClean loop
#axiomsClean execution
#axiomsClean body_memory
end
end VeriTile.Triton.FP.ScaleInGemm.Rounded
