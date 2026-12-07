import bench.bug_detection.tasks.attn_dropout_at_eval.Proofs.FP.ExtGenericLoop
import bench.support.FP.SiluExpansion
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def headOffset (heads depth head : Nat) {seq : Nat} (i : TileIndex [seq,depth]) :=
  (i.1.val*heads+head)*depth+i.2.1.val

theorem headOffset_injective (heads seq depth head : Nat) (headsPositive : 0<heads) (depthPositive : 0<depth) :
    Function.Injective (@headOffset heads depth head seq) := by
  intro i j equal
  have hc : i.2.1=j.2.1 := by
    apply Fin.ext
    have modulus := congrArg (fun n=>n%depth) equal
    simpa [headOffset,Nat.add_mod,Nat.mul_mod,Nat.mod_eq_of_lt i.2.1.isLt,Nat.mod_eq_of_lt j.2.1.isLt] using modulus
  have hr : i.1=j.1 := by
    apply Fin.ext
    have ec : i.2.1.val=j.2.1.val := congrArg Fin.val hc
    simp only [headOffset,ec] at equal
    have product := Nat.add_right_cancel equal
    have group := Nat.mul_right_cancel depthPositive product
    have row := Nat.add_right_cancel group
    exact Nat.mul_right_cancel headsPositive row
  rcases i with ⟨ri,ci,taili⟩
  rcases j with ⟨rj,cj,tailj⟩
  cases taili
  cases tailj
  cases hr
  cases hc
  rfl
#axiomsClean headOffset_injective

def qValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "q" ((head*seq+i.1.val)*depth+i.2.1.val))
def kValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [depth,seq] :=
  fun i=>Cell.read .bf16 (mem "k" ((head*seq+i.2.1.val)*depth+i.1.val))
def vValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "v" ((head*seq+i.1.val)*depth+i.2.1.val))

def dotValues (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) {rows cols width : Nat}
    (a : Values Ext .bf16 [rows,width]) (b : Values Ext .bf16 [width,cols]) := dot a b

def scores (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .real [seq,seq] :=
  let projected:=dotValues rest dot supported (qValues mem seq depth head) (kValues mem seq depth head)
  fun i=>
    let scaled:=rest.binary (some .fp32) .real .mul
      (rest.cast (some .fp32) .bf16 .real (rest.cast none .fp32 .bf16 (projected i))) (scale rest dot supported)
    let masked:=rest.binary (some .fp32) .real .add scaled
      (if i.1.val < i.2.1.val then rest.negInf else rest.literal (some .fp32) .real 0)
    rest.cast (some .fp32) .real .real masked

def probabilities (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,seq] :=
  let s:=scores rest dot supported fill mem seq depth head
  let maximum:=rest.reduceMax (some .fp32) (shape:=[seq,seq]) 1 Bool.true s
  let e:=fun i : TileIndex [seq,seq]=>
    rest.unary (some .fp32) .exp
      (rest.binary (some .fp32) .real .sub (s i) (maximum (i.1,(0 : Fin 1),PUnit.unit)))
  let total:=rest.reduceSum (some .fp32) (shape:=[seq,seq]) 1 Bool.true e
  fun i=>rest.cast none .real .bf16
    (rest.binary (some .fp32) .real .div (e i) (total (i.1,(0 : Fin 1),PUnit.unit)))


def postProbabilities (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (drop : Bool) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,seq] :=
  let p:=probabilities rest dot supported Bool.false mem seq depth head
  if drop then fun i=>rest.cast none .bf16 .bf16
    (if Cell.read .bool (mem "dropout_keep" ((head*seq+i.1.val)*seq+i.2.1.val)) then
      rest.binary (some .fp32) .bf16 .mul (p i)
        (rest.literal (some .fp32) .bf16 1.1111111111111112)
    else rest.literal (some .fp32) .bf16 0)
  else p

def resultValues (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,depth] :=
  fun i=>rest.cast none .fp32 .bf16
    (dotValues rest dot supported (postProbabilities rest dot supported fill mem seq depth head) (vValues mem seq depth head) i)

theorem body_memory (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem=
      ((TileShape.allIndices [seq,depth]).foldl (fun s i=>s.write "out" (headOffset heads depth head i)
        (Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth head i))) initial).mem := by
  cases fill <;> simp only [bodyExecution,originalBodyExecution,candidateBodyExecution]
  all_goals rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  all_goals simp only [resultValues,postProbabilities,probabilities,scores,dotValues,qValues,kValues,vValues,headOffset,
    integralFloorDiv,Nat.div_one,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex]
  all_goals simp only [bop,Function.comp_apply,id_eq,show (0.0 : ℝ)=0 by norm_num,Bool.false_eq_true,↓reduceIte,Nat.add_zero]
  all_goals rfl
#axiomsClean body_memory

end
end VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph.OnExt
