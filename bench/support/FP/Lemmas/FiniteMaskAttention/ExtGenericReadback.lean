import bench.support.FP.SiluExpansion
import bench.support.FP.Rounded.Model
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
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.FiniteMaskAttention.OnExt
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

def keyHead (head : Nat) : Nat := head / 2

def qValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "q" ((head*seq+i.1.val)*depth+i.2.1.val))
def kValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [depth,seq] :=
  fun i=>Cell.read .bf16 (mem "k" ((head*seq+i.2.1.val)*depth+i.1.val))
def vValues (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "v" ((head*seq+i.1.val)*depth+i.2.1.val))

def dotValues (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) {rows cols width : Nat}
    (a : Values Ext .bf16 [rows,width]) (b : Values Ext .bf16 [width,cols]) := dot a b

def maskedScore (rest : Algebra Ext) (fill : Bool) (blocked : Prop) [Decidable blocked]
    (score s : Ext) : Ext :=
  if fill then
    let rounded := rest.cast none .real .bf16
      (rest.binary (some .fp32) .real .mul (rest.cast (some .fp32) .fp32 .real score) s)
    rest.cast (some .fp32) .bf16 .real
      (if blocked then rest.literal none .bf16 (-10000.0) else rounded)
  else
    let rounded := rest.cast none .bf16 .bf16 (rest.binary (some .fp32) .bf16 .mul
      (rest.cast none .fp32 .bf16 score) (rest.cast (some .fp32) .real .bf16 s))
    rest.cast (some .fp32) .real .real
      (rest.binary none .real .add (rest.cast (some .fp32) .bf16 .real rounded)
        (if blocked then rest.literal (some .fp32) .real (-338953138925153547590470800371487866880.0)
         else rest.literal (some .fp32) .real 0))

def scores (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) : Values Ext .real [seq,seq] :=
  let projected := dotValues rest dot supported (qValues mem seq depth head) (kValues mem seq depth (keyHead head))
  fun i => maskedScore rest fill (i.1 < i.2.1) (projected (i.1,i.2.1,PUnit.unit)) (scale rest dot supported)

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

def resultValues (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Ext) (seq depth head : Nat) :
    Values Ext .bf16 [seq,depth] :=
  fun i=>rest.cast none .fp32 .bf16
    (dotValues rest dot supported (probabilities rest dot supported fill mem seq depth head) (vValues mem seq depth (keyHead head)) i)

theorem body_memory (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem=
      ((TileShape.allIndices [seq,depth]).foldl (fun s i=>s.write "out" (headOffset heads depth head i)
        (Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth head i))) initial).mem := by
  cases fill <;> simp only [bodyExecution,originalBodyExecution,candidateBodyExecution]
  all_goals rw [FP.SiluExpansion.scatter_memory,FP.SiluExpansion.scatter_memory]
  all_goals simp only [resultValues,keyHead,probabilities,scores,maskedScore,dotValues,qValues,kValues,vValues,headOffset,
    integralFloorDiv,integralMod,Nat.div_one,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.insertAxisIndex]
  all_goals simp only [bop,Function.comp_apply,id_eq,show (0.0 : ℝ)=0 by norm_num,Bool.false_eq_true,↓reduceIte,Nat.add_zero]
  all_goals rfl
#axiomsClean body_memory

end
end VeriTile.Triton.FP.FiniteMaskAttention.OnExt

