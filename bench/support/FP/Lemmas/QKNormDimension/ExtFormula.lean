import bench.support.FP.Rounded.Model
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.DenseTile
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.QKNormDimension.ExtModel
import bench.support.FP.Lemmas.QKNormDimension.ExtSource
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 6300000

def widen (rest : Algebra Ext) {shape : TileShape} (x : Values Ext .bf16 shape) :
    Values Ext .real shape :=
  fun i=>(profile rest).cast p32 .bf16 .real (x i)

def loadedQuery (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head : Nat) :
    Values Ext .real [16,128] := widen rest (OnExt.qValues mem 16 128 head)

def loadedKey (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head : Nat) :
    Values Ext .real [128,16] := widen rest (OnExt.kValues mem 16 128 head)

def allQueries (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [16,2048] :=
  widen rest (fun i=>(mem "q" (((i.2.1.val/128)*16+i.1.val)*128+i.2.1.val%128)).read .bf16)

def allKeys (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) :
    Values Ext .real [2048,16] :=
  widen rest (fun i=>(mem "k" (((i.1.val/128)*16+i.2.1.val)*128+i.1.val%128)).read .bf16)

def loadedWeight (rest : Algebra Ext) (region : RegionName) (mem : RegionName → Nat → Cell Ext)
    (i : Fin 128) : Ext :=
  (profile rest).fp32Load ((mem region i.val).read .real)

def square (rest : Algebra Ext) {shape : TileShape} (values : Values Ext .real shape) :
    Values Ext .real shape :=
  fun i=>(profile rest).binary p32 .real .mul (values i) (values i)

def inverse (rest : Algebra Ext) (count : ℝ) (total : Ext) : Ext :=
  let M := profile rest
  let variance := M.binary p32 .real .div total (M.literal p32 .real count)
  M.unary p32 .rsqrt (M.binary p32 .real .add variance (M.literal p32 .real 0.000001))

def queryTotal (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) (head : Nat)
    (row : Fin 16) : Ext :=
  if candidate then
    (profile rest).reduceSum p32 (shape:=[16,2048]) 1 Bool.true (square rest (allQueries rest mem)) (row,0,PUnit.unit)
  else
    (profile rest).reduceSum p32 (shape:=[16,128]) 1 Bool.true (square rest (loadedQuery rest mem head)) (row,0,PUnit.unit)

def keyTotal (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) (head : Nat)
    (col : Fin 16) : Ext :=
  if candidate then
    (profile rest).reduceSum p32 (shape:=[2048,16]) 0 Bool.true (square rest (allKeys rest mem)) (0,col,PUnit.unit)
  else
    (profile rest).reduceSum p32 (shape:=[128,16]) 0 Bool.true (square rest (loadedKey rest mem head)) (0,col,PUnit.unit)

def applyNorm (rest : Algebra Ext) (data inv weight : Ext) : Ext :=
  let M := profile rest
  M.cast none .real .bf16 (M.binary p32 .real .mul (M.binary p32 .real .mul data inv) weight)

def normalizedQuery (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) (head : Nat) :
    Values Ext .bf16 [16,128] :=
  fun i=>applyNorm rest (loadedQuery rest mem head i)
    (inverse rest (if candidate then 2048 else 128) (queryTotal rest candidate mem head i.1))
    (loadedWeight rest "qw" mem i.2.1)

def normalizedKey (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext) (head : Nat) :
    Values Ext .bf16 [128,16] :=
  fun i=>applyNorm rest (loadedKey rest mem head i)
    (inverse rest (if candidate then 2048 else 128) (keyTotal rest candidate mem head i.2.1))
    (loadedWeight rest "kw" mem i.1)

def scores (rest : Algebra Ext) (q : Values Ext .bf16 [16,128]) (k : Values Ext .bf16 [128,16]) :
    Values Ext .real [16,16] :=
  let M := profile rest
  fun i=>M.cast p32 .real .real (M.binary p32 .real .add
    (M.binary p32 .real .mul
      (M.cast p32 .bf16 .real (M.cast none .fp32 .bf16 (dot rest q k i)))
      (OnExt.scale M (dot rest) (dot_supported rest)))
    (if i.1.val < i.2.1.val then M.negInf else M.literal p32 .real 0))

def exponentials (rest : Algebra Ext) (s : Values Ext .real [16,16]) : Values Ext .real [16,16] :=
  let M := profile rest
  fun i=>M.unary p32 .exp (M.binary p32 .real .sub (s i)
    (M.reduceMax p32 (shape:=[16,16]) 1 Bool.true s (i.1,0,PUnit.unit)))

def probabilities (rest : Algebra Ext) (q : Values Ext .bf16 [16,128]) (k : Values Ext .bf16 [128,16]) :
    Values Ext .bf16 [16,16] :=
  let M := profile rest
  let ex := exponentials rest (scores rest q k)
  fun i=>M.cast none .real .bf16 (M.binary p32 .real .div (ex i)
    (M.reduceSum p32 (shape:=[16,16]) 1 Bool.true ex (i.1,0,PUnit.unit)))

def result (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head : Nat)
    (q : Values Ext .bf16 [16,128]) (k : Values Ext .bf16 [128,16]) :
    Values Ext .bf16 [16,128] :=
  fun i=>(profile rest).cast none .fp32 .bf16 (dot rest (probabilities rest q k) (OnExt.vValues mem 16 128 head) i)

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

