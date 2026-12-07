import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtRegisters

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false

abbrev p32 : Option ComputeDType := some .fp32

def blockKey (mem : RegionName → Nat → Cell Ext) (head block : Nat) : Values Ext .bf16 [128,16] :=
  fun i=>(mem "k" ((head*64+(block*16+i.2.1.val))*128+i.1.val)).read .bf16

def blockValue (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head block : Nat) :
    Values Ext .real [16,128] :=
  fun i=>(profile rest).cast p32 .bf16 .real
    ((mem "v" ((head*64+(block*16+i.1.val))*128+i.2.1.val)).read .bf16)

def blockLogits (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (head block : Nat) :
    Values Ext .real [64,16] :=
  let M := profile rest
  let score := dot16 rest (OnExt.qValues mem 64 128 head) (blockKey mem head block)
  fun i=>
    let current := M.binary p32 .real .mul (M.cast p32 .bf16 .real (M.cast p32 .fp32 .bf16 (score i)))
      (OnExt.scale M (dot16 rest) (dot16_available rest))
    M.binary p32 .real .add current
      (if i.1.val<block*16+i.2.1.val then M.negInf else M.literal p32 .real 0)

def blockNextMax (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (head block : Nat) (acc : Accumulator) : Values Ext .real [64,1] :=
  let M := profile rest
  let maximum := M.reduceMax p32 (shape:=[64,16]) 1 Bool.true (blockLogits rest mem head block)
  fun i=>M.binary p32 .real .max (acc.max i) (maximum i)

def blockAlpha (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (head block : Nat) (acc : Accumulator) : Values Ext .real [64,1] :=
  let M := profile rest
  let next := blockNextMax rest mem head block acc
  fun i=>M.unary p32 .exp (M.binary p32 .real .sub (acc.max i) (next i))

def blockWeights (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (head block : Nat) (acc : Accumulator) : Values Ext .real [64,16] :=
  let M := profile rest
  let next := blockNextMax rest mem head block acc
  fun i=>M.unary p32 .exp (M.binary p32 .real .sub (blockLogits rest mem head block i)
    (next (i.1,0,PUnit.unit)))

def blockNextSum (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (head block : Nat) (acc : Accumulator) : Values Ext .real [64,1] :=
  let M := profile rest
  let alpha := blockAlpha rest mem head block acc
  let total := M.reduceSum p32 (shape:=[64,16]) 1 Bool.true (blockWeights rest mem head block acc)
  fun i=>M.binary p32 .real .add (M.binary p32 .real .mul (acc.sum i) (alpha i)) (total i)

def blockNextNumerator (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext)
    (head block : Nat) (acc : Accumulator) : Values Ext .real [64,128] :=
  let M := profile rest
  let alpha := blockAlpha rest mem head block acc
  let product := dot32 (blockWeights rest mem head block acc) (blockValue rest mem head block)
  fun i=>M.binary p32 .real .add
    (M.binary p32 .real .mul (acc.numerator i) (alpha (i.1,0,PUnit.unit))) (product i)


end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
