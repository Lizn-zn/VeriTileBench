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
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 5500000
set_option linter.unusedVariables false


def tokenInput (mem : RegionName → Nat → Cell Ext) (token : Nat) : Values Ext .bf16 [1,2048] :=
  fun i=>(mem "x" (token*2048+i.2.1.val)).read .bf16

def gateInput (mem : RegionName → Nat → Cell Ext) (region : RegionName) (expert : Nat) :
    Values Ext .bf16 [2048,640] :=
  fun i=>(mem region (expert*1310720+i.2.1.val*2048+i.1.val)).read .bf16

def downInput (mem : RegionName → Nat → Cell Ext) (expert : Nat) : Values Ext .bf16 [640,2048] :=
  fun i=>(mem "down" (expert*1310720+i.2.1.val*640+i.1.val)).read .bf16

def dotOutput (rest : Algebra Ext) {a b c : Nat} (x : Values Ext .bf16 [a,b])
    (y : Values Ext .bf16 [b,c]) : Values Ext .bf16 [a,c] :=
  fun i=>(profile rest).cast none .fp32 .bf16 (dot16 rest x y i)

def siluValue (rest : Algebra Ext) (g : Ext) : Ext :=
  let M := profile rest
  let w := M.cast p32 .bf16 .real g
  M.cast none .real .bf16 (M.binary p32 .real .mul w (M.unary p32 .sigmoid w))

def activationValue (rest : Algebra Ext) (gate up : Ext) : Ext :=
  let M := profile rest
  M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul (siluValue rest gate) up)

def expertActivation (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (token expert : Nat) :
    Values Ext .bf16 [1,640] :=
  let x := tokenInput mem token
  let g := dotOutput rest x (gateInput mem "gate" expert)
  let u := dotOutput rest x (gateInput mem "up" expert)
  fun i=>activationValue rest (g i) (u i)

def expertValue (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (token expert : Nat) :
    Values Ext .bf16 [1,2048] :=
  dotOutput rest (expertActivation rest mem token expert) (downInput mem expert)

def outputAfter (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (token expert slot : Nat) :
    Values Ext .bf16 [1,2048] :=
  let M := profile rest
  let y := expertValue rest mem token expert
  fun i=>
    let w := (mem "route_prob" (token*6+slot)).read .bf16
    let acc := (mem "out" (token*2048+i.2.1.val)).read .bf16
    let weighted := M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul w (y i))
    M.cast none .bf16 .bf16 (M.binary p32 .bf16 .add acc weighted)

structure Dispatch (s : State Ext) (token slot : Nat) : Prop where
  tokenIndex : s.regs .nat [] "token"=some (fun _=>token)
  axes : Axes s
  index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot

structure ExpertInputs (s : State Ext) (token slot : Nat) : Prop where
  axes : Axes s
  tokenIndex : s.regs .nat [] "token"=some (fun _=>token)
  slotIndex : s.regs .nat [] "slot"=some (fun _=>slot)
  expertIndex : s.regs .nat [] "expert"=some (fun _=>slot)
  routingWeight : s.regs .bf16 [] "weight"=some (fun _=>(s.mem "route_prob" (token*6+slot)).read .bf16)
  input : s.regs .bf16 [1,2048] "xin"=some (tokenInput s.mem token)
  gate : s.regs .bf16 [2048,640] "wg"=some (gateInput s.mem "gate" slot)
  up : s.regs .bf16 [2048,640] "wu"=some (gateInput s.mem "up" slot)

structure ExpertActivated (rest : Algebra Ext) (s : State Ext) (token slot : Nat) : Prop where
  axes : Axes s
  tokenIndex : s.regs .nat [] "token"=some (fun _=>token)
  expertIndex : s.regs .nat [] "expert"=some (fun _=>slot)
  routingWeight : s.regs .bf16 [] "weight"=some (fun _=>(s.mem "route_prob" (token*6+slot)).read .bf16)
  activation : s.regs .bf16 [1,640] "act"=some (expertActivation rest s.mem token slot)

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 5500000
set_option linter.unusedVariables false


def expertLoadCode := expertCode.take 5
def expertActivationCode := (expertCode.drop 5).take 4
def expertFinishCode := expertCode.drop 9

theorem expert_split : expertCode=expertLoadCode++(expertActivationCode++expertFinishCode) := rfl

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

