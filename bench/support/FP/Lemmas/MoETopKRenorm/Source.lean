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
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.Reference
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 5000000

def emptyLoop : ComputeStmt := .forRangeDyn "" (.constNat 0) (.constNat 0) (.constNat 1) []

end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 5000000

def source (candidate : Bool) : ComputeKernel :=
  if candidate then VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.candidate
  else VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original

def program (candidate : Bool) := (source candidate).surfaceBody

def setupCode := (program Bool.false).take 5

def scoreCode := ((program Bool.false).drop 5).take 5

def routingStmt := ((program Bool.false)[10]?).getD emptyLoop

def routingCode := match routingStmt with
  | .forRangeDyn _ _ _ _ code=>code
  | _=>[]

def probabilityCode (candidate : Bool) := ((program candidate).drop 11).take (if candidate then 5 else 6)

def expertStmt := ((program Bool.false)[17]?).getD emptyLoop

def tokenCode := match expertStmt with
  | .forRangeDyn _ _ _ _ code=>code
  | _=>[]

def expertCode := match tokenCode[0]? with
  | some (.forRangeDyn _ _ _ _ code)=>code
  | _=>[]

def sharedCode := (program Bool.false).drop 18

theorem routing_stmt : routingStmt=.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) routingCode := rfl

theorem token_code : tokenCode=[.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) expertCode] := rfl

theorem expert_stmt : expertStmt=.forRangeDyn "token" (.constNat 0) (.constNat 16) (.constNat 1) tokenCode := rfl

theorem program_code (candidate : Bool) :
    program candidate=setupCode++(scoreCode++([routingStmt]++(probabilityCode candidate++([expertStmt]++sharedCode)))) := by
  cases candidate <;> rfl

#axiomsClean routing_stmt
#axiomsClean expert_stmt
#axiomsClean token_code
#axiomsClean program_code
end
end VeriTile.Triton.FP.MoETopKRenorm

