import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.Reference
import bench.support.FP.Lemmas.MoETopKRenorm.Reference
import bench.support.FP.Lemmas.MoETopKRenorm.Run
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.Reference
open VeriTile.Triton.FP.MoETopKRenorm
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 5600000

def candidateCode := Kernels.candidate.surfaceBody
def candidateExperts := candidateCode[17]?.getD emptyLoop
def tokens :=
  match candidateExperts with
  | .forRangeDyn _ _ _ _ body=>body
  | _=>[]
def slots :=
  match tokens[0]? with
  | some (.forRangeDyn _ _ _ _ body)=>body
  | _=>[]

def pickCode := slots.take 4
def projectionInputCode := (slots.drop 4).take 2
def activationCode := (slots.drop 6).take 4
def downCode := (slots.drop 10).take 2
def storeCode := slots.drop 12

theorem reference_source :
    Kernels.original=MoETopKRenorm.source Bool.false := rfl

theorem candidate_code :
    candidateCode=setupCode++(scoreCode++([routingStmt]++(probabilityCode Bool.false++([candidateExperts]++sharedCode)))) := rfl

theorem token_loop_code :
    candidateExperts=.forRangeDyn "token" (.constNat 0) (.constNat 16) (.constNat 1) tokens := rfl

theorem slot_loop_code :
    tokens=[.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) slots] := rfl

theorem slots_code :
    slots=pickCode++(projectionInputCode++(activationCode++(downCode++storeCode))) := rfl

#axiomsClean reference_source
#axiomsClean candidate_code
#axiomsClean slots_code
end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput
