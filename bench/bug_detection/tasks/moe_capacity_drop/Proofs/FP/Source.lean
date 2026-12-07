import bench.bug_detection.tasks.moe_capacity_drop.Kernels
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.Prefix

namespace VeriTile.Triton.FP.MoECapacityDrop
open VeriTile Triton FP.Structural
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 6200000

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

def pickCode := slots.take 3
def counterCode := (slots.drop 3).take 3
def counterBody :=
  match counterCode[1]? with
  | some (.forRangeDyn _ _ _ _ body)=>body
  | _=>[]
def weightLoads := (slots.drop 6).take 2
def activationCode := (slots.drop 8).take 4
def downCode := (slots.drop 12).take 2
def storeCode := slots.drop 14

theorem reference_source : Kernels.original=MoETopKRenorm.source Bool.false := rfl

theorem candidate_code :
    candidateCode=MoEProbabilitiesOnInput.prefixCode++([candidateExperts]++sharedCode) := rfl

theorem token_loop_code :
    candidateExperts=.forRangeDyn "token" (.constNat 0) (.constNat 16) (.constNat 1) tokens := rfl

theorem slot_loop_code :
    tokens=[.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) slots] := rfl

theorem slot_code :
    slots=pickCode++(counterCode++(weightLoads++(activationCode++(downCode++storeCode)))) := rfl

theorem common_pick : pickCode=expertLoadCode.take 3 := rfl
theorem common_weights : weightLoads=expertLoadCode.drop 3 := rfl
theorem common_activation : activationCode=expertActivationCode := rfl
theorem common_down : downCode=expertDownCode := rfl

#axiomsClean reference_source
#axiomsClean candidate_code
#axiomsClean slot_code
end
end VeriTile.Triton.FP.MoECapacityDrop
