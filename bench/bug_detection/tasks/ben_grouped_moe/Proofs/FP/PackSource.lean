import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Model
namespace VeriTile.Triton.FP.GroupedMoE
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.MoETopKRenorm (p32)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 8500000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false

def packInit := packing.take 1

def packTokenCode :=
  match packing[1]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ code) => code
  | _ => []

def tokenInit := packTokenCode.take 2

def packingSlot :=
  match packTokenCode[2]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ code) => code
  | _ => []

def packWrite := packTokenCode.drop 3

theorem pack_parts :
    packing = packInit ++
      [.forRangeDyn "token" (.constNat 0) (.constNat 16) (.constNat 1) (packTokenCode)] := rfl

theorem token_parts :
    packTokenCode = tokenInit ++
      [.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) (packingSlot)] ++ packWrite := rfl

#axiomsClean pack_parts
#axiomsClean token_parts
end
end VeriTile.Triton.FP.GroupedMoE
