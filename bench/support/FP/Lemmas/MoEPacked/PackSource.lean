import bench.support.FP.Lemmas.MoEPacked.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked
open VeriTile Triton
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 11000000

def packInit (tokens : Nat) := (packCode tokens).take 1

def tokenCode (tokens : Nat) :=
  match (packCode tokens)[1]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ code) => code
  | _ => []

def tokenInit (tokens : Nat) := (tokenCode tokens).take 2

def packingSlot (tokens : Nat) :=
  match (tokenCode tokens)[2]? with
  | some (ComputeStmt.forRangeDyn _ _ _ _ code) => code
  | _ => []

def packWrite (tokens : Nat) := (tokenCode tokens).drop 3

theorem pack_parts (tokens : Nat) :
    packCode tokens = packInit tokens ++
      [.forRangeDyn "token" (.constNat 0) (.constNat tokens) (.constNat 1) (tokenCode tokens)] := rfl

theorem token_parts (tokens : Nat) :
    tokenCode tokens = tokenInit tokens ++
      [.forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) (packingSlot tokens)] ++ packWrite tokens := rfl

#axiomsClean pack_parts
#axiomsClean token_parts
end
end VeriTile.Triton.FP.MoEPacked

