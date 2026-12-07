import bench.support.FP.Lemmas.MoEPacked.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked
open VeriTile Triton
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 11000000

def setupCode (tokens : Nat) := (prefixCode tokens).take 5

def scoreCode (tokens : Nat) := ((prefixCode tokens).drop 5).take 6

def routingStmt (tokens : Nat) := ((prefixCode tokens)[11]?).getD emptyLoop

def routingCode (tokens : Nat) :=
  match routingStmt tokens with
  | .forRangeDyn _ _ _ _ code => code
  | _ => []

def probabilityCode (tokens : Nat) := (prefixCode tokens).drop 12

theorem prefix_parts (tokens : Nat) :
    prefixCode tokens = setupCode tokens ++ scoreCode tokens ++
      [routingStmt tokens] ++ probabilityCode tokens := rfl

theorem routing_stmt (tokens : Nat) :
    routingStmt tokens = .forRangeDyn "slot" (.constNat 0) (.constNat 6) (.constNat 1) (routingCode tokens) := rfl

#axiomsClean prefix_parts
#axiomsClean routing_stmt
end
end VeriTile.Triton.FP.MoEPacked

