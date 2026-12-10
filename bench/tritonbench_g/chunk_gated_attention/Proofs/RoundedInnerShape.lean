import bench.tritonbench_g.chunk_gated_attention.Proofs.RoundedCumulative
import bench.tritonbench_g.chunk_gated_attention.Proofs.HSourceFP
namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

def innerSource (cand : Bool) (c : HostFP.Inner) (base : Nat) : ComputeKernel :=
  if cand then (innerSumLeft c base).kernel else (innerOriginal c base).kernel

def parts (cand : Bool) (c : HostFP.Inner) (base : Nat) : Source.IntRange :=
  (Source.intRange? (innerSource cand c base).surfaceBody "i_t").getD
    ⟨[],.constInt 0,.constInt 0,.constNat 1,[],[]⟩

def branch (cand : Bool) (c : HostFP.Inner) (base : Nat) : Source.Conditional :=
  (Source.conditional? (parts cand c base).body (fun _=>Bool.true)).getD
    ⟨[],.constBool Bool.false,[],[],[]⟩

def arm (cand positive : Bool) (c : HostFP.Inner) (base : Nat) :=
  if positive then (branch cand c base).yes else (branch cand c base).no

def site (cand : Bool) (c : HostFP.Inner) : ComputeStmt :=
  let a : Op .real [c.BK,c.BV] := .ref .real _ "b_h"
  let b := HSourceFP.blockDot .fp32 c.BK c.BT c.BV
  .assign .real [c.BK,c.BV] "b_h" (.compute (.alg .fp32
    (if cand then .add .real (.consSame (.consSame .nil)) b a
     else .add .real (.consSame (.consSame .nil)) a b)))

theorem inner_split (cand : Bool) (c : HostFP.Inner) (base : Nat) :
    (innerSource cand c base).surfaceBody=(parts Bool.false c base).before++
       [.forRangeInt "i_t" (.castNatToInt (.constNat 0)) (.castNatToInt (.constNat c.NT)) (.castIntToNat (.castNatToInt (.constNat 1)))
         (parts cand c base).body]++(parts Bool.false c base).after := by
  cases cand <;> rfl

theorem branch_split (cand : Bool) (c : HostFP.Inner) (base : Nat) :
    (parts cand c base).body=(branch Bool.false c base).before++
      [.ifThenElse (.constBool c.gateK) (arm cand Bool.true c base) (arm cand Bool.false c base)] := by
  cases cand <;> rfl

theorem arm_split (cand side : Bool) (c : HostFP.Inner) (base : Nat) :
    arm cand side c base=(arm Bool.false side c base).take ((arm Bool.false side c base).length-1)++[site cand c] := by
  cases cand <;> cases side <;> rfl

#axiomsClean inner_split
#axiomsClean arm_split
end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
