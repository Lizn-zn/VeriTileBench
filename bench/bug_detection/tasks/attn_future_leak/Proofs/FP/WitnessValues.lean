import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.Words
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def vPayload (offset : Nat) : FP.Value .bf16 := if offset/128%16=0 then one16 else zero16

def witnessState : State Carrier where
  mem:=fun q offset=>Cell.mk .bf16 (if q="v" then value16 (vPayload offset) else value16 zero16)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem q_zero (row : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "q" (row.val*128+k.val))=value16 zero16 := by simp [witnessState,Cell.read_same]
theorem key_zero (col : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "k" (col.val*128+k.val))=value16 zero16 := by simp [witnessState,Cell.read_same]
theorem value_at (row : Fin 16) (k : Fin 128) :
    Cell.read .bf16 (witnessState.mem "v" (row.val*128+k.val))=value16 (if row.val=0 then one16 else zero16) := by
  have offset : (row.val*128+k.val)/128%16=row.val := by omega
  simp [witnessState,Cell.read_same,vPayload,offset]
#axiomsClean q_zero
#axiomsClean key_zero
#axiomsClean value_at
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph
