import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedGrid
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole
noncomputable section
set_option maxHeartbeats 4000000

def witness : Parameters :=
  { q:="Q",k:="K",v:="V",bias:="Bias",output:="O",scale:=1,scaleWord:=0x3f800000
    qBatchStride:=16,qHeadStride:=16,qRowStride:=16,qColStride:=1
    kBatchStride:=16,kHeadStride:=16,kSeqStride:=16,kDimStride:=1
    vBatchStride:=16,vHeadStride:=16,vSeqStride:=16,vDimStride:=1
    outBatchStride:=16,outHeadStride:=16,outRowStride:=16,outColStride:=1
    biasBatchStride:=128,biasHeadStride:=128,biasRowStride:=128
    batches:=1,heads:=1,length:=1,blockM:=16,blockN:=16,head:=16,biasLast:=64,biasNumel:=128 }

def witness_guard : Guard witness := by
  refine ⟨⟨by decide,by decide,by decide,rfl,rfl⟩,by decide,?_,?_,?_,?_,?_,?_⟩
  · intro _
    refine ⟨[0,1,2,3],by decide,?_⟩
    simp [Layout.Guarded,Layout.width,extentAt,strideAt,oStrides,witness]
  · intro _;decide
  · intro _ s hs
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hs
    rcases hs with rfl|rfl|rfl|rfl|rfl <;> decide
  · intro _ s hs v hv
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hs
    rcases hs with rfl|rfl|rfl|rfl|rfl
    all_goals simp only [List.mem_cons,List.not_mem_nil,or_false] at hv
    all_goals rcases hv with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl <;> decide
  · intro _ s hs
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hs
    rcases hs with rfl|rfl|rfl|rfl <;> decide
  · intro _;decide

def witnessDtype (bf16 : Bool) : TileDType := if bf16 then .bf16 else .fp16

theorem legal_inputs (bf16 : Bool) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io (witnessDtype bf16) witness).Inputs,
      IO.FP.admissible (witnessDtype bf16) witness vals ∧ StandardInputs (IO.FP.io (witnessDtype bf16) witness) vals ∧
      ∃ b s,(IO.FP.io (witnessDtype bf16) witness).InBounds b vals ∧ (IO.FP.io (witnessDtype bf16) witness).InputCells vals s := by
  let d:=witnessDtype bf16
  let io:=IO.FP.io d witness
  let vals:io.Inputs:=fun k _=>defaultValue io.inputs[k].dtype
  let s:State Ext:={mem:=fun _ _=>Cell.mk d (defaultValue d),regs:=fun _ _ _=>none,pids:=fun _=>0,numPids:=fun _=>1,undef:=fun dt _ _=>defaultValue dt}
  let b (rg : RegionName):=if rg∈io.buffers then 128 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨⟨witness_guard⟩,fun _=>⟨by decide,by decide,by decide,by decide⟩⟩,?_,b,s,?_,?_⟩
  · cases bf16 <;> intro k j act <;> change Fin 4 at k <;> fin_cases k <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun rg h=>if_neg h,?_,?_,?_⟩
    · intro k j act
      change Fin 4 at k
      fin_cases k
      · change TileIndex [1,1,1,16] at j
        change j.1.val*16+j.2.1.val*16+j.2.2.1.val*16+j.2.2.2.1.val*1 < b "Q"
        have bound : b "Q"=128 := by simp [b,io,IO.FP.io,ofMemory,Interface.layout,witness]
        rw [bound]
        omega
      · change TileIndex [1,1,1,16] at j
        change j.1.val*16+j.2.1.val*16+j.2.2.1.val*16+j.2.2.2.1.val*1 < b "K"
        have bound : b "K"=128 := by simp [b,io,IO.FP.io,ofMemory,Interface.layout,witness]
        rw [bound]
        omega
      · change TileIndex [1,1,1,16] at j
        change j.1.val*16+j.2.1.val*16+j.2.2.1.val*16+j.2.2.2.1.val*1 < b "V"
        have bound : b "V"=128 := by simp [b,io,IO.FP.io,ofMemory,Interface.layout,witness]
        rw [bound]
        omega
      · change TileIndex [1,1,1,128] at j
        change j.1.val*128+j.2.1.val*128+j.2.2.1.val*128+j.2.2.2.1.val*1 < b "Bias"
        have bound : b "Bias"=128 := by simp [b,io,IO.FP.io,ofMemory,Interface.layout,witness]
        rw [bound]
        omega
    · intro o j act
      change Fin 1 at o
      fin_cases o
      change TileIndex [1,1,1,16] at j
      have h₁:j.1.val=0:=by omega
      have h₂:j.2.1.val=0:=by omega
      have h₃:j.2.2.1.val=0:=by omega
      have h₄:=j.2.2.2.1.isLt
      simp [b,io,IO.FP.io,ofMemory,Interface.layout,Interface.shape,Whole.offset,oStrides,witness,h₁,h₂,h₃]
      omega
    · intro k;exact k.elim0
  · intro k j act
    change Fin 4 at k
    cases bf16 <;> fin_cases k <;> rfl
#axiomsClean witness_guard
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
