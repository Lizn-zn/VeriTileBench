import bench.tritonbench_g.fused_rotary_embedding.Proofs.RoundedExecution
import bench.tritonbench_g.fused_rotary_embedding.Proofs.RawGrid

namespace VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
open VeriTile.Triton FP.Structural FusedRotaryEmbedding
open Source
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000
variable {α : Type} [Inhabited α]

def view (M : Algebra α) (m : Mem α) : Memory α := fun r o=>M.fp32Load (rawValues m r o)

theorem raw_pair (M : Algebra α) (c : Config)
    (pid : Program) (m : Mem α) (key high : Bool) (i : HalfLane (parameters c.shape))
    (hi : i.1.val < c.shape.half) :
    pair M (parameters c.shape) (state pid m) key high i =
      .mk .real (component (pairValues c.shape (fun _=>ops M) (work c.shape pid key i.1.val)
        (view M m)) high) := by
  simp only [pair,load,active_nat,hi,ite_true,dataOffset_nat,coefficientOffset_nat]
  cases key <;> simp [state,view,rawValues,region,pairValues,work,Kind.input]

theorem raw_rotation_scatter (M : Algebra α) (c : Config) (hc : c.Valid)
    (pid : Program) (ht : pid.2 < c.shape.tokens) (entry : Mem α)
    (hm : MetadataBinding c entry) (key high : Bool) (st : State α) :
    (scatter (TileShape.allIndices [(parameters c.shape).BLOCK_HALF])
      (if key then "k_cache" else "q") (active (parameters c.shape))
      (if key then cacheOffset (parameters c.shape) (state pid entry) high
       else dataOffset (parameters c.shape) (state pid entry) Bool.false high)
      (pair M (parameters c.shape) (state pid entry) key high) st).mem =
    rawCommit (rotationWrites c (ops M) pid key high (view M entry)) st.mem := by
  have h := raw_scatter (if key then .k else .q) c.shape.halfBlock c.shape.half (half_covered c.shape)
    (active (parameters c.shape))
    (if key then cacheOffset (parameters c.shape) (state pid entry) high
      else dataOffset (parameters c.shape) (state pid entry) Bool.false high)
    (pair M (parameters c.shape) (state pid entry) key high)
    (fun i=>c.output (work c.shape pid key i) high)
    (fun i=>component (pairValues c.shape (fun _=>ops M) (work c.shape pid key i) (view M entry)) high)
    (active_nat c.shape)
    (by intro i hi; have ha : i.1.val<c.shape.half := (active_nat _ _).mp hi
        cases key <;> simp [raw_cacheOffset c hc pid ht entry hm high i ha,Config.output,work])
    (by intro i hi; exact raw_pair M c pid entry key high i ((active_nat _ _).mp hi)) st
  cases key <;> simpa [rotationWrites,work,region,Kind.output,parameters] using h

theorem raw_v_scatter (M : Algebra α) (c : Config) (hc : c.Valid) (pid : Program)
    (ht : pid.2<c.shape.tokens) (entry : Mem α) (hm : MetadataBinding c entry) (st : State α) :
    (scatter (TileShape.allIndices [(parameters c.shape).BLOCK_DIM]) "v_cache"
      (fun i=>i.1.val<(parameters c.shape).HEAD_DIM)
      (valueCacheOffset (parameters c.shape) (state pid entry))
      (fun i=>.mk .real (M.fp32Load (((state pid entry).mem "v"
        (valueOffset (parameters c.shape) (state pid entry) i)).read .real))) st).mem =
      rawCommit (vWrites c pid (view M entry)) st.mem := by
  apply raw_scatter .v c.shape.fullBlock c.shape.width (full_covered c.shape)
    _ _ _ (fun i=>c.shape.cache Bool.false (c.block pid.2) (pid.1/c.shape.groups) (c.slot pid.2) i)
    (fun i=>(view M entry) .v (c.shape.data .v pid.2 (pid.1/c.shape.groups) i))
  · intro i; rfl
  · intro i _; exact raw_valueCacheOffset c hc pid ht entry hm i
  · intro i _
    rw [valueOffset_nat]
    rfl

theorem raw_written_memory (M : Algebra α) (c : Config) (hc : c.Valid)
    (pid : Program) (ht : pid.2<c.shape.tokens) (m : Mem α) (hm : MetadataBinding c m) :
    (written M (parameters c.shape) (state pid m)).mem = rawCommit (programWrites c (ops M) pid (view M m)) m := by
  let s := state pid m
  let q0 := scatter (TileShape.allIndices [c.shape.halfBlock]) "q" (active (parameters c.shape))
    (dataOffset (parameters c.shape) s Bool.false Bool.false)
    (pair M (parameters c.shape) s Bool.false Bool.false) s
  have hq0 : q0.mem = rawCommit (rotationWrites c (ops M) pid Bool.false Bool.false (view M m)) m :=
    raw_rotation_scatter M c hc pid ht m hm Bool.false Bool.false s
  let q1 := scatter (TileShape.allIndices [c.shape.halfBlock]) "q" (active (parameters c.shape))
    (dataOffset (parameters c.shape) s Bool.false Bool.true)
    (pair M (parameters c.shape) s Bool.false Bool.true) q0
  have hq1 : q1.mem = rawCommit (rotationWrites c (ops M) pid Bool.false Bool.true (view M m)) q0.mem :=
    raw_rotation_scatter M c hc pid ht m hm Bool.false Bool.true q0
  by_cases leader : pid.1%c.shape.groups=0
  · let k0 := scatter (TileShape.allIndices [c.shape.halfBlock]) "k_cache" (active (parameters c.shape))
      (cacheOffset (parameters c.shape) s Bool.false)
      (pair M (parameters c.shape) s Bool.true Bool.false) q1
    have hk0 : k0.mem = rawCommit (rotationWrites c (ops M) pid Bool.true Bool.false (view M m)) q1.mem :=
      raw_rotation_scatter M c hc pid ht m hm Bool.true Bool.false q1
    let k1 := scatter (TileShape.allIndices [c.shape.halfBlock]) "k_cache" (active (parameters c.shape))
      (cacheOffset (parameters c.shape) s Bool.true)
      (pair M (parameters c.shape) s Bool.true Bool.true) k0
    have hk1 : k1.mem = rawCommit (rotationWrites c (ops M) pid Bool.true Bool.true (view M m)) k0.mem :=
      raw_rotation_scatter M c hc pid ht m hm Bool.true Bool.true k0
    have hv := raw_v_scatter M c hc pid ht m hm k1
    rw [hk1,hk0,hq1,hq0] at hv
    simpa only [written,programWrites,state,parameters,leader,ite_true,
      rawCommit,List.foldl_append] using hv
  · rw [hq0] at hq1
    simpa only [written,programWrites,state,parameters,leader,ite_true,ite_false,
      rawCommit,List.foldl_append,List.foldl_nil] using hq1

theorem written_mem_congr (M : Algebra α) (p : Parameters)
    (s t : State α) (hm : s.mem = t.mem) (hp : s.pids = t.pids) :
    (written M p s).mem = (written M p t).mem := by
  by_cases leader : s.pids 0%p.KV_GROUP_NUM=0
  all_goals
    have leader' := leader
    rw [hp] at leader'
    simp only [written,leader,leader',ite_true,ite_false]
    simp only [scatter,
    VeriTile.Bench.TritonBenchG.KcacheCopyTriton.TypedCopy.masked_scatter_memory,
    dataOffset,coefficientOffset,cacheOffset,valueOffset,valueCacheOffset,pair,load,past,block,slot,head,hm,hp]


#axiomsClean raw_pair
#axiomsClean raw_written_memory
end
end VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.Actual
