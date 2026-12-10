import bench.tritonbench_g.chunk_gla_fwd.Proofs.RoundedFrameGap
import bench.tritonbench_g.chunk_gla_fwd.Proofs.FPDiagonalComplete
namespace VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ChunkGlaFwd
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

def splitStore : ComputeStmt := .store .real [16]
  (.region "scratch" (.add .nat .scalarR (.ref .nat [16] "o_A") (.ref .nat [] "j")))
  (.compute (.alg .fp32 (.ref .real [16] "b_A"))) (.mask (.ref .bool [16] "m_A"))

theorem split_store_source (scale : ℝ) : (FPDiagonal.parts Bool.true ⟨1,257,16,16,128,1⟩ scale).body[7]?=some splitStore := rfl

theorem actual_store_tag (M : Algebra Ext) (s : State Ext) (v : Values Ext .real [16])
    (ho : s.regs .nat [16] "o_A"=some (fun i=>i.1.val*16))
    (hj : s.regs .nat [] "j"=some (fun _=>0))
    (hv : s.regs .real [16] "b_A"=some v)
    (hm : s.regs .bool [16] "m_A"=some (fun i=>decide (i.1.val=0))) :
    ∃ t,step M splitStore s=some t ∧ t.mem "scratch" 0=.mk .real (v (0,())) := by
  simp [splitStore,step,evalExpr,evalComputeOp,evalOp_unfold,store,ComputeDType.eraseDType,ho,hj,hv,hm,
    numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,Region.cast]
  have h:=State.masked_readback_active (shape:=[16]) (α:=Ext) "scratch" (fun i=>i.1.val*16)
    (fun i=>.mk .real (v i)) (fun i=>i.1.val=0) s (0,()) rfl
    (by intro a b ha hb eq; exact Prod.ext (Fin.ext (by omega)) (Subsingleton.elim _ _))
  exact h

theorem local_frame_conflict (M : Algebra Ext) (s : State Ext) (v : Values Ext .real [16])
    (ho : s.regs .nat [16] "o_A"=some (fun i=>i.1.val*16))
    (hj : s.regs .nat [] "j"=some (fun _=>0))
    (hv : s.regs .real [16] "b_A"=some v)
    (hm : s.regs .bool [16] "m_A"=some (fun i=>decide (i.1.val=0)))
    (init : s.mem "scratch" 0=.mk .fp32 (.fin 0)) :
    ∃ t,step M splitStore s=some t ∧ t.mem "scratch" 0≠s.mem "scratch" 0 := by
  obtain ⟨t,ran,read⟩:=actual_store_tag M s v ho hj hv hm
  refine ⟨t,ran,?_⟩
  rw [read,init]
  intro eq
  have tags:=congrArg (fun cell : Cell Ext=>match cell with | .mk d _=>d) eq
  cases tags
#axiomsClean split_store_source
#axiomsClean actual_store_tag
#axiomsClean local_frame_conflict
end
end VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
