import bench.support.FP.Lemmas.StableTopK.Trace
import VeriTile.Triton.Float.ProgramIO

namespace VeriTile.Triton.FP.BaddbmmMask
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section

theorem bind_source_trace {α : Type} [Inhabited α] (kernel : ComputeKernel) (M : Algebra α)
    (bounds : RegionName→Nat) (s t : State α) (code : List ComputeStmt)
    (source : kernel.surfaceBody=code)
    (initial : (⟨kernel,M,[],Bool.false,fun _=>0,fun _=>Bool.true,none⟩ : Invocation α).initial s=s)
    (trace : Trace M bounds code s t) :
    ScheduleSafe bounds [{kernel:=kernel,backend:=M,pids:=fun _=>0}] s ∧
      runSchedule [{kernel:=kernel,backend:=M,pids:=fun _=>0}] s=some t := by
  have safe : Safety.traceSafeList M bounds kernel.surfaceBody s := by
    rw [source]
    exact trace.safe
  have ran : run M kernel.surfaceBody s=some t := by
    rw [source]
    exact trace.ran
  exact ⟨by simpa only [scheduleSafe_singleton,Invocation.Safe,TraceSafe,initial] using safe,
    by simpa only [runSchedule_singleton,Invocation.run,exec,initial] using ran⟩

#axiomsClean bind_source_trace
end
end VeriTile.Triton.FP.BaddbmmMask
