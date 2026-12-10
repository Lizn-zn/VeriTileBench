import bench.tritonbench_g.rms_rbe_matmul.Proofs.RoundedFragments

namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul KernelSource
noncomputable section
set_option maxHeartbeats 7000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem loopCode_conn (r : Rounding) (plans : Plans) (fp8 : Bool) (p : Parameters) (s : State Ext) :
    run (model r plans) (loopCode fp8 p) s = run (engine (actualOps r plans)) (loopCode fp8 p) s ∧
    ∀ bounds, Safety.traceSafeList (model r plans) bounds (loopCode fp8 p) s ↔
      Safety.traceSafeList (engine (actualOps r plans)) bounds (loopCode fp8 p) s := by
  let M := model r plans
  let A := engine (actualOps r plans)
  have ha := RmsMatmulRbeScalarDomain.range_header M (headerArguments p) s
  have hb := RmsMatmulRbeScalarDomain.range_header A (headerArguments p) s
  have h := rangeInt_backend_congruence M A "step" 0 (steps p) 1 (loop fp8 p)
    (loop_run r plans fp8 p) (fun bounds s=>loop_safe r plans fp8 p s bounds) s
  rw [loopCode_header]
  constructor
  · change run M _ s=run A _ s
    simp only [run,step,ha.1,ha.2.1,ha.2.2,hb.1,hb.2.1,hb.2.2,Option.bind_some]
    simpa [Option.bind, headerArguments, steps] using congrArg (fun v : Option (State Ext) => v.bind some) h.1
  · intro bounds
    have sa := RmsMatmulRbeScalarDomain.IOSafety.range_header_safe M (headerArguments p) s bounds
    have sb := RmsMatmulRbeScalarDomain.IOSafety.range_header_safe A (headerArguments p) s bounds
    change Safety.traceSafeList M bounds _ s ↔ Safety.traceSafeList A bounds _ s
    simp only [Safety.traceSafeList_cons,Safety.traceSafeList_nil,implies_true,forall_const,and_true,
      Safety.stepSafe_unfold,sa.1,sa.2.1,sa.2.2,sb.1,sb.2.1,sb.2.2,
      ha.1,ha.2.1,ha.2.2,hb.1,hb.2.1,hb.2.2]
    simpa [headerArguments, steps] using h.2 bounds


private def Cong (r : Rounding) (plans : Plans) (code : List ComputeStmt) : Prop :=
  ∀ s, run (model r plans) code s=run (engine (actualOps r plans)) code s ∧
    ∀ bounds,Safety.traceSafeList (model r plans) bounds code s ↔
      Safety.traceSafeList (engine (actualOps r plans)) bounds code s

private theorem conc (r : Rounding) (plans : Plans) (c d : List ComputeStmt)
    (hc : Cong r plans c) (hd : Cong r plans d) : Cong r plans (c++d) := by
  intro s
  exact append_backend_congruence (model r plans) (engine (actualOps r plans)) c d
    (fun t=>(hc t).1) (fun t=>(hd t).1)
    (fun b t=>(hc t).2 b) (fun b t=>(hd t).2 b) s

theorem source_congr (r : Rounding) (plans : Plans) (fp8 : Bool) (p : Parameters) (s : State Ext) :
    exec (model r plans) (kernel fp8 p) s=exec (engine (actualOps r plans)) (kernel fp8 p) s ∧
    ∀ bounds,TraceSafe (model r plans) bounds (kernel fp8 p) s ↔
      TraceSafe (engine (actualOps r plans)) bounds (kernel fp8 p) s := by
  have h : Cong r plans (kernel fp8 p).surfaceBody := by
    rw [source_split]
    apply conc
    · apply conc
      · apply conc
        · apply conc
          · exact fun s=>⟨prefix_run r plans fp8 p s,fun b=>prefix_safe r plans fp8 p s b⟩
          · exact loopCode_conn r plans fp8 p
        · exact fun s=>⟨statistics_run r plans fp8 p s,fun b=>statistics_safe r plans fp8 p s b⟩
      · exact fun s=>⟨rotation_run r plans fp8 p s,fun b=>rotation_safe r plans fp8 p s b⟩
    · exact fun s=>⟨stores_run r plans fp8 p s,fun b=>stores_safe r plans fp8 p s b⟩
  exact h s

#axiomsClean source_congr
end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
