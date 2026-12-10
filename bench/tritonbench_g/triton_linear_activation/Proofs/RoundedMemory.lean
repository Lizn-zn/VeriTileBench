import bench.tritonbench_g.triton_linear_activation.Proofs.RoundedLoopTail
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelValues KernelPrefix KernelLoop KernelTail
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 35000

def actualWritten (M : Algebra Ext) (mode : Mode) (p : Parameters) (s : State Ext) (acc : Accumulator Ext p) : State Ext :=
  let saved:=if p.saveInputs then actualScatter M mode p s s p.saved (savedOffset p s) acc else s
  actualScatter M mode p s saved p.output (KernelValues.outputOffset p s)
    (fun i=>KernelValues.activation M p.activation (acc i))

theorem actual_executes (r : Rounding) (plans : Plans) (mode : Mode) (p : Parameters)
    (s : State Ext) (positive : 0<p.blockInner) :
    ∃ final, exec (model r plans) (source mode p) s=some final ∧
      final.mem=(actualWritten (model r plans) mode p s (accumulated (model r plans) (dots r plans) mode p s)).mem := by
  obtain ⟨a,ha,oa⟩ := scalars_run (model r plans) p s
  obtain ⟨b,hb,rb⟩ := actual_seeds_run r plans mode p s a oa
  obtain ⟨c,hc,rc⟩ := actual_loop_run r plans mode p s b positive 0 (Nat.zero_le _) rb
  have tailReady : TailReady p s c (accumulated (model r plans) (dots r plans) mode p s) := ⟨rc.rawm,rc.rawn,rc.acc⟩
  obtain ⟨d,hd,rd,md⟩ := actual_save_run r plans mode p s c _ tailReady rc.mem
  obtain ⟨e,he,re,me⟩ := actual_activation_run r plans p s d _ rd
  obtain ⟨f,hf,mf⟩ := actual_store_run r plans mode p s e
    (if p.saveInputs then actualScatter (model r plans) mode p s s p.saved (savedOffset p s) (accumulated (model r plans) (dots r plans) mode p s) else s)
    _ re (me.trans md)
  refine ⟨f,?_,mf⟩
  change FP.Structural.run (model r plans) (source mode p).surfaceBody s=some f
  rw [source_split,front_split,tail_split]
  simp only [run_append,ha,hb,Option.bind_some,FP.Structural.run,actual_statement_eval,hc,hd,he,hf,bind,Option.bind]

theorem actual_scatter_frame (M : Algebra Ext) (mode : Mode) (p : Parameters) (geometry base : State Ext)
    (region : RegionName) (off : TileIndex [p.blockRows,p.blockColumns] → Nat) (values : Accumulator Ext p)
    (r : RegionName) (o : Nat)
    (outside : r≠region ∨ ∀ i, active p geometry i=Bool.true → o≠off i) :
    (actualScatter M mode p geometry base region off values).mem r o=base.mem r o := by
  apply State.masked_scatter_frame
  rcases outside with hr | ho
  · exact Or.inl hr
  · exact Or.inr (fun i _ hi=>ho i hi)

theorem actual_frame (M : Algebra Ext) (mode : Mode) (p : Parameters)
    (s : State Ext) (acc : Accumulator Ext p) (r : RegionName) (o : Nat)
    (ho : r≠p.output ∨ ∀ i, active p s i=Bool.true → o≠KernelValues.outputOffset p s i)
    (hs : p.saveInputs=Bool.false ∨ r≠p.saved ∨ ∀ i,active p s i=Bool.true → o≠savedOffset p s i) :
    (actualWritten M mode p s acc).mem r o=s.mem r o := by
  rw [actualWritten,actual_scatter_frame M mode p s _ _ _ _ r o ho]
  cases saved : p.saveInputs
  · simp [saved]
  · simp only [saved,if_true]
    apply actual_scatter_frame
    simpa [saved] using hs

#axiomsClean actual_executes
#axiomsClean actual_frame
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
