import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedSafety
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels Whole SourceArithmetic
open SourceSafety (geometryState)
open VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages (foldRange range_values)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
local instance : Inhabited Word := ⟨FP.Value.zero .fp32⟩

def instanceState (pid : Nat) (s : State Ext) : State Ext :=
  {s with pids := fun ax=>if ax=0 then pid else 0}

def Post (rd : Rounding) (plans : Plans) (p : Parameters) (s t : State Ext) (a : Accumulator p) : Prop :=
  (∀ i,active p s i=Bool.true → t.mem p.output (outputOffset p s i)=.mk .fp32 (outputValues rd plans p a i)) ∧
  (∀ r o,(r≠p.output ∨ ∀ i,active p s i=Bool.true → o≠outputOffset p s i)→t.mem r o=s.mem r o)

theorem output_injective_active (p : Parameters) (s : State Ext)
    (hc : p.outputColumnStride=1) (hw : p.columns≤p.outputRowStride)
    (i j : TileIndex [p.blockRows,p.blockColumns])
    (hi : active p s i=Bool.true) (hj : active p s j=Bool.true) (he : outputOffset p s i=outputOffset p s j) : i=j :=
  FPValue.output_injective_active p {geometryState with pids:=s.pids} hc hw i j hi hj he

theorem source_offset (r : Request) (s : State Ext) (q : CIndex r) :
    outputOffset r.parameters s q=offset r (row r.parameters s q.1) (col r.parameters s q.2.1) :=
  Whole.source_offset r {geometryState with pids:=s.pids} q

theorem canonical_of_lane (r : Request) (s : State Ext) (pid : Nat) (q : CIndex r) :
    canonicalPid r (row r.parameters (instanceState pid s) q.1) (col r.parameters (instanceState pid s) q.2.1)=pid ∧
    canonicalIndex r (row r.parameters (instanceState pid s) q.1) (col r.parameters (instanceState pid s) q.2.1)=q :=
  Whole.canonical_of_lane r geometryState pid q

theorem written_post_active (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (a : Accumulator p)
    (hinj : ∀ i j, active p s i=Bool.true → active p s j=Bool.true → outputOffset p s i=outputOffset p s j → i=j) :
    Post r plans p s (written r plans p s a) a := by
  constructor
  · intro i hi
    exact FPValue.masked_readback_active _ _ _ (fun j => active p s j=Bool.true) s i hi (hinj i · hi)
  · intro r o ho
    exact State.masked_scatter_frame _ _ _ (fun i => active p s i=Bool.true) _ r o
      (ho.imp_right fun hh i _ => hh i) s


def reference (rd : Rounding) (plans : Plans) (g : Graph)
    (r : Request) (initial : State Ext) (i j : Nat) : Ext :=
  outputValues rd plans r.parameters
    (accumulated rd plans g r.parameters (instanceState (canonicalPid r i j) initial))
      (canonicalIndex r i j)

def Good (rd : Rounding) (plans : Plans) (g : Graph)
    (r : Request) (initial current : State Ext) (i j : Nat) : Prop :=
  current.mem r.C (offset r i j)=Cell.mk .fp32 (reference rd plans g r initial i j)

def Covered (r : Request) (s : State Ext) (ids : List Nat) (i j : Nat) : Prop :=
  ∃ pid∈ids, ∃ q : CIndex r, row r.parameters (instanceState pid s) q.1=i ∧
    col r.parameters (instanceState pid s) q.2.1=j

def Result (rd : Rounding) (plans : Plans) (g : Graph)
    (r : Request) (initial final : State Ext) : Prop :=
  (∀ i<r.rows, ∀ j<r.columns, Good rd plans g r initial final i j) ∧
  (∀ region o, ¬Footprint r region o → final.mem region o=initial.mem region o)


theorem accumulated_inputs (rd : Rounding) (plans : Plans)
    (g : Graph) (r : Request) (initial current : State Ext) (pid : Nat)
    (ha : ∀ o, current.mem r.A o=initial.mem r.A o)
    (hb : ∀ o, current.mem r.B o=initial.mem r.B o) :
    accumulated rd plans g r.parameters (instanceState pid current)=
      accumulated rd plans g r.parameters (instanceState pid initial) := by
  have hav (k : Nat) : aValues r.parameters (instanceState pid current) k=
      aValues r.parameters (instanceState pid initial) k := by
    funext q
    simp only [aValues,instanceState,Request.parameters,aOffset,aBase,row,rowBlock,columnsGrid]
    rw [ha]
  have hbv (k : Nat) : bValues r.parameters (instanceState pid current) k=
      bValues r.parameters (instanceState pid initial) k := by
    funext q
    simp only [bValues,instanceState,Request.parameters,bOffset,bBase,col,colBlock,columnsGrid]
    rw [hb]
  have hu : update rd plans g r.parameters (instanceState pid current)=
      update rd plans g r.parameters (instanceState pid initial) := by
    funext k a
    cases g <;> simp only [update,hav,hbv]
  unfold accumulated
  rw [hu]

theorem source_reference (rd : Rounding) (plans : Plans)
    (g : Graph) (r : Request) (initial current : State Ext) (pid : Nat)
    (ha : ∀ o, current.mem r.A o=initial.mem r.A o)
    (hb : ∀ o, current.mem r.B o=initial.mem r.B o) (q : CIndex r) :
    outputValues rd plans r.parameters (accumulated rd plans g r.parameters (instanceState pid current)) q=
      reference rd plans g r initial (row r.parameters (instanceState pid current) q.1)
        (col r.parameters (instanceState pid current) q.2.1) := by
  unfold reference
  rw [(canonical_of_lane r current pid q).1,(canonical_of_lane r current pid q).2]
  rw [accumulated_inputs rd plans g r initial current pid ha hb]

theorem program_correct (rd : Rounding) (plans : Plans)
    (g : Graph) (r : Request) (initial current : State Ext) (pid : Nat)
    (hCA : r.C≠r.A) (hCB : r.C≠r.B)
    (hA : ∀ o, current.mem r.A o=initial.mem r.A o)
    (hB : ∀ o, current.mem r.B o=initial.mem r.B o) :
    ∃ next, FP.Structural.exec (model rd plans) (Kernels.source r.schedule g r.parameters)
        (instanceState pid current)=some next ∧
      (∀ o, next.mem r.A o=initial.mem r.A o) ∧
      (∀ o, next.mem r.B o=initial.mem r.B o) ∧
      (∀ region o, ¬Footprint r region o → next.mem region o=current.mem region o) ∧
      (∀ i<r.rows, ∀ j<r.columns, Good rd plans g r initial current i j → Good rd plans g r initial next i j) ∧
      (∀ i<r.rows, ∀ j<r.columns, Covered r initial [pid] i j → Good rd plans g r initial next i j) := by
  let start := instanceState pid current
  obtain ⟨next,he,hm⟩ := execution_memory rd plans r.schedule g r.parameters start
  have hp := written_post_active rd plans r.parameters start (accumulated rd plans g r.parameters start)
    (output_injective_active r.parameters start rfl (le_max_left _ _))
  have hp' : Post rd plans r.parameters start next (accumulated rd plans g r.parameters start) := by
    simpa only [Post,hm] using hp
  obtain ⟨hv,hf⟩ := hp'
  have value (q : CIndex r) (hq : active r.parameters start q=Bool.true) :
      Good rd plans g r initial next (row r.parameters start q.1) (col r.parameters start q.2.1) := by
    have h := hv q hq
    rw [source_reference rd plans g r initial current pid hA hB q,source_offset] at h
    exact h
  refine ⟨next,he,?_,?_,?_,?_,?_⟩
  · intro o
    exact (hf r.A o (Or.inl (Ne.symm hCA))).trans (hA o)
  · intro o
    exact (hf r.B o (Or.inl (Ne.symm hCB))).trans (hB o)
  · intro region o hn
    apply hf
    by_cases hr : region=r.C
    · right
      intro q hq heq
      apply hn
      have hq' : row r.parameters start q.1<r.rows ∧ col r.parameters start q.2.1<r.columns := by
        simpa only [active,Bool.and_eq_true,decide_eq_true_eq,Request.parameters] using hq
      refine ⟨hr,?_⟩
      rw [heq,source_offset]
      exact output_bound r _ _ hq'.1 hq'.2
    · exact Or.inl hr
  · intro i hi j hj hg
    by_cases hw : ∃ q : CIndex r, active r.parameters start q=Bool.true ∧ offset r i j=outputOffset r.parameters start q
    · obtain ⟨q,hq,hw⟩ := hw
      have hq' : row r.parameters start q.1<r.rows ∧ col r.parameters start q.2.1<r.columns := by
        simpa only [active,Bool.and_eq_true,decide_eq_true_eq,Request.parameters] using hq
      rw [source_offset] at hw
      have hh := offset_injective r hj hq'.2 hw
      simpa only [hh.1,hh.2] using value q hq
    · exact (hf r.C (offset r i j) (Or.inr (by intro q hq heq; exact hw ⟨q,hq,heq⟩))).trans hg
  · intro i hi j hj hcov
    obtain ⟨p,hp,q,hrow,hcol⟩ := hcov
    have hp' : p=pid := by simpa using hp
    subst p
    have hrow' : row r.parameters start q.1=i := hrow
    have hcol' : col r.parameters start q.2.1=j := hcol
    have hq : active r.parameters start q=Bool.true := by
      simp only [active,Bool.and_eq_true,decide_eq_true_eq]
      change row r.parameters start q.1<r.rows ∧ col r.parameters start q.2.1<r.columns
      rw [hrow',hcol']
      exact ⟨hi,hj⟩
    simpa only [hrow',hcol'] using value q hq

theorem programs_correct (rd : Rounding) (plans : Plans)
    (g : Graph) (r : Request) (initial current : State Ext) (ids : List Nat)
    (hCA : r.C≠r.A) (hCB : r.C≠r.B)
    (hA : ∀ o, current.mem r.A o=initial.mem r.A o)
    (hB : ∀ o, current.mem r.B o=initial.mem r.B o) :
    ∃ final, Kernel.runPrograms (model rd plans) g r ids current=some final ∧
      (∀ o, final.mem r.A o=initial.mem r.A o) ∧
      (∀ o, final.mem r.B o=initial.mem r.B o) ∧
      (∀ region o, ¬Footprint r region o → final.mem region o=current.mem region o) ∧
      (∀ i<r.rows, ∀ j<r.columns, Good rd plans g r initial current i j → Good rd plans g r initial final i j) ∧
      (∀ i<r.rows, ∀ j<r.columns, Covered r initial ids i j → Good rd plans g r initial final i j) := by
  induction ids generalizing current with
  | nil =>
    refine ⟨current,rfl,hA,hB,fun _ _ _ => rfl,fun _ _ _ _ h => h,?_⟩
    intro i hi j hj hcov
    obtain ⟨p,hp,_⟩ := hcov
    simp at hp
  | cons pid ids ih =>
    obtain ⟨next,he,ha,hb,hframe,hkeep,hvalue⟩ := program_correct rd plans g r initial current pid hCA hCB hA hB
    obtain ⟨final,hfin,ha',hb',hframe',hkeep',hvalue'⟩ := ih next ha hb
    refine ⟨final,?_,ha',hb',?_,?_,?_⟩
    · change (FP.Structural.exec (model rd plans) (Kernels.source r.schedule g r.parameters) (instanceState pid current)).bind (Kernel.runPrograms (model rd plans) g r ids)=some final
      rw [he,Option.bind_some]
      exact hfin
    · intro region o hn
      exact (hframe' region o hn).trans (hframe region o hn)
    · intro i hi j hj hg
      exact hkeep' i hi j hj (hkeep i hi j hj hg)
    · intro i hi j hj hcov
      obtain ⟨p,hp,q,hrow,hcol⟩ := hcov
      rcases List.mem_cons.mp hp with hp | hp
      · subst p
        exact hkeep' i hi j hj (hvalue i hi j hj ⟨pid,by simp,q,hrow,hcol⟩)
      · exact hvalue' i hi j hj ⟨p,hp,q,hrow,hcol⟩


theorem cell_covered (r : Request) (s : State Ext) (i j : Nat) (hi : i<r.rows) (hj : j<r.columns) :
    Covered r s (List.range (programs r)) i j :=
  Whole.cell_covered r geometryState i j hi hj

theorem complete_grid (rd : Rounding) (plans : Plans) (graph : Graph) (r : Request) (s : State Ext)
    (ids : List Nat) (order : ids.Perm (List.range (programs r))) (hCA : r.C≠r.A) (hCB : r.C≠r.B) :
    ∃ final, Kernel.runPrograms (model rd plans) graph r ids s=some final ∧ Result rd plans graph r s final := by
  obtain ⟨final,he,_,_,hf,_,hv⟩:=programs_correct rd plans graph r s s ids hCA hCB (fun _=>rfl) (fun _=>rfl)
  refine ⟨final,he,?_,hf⟩
  intro i hi j hj
  obtain ⟨pid,hp,q,hrow,hcol⟩:=cell_covered r s i j hi hj
  exact hv i hi j hj ⟨pid,order.mem_iff.mpr hp,q,hrow,hcol⟩
#axiomsClean complete_grid
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
