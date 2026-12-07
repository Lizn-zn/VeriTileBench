import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.SortCut
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort

open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)

noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

def valueRanging (d : Regions) : List ComputeStmt :=
  valueRankStart d ++ [.forRangeDyn valueRanks.other (.constNat 0) (.constNat 16) (.constNat 1) (valueRankLoop d)]

def valueSelecting (d : Regions) : List ComputeStmt :=
  valueRanging d ++ (valueCutStart d ++
    [.forRangeDyn valueCuts.cutoff (.constNat 0) (.constNat 16) (.constNat 1) (valueCutLoop d)])

theorem value_code (d : Regions) : (valueSource 512 d).surfaceBody=valueSelecting d++valueCutTail d := by
  rw [valueRank_split,valueCut_split]
  simp only [valueSelecting,valueRanging,List.append_assoc]

theorem value_ranks {α : Type} [Inhabited α]
    (rest : Algebra α) (eq lt : α→α→Bool) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) (vals : Clean α)
    (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=vals i) :
    ∃ t, Trace (rankModel rest eq lt) b (valueRanging d) s t ∧
      RankReady valueRanks d t vals (computeRank eq lt vals 16) ∧ t.mem=s.mem := by
  inline_lets =>
    let M := rankModel rest eq lt
    let setup := valueRankSetup M d s
    have ready : RankReady valueRanks d setup.val vals (computeRank eq lt vals 0) :=
      valueRank_setup_ready M d s (rankModel_load rest eq lt) vals read
    have next (cur : Nat) (z : State α) (_ : cur<16)
        (ok : RankReady valueRanks d z vals (computeRank eq lt vals cur)) :
        ∃ t, run M (valueRankLoop d) (z.setReg valueRanks.other .nat [] (fun _=>cur))=some t ∧
          Safety.traceSafeList M b (valueRankLoop d) (z.setReg valueRanks.other .nat [] (fun _=>cur)) ∧
          RankReady valueRanks d t vals (computeRank eq lt vals (cur+1)) ∧ t.mem=z.mem := by
      let out := valueRankStep rest eq lt d z vals (computeRank eq lt vals cur) cur ok
      refine ⟨out.val,out.property,valueRank_step_safe rest eq lt d z vals _ cur ok b bound,?_,rfl⟩
      rw [rank_succ]
      exact valueRank_step_ready rest eq lt d z vals _ cur ok
    obtain ⟨t,ran,safe,reg,mem⟩ := loop_verified rest eq lt b d valueRanks (valueRankLoop d)
      vals 16 next 0 (by decide) setup.val ready
    exact ⟨t,Trace.concat ⟨setup.property,valueRank_setup_safe M d s b bound⟩
      (Trace.rangeStmt ran safe),reg,mem⟩

theorem value_selects {α : Type} [Inhabited α]
    (rest : Algebra α) (eq lt : α→α→Bool) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) (vals : Clean α)
    (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=vals i) :
    let chosen := selectedRanks (computeRank eq lt vals 16)
    ∃ t, Trace (rankModel rest eq lt) b (valueSelecting d) s t ∧
      CutReady valueRanks valueCuts t chosen (computeCut chosen 16) ∧ t.mem=s.mem := by
  inline_lets =>
    let M := rankModel rest eq lt
    let ranks := computeRank eq lt vals 16
    let chosen := selectedRanks ranks
    obtain ⟨ranked,rankTrace,rankReady,rankMem⟩ := value_ranks rest eq lt d s b bound vals read
    let setup := valueCutSetup M d ranked vals ranks rankReady
    have ready : CutReady valueRanks valueCuts setup.val chosen (computeCut chosen 0) :=
      valueCut_setup_ready M d ranked vals ranks rankReady
    have next (cur : Nat) (z : State α) (_ : cur<16)
        (ok : CutReady valueRanks valueCuts z chosen (computeCut chosen cur)) :
        ∃ t, run M (valueCutLoop d) (z.setReg valueCuts.cutoff .nat [] (fun _=>cur))=some t ∧
          Safety.traceSafeList M b (valueCutLoop d) (z.setReg valueCuts.cutoff .nat [] (fun _=>cur)) ∧
          CutReady valueRanks valueCuts t chosen (computeCut chosen (cur+1)) ∧ t.mem=z.mem := by
      let out := valueCutStep M d z chosen (computeCut chosen cur) cur ok
      refine ⟨out.val,out.property,valueCut_step_safe M d z chosen _ cur ok b,?_,rfl⟩
      rw [cut_succ]
      exact valueCut_step_ready M d z chosen _ cur ok
    obtain ⟨t,ran,safe,reg,mem⟩ := cut_loop M b valueRanks valueCuts (valueCutLoop d)
      chosen 16 next 0 (by decide) setup.val ready
    refine ⟨t,Trace.concat rankTrace
      (Trace.concat ⟨setup.property,valueCut_setup_safe M d ranked vals ranks rankReady b⟩
        (Trace.rangeStmt ran safe)),reg,?_⟩
    exact mem.trans ((valueCut_setup_memory M d ranked vals ranks rankReady).trans rankMem)

#axiomsClean value_code
#axiomsClean value_selects

def indexRanging (d : Regions) : List ComputeStmt :=
  indexRankStart d ++ [.forRangeDyn indexRanks.other (.constNat 0) (.constNat 16) (.constNat 1) (indexRankLoop d)]

def indexSelecting (d : Regions) : List ComputeStmt :=
  indexRanging d ++ (indexCutStart d ++
    [.forRangeDyn indexCuts.cutoff (.constNat 0) (.constNat 16) (.constNat 1) (indexCutLoop d)])

theorem index_code (d : Regions) : (indexSource 512 d).surfaceBody=indexSelecting d++indexCutTail d := by
  rw [indexRank_split,indexCut_split]
  simp only [indexSelecting,indexRanging,List.append_assoc]

theorem index_ranks {α : Type} [Inhabited α]
    (rest : Algebra α) (eq lt : α→α→Bool) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) (vals : Clean α)
    (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=vals i) :
    ∃ t, Trace (rankModel rest eq lt) b (indexRanging d) s t ∧
      RankReady indexRanks d t vals (computeRank eq lt vals 16) ∧ t.mem=s.mem := by
  inline_lets =>
    let M := rankModel rest eq lt
    let setup := indexRankSetup M d s
    have ready : RankReady indexRanks d setup.val vals (computeRank eq lt vals 0) :=
      indexRank_setup_ready M d s (rankModel_load rest eq lt) vals read
    have next (cur : Nat) (z : State α) (_ : cur<16)
        (ok : RankReady indexRanks d z vals (computeRank eq lt vals cur)) :
        ∃ t, run M (indexRankLoop d) (z.setReg indexRanks.other .nat [] (fun _=>cur))=some t ∧
          Safety.traceSafeList M b (indexRankLoop d) (z.setReg indexRanks.other .nat [] (fun _=>cur)) ∧
          RankReady indexRanks d t vals (computeRank eq lt vals (cur+1)) ∧ t.mem=z.mem := by
      let out := indexRankStep rest eq lt d z vals (computeRank eq lt vals cur) cur ok
      refine ⟨out.val,out.property,indexRank_step_safe rest eq lt d z vals _ cur ok b bound,?_,rfl⟩
      rw [rank_succ]
      exact indexRank_step_ready rest eq lt d z vals _ cur ok
    obtain ⟨t,ran,safe,reg,mem⟩ := loop_verified rest eq lt b d indexRanks (indexRankLoop d)
      vals 16 next 0 (by decide) setup.val ready
    exact ⟨t,Trace.concat ⟨setup.property,indexRank_setup_safe M d s b bound⟩
      (Trace.rangeStmt ran safe),reg,mem⟩

theorem index_selects {α : Type} [Inhabited α]
    (rest : Algebra α) (eq lt : α→α→Bool) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) (vals : Clean α)
    (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=vals i) :
    let chosen := selectedRanks (computeRank eq lt vals 16)
    ∃ t, Trace (rankModel rest eq lt) b (indexSelecting d) s t ∧
      CutReady indexRanks indexCuts t chosen (computeCut chosen 16) ∧ t.mem=s.mem := by
  inline_lets =>
    let M := rankModel rest eq lt
    let ranks := computeRank eq lt vals 16
    let chosen := selectedRanks ranks
    obtain ⟨ranked,rankTrace,rankReady,rankMem⟩ := index_ranks rest eq lt d s b bound vals read
    let setup := indexCutSetup M d ranked vals ranks rankReady
    have ready : CutReady indexRanks indexCuts setup.val chosen (computeCut chosen 0) :=
      indexCut_setup_ready M d ranked vals ranks rankReady
    have next (cur : Nat) (z : State α) (_ : cur<16)
        (ok : CutReady indexRanks indexCuts z chosen (computeCut chosen cur)) :
        ∃ t, run M (indexCutLoop d) (z.setReg indexCuts.cutoff .nat [] (fun _=>cur))=some t ∧
          Safety.traceSafeList M b (indexCutLoop d) (z.setReg indexCuts.cutoff .nat [] (fun _=>cur)) ∧
          CutReady indexRanks indexCuts t chosen (computeCut chosen (cur+1)) ∧ t.mem=z.mem := by
      let out := indexCutStep M d z chosen (computeCut chosen cur) cur ok
      refine ⟨out.val,out.property,indexCut_step_safe M d z chosen _ cur ok b,?_,rfl⟩
      rw [cut_succ]
      exact indexCut_step_ready M d z chosen _ cur ok
    obtain ⟨t,ran,safe,reg,mem⟩ := cut_loop M b indexRanks indexCuts (indexCutLoop d)
      chosen 16 next 0 (by decide) setup.val ready
    refine ⟨t,Trace.concat rankTrace
      (Trace.concat ⟨setup.property,indexCut_setup_safe M d ranked vals ranks rankReady b⟩
        (Trace.rangeStmt ran safe)),reg,?_⟩
    exact mem.trans ((indexCut_setup_memory M d ranked vals ranks rankReady).trans rankMem)

#axiomsClean index_code
#axiomsClean index_selects

end

end VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort
