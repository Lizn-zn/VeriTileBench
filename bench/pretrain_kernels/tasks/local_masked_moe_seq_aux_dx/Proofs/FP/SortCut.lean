import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.SortRank

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort

open VeriTile Triton FP.Structural

noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

abbrev Picked α := Values α .bool [512,16]
abbrev IndexTile α := Values α .int [512]

def selectedRanks {α : Type} (ranks : RankTile α) : Picked α :=
  fun i=>decide (ranks i = Int.ofNat (i.1.val%16))

def advanceCut {α : Type} (chosen : Picked α) (cutoff : Nat) (acc : IndexTile α) : IndexTile α :=
  fun i=>acc i + Int.ofNat (TileShape.discreteBoolSum (shape:=[512,16]) 1 Bool.false
    (fun j=>chosen j && decide (cutoff < j.2.1.val)) i)

def computeCut {α : Type} (chosen : Picked α) (stop : Nat) : IndexTile α :=
  (List.range stop).foldl (fun acc cutoff=>advanceCut chosen cutoff acc) (fun _=>0)

theorem cut_succ {α : Type} (chosen : Picked α) (cutoff : Nat) :
    computeCut chosen (cutoff+1)=advanceCut chosen cutoff (computeCut chosen cutoff) := by
  simp [computeCut,List.range_succ,List.foldl_append]

structure CutNames where
  selected : RegName
  count : RegName
  cutoff : RegName

def valueCuts : CutNames := ⟨"r9_selected","r9_value","r9_cutoff"⟩
def indexCuts : CutNames := ⟨"r10_selected","r10_value","r10_cutoff"⟩

structure CutReady {α : Type} (rankNames : RankNames) (names : CutNames) (s : State α)
    (chosen : Picked α) (acc : IndexTile α) : Prop where
  z : s.regs .nat [512] rankNames.z=some (fun i=>i.1.val)
  lane : s.regs .nat [16] rankNames.lane=some (fun i=>i.1.val)
  selected : s.regs .bool [512,16] names.selected=some chosen
  count : s.regs .int [512] names.count=some acc

theorem cut_loop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (rankNames : RankNames) (names : CutNames) (code : List ComputeStmt) (chosen : Picked α)
    (limit : Nat)
    (next : ∀ cur s, cur<limit → CutReady rankNames names s chosen (computeCut chosen cur) →
      ∃ t, run M code (s.setReg names.cutoff .nat [] (fun _=>cur))=some t ∧
        Safety.traceSafeList M bounds code (s.setReg names.cutoff .nat [] (fun _=>cur)) ∧
        CutReady rankNames names t chosen (computeCut chosen (cur+1)) ∧ t.mem=s.mem)
    (cur : Nat) (inside : cur≤limit) (s : State α)
    (ready : CutReady rankNames names s chosen (computeCut chosen cur)) :
    ∃ t, range M names.cutoff cur limit 1 code s=some t ∧
      Safety.rangeSafe M bounds names.cutoff cur limit 1 code s ∧
      CutReady rankNames names t chosen (computeCut chosen limit) ∧ t.mem=s.mem := by
  by_cases h : cur<limit
  · obtain ⟨middle,stepRun,stepSafe,stepReady,frame⟩ := next cur s h ready
    obtain ⟨final,tailRun,tailSafe,tailReady,tailMem⟩ := cut_loop M bounds rankNames names code chosen
      limit next (cur+1) (by omega) middle stepReady
    refine ⟨final,?_,?_,tailReady,tailMem.trans frame⟩
    · rw [range.eq_1]
      simp [h,stepRun,tailRun]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,h,if_true,stepRun]
      exact ⟨stepSafe,tailSafe⟩
  · have same : cur=limit := by omega
    subst cur
    refine ⟨s,?_,?_,ready,rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by limit-cur
decreasing_by omega

#axiomsClean cut_succ
#axiomsClean cut_loop

def valueCutStart (d : Regions) := ((valueSource 512 d).surfaceBody.drop 5).take 2
def valueCutLoop (d : Regions) :=
  match ((valueSource 512 d).surfaceBody.drop 7).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []
def valueCutTail (d : Regions) := (valueSource 512 d).surfaceBody.drop 8

theorem valueCut_split (d : Regions) :
    valueRankAfterRank d=valueCutStart d++
      [.forRangeDyn valueCuts.cutoff (.constNat 0) (.constNat 16) (.constNat 1) (valueCutLoop d)]++
      valueCutTail d := rfl

def valueCutSetup {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady valueRanks d s values ranks) :
    {t : State α // run M (valueCutStart d) s=some t} := by
  have hz := ready.z
  have hRank := ready.rank
  dsimp [valueRanks] at hz hRank
  refine ⟨?_,?_⟩
  swap
  simp [valueCutStart,valueSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hRank]
  rfl

theorem valueCut_setup_ready {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady valueRanks d s values ranks) :
    CutReady valueRanks valueCuts (valueCutSetup M d s values ranks ready).val
      (selectedRanks ranks) (fun _=>0) := by
  have hz := ready.z
  have hl := ready.lane
  dsimp [valueRanks] at hz hl
  constructor <;> simp [valueCutSetup,valueRanks,valueCuts,State.setReg,hz,hl,
    selectedRanks,integralMod,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex]
  rfl

theorem valueCut_setup_safe {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady valueRanks d s values ranks)
    (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (valueCutStart d) s := by
  have hz := ready.z
  have hRank := ready.rank
  dsimp [valueRanks] at hz hRank
  simp [valueCutStart,valueSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,
    Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hRank]

theorem valueCut_setup_memory {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady valueRanks d s values ranks) :
    (valueCutSetup M d s values ranks ready).val.mem=s.mem := rfl

def valueCutStep {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady valueRanks valueCuts s chosen acc) :
    {t : State α // run M (valueCutLoop d)
       (s.setReg valueCuts.cutoff .nat [] (fun _=>cur))=some t} := by
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [valueRanks,valueCuts] at hl hsel hc
  refine ⟨?_,?_⟩
  swap
  simp [valueCutLoop,valueSource,valueCuts,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,numericLt,natLt,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hl,hsel,hc]
  rfl

theorem valueCut_step_ready {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady valueRanks valueCuts s chosen acc) :
    CutReady valueRanks valueCuts (valueCutStep M d s chosen acc cur ready).val chosen
      (advanceCut chosen cur acc) := by
  have hz := ready.z
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [valueRanks,valueCuts] at hz hl hsel hc
  constructor <;>
    simp [valueCutStep,valueRanks,valueCuts,State.setReg,hz,hl,hsel,hc,
      advanceCut,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex]
  rfl

theorem valueCut_step_safe {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady valueRanks valueCuts s chosen acc) (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (valueCutLoop d)
      (s.setReg valueCuts.cutoff .nat [] (fun _=>cur)) := by
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [valueRanks,valueCuts] at hl hsel hc
  simp [valueCutLoop,valueSource,valueCuts,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericLt,natLt,bop,
    store,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,hl,hsel,hc]

theorem valueCut_step_mem {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (chosen : Picked α) (acc : IndexTile α) (cur : Nat) (ready : CutReady valueRanks valueCuts s chosen acc) :
    (valueCutStep M d s chosen acc cur ready).val.mem=s.mem := rfl

#axiomsClean valueCut_setup_ready
#axiomsClean valueCut_setup_safe
#axiomsClean valueCut_step_ready
#axiomsClean valueCut_step_safe

def indexCutStart (d : Regions) := ((indexSource 512 d).surfaceBody.drop 5).take 2
def indexCutLoop (d : Regions) :=
  match ((indexSource 512 d).surfaceBody.drop 7).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []
def indexCutTail (d : Regions) := (indexSource 512 d).surfaceBody.drop 8

theorem indexCut_split (d : Regions) :
    indexRankAfterRank d=indexCutStart d++
      [.forRangeDyn indexCuts.cutoff (.constNat 0) (.constNat 16) (.constNat 1) (indexCutLoop d)]++
      indexCutTail d := rfl

def indexCutSetup {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady indexRanks d s values ranks) :
    {t : State α // run M (indexCutStart d) s=some t} := by
  have hz := ready.z
  have hRank := ready.rank
  dsimp [indexRanks] at hz hRank
  refine ⟨?_,?_⟩
  swap
  simp [indexCutStart,indexSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hRank]
  rfl

theorem indexCut_setup_ready {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady indexRanks d s values ranks) :
    CutReady indexRanks indexCuts (indexCutSetup M d s values ranks ready).val
      (selectedRanks ranks) (fun _=>0) := by
  have hz := ready.z
  have hl := ready.lane
  dsimp [indexRanks] at hz hl
  constructor <;> simp [indexCutSetup,indexRanks,indexCuts,State.setReg,hz,hl,
    selectedRanks,integralMod,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex]
  rfl

theorem indexCut_setup_safe {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady indexRanks d s values ranks)
    (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (indexCutStart d) s := by
  have hz := ready.z
  have hRank := ready.rank
  dsimp [indexRanks] at hz hRank
  simp [indexCutStart,indexSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,
    Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericEq,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hRank]

theorem indexCut_setup_memory {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) (ready : RankReady indexRanks d s values ranks) :
    (indexCutSetup M d s values ranks ready).val.mem=s.mem := rfl

def indexCutStep {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady indexRanks indexCuts s chosen acc) :
    {t : State α // run M (indexCutLoop d)
       (s.setReg indexCuts.cutoff .nat [] (fun _=>cur))=some t} := by
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [indexRanks,indexCuts] at hl hsel hc
  refine ⟨?_,?_⟩
  swap
  simp [indexCutLoop,indexSource,indexCuts,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,State.setReg,numeric,numericLt,natLt,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hl,hsel,hc]
  rfl

theorem indexCut_step_ready {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady indexRanks indexCuts s chosen acc) :
    CutReady indexRanks indexCuts (indexCutStep M d s chosen acc cur ready).val chosen
      (advanceCut chosen cur acc) := by
  have hz := ready.z
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [indexRanks,indexCuts] at hz hl hsel hc
  constructor <;>
    simp [indexCutStep,indexRanks,indexCuts,State.setReg,hz,hl,hsel,hc,
      advanceCut,bop,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex]
  rfl

theorem indexCut_step_safe {α : Type} [Inhabited α] (M : Algebra α)
    (d : Regions) (s : State α) (chosen : Picked α) (acc : IndexTile α) (cur : Nat)
    (ready : CutReady indexRanks indexCuts s chosen acc) (bounds : RegionName→Nat) :
    Safety.traceSafeList M bounds (indexCutLoop d)
      (s.setReg indexCuts.cutoff .nat [] (fun _=>cur)) := by
  have hl := ready.lane
  have hsel := ready.selected
  have hc := ready.count
  dsimp [indexRanks,indexCuts] at hl hsel hc
  simp [indexCutLoop,indexSource,indexCuts,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericLt,natLt,bop,
    store,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,
    State.scatter_regs,hl,hsel,hc]

theorem indexCut_step_mem {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (chosen : Picked α) (acc : IndexTile α) (cur : Nat) (ready : CutReady indexRanks indexCuts s chosen acc) :
    (indexCutStep M d s chosen acc cur ready).val.mem=s.mem := rfl

#axiomsClean indexCut_setup_ready
#axiomsClean indexCut_setup_safe
#axiomsClean indexCut_step_ready
#axiomsClean indexCut_step_safe

end

end VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort
