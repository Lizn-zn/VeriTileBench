import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.SortSource
import bench.support.FP.Lemmas.StableTopK.ScratchBase
namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort

open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (readIndex)

noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

/-- Total comparisons for the exact FP32 comparison channel of the rank loop. -/
def rankModel {α : Type} (rest : Algebra α) (eq lt : α → α → Bool) : Algebra α :=
  { rest with
    compareEq := fun p dtype => if dtype = .real then some eq else rest.compareEq p dtype
    compareLt := fun p dtype => if dtype = .real then some lt else rest.compareLt p dtype
    fp32Load := id }

theorem rankModel_load {α : Type} (rest : Algebra α) (eq lt : α → α → Bool) (x : α) :
    (rankModel rest eq lt).fp32Load x = x := rfl


theorem comparison_eq {α : Type} (rest : Algebra α) (eq lt : α → α → Bool)
    (p : Option ComputeDType) : (rankModel rest eq lt).compareEq p .real = some eq := rfl

theorem comparison_lt {α : Type} (rest : Algebra α) (eq lt : α → α → Bool)
    (p : Option ComputeDType) : (rankModel rest eq lt).compareLt p .real = some lt := rfl

theorem address_bound (row lane : Nat) : readIndex 16 32 row lane < 512 := by
  unfold readIndex
  omega


abbrev Clean α := Fin 512 → α
abbrev RankTile α := Values α .int [512,16]

def cleanCell {α : Type} (values : Clean α) (row col : Nat) : α :=
  values ⟨readIndex 16 32 row col,address_bound row col⟩

def rankRows {α : Type} (values : Clean α) : Values α .real [512,16] :=
  fun i=>cleanCell values i.1.val i.2.1.val

def advanceRank {α : Type} (eq lt : α→α→Bool) (values : Clean α)
    (other : Nat) (rank : RankTile α) : RankTile α :=
  fun i=>
    let a := cleanCell values i.1.val other
    let b := cleanCell values i.1.val i.2.1.val
    let aNaN := !(eq a a)
    let bNaN := !(eq b b)
    let strict := (aNaN && !bNaN) || ((!aNaN && !bNaN) && lt b a)
    let tied := (aNaN && bNaN) || eq a b
    rank i + (if strict || (tied && decide (other < i.2.1.val)) then 1 else 0)

def computeRank {α : Type} (eq lt : α→α→Bool) (values : Clean α) (stop : Nat) : RankTile α :=
  (List.range stop).foldl (fun rank step=>advanceRank eq lt values step rank) (fun _=>0)

theorem rank_succ {α : Type} (eq lt : α→α→Bool) (values : Clean α) (step : Nat) :
    computeRank eq lt values (step+1)=advanceRank eq lt values step (computeRank eq lt values step) := by
  simp [computeRank,List.range_succ,List.foldl_append]

structure RankNames where
  z : RegName
  lane : RegName
  row : RegName
  rank : RegName
  other : RegName

def valueRanks : RankNames := ⟨"r9_z","r9_lane","r9_row_values","r9_rank","r9_other"⟩
def indexRanks : RankNames := ⟨"r10_z","r10_lane","r10_row_values","r10_rank","r10_other"⟩

structure RankReady {α : Type} [Inhabited α] (names : RankNames) (d : Regions) (s : State α)
    (values : Clean α) (ranks : RankTile α) : Prop where
  data : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=values i
  z : s.regs .nat [512] names.z=some (fun i=>i.1.val)
  lane : s.regs .nat [16] names.lane=some (fun i=>i.1.val)
  row : s.regs .real [512,16] names.row=some (rankRows values)
  rank : s.regs .int [512,16] names.rank=some ranks

theorem loop_verified {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (bounds : RegionName→Nat) (d : Regions) (names : RankNames) (code : List ComputeStmt)
    (values : Clean α) (limit : Nat)
    (next : ∀ cur s, cur<limit → RankReady names d s values (computeRank eq lt values cur) →
      ∃ t, run (rankModel rest eq lt) code (s.setReg names.other .nat [] (fun _=>cur))=some t ∧
        Safety.traceSafeList (rankModel rest eq lt) bounds code (s.setReg names.other .nat [] (fun _=>cur)) ∧
        RankReady names d t values (computeRank eq lt values (cur+1)) ∧ t.mem=s.mem)
    (cur : Nat) (inside : cur≤limit) (s : State α)
    (ready : RankReady names d s values (computeRank eq lt values cur)) :
    ∃ t, range (rankModel rest eq lt) names.other cur limit 1 code s=some t ∧
      Safety.rangeSafe (rankModel rest eq lt) bounds names.other cur limit 1 code s ∧
      RankReady names d t values (computeRank eq lt values limit) ∧ t.mem=s.mem := by
  by_cases h : cur<limit
  · obtain ⟨middle,stepRun,stepSafe,stepReady,frame⟩ := next cur s h ready
    obtain ⟨final,tailRun,tailSafe,tailReady,tailMem⟩ := loop_verified rest eq lt bounds d names code
      values limit next (cur+1) (by omega) middle stepReady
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

#axiomsClean rank_succ
#axiomsClean loop_verified

def valueRankStart (d : Regions) := (valueSource 512 d).surfaceBody.take 4
def valueRankLoop (d : Regions) :=
  match ((valueSource 512 d).surfaceBody.drop 4).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def valueRankAfterRank (d : Regions) := (valueSource 512 d).surfaceBody.drop 5

theorem valueRank_split (d : Regions) :
    (valueSource 512 d).surfaceBody=valueRankStart d++
      [.forRangeDyn valueRanks.other (.constNat 0) (.constNat 16) (.constNat 1) (valueRankLoop d)]++
      valueRankAfterRank d := rfl

def valueRankSetup {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α) :
    {t : State α // run M (valueRankStart d) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [valueRankStart,valueSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  rfl

theorem valueRank_setup_ready {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (load : ∀ x, M.fp32Load x = x)
    (values : Clean α) (h : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=values i) :
    RankReady valueRanks d (valueRankSetup M d s).val values (fun _=>0) := by
  refine ⟨h,?_,?_,?_,?_⟩
  · simp [valueRankSetup,valueRanks,State.setReg]
  · simp [valueRankSetup,valueRanks,State.setReg]
  · simp only [valueRankSetup,valueRanks]
    simp [State.setReg,rankRows,cleanCell,readIndex,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      TileShape.dropInsertedIndex,load]
    exact funext (fun i=>h ⟨_,address_bound i.1.val i.2.1.val⟩)
  · simp [valueRankSetup,valueRanks,State.setReg]

theorem valueRank_setup_safe {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) :
    Safety.traceSafeList M b (valueRankStart d) s := by
  simp [valueRankStart,valueSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,
    Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  intro i j
  exact (address_bound i.val j.val).trans_le bound

def valueRankStep {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady valueRanks d s values ranks) :
    {t : State α // run (rankModel rest eq lt) (valueRankLoop d)
      (s.setReg valueRanks.other .nat [] (fun _=>other))=some t} := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [valueRanks] at hz hl hr hRank
  refine ⟨?_,?_⟩
  swap
  simp [valueRankLoop,valueSource,valueRanks,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,comparison_eq,comparison_lt,hz,hl,hr,hRank]
  rfl

theorem valueRank_step_ready {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady valueRanks d s values ranks) :
    RankReady valueRanks d (valueRankStep rest eq lt d s values ranks other ready).val values
      (advanceRank eq lt values other ranks) := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [valueRanks] at hz hl hr hRank
  refine ⟨ready.data,?_,?_,?_,?_⟩
  · simp [valueRankStep,valueRanks,State.setReg,hz,hl,hr,hRank]
  · simp [valueRankStep,valueRanks,State.setReg,hz,hl,hr,hRank]
  · simp [valueRankStep,valueRanks,State.setReg,hz,hl,hr,hRank]
  · simp [valueRankStep,valueRanks,State.setReg,hz,hl,hr,hRank]
    funext i
    have a := ready.data ⟨readIndex 16 32 i.1.val other,address_bound i.1.val other⟩
    simp only [readIndex] at a
    simpa [advanceRank,rankRows,cleanCell,readIndex,ofFloat,toFloat,bop,Broadcast.leftIndex,Broadcast.rightIndex,integralMod,
      TileShape.dropInsertedIndex,a,rankModel_load,natLt,numeric]

theorem valueRank_step_safe {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady valueRanks d s values ranks) (b : RegionName→Nat) (bound : 512≤b d.clean) :
    Safety.traceSafeList (rankModel rest eq lt) b (valueRankLoop d)
      (s.setReg valueRanks.other .nat [] (fun _=>other)) := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [valueRanks] at hz hl hr hRank
  simp [valueRankLoop,valueSource,valueRanks,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericLt,numericEq,natLt,bop,
    store,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    comparison_eq,comparison_lt,hz,hl,hr,hRank]
  intro i
  exact (address_bound i.val other).trans_le bound

theorem valueRank_step_mem {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady valueRanks d s values ranks) :
    (valueRankStep rest eq lt d s values ranks other ready).val.mem=s.mem := rfl

#axiomsClean valueRank_setup_ready
#axiomsClean valueRank_setup_safe
#axiomsClean valueRank_step_ready
#axiomsClean valueRank_step_safe

def indexRankStart (d : Regions) := (indexSource 512 d).surfaceBody.take 4
def indexRankLoop (d : Regions) :=
  match ((indexSource 512 d).surfaceBody.drop 4).head? with
  | some (.forRangeDyn _ _ _ _ code) => code
  | _ => []

def indexRankAfterRank (d : Regions) := (indexSource 512 d).surfaceBody.drop 5

theorem indexRank_split (d : Regions) :
    (indexSource 512 d).surfaceBody=indexRankStart d++
      [.forRangeDyn indexRanks.other (.constNat 0) (.constNat 16) (.constNat 1) (indexRankLoop d)]++
      indexRankAfterRank d := rfl

def indexRankSetup {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α) :
    {t : State α // run M (indexRankStart d) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [indexRankStart,indexSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  rfl

theorem indexRank_setup_ready {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (load : ∀ x, M.fp32Load x = x)
    (values : Clean α) (h : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=values i) :
    RankReady indexRanks d (indexRankSetup M d s).val values (fun _=>0) := by
  refine ⟨h,?_,?_,?_,?_⟩
  · simp [indexRankSetup,indexRanks,State.setReg]
  · simp [indexRankSetup,indexRanks,State.setReg]
  · simp only [indexRankSetup,indexRanks]
    simp [State.setReg,rankRows,cleanCell,readIndex,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      TileShape.dropInsertedIndex,load]
    exact funext (fun i=>h ⟨_,address_bound i.1.val i.2.1.val⟩)
  · simp [indexRankSetup,indexRanks,State.setReg]

theorem indexRank_setup_safe {α : Type} [Inhabited α] (M : Algebra α) (d : Regions) (s : State α)
    (b : RegionName→Nat) (bound : 512≤b d.clean) :
    Safety.traceSafeList M b (indexRankStart d) s := by
  simp [indexRankStart,indexSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,
    Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs]
  intro i j
  exact (address_bound i.val j.val).trans_le bound

def indexRankStep {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady indexRanks d s values ranks) :
    {t : State α // run (rankModel rest eq lt) (indexRankLoop d)
      (s.setReg indexRanks.other .nat [] (fun _=>other))=some t} := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [indexRanks] at hz hl hr hRank
  refine ⟨?_,?_⟩
  swap
  simp [indexRankLoop,indexSource,indexRanks,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericLt,numericEq,natLt,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,comparison_eq,comparison_lt,hz,hl,hr,hRank]
  rfl

theorem indexRank_step_ready {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady indexRanks d s values ranks) :
    RankReady indexRanks d (indexRankStep rest eq lt d s values ranks other ready).val values
      (advanceRank eq lt values other ranks) := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [indexRanks] at hz hl hr hRank
  refine ⟨ready.data,?_,?_,?_,?_⟩
  · simp [indexRankStep,indexRanks,State.setReg,hz,hl,hr,hRank]
  · simp [indexRankStep,indexRanks,State.setReg,hz,hl,hr,hRank]
  · simp [indexRankStep,indexRanks,State.setReg,hz,hl,hr,hRank]
  · simp [indexRankStep,indexRanks,State.setReg,hz,hl,hr,hRank]
    funext i
    have a := ready.data ⟨readIndex 16 32 i.1.val other,address_bound i.1.val other⟩
    simp only [readIndex] at a
    simpa [advanceRank,rankRows,cleanCell,readIndex,ofFloat,toFloat,bop,Broadcast.leftIndex,Broadcast.rightIndex,integralMod,
      TileShape.dropInsertedIndex,a,rankModel_load,natLt,numeric]

theorem indexRank_step_safe {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady indexRanks d s values ranks) (b : RegionName→Nat) (bound : 512≤b d.clean) :
    Safety.traceSafeList (rankModel rest eq lt) b (indexRankLoop d)
      (s.setReg indexRanks.other .nat [] (fun _=>other)) := by
  have hz := ready.z
  have hl := ready.lane
  have hr := ready.row
  have hRank := ready.rank
  dsimp [indexRanks] at hz hl hr hRank
  simp [indexRankLoop,indexSource,indexRanks,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,numericLt,numericEq,natLt,bop,
    store,Region.cast,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,
    comparison_eq,comparison_lt,hz,hl,hr,hRank]
  intro i
  exact (address_bound i.val other).trans_le bound

theorem indexRank_step_mem {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (s : State α) (values : Clean α) (ranks : RankTile α) (other : Nat)
    (ready : RankReady indexRanks d s values ranks) :
    (indexRankStep rest eq lt d s values ranks other ready).val.mem=s.mem := rfl

#axiomsClean indexRank_setup_ready
#axiomsClean indexRank_setup_safe
#axiomsClean indexRank_step_ready
#axiomsClean indexRank_step_safe

end

end VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort
