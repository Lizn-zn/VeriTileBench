import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.SortIteration
import bench.support.FP.Lemmas.StableTopK.PrefixBase
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort

open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Triton.FP.StableTopKScratch (Trace Frames readIndex)

noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 7600000
set_option linter.unusedSimpArgs false
attribute [local irreducible] List.finRange TileShape.allIndices

def valueTailCode (n : Nat) (d : Regions) := (valueSource n d).surfaceBody.drop 8
def indexTailCode (n : Nat) (d : Regions) := (indexSource n d).surfaceBody.drop 8

abbrev sortedCount {α : Type} (eq lt : α → α → Bool) (values : Clean α) : IndexTile α :=
  computeCut (selectedRanks (computeRank eq lt values 16)) 16

structure SortBounds (d : Regions) (bounds : RegionName → Nat) : Prop where
  clean : 512 ≤ bounds d.clean
  values : 512 ≤ bounds d.value
  indices : 512 ≤ bounds d.index

def countAddress (z : Nat) (count : Int) :=
  readIndex 16 32 z (integralMod (α := Unit) .int count 4294967296).toNat

theorem count_bound (z : Nat) (count : Int) : countAddress z count<512 :=
  address_bound z (integralMod (α := Unit) .int count 4294967296).toNat

structure TailReady {α : Type} (n : Nat) (rankNames : RankNames) (names : CutNames)
    (s : State α) (count : Values α .int [n]) : Prop where
  z : s.regs .nat [n] rankNames.z=some (fun i=>i.1.val)
  count : s.regs .int [n] names.count=some count

theorem value_tail_code (d : Regions) : valueCutTail d=valueTailCode 512 d := rfl
theorem index_tail_code (d : Regions) : indexCutTail d=indexTailCode 512 d := rfl

def storedRankValue {α : Type} {n : Nat} (M : Algebra α) (values : Clean α) (count : Values α .int [n])
    (i : Fin n) : α :=
  M.cast (some .fp32) .real .real
    (M.fp32Load (values ⟨countAddress i.val (count (i,PUnit.unit)),count_bound _ _⟩))

def valueTailRun {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n valueRanks valueCuts s count) :
    {t : State α // run M (valueTailCode n d) s=some t} := by
  have hz := h.z
  have hc := h.count
  dsimp [valueRanks,valueCuts] at hz hc
  refine ⟨?_,?_⟩
  swap
  simp [valueTailCode,valueSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hc]
  rfl

theorem valueTailSafe {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n valueRanks valueCuts s count)
    (b : RegionName→Nat) (read : 512≤b d.clean) (stored : n≤b d.value) :
    Safety.traceSafeList M b (valueTailCode n d) s := by
  have hz := h.z
  have hc := h.count
  dsimp [valueRanks,valueCuts] at hz hc
  simp [valueTailCode,valueSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hc]
  constructor
  · intro i
    exact (count_bound i.val (count (i,PUnit.unit))).trans_le read
  · intro i
    exact i.isLt.trans_le stored

theorem valueTailCell {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n valueRanks valueCuts s count)
    (values : Clean α) (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=values i)
    (i : Fin n) :
    (valueTailRun n M d s count h).val.mem d.value i.val=
      Cell.mk .real (storedRankValue M values count i) := by
  simp only [valueTailRun]
  rw [dense_at n d.value _ _ i.val i.isLt]
  have get := read ⟨countAddress i.val (count (i,PUnit.unit)),count_bound _ _⟩
  simp only [countAddress,readIndex,integralMod] at get
  simp only [storedRankValue,countAddress,readIndex,ofFloat,toFloat,bop,Broadcast.leftIndex,
    Broadcast.rightIndex,integralMod,id_eq,get]

theorem valueTailFrame {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n valueRanks valueCuts s count)
    (r : RegionName) (i : Nat) (outside : Or (r ≠ d.value) (n ≤ i)) :
    (valueTailRun n M d s count h).val.mem r i=s.mem r i := by
  simp only [valueTailRun]
  exact dense_frame n d.value _ _ r i outside

def indexTailRun {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n indexRanks indexCuts s count) :
    {t : State α // run M (indexTailCode n d) s=some t} := by
  have hz := h.z
  have hc := h.count
  dsimp [indexRanks,indexCuts] at hz hc
  refine ⟨?_,?_⟩
  swap
  simp [indexTailCode,indexSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hc]
  rfl

theorem indexTailSafe {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n indexRanks indexCuts s count)
    (b : RegionName→Nat) (stored : n≤b d.index) :
    Safety.traceSafeList M b (indexTailCode n d) s := by
  have hz := h.z
  have hc := h.count
  dsimp [indexRanks,indexCuts] at hz hc
  simp [indexTailCode,indexSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
    Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,bop,store,Region.cast,
    ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,hz,hc]
  intro i
  exact i.isLt.trans_le stored

theorem indexTailCell {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n indexRanks indexCuts s count) (i : Fin n) :
    (indexTailRun n M d s count h).val.mem d.index i.val=Cell.mk .int (count (i,PUnit.unit)) := by
  simp only [indexTailRun]
  exact dense_at n d.index _ _ i.val i.isLt

theorem indexTailFrame {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions) (s : State α)
    (count : Values α .int [n]) (h : TailReady n indexRanks indexCuts s count)
    (r : RegionName) (i : Nat) (outside : Or (r ≠ d.index) (n ≤ i)) :
    (indexTailRun n M d s count h).val.mem r i=s.mem r i := by
  simp only [indexTailRun]
  exact dense_frame n d.index _ _ r i outside

#axiomsClean valueTailSafe
#axiomsClean valueTailCell
#axiomsClean indexTailSafe
#axiomsClean indexTailCell

theorem publish_values {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions)
    (s : State α) (counts : Values α .int [n]) (loaded : TailReady n valueRanks valueCuts s counts)
    (b : RegionName→Nat) (hread : 512≤b d.clean) (hwrite : n≤b d.value)
    (data : Clean α) (read : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=data i) :
    ∃ t, Trace M b (valueTailCode n d) s t ∧ Frames [(d.value,n)] s t ∧
      ∀ i : Fin n, t.mem d.value i.val=Cell.mk .real (storedRankValue M data counts i) := by
  inline_lets =>
    let endState := valueTailRun n M d s counts loaded
    refine ⟨endState.val,⟨endState.property,valueTailSafe n M d s counts loaded b hread hwrite⟩,?_,
      valueTailCell n M d s counts loaded data read⟩
    intro r i outside
    exact valueTailFrame n M d s counts loaded r i (outside (d.value,n) (by simp))

theorem publish_indices {α : Type} [Inhabited α] (n : Nat) (M : Algebra α) (d : Regions)
    (s : State α) (counts : Values α .int [n]) (loaded : TailReady n indexRanks indexCuts s counts)
    (b : RegionName→Nat) (hwrite : n≤b d.index) :
    ∃ t, Trace M b (indexTailCode n d) s t ∧ Frames [(d.index,n)] s t ∧
      ∀ i : Fin n, t.mem d.index i.val=Cell.mk .int (counts (i,PUnit.unit)) := by
  inline_lets =>
    let endState := indexTailRun n M d s counts loaded
    refine ⟨endState.val,⟨endState.property,indexTailSafe n M d s counts loaded b hwrite⟩,?_,
      indexTailCell n M d s counts loaded⟩
    intro r i outside
    exact indexTailFrame n M d s counts loaded r i (outside (d.index,n) (by simp))

#axiomsClean publish_values
#axiomsClean publish_indices

theorem sort_values {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (b : RegionName→Nat) (access : SortBounds d b) (s : State α) (data : Clean α)
    (cells : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=data i) :
    ∃ t, Trace (rankModel rest eq lt) b (valueSource 512 d).surfaceBody s t ∧
      Frames [(d.value,512)] s t ∧
      ∀ i : Fin 512, t.mem d.value i.val=
        Cell.mk .real (storedRankValue (rankModel rest eq lt) data (sortedCount eq lt data) i) := by
  let M := rankModel rest eq lt
  obtain ⟨mid,ran,ready,mem⟩ := value_selects rest eq lt d s b access.clean data cells
  have h : TailReady 512 valueRanks valueCuts mid (sortedCount eq lt data) := ⟨ready.z,ready.count⟩

  have normalized : ∀ i : Fin 512, (mid.mem d.clean i.val).read .real=data i := by
    intro i
    rw [mem]
    exact cells i
  obtain ⟨t,published,frame,words⟩ :=
    publish_values 512 M d mid (sortedCount eq lt data) h b access.clean access.values data normalized
  refine ⟨t,?_,?_,words⟩
  · rw [value_code,value_tail_code]
    exact ran.concat published
  · intro r i outside
    exact (frame r i outside).trans (congrFun (congrFun mem r) i)

#axiomsClean sort_values

theorem sort_indices {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (d : Regions) (b : RegionName→Nat) (access : SortBounds d b) (s : State α) (data : Clean α)
    (cells : ∀ i : Fin 512, (s.mem d.clean i.val).read .real=data i) :
    ∃ t, Trace (rankModel rest eq lt) b (indexSource 512 d).surfaceBody s t ∧
      Frames [(d.index,512)] s t ∧
      ∀ i : Fin 512, t.mem d.index i.val=
        Cell.mk .int (sortedCount eq lt data (i,PUnit.unit)) := by
  let M := rankModel rest eq lt
  obtain ⟨mid,ran,ready,mem⟩ := index_selects rest eq lt d s b access.clean data cells
  have h : TailReady 512 indexRanks indexCuts mid (sortedCount eq lt data) := ⟨ready.z,ready.count⟩

  obtain ⟨t,published,frame,words⟩ :=
    publish_indices 512 M d mid (sortedCount eq lt data) h b access.indices
  refine ⟨t,?_,?_,words⟩
  · rw [index_code,index_tail_code]
    exact ran.concat published
  · intro r i outside
    exact (frame r i outside).trans (congrFun (congrFun mem r) i)

#axiomsClean sort_indices

end

end VeriTile.Triton.FP.MaskedSeqAuxBackward.Sort
