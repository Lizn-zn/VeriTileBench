import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.MoEPacked.Source
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NActivation
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NDown
import bench.support.FP.Lemmas.MoEPacked.NDownWords
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NGateStage
import bench.support.FP.Lemmas.MoEPacked.NGateWords
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NPrefix
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProbabilityWords
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteLoop
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NScoreWords
import bench.support.FP.Lemmas.MoEPacked.NShared
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertAlgebra
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile dot16_available activationValue activationWith singleWord read_word matrixScatter)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (dot16)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 28000
set_option maxHeartbeats 15000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

theorem parts (packed : Bool) (tokens : Nat) :
    projectionCode packed tokens tokens =
      projectionInput tokens ++ gateCode packed tokens ++ activationCode packed tokens ++
        downProjectionCode packed tokens ++ storeCode packed tokens := by
  cases packed <;> rfl

theorem actual_gate (rest : Algebra Ext) (packed isUp : Bool) (tokens expert : Nat)
    (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem) (row : Fin tokens) (col : Fin 640) :
    takenGate (profile rest) (dot16 rest) packed isUp tokens expert mem (row,col,PUnit.unit) =
      value16 (if expert=0 ∧ col.val=0 then expertGateWord isUp else zero16) := by
  cases packed
  · exact gate_separate_word rest tokens expert isUp mem sample row col
  · exact gate_combined_word rest tokens expert isUp mem sample row col


def preparingCode (packed : Bool) (tokens : Nat) :=
  projectionInput tokens ++ gateCode packed tokens ++ activationCode packed tokens

structure ActiveProjection (M : Algebra Ext) (b : RegionName→Nat)
    (packed : Bool) (tokens expert : Nat) (s t : State Ext) (data : Values Ext .bf16 [tokens,640]) : Prop where
  trace : Trace M b (preparingCode packed tokens) s t
  follow : SharedReady tokens t
  active : t.regs .nat [] "expert"=some (fun _=>expert)
  rows : t.regs .nat [tokens] "tokens"=some (fun i=>i.1.val)
  weights : t.regs .real [tokens,1] "weight"=some (loadedWeights M tokens (value32 packedWeight))
  dataReg : t.regs .bf16 [tokens,640] "act"=some data
  memory : t.mem=s.mem
  observed : ∀ (row : Fin tokens) (col : Fin 640),
    data (row,col,PUnit.unit)=value16 (singleWord (actSeed packed expert) col.val)

theorem prepared_activation (rest : Algebra Ext) (packed : Bool) (tokens expert : Nat)
    (inside : expert<128) (b : RegionName→Nat) (bounds : Fits tokens b)
    (s : State Ext) (ready : SharedReady tokens s) (active : s.regs .nat [] "expert"=some (fun _=>expert))
    (packedCells : PackedCells tokens (value32 packedWeight) s.mem) (sample : SampleMemory s.mem) :
    ∃ t data, ActiveProjection (profile rest) b packed tokens expert s t data := by
  let M := profile rest
  let dot := fun {m k n} => @dot16 rest m k n
  have supports := dot16_available rest
  let base := projectionSetup M tokens (value32 packedWeight) s
  have load : Trace M b (projectionInput tokens) s base :=
    projection_input_trace M tokens _ b bounds.packedIndex bounds.packedWeight bounds.input s ready.axes packedCells
  have gateReady := projection_setup_gate M tokens expert (value32 packedWeight) s ready.axes active
  let gate := gateState M dot packed tokens expert base gateReady
  have gateTrace : Trace M b (gateCode packed tokens) base gate :=
    gate_stage_trace M dot supports packed tokens expert base gateReady b bounds inside
  let g := takenGate M dot packed Bool.false tokens expert s.mem
  let u := takenGate M dot packed Bool.true tokens expert s.mem
  let w := loadedWeights M tokens (value32 packedWeight)
  have gateBoth := gate_read M dot packed tokens expert base gateReady
  have gw : gate.regs .real [tokens,1] "weight"=some w := by
    rw [gate_register_frame M dot packed tokens expert base gateReady _ _ _ (by decide)]
    simp [base,projectionSetup,State.setReg]
    rfl
  let pointwise := activationState M packed tokens g u w gate
  have pw : Trace M b (activationCode packed tokens) gate pointwise :=
    activation_trace M packed tokens g u w gate gateBoth.1 gateBoth.2 gw b
  let data := if packed then weightedTile M tokens (activeTile M tokens g u) w else activeTile M tokens g u
  have dataReg : pointwise.regs .bf16 [tokens,640] "act"=some data := by
    cases packed <;> simp [pointwise,activationState,data,State.setReg]
  have unchanged (d : TileDType) (shape : TileShape) (r : RegName)
      (a : r∉gateRegisters) (b : r≠"act") (c : r≠"a") :
      pointwise.regs d shape r=base.regs d shape r := by
    have step := gate_register_frame M dot packed tokens expert base gateReady d shape r a
    cases packed <;> simpa [pointwise,activationState,State.setReg,b,c] using step
  have pointAxes : Axes tokens pointwise := by
    constructor
    · rw [unchanged _ _ _ (by decide) (by decide) (by decide)]; exact gateReady.axes.tokensAxis
    · rw [unchanged _ _ _ (by decide) (by decide) (by decide)]; exact gateReady.axes.hidden
    · rw [unchanged _ _ _ (by decide) (by decide) (by decide)]; exact gateReady.axes.experts
    · rw [unchanged _ _ _ (by decide) (by decide) (by decide)]; exact gateReady.axes.slots
    · rw [unchanged _ _ _ (by decide) (by decide) (by decide)]; exact gateReady.axes.intermediate
  have pointExpert : pointwise.regs .nat [] "expert"=some (fun _=>expert) := by
    rw [unchanged _ _ _ (by decide) (by decide) (by decide)]
    exact gateReady.expertReg
  have pointWeight : pointwise.regs .real [tokens,1] "weight"=some w := by
    cases packed <;> simpa [pointwise,activationState,State.setReg] using gw
  have pointMem : pointwise.mem=s.mem := by
    have h := gate_state_mem M dot packed tokens expert base gateReady
    cases packed <;> simpa [pointwise,activationState,base,projectionSetup,State.setReg_mem] using h
  have pointRows : pointwise.regs .nat [tokens] "tokens"=some (fun i=>i.1.val) := by
    rw [unchanged _ _ _ (by decide) (by decide) (by decide)]
    simp [base,projectionSetup,State.setReg]
  have pointInput : pointwise.regs .bf16 [tokens,2048] "x"=some (xValues tokens pointwise.mem) := by
    rw [unchanged _ _ _ (by decide) (by decide) (by decide),pointMem]
    simpa [base,projectionSetup,State.setReg] using ready.x
  refine ⟨pointwise,data,?_,⟨pointAxes,pointInput⟩,pointExpert,pointRows,pointWeight,dataReg,pointMem,?_⟩
  · exact (load.concat gateTrace).concat pw
  · intro row col
    have raw : activeTile M tokens g u (row,col,PUnit.unit) =
        value16 (singleWord (if expert=0 then half16 else zero16) col.val) := by
      unfold activeTile
      have gateWord : g (row,col,PUnit.unit)=value16 (if expert=0 ∧ col.val=0 then tiny16 else zero16) :=
        actual_gate rest packed Bool.false tokens expert s.mem sample row col
      have upWord : u (row,col,PUnit.unit)=value16 (if expert=0 ∧ col.val=0 then big16 else zero16) :=
        actual_gate rest packed Bool.true tokens expert s.mem sample row col
      rw [gateWord,upWord]
      exact both_activations_same rest expert col
    cases packed
    · exact raw.trans (original_seed expert col)
    · exact activation_weighted_word rest tokens expert _ w row col raw (kept_weight rest)

theorem append_projection_output (rest : Algebra Ext) (packed : Bool) (tokens expert : Nat)
    (present : 0<tokens) (inside : expert<128) (b : RegionName→Nat) (bounds : Fits tokens b)
    (s mid : State Ext) (data : Values Ext .bf16 [tokens,640])
    (base : ActiveProjection (profile rest) b packed tokens expert s mid data)
    (sample : SampleMemory s.mem) (old : s.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed expert))) :
    ∃ t, Trace (profile rest) b (downProjectionCode packed tokens ++ storeCode packed tokens) mid t ∧
      SharedReady tokens t ∧ (∀ (r : RegionName) i, r≠"out" → t.mem r i=s.mem r i) ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed (expert+1))) := by
  let M := profile rest
  let dot := fun {m k n} => @dot16 rest m k n
  let w := loadedWeights M tokens (value32 packedWeight)
  let down := downState M dot packed tokens expert data w mid
  have hDown : Trace M b (downProjectionCode packed tokens) mid down :=
    down_trace M dot (dot16_available rest) packed tokens expert mid base.follow.axes
      base.active inside data w base.dataReg base.weights b bounds.down
  have keepsReg (d : TileDType) (shape : TileShape) (r : RegName) (w₁ : r≠"wd") (w₂ : r≠"y") :
      down.regs d shape r=mid.regs d shape r := by
    cases packed <;> simp [down,downState,State.setReg,w₁,w₂]
  have hRows : down.regs .nat [tokens] "tokens"=some (fun i=>i.1.val) := by
    rw [keepsReg _ _ _ (by decide) (by decide)]
    exact base.rows
  have hHidden : down.regs .nat [2048] "h"=some (fun i=>i.1.val) := by
    rw [keepsReg _ _ _ (by decide) (by decide)]
    exact base.follow.axes.hidden
  let delta := downContribution M dot packed tokens expert data w mid
  have yReg := contribution_reg M dot packed tokens expert data w mid
  let result := writeOutput M tokens delta down
  have hWrite : Trace M b (storeCode packed tokens) down result :=
    output_trace M packed tokens down hHidden hRows delta yReg b bounds.out
  have downMem : down.mem=s.mem := by
    cases packed <;> simpa [down,downState,State.setReg_mem] using base.memory
  have frame (r : RegionName) (i : Nat) (away : r≠"out") : result.mem r i=s.mem r i :=
    (output_frame M tokens delta down r i away).trans (congrFun (congrFun downMem r) i)
  refine ⟨result,hDown.concat hWrite,?_,frame,?_⟩
  · have preserved (d : TileDType) (sh : TileShape) (r : RegName)
        (w₁ : r≠"wd") (w₂ : r≠"y") (w₃ : r≠"out") : result.regs d sh r=mid.regs d sh r := by
      simpa [result,writeOutput,matrixScatter,State.scatter_regs,State.setReg,w₃]
        using keepsReg d sh r w₁ w₂
    constructor
    · constructor
      · rw [preserved _ _ _ (by decide) (by decide) (by decide)]; exact base.follow.axes.tokensAxis
      · rw [preserved _ _ _ (by decide) (by decide) (by decide)]; exact base.follow.axes.hidden
      · rw [preserved _ _ _ (by decide) (by decide) (by decide)]; exact base.follow.axes.experts
      · rw [preserved _ _ _ (by decide) (by decide) (by decide)]; exact base.follow.axes.slots
      · rw [preserved _ _ _ (by decide) (by decide) (by decide)]; exact base.follow.axes.intermediate
    · have keepX : xValues tokens result.mem=xValues tokens mid.mem := by
        funext i
        change (result.mem "x" _).read .bf16=(mid.mem "x" _).read .bf16
        rw [frame "x" _ (by decide),base.memory]
      rw [preserved _ _ _ (by decide) (by decide) (by decide),keepX]
      exact base.follow.x
  · let row : Fin tokens := ⟨0,present⟩
    have observed := expert_contribution_word rest packed tokens expert mid
      (by rw [base.memory]; exact sample) data w row (base.observed row) (kept_weight rest)
    have accumulated : outputTile tokens down.mem (row,(0:Fin 2048),PUnit.unit) =
        value16 (beforeExpert packed expert) := by
      change (down.mem "out" 0).read .bf16=_
      rw [downMem,old,read_word]
    have written := output_readback M tokens delta down row (0:Fin 2048)
    change result.mem "out" (row.val*2048+(0:Fin 2048).val)=_
    rw [written,accumulated]
    rw [show delta (row,(0:Fin 2048),PUnit.unit)=_ from observed,exact_accum]
theorem projected_expert (rest : Algebra Ext) (packed : Bool) (tokens expert : Nat)
    (present : 0<tokens) (inside : expert<128) (b : RegionName→Nat) (bounds : Fits tokens b)
    (s : State Ext) (ready : SharedReady tokens s) (active : s.regs .nat [] "expert"=some (fun _=>expert))
    (packedCells : PackedCells tokens (value32 packedWeight) s.mem) (sample : SampleMemory s.mem)
    (old : s.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed expert))) :
    ∃ t, Trace (profile rest) b (projectionCode packed tokens tokens) s t ∧
      SharedReady tokens t ∧ (∀ (r : RegionName) i, r≠"out" → t.mem r i=s.mem r i) ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed (expert+1))) := by
  obtain ⟨mid,data,base⟩ := prepared_activation rest packed tokens expert inside b bounds s ready active packedCells sample
  obtain ⟨result,finished,shared,frame,word⟩ :=
    append_projection_output rest packed tokens expert present inside b bounds s mid data base sample old
  refine ⟨result,?_,shared,frame,word⟩
  rw [parts]
  simpa only [preparingCode,List.append_assoc] using base.trace.concat finished

#axiomsClean prepared_activation
#axiomsClean append_projection_output
#axiomsClean projected_expert
end
end VeriTile.Triton.FP.MoEPacked.OnN

