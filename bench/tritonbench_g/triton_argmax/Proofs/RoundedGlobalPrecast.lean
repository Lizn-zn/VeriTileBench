import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalSelection
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalGap
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
abbrev GModel (rd : Rounding) (plans : Plans) := Dim.model rd plans

def loadGlobal (rd : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (size block pid : Nat) (lane : Fin block) : Ext :=
  (GModel rd plans).fp32Load (if pid*block+lane.val<size then (s.mem X (pid*block+lane.val)).read .real else .negInf)
def firstIndex (rd : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (size block base : Nat) (positive : 0<block) : Nat :=
  Dim.selected positive (loadGlobal rd plans s X size block (s.pids 0+base))+(s.pids 0+base)*block
def loadedValue (rd : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (size block base : Nat) (positive : 0<block) : Ext :=
  (GModel rd plans).fp32Load ((s.mem X (firstIndex rd plans s X size block base positive)).read .real)

theorem loaded_valid (rd : Rounding) (plans : Plans) (s : State Ext) (X : RegionName) (size block base : Nat)
    (positive : 0<block) (active : (s.pids 0+base)*block<size)
    (finite : ∀ i<size,∃ x, (GModel rd plans).fp32Load ((s.mem X i).read .real)=.fin x) :
    firstIndex rd plans s X size block base positive < size := by
  let pid:=s.pids 0+base
  have has : ∃ i x,loadGlobal rd plans s X size block pid i=.fin x := by
    obtain ⟨x,hx⟩:=finite (pid*block) active
    exact ⟨⟨0,positive⟩,x,by simpa [loadGlobal,pid,active] using hx⟩
  have all (i : Fin block) : FiniteOrPad (loadGlobal rd plans s X size block pid i) := by
    unfold loadGlobal
    split
    · exact Or.inl (finite _ (by assumption))
    · exact Or.inr rfl
  obtain ⟨h,x,hx⟩ := selected_finite positive _ all has
  unfold loadGlobal at hx
  split at hx
  · unfold firstIndex
    change (Dim.selected positive (loadGlobal rd plans s X size block pid)) + pid*block < size
    rename_i live
    change pid*block + Dim.selected positive (loadGlobal rd plans s X size block pid) < size at live
    omega
  · cases hx

/-- Actual common register selection prefix before the dtype-specific store. -/
def globalPrefix (dtype : SourceDType) (X V : RegionName) (I : Region .int) (block : Nat) (index64 : Bool) :=
  (JITSource.argmax_kernel_1_repairedKernel X V I dtype block index64).surfaceBody.take 17

theorem prefix_dtype (dtype : SourceDType) (X V : RegionName) (I : Region .int) (block : Nat) (wide : Bool) :
    globalPrefix dtype X V I block wide=globalPrefix .fp32 X V I block wide := by cases dtype <;> rfl

structure FirstReady (s t : State Ext) (X V : RegionName) (I : Region .int)
    (size block base : Nat) (positive : 0<block) (rd : Rounding) (plans : Plans) : Prop where
  memory : t.mem=s.mem
  mid : t.regs .ptr [] "mid_value_ptr"=some (fun _=>(V,s.pids 0+base))
  idx : t.regs .ptr [] "max_index_ptr"=some (fun _=>(Region.cast I,s.pids 0+base))
  winner : t.regs .int [] "max_index"=some (fun _=>(firstIndex rd plans s X size block base positive : Int))
  selected : t.regs .real [] "stored_value"=some (fun _=>loadedValue rd plans s X size block base positive)
  raw : t.regs .real [] "max_val"=some (fun _=>loadedValue rd plans s X size block base positive)

theorem prefix_run (rd : Rounding) (plans : Plans) (s : State Ext) (dtype : SourceDType)
    (X V : RegionName) (I : Region .int) (size block base : Nat) (index64 : Bool) (positive : 0<block) :
    ∃ t, run (GModel rd plans) (globalPrefix dtype X V I block index64) (JITStage1.arguments s size base)=some t ∧
      FirstReady s t X V I size block base positive rd plans := by
  rw [prefix_dtype]
  cases index64 <;>
    simp [globalPrefix,JITSource.argmax_kernel_1_repairedKernel,JITStage1.arguments,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,ComputeDType.eraseDType,GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,
      TileShape.axisDim,positive,Nat.ne_of_gt positive,TileShape.insertAxisIndex,TileShape.eraseAxis,
      ofFloat,toFloat,bop,numeric,numericLt,numericEq,natLt,TileShape.discreteMaximum,TileShape.discreteIntArgMax,
      FirstReady,firstIndex,loadedValue,loadGlobal,Dim.selected,Dim.flag,Dim.clean,Option.bind,store,Region.cast,
      -Nat.cast_add,-Nat.cast_mul,←Int.natCast_add,←Int.natCast_mul]
  all_goals try simp only [← apply_ite (fun n : Nat => (n : Int)), ← Int.natCast_add, Int.toNat_natCast, State.write, State.setReg_mem]
  all_goals try simp [Dim.flag,Dim.clean,loadGlobal]
  all_goals constructor <;> simp [firstIndex,loadedValue,loadGlobal,Dim.selected,Dim.flag,Dim.clean,GModel,Dim.model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,State.setReg_mem,Region.cast]
  all_goals try simp [bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals funext i
  all_goals cases i
  all_goals cases V
  all_goals cases I
  all_goals try simp [bop,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try rfl

#axiomsClean loaded_valid
#axiomsClean prefix_run
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
