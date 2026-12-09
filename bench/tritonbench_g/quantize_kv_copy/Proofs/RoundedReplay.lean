import bench.tritonbench_g.quantize_kv_copy.FPEquiv
import bench.tritonbench_g.quantize_kv_copy.Proofs.LegacyFPEquiv
/-! Actual rounded signed8 conversion, typed replay, readback and safety.
The old total-conversion backend does not justify success for undefined quotients. -/
namespace VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Kernel
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

theorem same_execution (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads) s =
      exec (model r plans) (kernel p) s := by
  simp [kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel,
    FP.Structural.exec,ComputeKernel.surfaceBody, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp_unfold,
    FP.Structural.store, FP.Structural.numeric, FP.Structural.bop, FP.Structural.natLt,
    FP.Structural.numericEq, FP.Structural.numericLt, ComputeDType.eraseDType,
    FP.Structural.ofFloat, FP.Structural.toFloat, Region.cast, Option.bind, TileShape.axisDim,
    FP.ScalarReduction.algebra,algebraOf]
  generalize h : @collectValues? (TileIndex [p.block,8]) Int _ = cv
  cases cv with
  | none => rfl
  | some v =>
    simp [Option.bind,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]
    congr 2
    simp only [State.setReg]
    congr 1
    funext d sh name
    by_cases ho : name="o_ptrs"
    · subst name; simp only [String.reduceEq,if_false,if_true]
    by_cases hs : name="os_ptrs"
    · subst name; simp only [String.reduceEq,if_false,if_true]
    simp only [ho,hs,if_false]

#axiomsClean same_execution

def loaded (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : TileIndex [p.block,8]) : Ext :=
  (model r plans).fp32Load (if i.1.val<p.groups then
    (s.mem "K" (Kernel.inputOffset p (s.pids 0*p.heads+s.pids 1) i.1.val i.2.1.val)).read .real
    else (model r plans).literal (some .fp32) .real 0)
def maximum (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (g : Fin p.block) : Ext :=
  (model r plans).reduceMax (some .fp32) (shape := [p.block,8]) (1:Fin 2) Bool.false
    (fun i=> (model r plans).unary (some .fp32) (.abs .real) (loaded r plans p s i)) (g,PUnit.unit)
def scale (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (g : Fin p.block) : Ext :=
  (model r plans).cast (some .fp32) .real .real
    ((model r plans).binary (some .fp32) .real .div (maximum r plans p s g)
      ((model r plans).literal (some .fp32) .real 127))
def quotient (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (i : TileIndex [p.block,8]) : Ext :=
  (model r plans).binary (some .fp32) .real .div (loaded r plans p s i)
    (if Ext.eq (maximum r plans p s i.1) ((model r plans).literal (some .fp32) .real 0) then
      (model r plans).literal (some .fp32) .real 1 else scale r plans p s i.1)
def convert (a : Ext) : Option Int :=
  match a with
  | .fin x =>
    let z : ℤ := if 0≤x then ⌊x⌋ else ⌈x⌉
    if -(2:ℤ)^7≤z ∧ z<(2:ℤ)^7 then some z else none
  | _=>none
def Defined (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) : Prop :=
  ∀ i,(convert (quotient r plans p s i)).isSome

private theorem collect_defined {ι : Type} (f : ι→Ext)
    (h : ∀ i,(convert (f i)).isSome) :
    collectValues? (fun i=>convert (f i))=some (fun i=>(convert (f i)).getD 0) := by
  unfold collectValues?
  rw [dif_pos h]
  congr 1
  funext i
  exact Option.get_eq_getD _

private theorem loads_index (p : Parameters) (s : State Ext) (i : TileIndex [p.block,8]) :
    Int.toNat ((s.pids 0:Int)*(p.heads*p.groups*8)+(s.pids 1:Int)*(p.groups*8)+(i.1.val:Int)*8+(i.2.1.val:Int)) =
      Kernel.inputOffset p (s.pids 0*p.heads+s.pids 1) i.1.val i.2.1.val := by
  rw [Kernel.index8_toNat]
  simp [Kernel.inputOffset,Nat.add_mul,Nat.mul_assoc,Nat.mul_add]

private theorem collect_actual (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (defined : Defined r plans p s) :
    collectValues? (fun i=>convert (quotient r plans p s i)) =
      some (fun i=>(convert (quotient r plans p s i)).getD 0) :=
  collect_defined _ defined

theorem source_success (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (defined : Defined r plans p s) : ∃ t,exec (model r plans) (kernel p) s=some t := by
  have hcollect := collect_actual r plans p s defined
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [quotient,loaded,maximum,scale,convert,model,FP.ScalarReduction.algebra,algebraOf] at hcollect
  simp [kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    FP.Structural.exec,ComputeKernel.surfaceBody, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp_unfold,
    FP.Structural.store, FP.Structural.numeric, FP.Structural.bop, FP.Structural.natLt,
    FP.Structural.numericEq, FP.Structural.numericLt, ComputeDType.eraseDType,
    FP.Structural.ofFloat, FP.Structural.toFloat, Region.cast, Option.bind, TileShape.axisDim,
    FP.ScalarReduction.algebra,algebraOf,loads_index,hzero,hone,hlevels,
    Broadcast.leftIndex,Broadcast.rightIndex]
  erw [hcollect]
  simp [Option.bind,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]

theorem source_none (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (defined : ¬ Defined r plans p s) : exec (model r plans) (kernel p) s=none := by
  have hcollect : collectValues? (fun i=>convert (quotient r plans p s i))=none := by
    unfold collectValues? Defined at *
    rw [dif_neg defined]
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [quotient,loaded,maximum,scale,convert,model,FP.ScalarReduction.algebra,algebraOf] at hcollect
  simp [kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    FP.Structural.exec,ComputeKernel.surfaceBody, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp_unfold,
    FP.Structural.store, FP.Structural.numeric, FP.Structural.bop, FP.Structural.natLt,
    FP.Structural.numericEq, FP.Structural.numericLt, ComputeDType.eraseDType,
    FP.Structural.ofFloat, FP.Structural.toFloat, Region.cast, Option.bind, TileShape.axisDim,
    FP.ScalarReduction.algebra,algebraOf,loads_index,hzero,hone,hlevels,
    Broadcast.leftIndex,Broadcast.rightIndex]
  erw [hcollect]

#axiomsClean source_success
#axiomsClean source_none


def written (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (row : Nat) : State Ext :=
  let codes := (TileShape.allIndices [p.block,8]).foldl (fun t i=>
    if i.1.val<p.groups then t.write "O" (Kernel.codeOffset p row i.1.val i.2.1.val)
      (.mk .int ((convert (quotient r plans p s i)).getD 0)) else t) s
  (TileShape.allIndices [p.block]).foldl (fun t i=>
    if i.1.val<p.groups then t.write "S" (Kernel.scaleOffset p row i.1.val)
      (.mk .real (scale r plans p s i.1)) else t) codes

theorem source_result (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (defined : Defined r plans p s) (dst : Nat) (hd : (s.mem "D" (s.pids 0)).read .int = (dst:Int)) :
    ∃ t,exec (model r plans) (kernel p) s=some t ∧ t.mem=(written r plans p s (dst*p.heads+s.pids 1)).mem := by
  have hcollect := collect_actual r plans p s defined
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [quotient,loaded,maximum,scale,convert,model,FP.ScalarReduction.algebra,algebraOf] at hcollect
  simp [kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    FP.Structural.exec,ComputeKernel.surfaceBody, FP.Structural.run, FP.Structural.step,
    FP.Structural.evalExpr, FP.Structural.evalComputeOp, FP.Structural.evalOp_unfold,
    FP.Structural.store, FP.Structural.numeric, FP.Structural.bop, FP.Structural.natLt,
    FP.Structural.numericEq, FP.Structural.numericLt, ComputeDType.eraseDType,
    FP.Structural.ofFloat, FP.Structural.toFloat, Region.cast, Option.bind, TileShape.axisDim,
    FP.ScalarReduction.algebra,algebraOf,loads_index,hzero,hone,hlevels,
    Broadcast.leftIndex,Broadcast.rightIndex]
  erw [hcollect]
  simp [Option.bind,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs,
    hd,Kernel.index8_toNat,Kernel.index_toNat,written,loaded,maximum,scale,quotient,convert,
    model,FP.ScalarReduction.algebra,algebraOf,Kernel.codeOffset,Kernel.scaleOffset,
    Nat.add_mul,Nat.mul_add,Nat.mul_assoc,Nat.add_assoc,State.masked_scatter_memory]
  rfl


#axiomsClean source_result

theorem source_safe (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (defined : Defined r plans p s) (bounds : RegionName → Nat) (dest : Nat)
    (hd : (s.mem "D" (s.pids 0)).read .int = (dest:Int))
    (hD : s.pids 0 < bounds "D")
    (hK : ∀ g c, g < p.groups → c < 8 → Kernel.inputOffset p (s.pids 0*p.heads+s.pids 1) g c < bounds "K")
    (hO : ∀ g c, g < p.groups → c < 8 → Kernel.codeOffset p (dest*p.heads+s.pids 1) g c < bounds "O")
    (hS : ∀ g, g < p.groups → Kernel.scaleOffset p (dest*p.heads+s.pids 1) g < bounds "S") :
    TraceSafe (model r plans) bounds (kernel p) s := by
  have hcollect := collect_actual r plans p s defined
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [quotient,loaded,maximum,scale,convert,model,FP.ScalarReduction.algebra,algebraOf] at hcollect
  simp (maxSteps := 1600000) [FP.Structural.TraceSafe, kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    ComputeKernel.surfaceBody, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold,
    Safety.safeAddress_unfold, Safety.safeMask_unfold, Safety.addressSafe_unfold,
    Safety.maskActive_unfold, step, evalExpr, evalComputeOp, evalOp_unfold,
    store, Option.bind, numeric, bop, natLt, numericLt, numericEq,
    ofFloat, toFloat, Region.cast, FP.ScalarReduction.algebra, algebraOf, ComputeDType.eraseDType,
    hd, hzero, hone, hlevels, TileShape.axisDim, loads_index, Broadcast.leftIndex,Broadcast.rightIndex,
    ]
  erw [hcollect]
  simp [Option.bind,State.masked_scatter_regs,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,
    hd,index_toNat,index8_toNat,-Nat.cast_mul,-Nat.cast_add,← Int.natCast_mul,← Int.natCast_add,Int.ofNat_lt,Int.toNat_natCast]
  refine ⟨hD, ?_, ?_, ?_⟩
  · intro g c hg
    simp only [Value] at *
    norm_cast
    simpa only [inputOffset, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc] using hK g.val c.val hg c.isLt
  · intro g c hg
    simp only [Value] at *
    norm_cast
    simpa only [codeOffset, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc] using hO g.val c.val hg c.isLt
  · intro g hg
    simpa only [scaleOffset, Nat.add_mul, Nat.mul_assoc, Nat.add_assoc] using hS g.val hg


#axiomsClean source_safe

theorem same_safety (r : Rounding) (plans : Plans) (p : Parameters) (bounds : RegionName→Nat) (s : State Ext) :
    TraceSafe (model r plans) bounds (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads) s ↔
      TraceSafe (model r plans) bounds (kernel p) s := by
  simp (maxSteps := 1600000) [FP.Structural.TraceSafe, kernel, KernelSyntax._fwd_kernel_destindex_copy_quantize_kvKernel,
    KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel, ComputeKernel.surfaceBody, Safety.traceSafeList_unfold,
    Safety.stepSafe_unfold, Safety.safeExpr_unfold, Safety.safeCompute_unfold,
    Safety.safeOp_unfold, Safety.safeAddress_unfold, Safety.safeMask_unfold,
    Safety.maskActive_unfold,Safety.addressSafe_unfold, step, evalExpr, evalComputeOp,
    evalOp_unfold, store, Option.bind, numeric, bop, natLt, numericLt, numericEq,
    ofFloat, toFloat, Region.cast, FP.ScalarReduction.algebra, algebraOf, ComputeDType.eraseDType,
    TileShape.axisDim,Broadcast.leftIndex,Broadcast.rightIndex]
  generalize h : @collectValues? (TileIndex [p.block,8]) Int _=cv
  cases cv with
  | none=>simp [Option.bind]
  | some v=>simp [Option.bind,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs,State.setReg]

#axiomsClean same_safety
end
end VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
