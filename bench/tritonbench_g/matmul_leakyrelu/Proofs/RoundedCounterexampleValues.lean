import bench.tritonbench_g.matmul_leakyrelu.FPEquiv
import bench.tritonbench_g.matmul_leakyrelu.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Single
open VeriTile.Bench.Nearest
namespace VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.MatmulLeakyrelu
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false
abbrev witnessR := nearestExactSingle
noncomputable def witnessPlans : Plans where
  sums:=fun _ _ _ _ _=>FP.Equational.ReductionPlan.withSeed _
  dots:=fun k=>.tree (FP.Equational.ReductionPlan.withSeed k)
  scans:=fun k=>FP.Equational.ReductionPlan.withSeed k
abbrev back := FP.ScalarReduction.algebra (algebraOf witnessR witnessPlans) witnessPlans.sums

def parameters : KernelInterface.Parameters where
  A:="a"; B:="b"; C:="c"
  rows:=1; inner:=96; columns:=1
  strideAM:=96; strideAK:=1; strideBK:=1; strideBN:=1
  activation:=""
def a (k : Nat) : Ext := .fin (if k=0 ∨ k=32 then 128 else if k=1 then (1:ℝ)/256 else if k=64 then -256 else 0)
def b (k : Nat) : Ext := .fin (if k=0 ∨ k=32 ∨ k=64 then 256 else if k=1 then 1 else 0)
def initial : State Ext where
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
  mem:=fun region k=>Cell.mk .fp32 (if region="a" then a k else if region="b" then b k else .fin 0)

private def f24 : Format := ⟨24,127,-150⟩
private def f11 : Format := ⟨11,127,-150⟩
private def f16 : Format := ⟨11,15,-25⟩
private theorem mma_round (d : FloatDType) (hd : d=.fp32∨d=.real) (x : ℝ) :
    witnessR.round (some .mma) (some .fp32) d x = nearestIn f24 x := by
  rcases hd with rfl|rfl <;> simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,f24]
private theorem tf_round (d : FloatDType) (hd : d=.fp32∨d=.real) (x : ℝ) :
    witnessR.round (some .tf32) (some .fp32) d x = nearestIn f11 x := by
  rcases hd with rfl|rfl <;> simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,tf32Of,format,f11]
private theorem half_round (x : ℝ) : witnessR.round none none .fp16 x = nearestIn f16 x := by
  simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,f16]
private theorem tf128 : nearestIn f11 128=.fin 128 := by
  convert Single.nearestIn_rep f11 (by decide) 1 7 (by norm_num [f11]) (by decide) (by norm_num [f11]) using 1 <;> norm_num [f11]
private theorem tf256 : nearestIn f11 256=.fin 256 := by
  convert Single.nearestIn_rep f11 (by decide) 1 8 (by norm_num [f11]) (by decide) (by norm_num [f11]) using 1 <;> norm_num [f11]
private theorem tfNeg256 : nearestIn f11 (-256)=.fin (-256) := by
  convert Single.nearestIn_rep f11 (by decide) (-1) 8 (by norm_num [f11]) (by decide) (by norm_num [f11]) using 1 <;> norm_num [f11]
private theorem tfSmall : nearestIn f11 (1/256)=.fin (1/256) := by
  convert Single.nearestIn_rep f11 (by decide) 1 (-8) (by norm_num [f11]) (by decide) (by norm_num [f11]) using 1 <;> norm_num [f11]
private theorem tf1 : nearestIn f11 1=.fin 1 := by
  convert Single.nearestIn_rep f11 (by decide) 1 0 (by norm_num [f11]) (by decide) (by norm_num [f11]) using 1 <;> norm_num [f11]
private theorem mma32768 : nearestIn f24 32768=.fin 32768 := by
  convert Single.nearestIn_rep f24 (by decide) 1 15 (by norm_num [f24]) (by decide) (by norm_num [f24]) using 1 <;> norm_num [f24]
private theorem mmaSmall : nearestIn f24 (1/256)=.fin (1/256) := by
  convert Single.nearestIn_rep f24 (by decide) 1 (-8) (by norm_num [f24]) (by decide) (by norm_num [f24]) using 1 <;> norm_num [f24]
private theorem mmaNeg65536 : nearestIn f24 (-65536)=.fin (-65536) := by
  convert Single.nearestIn_rep f24 (by decide) (-1) 16 (by norm_num [f24]) (by decide) (by norm_num [f24]) using 1 <;> norm_num [f24]
private theorem mma65536 : nearestIn f24 65536=.fin 65536 := by
  convert Single.nearestIn_rep f24 (by decide) 1 16 (by norm_num [f24]) (by decide) (by norm_num [f24]) using 1 <;> norm_num [f24]
private theorem mmaFirst : nearestIn f24 (32768+1/256)=.fin (32768+1/256) := by
  convert Single.nearestIn_rep f24 (by decide) 8388609 (-8) (by norm_num [f24]) (by decide) (by norm_num [f24]) using 1 <;> norm_num
private theorem halfSmall : nearestIn f16 (1/256)=.fin (1/256) := by
  convert Single.nearestIn_rep f16 (by decide) 1 (-8) (by norm_num [f16]) (by decide) (by norm_num [f16]) using 1 <;> norm_num [f16]
private theorem mmaTie : nearestIn f24 (65536+1/256)=.fin 65536 := by
  let x : ℝ := 65536+1/256
  have xp : 0 < |x| := by norm_num [x]
  have lo : (16:ℤ) ≤ Int.log 2 |x| := by
    rw [←Int.zpow_le_iff_le_log (by norm_num) xp]
    norm_num [x]
  have hi : Int.log 2 |x| < 17 := by
    rw [←Int.lt_zpow_iff_log_lt (by norm_num) xp]
    norm_num [x]
  have lg : Int.log 2 |x|=16 := by omega
  have bit : lastBitQ 24 (-149) x = -7 := by simp [lastBitQ,lastBit,lg]
  have rn : rne (x/(2:ℝ)^(-7:ℤ))=8388608 := by
    apply rne_unique
    right
    constructor
    · norm_num [x]
    · decide
  have q : roundQ 24 (-149) x=65536 := by
    unfold roundQ
    rw [bit,rn]
    norm_num
  change nearestIn f24 x=.fin 65536
  unfold nearestIn
  change (if |roundQ 24 (-149) x| < (2:ℝ)^(127+1:ℤ) then Ext.fin (roundQ 24 (-149) x) else _) = _
  rw [q]
  norm_num

private theorem seed_zero (d : FloatDType) (hd : d=.fp32∨d=.real) :
    witnessR.round none (some .fp32) d 0=.fin 0 := by
  rcases hd with rfl|rfl <;> simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format,Single.nearestIn_zero]
private def term (d : FloatDType) (block : Nat) (t : Fin 32) : Ext :=
  witnessR.apply (some .mma) (some .fp32) d
    ((witnessR.apply (some .tf32) (some .fp32) d (a (block*32+t.val))).mul
      (witnessR.apply (some .tf32) (some .fp32) d (b (block*32+t.val))))
private theorem term0 (d : FloatDType) (hd : d=.fp32∨d=.real) (t : Fin 32) : term d 0 t =
    if t.val=0 then .fin 32768 else if t.val=1 then .fin (1/256) else .fin 0 := by
  have ht:=t.isLt
  by_cases h0 : t.val=0
  · norm_num [term,a,b,h0,Rounding.apply,tf_round d hd,mma_round d hd,tf128,tf256,Ext.mul,mma32768]
  · by_cases h1 : t.val=1
    · norm_num [term,a,b,h0,h1,Rounding.apply,tf_round d hd,mma_round d hd,tfSmall,tf1,Ext.mul,mmaSmall]
    · have h32:t.val≠32 := by omega
      have h64:t.val≠64 := by omega
      simp [term,a,b,h0,h1,h32,h64,Rounding.apply,tf_round d hd,mma_round d hd,Single.nearestIn_zero,Ext.mul]
private theorem term1 (d : FloatDType) (hd : d=.fp32∨d=.real) (t : Fin 32) : term d 1 t =
    if t.val=0 then .fin 32768 else .fin 0 := by
  have ht:=t.isLt
  by_cases h0:t.val=0
  · norm_num [term,a,b,h0,Rounding.apply,tf_round d hd,mma_round d hd,tf128,tf256,Ext.mul,mma32768]
  · have n0:32+t.val≠0:=by omega
    have n1:32+t.val≠1:=by omega
    have n32:32+t.val≠32:=by omega
    have n64:32+t.val≠64:=by omega
    simp [term,a,b,h0,n0,n1,n32,n64,Rounding.apply,tf_round d hd,mma_round d hd,Single.nearestIn_zero,Ext.mul]
private theorem term2 (d : FloatDType) (hd : d=.fp32∨d=.real) (t : Fin 32) : term d 2 t =
    if t.val=0 then .fin (-65536) else .fin 0 := by
  have ht:=t.isLt
  by_cases h0:t.val=0
  · norm_num [term,a,b,h0,Rounding.apply,tf_round d hd,mma_round d hd,tfNeg256,tf256,Ext.mul,mmaNeg65536]
  · have n0:64+t.val≠0:=by omega
    have n1:64+t.val≠1:=by omega
    have n32:64+t.val≠32:=by omega
    have n64:64+t.val≠64:=by omega
    simp [term,a,b,h0,n0,n1,n32,n64,Rounding.apply,tf_round d hd,mma_round d hd,Single.nearestIn_zero,Ext.mul]

private theorem tail_zero (d : FloatDType) (hd : d=.fp32∨d=.real) (block : Nat) (ls : List (Fin 32))
    (h : ∀ t∈ls,term d block t=.fin 0) :
    treeSum witnessR (some .fp32) d (some .mma) (term d block) (FP.Equational.ReductionTree.ofList ls)=.fin 0 := by
  induction ls with
  | nil=>exact seed_zero d hd
  | cons t ls ih=>
    have ht:=h t (by simp)
    have hls:=ih (fun u hu=>h u (by simp [hu]))
    change witnessR.apply (some .mma) (some .fp32) d ((term d block t).add
      (treeSum witnessR (some .fp32) d (some .mma) (term d block) (FP.Equational.ReductionTree.ofList ls)))=.fin 0
    rw [ht,hls];simp [Ext.add,Rounding.apply,mma_round d hd,Single.nearestIn_zero]

private def treeVal (d : FloatDType) (block : Nat) : Ext :=
  treeSum witnessR (some .fp32) d (some .mma) (term d block) (FP.Equational.ReductionPlan.withSeed 32).tree
private theorem tree0 (d : FloatDType) (hd : d=.fp32∨d=.real) : treeVal d 0=.fin (32768+1/256) := by
  unfold treeVal
  change treeSum witnessR (some .fp32) d (some .mma) (term d 0) (FP.Equational.ReductionTree.ofList (List.finRange 32))=_
  rw [List.finRange_succ (n:=31),List.finRange_succ (n:=30),List.map_cons]
  have tzero := tail_zero d hd 0 (((List.finRange 30).map Fin.succ).map Fin.succ) (by
    intro t ht
    obtain ⟨j,hj,rfl⟩:=List.mem_map.mp ht
    obtain ⟨k,_,rfl⟩:=List.mem_map.mp hj
    rw [term0 d hd]
    have h0 : k.succ.succ.val≠0 := by simp
    have h1 : k.succ.succ.val≠1 := by simp [Fin.val_succ]
    simp [h0,h1])
  change witnessR.apply (some .mma) (some .fp32) d ((term d 0 0).add
      (witnessR.apply (some .mma) (some .fp32) d ((term d 0 ((0:Fin 31).succ)).add
        (treeSum witnessR (some .fp32) d (some .mma) (term d 0)
          (FP.Equational.ReductionTree.ofList (((List.finRange 30).map Fin.succ).map Fin.succ))))))=_
  rw [tzero,term0 d hd,term0 d hd]
  norm_num [Rounding.apply,mma_round d hd,Ext.add,mmaSmall,mmaFirst]
  convert mmaFirst using 1 <;> norm_num
private theorem tree1 (d : FloatDType) (hd : d=.fp32∨d=.real) : treeVal d 1=.fin 32768 := by
  unfold treeVal
  change treeSum witnessR (some .fp32) d (some .mma) (term d 1) (FP.Equational.ReductionTree.ofList (List.finRange 32))=_
  rw [List.finRange_succ (n:=31)]
  have tz := tail_zero d hd 1 ((List.finRange 31).map Fin.succ) (by
    intro t ht
    obtain ⟨j,_,rfl⟩:=List.mem_map.mp ht
    simp [term1 d hd,Fin.val_succ])
  change witnessR.apply (some .mma) (some .fp32) d ((term d 1 0).add
    (treeSum witnessR (some .fp32) d (some .mma) (term d 1) (FP.Equational.ReductionTree.ofList ((List.finRange 31).map Fin.succ))))=_
  rw [tz,term1 d hd]
  norm_num [Rounding.apply,mma_round d hd,Ext.add,mma32768]
private theorem tree2 (d : FloatDType) (hd : d=.fp32∨d=.real) : treeVal d 2=.fin (-65536) := by
  unfold treeVal
  change treeSum witnessR (some .fp32) d (some .mma) (term d 2) (FP.Equational.ReductionTree.ofList (List.finRange 32))=_
  rw [List.finRange_succ (n:=31)]
  have tz := tail_zero d hd 2 ((List.finRange 31).map Fin.succ) (by
    intro t ht
    obtain ⟨j,_,rfl⟩:=List.mem_map.mp ht
    simp [term2 d hd,Fin.val_succ])
  change witnessR.apply (some .mma) (some .fp32) d ((term d 2 0).add
    (treeSum witnessR (some .fp32) d (some .mma) (term d 2) (FP.Equational.ReductionTree.ofList ((List.finRange 31).map Fin.succ))))=_
  rw [tz,term2 d hd]
  norm_num [Rounding.apply,mma_round d hd,Ext.add,mmaNeg65536]

def numbers : Whole.Numerics Ext where
  zero := .fin 0
  add x y := back.binary (some .fp32) .real .add x (back.cast (some .fp32) .fp32 .real y)
  dot x y := dotEntry witnessR (some .fp32) ⟨witnessR.apply (some .tf32) (some .fp32) .fp32,some .mma,some .mma,.fp32⟩ (witnessPlans.dots 32) none x y
  nonnegative x := Ext.le (back.literal (some .fp32) .real 0) x
  slopeMul x := back.binary (some .fp32) .real .mul (back.literal (some .fp32) .real 0.01) x
  castHalf x := back.cast none .real .fp16 x
def fusedNumbers : Whole.Contracted.Numerics Ext where
  zero := .fin 0
  dotAcc x y acc := dotEntry witnessR (some .fp32) ⟨witnessR.apply (some .tf32) (some .fp32) .real,some .mma,some .mma,.real⟩ (witnessPlans.dots 32) (some acc) x y
  nonnegative x := Ext.le (back.literal (some .fp32) .real 0) x
  rightSlope x := back.binary (some .fp32) .real .mul x (back.literal (some .fp32) .real 0.01)
  castHalf x := back.cast none .real .fp16 x

private theorem loadA (block : Nat) (h : block<3) (i : Fin 32) :
    (if block*32+i.val<parameters.request.inner then Whole.inputA parameters.request initial 0 (block*32+i.val) else Ext.fin 0)=a (block*32+i.val) := by
  have hi:=i.isLt
  have live : block*32+i.val < parameters.request.inner := by change block*32+i.val<96; omega
  rw [if_pos live]
  simp [Whole.inputA,KernelInterface.Parameters.request,parameters,initial,Cell.read]
private theorem loadB (block : Nat) (h : block<3) (i : Fin 32) :
    (if block*32+i.val<parameters.request.inner then Whole.inputB parameters.request initial (block*32+i.val) 0 else Ext.fin 0)=b (block*32+i.val) := by
  have hi:=i.isLt
  have live : block*32+i.val < parameters.request.inner := by change block*32+i.val<96; omega
  rw [if_pos live]
  simp [Whole.inputB,KernelInterface.Parameters.request,parameters,initial,Cell.read]
private theorem separate_block (block : Nat) (h : block<3) :
    Whole.blockValue numbers parameters.request initial 0 0 block=treeVal .fp32 block := by
  unfold Whole.blockValue
  change numbers.dot (fun t=>if block*32+t.val<parameters.request.inner then _ else Ext.fin 0)
      (fun t=>if block*32+t.val<parameters.request.inner then _ else Ext.fin 0)=_
  rw [funext (loadA block h),funext (loadB block h)]
  rfl
private theorem fused_block (block : Nat) (h : block<3) (acc : Ext) :
    Whole.Contracted.blockStep fusedNumbers parameters.request initial 0 0 block acc=
      witnessR.apply (some .mma) (some .fp32) .real (acc.add (treeVal .real block)) := by
  unfold Whole.Contracted.blockStep
  change fusedNumbers.dotAcc (fun t=>if block*32+t.val<parameters.request.inner then _ else Ext.fin 0)
      (fun t=>if block*32+t.val<parameters.request.inner then _ else Ext.fin 0) acc=_
  rw [funext (loadA block h),funext (loadB block h)]
  rfl
private theorem add_fin (x y : ℝ) : numbers.add (.fin x) (.fin y)=.fin (x+y) := by
  simp [numbers,back,FP.ScalarReduction.algebra,algebraOf,nearestExactSingle,exactSingle,arith,Ext.add,Rounding.apply,binaryExact]
private theorem separate_acc : Whole.accumulator numbers parameters.request initial 0 0=.fin (1/256) := by
  unfold Whole.accumulator
  change VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange _ 0 3 1 (Ext.fin 0)=_
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 0<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 1<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 2<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,Nat.lt_irrefl]
  rw [separate_block 0 (by decide),separate_block 1 (by decide),separate_block 2 (by decide),tree0 .fp32 (.inl rfl),tree1 .fp32 (.inl rfl),tree2 .fp32 (.inl rfl)]
  norm_num [add_fin]
private theorem fused_acc : Whole.Contracted.accumulator fusedNumbers parameters.request initial 0 0=.fin 0 := by
  unfold Whole.Contracted.accumulator
  change VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange _ 0 3 1 (Ext.fin 0)=_
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 0<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 1<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,show 2<3 by decide,if_true]
  rw [VeriTile.Bench.TritonBenchG.ParallelAttention.FPStages.foldRange]
  simp only [Nat.one_ne_zero,if_false,Nat.lt_irrefl]
  rw [fused_block 0 (by decide),fused_block 1 (by decide),fused_block 2 (by decide),tree0 .real (.inr rfl),tree1 .real (.inr rfl),tree2 .real (.inr rfl)]
  have n1 : nearestIn f24 (8388609/256)=.fin (8388609/256) := by convert mmaFirst using 1 <;> norm_num
  have n2 : nearestIn f24 (16777217/256)=.fin 65536 := by convert mmaTie using 1 <;> norm_num
  norm_num [Rounding.apply,Ext.add,mma_round .real (.inr rfl),mmaFirst,mmaTie,n1,n2,Single.nearestIn_zero]

theorem original_value : Whole.reference numbers parameters.request initial 0 0=.fin (1/256) := by
  unfold Whole.reference
  rw [separate_acc]
  change witnessR.apply none none .fp16 (.fin (1/256))=_
  rw [Rounding.apply,half_round,halfSmall]
theorem candidate_value : Whole.Contracted.reference fusedNumbers parameters.request initial 0 0=.fin 0 := by
  unfold Whole.Contracted.reference
  rw [fused_acc]
  change witnessR.apply none none .fp16 (.fin 0)=_
  rw [Rounding.apply,half_round,Single.nearestIn_zero]

#axiomsClean original_value
#axiomsClean candidate_value
#axiomsClean tree0
#axiomsClean tree1
#axiomsClean tree2
#axiomsClean mmaTie
#axiomsClean mmaFirst
end
end VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
