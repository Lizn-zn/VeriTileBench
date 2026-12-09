import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages0
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages0
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages1
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages2
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages3
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages4
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem pair0_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original0Execution M left).val.mem "vto_copy" i.val=
      (candidate0Execution M right).val.mem "candidate_vto_copy" i.val := by
  have r0 : left.mem "input0" (i.val)=right.mem "input0" (i.val) := by
    have bound : i.val<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original0Execution,candidate0Execution]
  rw [dense_at 512 "vto_copy" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair0_same

theorem pair0_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original0.surfaceBody left=some lout)
    (re : run (model M) candidate0.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy" i.val=rout.mem "candidate_vto_copy" i.val := by
  have el : lout=(original0Execution M left).val := Option.some.inj (le.symm.trans (original0Execution M left).property)
  have er : rout=(candidate0Execution M right).val := Option.some.inj (re.symm.trans (candidate0Execution M right).property)
  rw [el,er]
  exact pair0_same M left right h0 i
#axiomsClean pair0_same_run

theorem pair1_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original1Execution M left).val.mem "vmul" i.val=
      (candidate32Execution M right).val.mem "candidate_vmul" i.val := by
  have r0 : left.mem "parameter0" (i.val)=right.mem "parameter0" (i.val) := by
    have bound : i.val<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original1Execution,candidate32Execution]
  rw [dense_at 512 "vmul" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair1_same

theorem pair1_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original1.surfaceBody left=some lout)
    (re : run (model M) candidate32.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul" i.val=rout.mem "candidate_vmul" i.val := by
  have el : lout=(original1Execution M left).val := Option.some.inj (le.symm.trans (original1Execution M left).property)
  have er : rout=(candidate32Execution M right).val := Option.some.inj (re.symm.trans (candidate32Execution M right).property)
  rw [el,er]
  exact pair1_same M left right h0 i
#axiomsClean pair1_same_run

theorem pair2_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy" i.val=right.mem "candidate_vto_copy" i.val)
    (i : Fin 512) :
    (original2Execution M left).val.mem "vlerp" i.val=
      (candidate64Execution M right).val.mem "candidate_vlerp" i.val := by
  have r0 : left.mem "vto_copy" (i.val)=right.mem "candidate_vto_copy" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original2Execution,candidate64Execution]
  rw [dense_at 512 "vlerp" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair2_same

theorem pair2_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original2.surfaceBody left=some lout)
    (re : run (model M) candidate64.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy" i.val=right.mem "candidate_vto_copy" i.val)
    (i : Fin 512) : lout.mem "vlerp" i.val=rout.mem "candidate_vlerp" i.val := by
  have el : lout=(original2Execution M left).val := Option.some.inj (le.symm.trans (original2Execution M left).property)
  have er : rout=(candidate64Execution M right).val := Option.some.inj (re.symm.trans (candidate64Execution M right).property)
  rw [el,er]
  exact pair2_same M left right h0 i
#axiomsClean pair2_same_run

theorem pair3_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original3Execution M left).val.mem "vmul_1" i.val=
      (candidate96Execution M right).val.mem "candidate_vmul_32" i.val := by
  simp only [original3Execution,candidate96Execution]
  rw [dense_at 512 "vmul_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_32" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair3_same

theorem pair3_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original3.surfaceBody left=some lout)
    (re : run (model M) candidate96.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_1" i.val=rout.mem "candidate_vmul_32" i.val := by
  have el : lout=(original3Execution M left).val := Option.some.inj (le.symm.trans (original3Execution M left).property)
  have er : rout=(candidate96Execution M right).val := Option.some.inj (re.symm.trans (candidate96Execution M right).property)
  rw [el,er]
  exact pair3_same M left right  i
#axiomsClean pair3_same_run

theorem pair4_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_1" i.val=right.mem "candidate_vmul_32" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy" i.val=right.mem "candidate_vto_copy" i.val)
    (i : Fin 512) :
    (original4Execution M left).val.mem "vaddcmul" i.val=
      (candidate128Execution M right).val.mem "candidate_vaddcmul" i.val := by
  have r0 : left.mem "vmul_1" (i.val)=right.mem "candidate_vmul_32" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy" (i.val)=right.mem "candidate_vto_copy" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original4Execution,candidate128Execution]
  rw [dense_at 512 "vaddcmul" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair4_same

theorem pair4_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original4.surfaceBody left=some lout)
    (re : run (model M) candidate128.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_1" i.val=right.mem "candidate_vmul_32" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy" i.val=right.mem "candidate_vto_copy" i.val)
    (i : Fin 512) : lout.mem "vaddcmul" i.val=rout.mem "candidate_vaddcmul" i.val := by
  have el : lout=(original4Execution M left).val := Option.some.inj (le.symm.trans (original4Execution M left).property)
  have er : rout=(candidate128Execution M right).val := Option.some.inj (re.symm.trans (candidate128Execution M right).property)
  rw [el,er]
  exact pair4_same M left right h0 h1 i
#axiomsClean pair4_same_run

theorem pair5_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul" i.val=right.mem "candidate_vaddcmul" i.val)
    (i : Fin 512) :
    (original5Execution M left).val.mem "vsqrt" i.val=
      (candidate160Execution M right).val.mem "candidate_vsqrt" i.val := by
  have r0 : left.mem "vaddcmul" (i.val)=right.mem "candidate_vaddcmul" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original5Execution,candidate160Execution]
  rw [dense_at 512 "vsqrt" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair5_same

theorem pair5_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original5.surfaceBody left=some lout)
    (re : run (model M) candidate160.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul" i.val=right.mem "candidate_vaddcmul" i.val)
    (i : Fin 512) : lout.mem "vsqrt" i.val=rout.mem "candidate_vsqrt" i.val := by
  have el : lout=(original5Execution M left).val := Option.some.inj (le.symm.trans (original5Execution M left).property)
  have er : rout=(candidate160Execution M right).val := Option.some.inj (re.symm.trans (candidate160Execution M right).property)
  rw [el,er]
  exact pair5_same M left right h0 i
#axiomsClean pair5_same_run

theorem pair6_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt" i.val=right.mem "candidate_vsqrt" i.val)
    (i : Fin 512) :
    (original6Execution M left).val.mem "vdiv" i.val=
      (candidate192Execution M right).val.mem "candidate_vdiv" i.val := by
  have r0 : left.mem "vsqrt" (i.val)=right.mem "candidate_vsqrt" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original6Execution,candidate192Execution]
  rw [dense_at 512 "vdiv" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair6_same

theorem pair6_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original6.surfaceBody left=some lout)
    (re : run (model M) candidate192.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt" i.val=right.mem "candidate_vsqrt" i.val)
    (i : Fin 512) : lout.mem "vdiv" i.val=rout.mem "candidate_vdiv" i.val := by
  have el : lout=(original6Execution M left).val := Option.some.inj (le.symm.trans (original6Execution M left).property)
  have er : rout=(candidate192Execution M right).val := Option.some.inj (re.symm.trans (candidate192Execution M right).property)
  rw [el,er]
  exact pair6_same M left right h0 i
#axiomsClean pair6_same_run

theorem pair7_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv" i.val=right.mem "candidate_vdiv" i.val)
    (i : Fin 512) :
    (original7Execution M left).val.mem "vadd" i.val=
      (candidate224Execution M right).val.mem "candidate_vadd" i.val := by
  have r0 : left.mem "vdiv" (i.val)=right.mem "candidate_vdiv" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original7Execution,candidate224Execution]
  rw [dense_at 512 "vadd" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair7_same

theorem pair7_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original7.surfaceBody left=some lout)
    (re : run (model M) candidate224.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv" i.val=right.mem "candidate_vdiv" i.val)
    (i : Fin 512) : lout.mem "vadd" i.val=rout.mem "candidate_vadd" i.val := by
  have el : lout=(original7Execution M left).val := Option.some.inj (le.symm.trans (original7Execution M left).property)
  have er : rout=(candidate224Execution M right).val := Option.some.inj (re.symm.trans (candidate224Execution M right).property)
  rw [el,er]
  exact pair7_same M left right h0 i
#axiomsClean pair7_same_run

theorem pair8_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul" i.val=right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp" i.val=right.mem "candidate_vlerp" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd" i.val=right.mem "candidate_vadd" i.val)
    (i : Fin 512) :
    (original8Execution M left).val.mem "vaddcdiv" i.val=
      (candidate256Execution M right).val.mem "candidate_vaddcdiv" i.val := by
  have r0 : left.mem "vmul" (i.val)=right.mem "candidate_vmul" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp" (i.val)=right.mem "candidate_vlerp" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd" (i.val)=right.mem "candidate_vadd" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original8Execution,candidate256Execution]
  rw [dense_at 512 "vaddcdiv" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair8_same

theorem pair8_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original8.surfaceBody left=some lout)
    (re : run (model M) candidate256.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul" i.val=right.mem "candidate_vmul" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp" i.val=right.mem "candidate_vlerp" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd" i.val=right.mem "candidate_vadd" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv" i.val=rout.mem "candidate_vaddcdiv" i.val := by
  have el : lout=(original8Execution M left).val := Option.some.inj (le.symm.trans (original8Execution M left).property)
  have er : rout=(candidate256Execution M right).val := Option.some.inj (re.symm.trans (candidate256Execution M right).property)
  rw [el,er]
  exact pair8_same M left right h0 h1 h2 i
#axiomsClean pair8_same_run

theorem pair9_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original9Execution M left).val.mem "vto_copy_1" i.val=
      (candidate1Execution M right).val.mem "candidate_vto_copy_1" i.val := by
  have r0 : left.mem "input0" ((i.val + 512))=right.mem "input0" ((i.val + 512)) := by
    have bound : (i.val + 512)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original9Execution,candidate1Execution]
  rw [dense_at 512 "vto_copy_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair9_same

theorem pair9_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original9.surfaceBody left=some lout)
    (re : run (model M) candidate1.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_1" i.val=rout.mem "candidate_vto_copy_1" i.val := by
  have el : lout=(original9Execution M left).val := Option.some.inj (le.symm.trans (original9Execution M left).property)
  have er : rout=(candidate1Execution M right).val := Option.some.inj (re.symm.trans (candidate1Execution M right).property)
  rw [el,er]
  exact pair9_same M left right h0 i
#axiomsClean pair9_same_run

theorem pair10_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original10Execution M left).val.mem "vmul_2" i.val=
      (candidate33Execution M right).val.mem "candidate_vmul_1" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 512))=right.mem "parameter0" ((i.val + 512)) := by
    have bound : (i.val + 512)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original10Execution,candidate33Execution]
  rw [dense_at 512 "vmul_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair10_same

theorem pair10_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original10.surfaceBody left=some lout)
    (re : run (model M) candidate33.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_2" i.val=rout.mem "candidate_vmul_1" i.val := by
  have el : lout=(original10Execution M left).val := Option.some.inj (le.symm.trans (original10Execution M left).property)
  have er : rout=(candidate33Execution M right).val := Option.some.inj (re.symm.trans (candidate33Execution M right).property)
  rw [el,er]
  exact pair10_same M left right h0 i
#axiomsClean pair10_same_run

theorem pair11_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_1" i.val=right.mem "candidate_vto_copy_1" i.val)
    (i : Fin 512) :
    (original11Execution M left).val.mem "vlerp_1" i.val=
      (candidate65Execution M right).val.mem "candidate_vlerp_1" i.val := by
  have r0 : left.mem "vto_copy_1" (i.val)=right.mem "candidate_vto_copy_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original11Execution,candidate65Execution]
  rw [dense_at 512 "vlerp_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair11_same

theorem pair11_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original11.surfaceBody left=some lout)
    (re : run (model M) candidate65.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_1" i.val=right.mem "candidate_vto_copy_1" i.val)
    (i : Fin 512) : lout.mem "vlerp_1" i.val=rout.mem "candidate_vlerp_1" i.val := by
  have el : lout=(original11Execution M left).val := Option.some.inj (le.symm.trans (original11Execution M left).property)
  have er : rout=(candidate65Execution M right).val := Option.some.inj (re.symm.trans (candidate65Execution M right).property)
  rw [el,er]
  exact pair11_same M left right h0 i
#axiomsClean pair11_same_run

theorem pair12_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original12Execution M left).val.mem "vmul_3" i.val=
      (candidate97Execution M right).val.mem "candidate_vmul_33" i.val := by
  simp only [original12Execution,candidate97Execution]
  rw [dense_at 512 "vmul_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_33" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair12_same

theorem pair12_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original12.surfaceBody left=some lout)
    (re : run (model M) candidate97.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_3" i.val=rout.mem "candidate_vmul_33" i.val := by
  have el : lout=(original12Execution M left).val := Option.some.inj (le.symm.trans (original12Execution M left).property)
  have er : rout=(candidate97Execution M right).val := Option.some.inj (re.symm.trans (candidate97Execution M right).property)
  rw [el,er]
  exact pair12_same M left right  i
#axiomsClean pair12_same_run

theorem pair13_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_3" i.val=right.mem "candidate_vmul_33" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_1" i.val=right.mem "candidate_vto_copy_1" i.val)
    (i : Fin 512) :
    (original13Execution M left).val.mem "vaddcmul_1" i.val=
      (candidate129Execution M right).val.mem "candidate_vaddcmul_1" i.val := by
  have r0 : left.mem "vmul_3" (i.val)=right.mem "candidate_vmul_33" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_1" (i.val)=right.mem "candidate_vto_copy_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original13Execution,candidate129Execution]
  rw [dense_at 512 "vaddcmul_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair13_same

theorem pair13_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original13.surfaceBody left=some lout)
    (re : run (model M) candidate129.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_3" i.val=right.mem "candidate_vmul_33" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_1" i.val=right.mem "candidate_vto_copy_1" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_1" i.val=rout.mem "candidate_vaddcmul_1" i.val := by
  have el : lout=(original13Execution M left).val := Option.some.inj (le.symm.trans (original13Execution M left).property)
  have er : rout=(candidate129Execution M right).val := Option.some.inj (re.symm.trans (candidate129Execution M right).property)
  rw [el,er]
  exact pair13_same M left right h0 h1 i
#axiomsClean pair13_same_run

theorem pair14_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_1" i.val=right.mem "candidate_vaddcmul_1" i.val)
    (i : Fin 512) :
    (original14Execution M left).val.mem "vsqrt_1" i.val=
      (candidate161Execution M right).val.mem "candidate_vsqrt_1" i.val := by
  have r0 : left.mem "vaddcmul_1" (i.val)=right.mem "candidate_vaddcmul_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original14Execution,candidate161Execution]
  rw [dense_at 512 "vsqrt_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair14_same

theorem pair14_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original14.surfaceBody left=some lout)
    (re : run (model M) candidate161.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_1" i.val=right.mem "candidate_vaddcmul_1" i.val)
    (i : Fin 512) : lout.mem "vsqrt_1" i.val=rout.mem "candidate_vsqrt_1" i.val := by
  have el : lout=(original14Execution M left).val := Option.some.inj (le.symm.trans (original14Execution M left).property)
  have er : rout=(candidate161Execution M right).val := Option.some.inj (re.symm.trans (candidate161Execution M right).property)
  rw [el,er]
  exact pair14_same M left right h0 i
#axiomsClean pair14_same_run

theorem pair15_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_1" i.val=right.mem "candidate_vsqrt_1" i.val)
    (i : Fin 512) :
    (original15Execution M left).val.mem "vdiv_1" i.val=
      (candidate193Execution M right).val.mem "candidate_vdiv_1" i.val := by
  have r0 : left.mem "vsqrt_1" (i.val)=right.mem "candidate_vsqrt_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original15Execution,candidate193Execution]
  rw [dense_at 512 "vdiv_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair15_same

theorem pair15_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original15.surfaceBody left=some lout)
    (re : run (model M) candidate193.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_1" i.val=right.mem "candidate_vsqrt_1" i.val)
    (i : Fin 512) : lout.mem "vdiv_1" i.val=rout.mem "candidate_vdiv_1" i.val := by
  have el : lout=(original15Execution M left).val := Option.some.inj (le.symm.trans (original15Execution M left).property)
  have er : rout=(candidate193Execution M right).val := Option.some.inj (re.symm.trans (candidate193Execution M right).property)
  rw [el,er]
  exact pair15_same M left right h0 i
#axiomsClean pair15_same_run

theorem pair16_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_1" i.val=right.mem "candidate_vdiv_1" i.val)
    (i : Fin 512) :
    (original16Execution M left).val.mem "vadd_1" i.val=
      (candidate225Execution M right).val.mem "candidate_vadd_1" i.val := by
  have r0 : left.mem "vdiv_1" (i.val)=right.mem "candidate_vdiv_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original16Execution,candidate225Execution]
  rw [dense_at 512 "vadd_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair16_same

theorem pair16_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original16.surfaceBody left=some lout)
    (re : run (model M) candidate225.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_1" i.val=right.mem "candidate_vdiv_1" i.val)
    (i : Fin 512) : lout.mem "vadd_1" i.val=rout.mem "candidate_vadd_1" i.val := by
  have el : lout=(original16Execution M left).val := Option.some.inj (le.symm.trans (original16Execution M left).property)
  have er : rout=(candidate225Execution M right).val := Option.some.inj (re.symm.trans (candidate225Execution M right).property)
  rw [el,er]
  exact pair16_same M left right h0 i
#axiomsClean pair16_same_run

theorem pair17_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_2" i.val=right.mem "candidate_vmul_1" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_1" i.val=right.mem "candidate_vlerp_1" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_1" i.val=right.mem "candidate_vadd_1" i.val)
    (i : Fin 512) :
    (original17Execution M left).val.mem "vaddcdiv_1" i.val=
      (candidate257Execution M right).val.mem "candidate_vaddcdiv_1" i.val := by
  have r0 : left.mem "vmul_2" (i.val)=right.mem "candidate_vmul_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_1" (i.val)=right.mem "candidate_vlerp_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_1" (i.val)=right.mem "candidate_vadd_1" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original17Execution,candidate257Execution]
  rw [dense_at 512 "vaddcdiv_1" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_1" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair17_same

theorem pair17_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original17.surfaceBody left=some lout)
    (re : run (model M) candidate257.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_2" i.val=right.mem "candidate_vmul_1" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_1" i.val=right.mem "candidate_vlerp_1" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_1" i.val=right.mem "candidate_vadd_1" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_1" i.val=rout.mem "candidate_vaddcdiv_1" i.val := by
  have el : lout=(original17Execution M left).val := Option.some.inj (le.symm.trans (original17Execution M left).property)
  have er : rout=(candidate257Execution M right).val := Option.some.inj (re.symm.trans (candidate257Execution M right).property)
  rw [el,er]
  exact pair17_same M left right h0 h1 h2 i
#axiomsClean pair17_same_run

theorem pair18_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original18Execution M left).val.mem "vto_copy_2" i.val=
      (candidate2Execution M right).val.mem "candidate_vto_copy_2" i.val := by
  have r0 : left.mem "input0" ((i.val + 1024))=right.mem "input0" ((i.val + 1024)) := by
    have bound : (i.val + 1024)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original18Execution,candidate2Execution]
  rw [dense_at 512 "vto_copy_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair18_same

theorem pair18_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original18.surfaceBody left=some lout)
    (re : run (model M) candidate2.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_2" i.val=rout.mem "candidate_vto_copy_2" i.val := by
  have el : lout=(original18Execution M left).val := Option.some.inj (le.symm.trans (original18Execution M left).property)
  have er : rout=(candidate2Execution M right).val := Option.some.inj (re.symm.trans (candidate2Execution M right).property)
  rw [el,er]
  exact pair18_same M left right h0 i
#axiomsClean pair18_same_run

theorem pair19_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original19Execution M left).val.mem "vmul_4" i.val=
      (candidate34Execution M right).val.mem "candidate_vmul_2" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 1024))=right.mem "parameter0" ((i.val + 1024)) := by
    have bound : (i.val + 1024)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original19Execution,candidate34Execution]
  rw [dense_at 512 "vmul_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair19_same

theorem pair19_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original19.surfaceBody left=some lout)
    (re : run (model M) candidate34.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_4" i.val=rout.mem "candidate_vmul_2" i.val := by
  have el : lout=(original19Execution M left).val := Option.some.inj (le.symm.trans (original19Execution M left).property)
  have er : rout=(candidate34Execution M right).val := Option.some.inj (re.symm.trans (candidate34Execution M right).property)
  rw [el,er]
  exact pair19_same M left right h0 i
#axiomsClean pair19_same_run

theorem pair20_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_2" i.val=right.mem "candidate_vto_copy_2" i.val)
    (i : Fin 512) :
    (original20Execution M left).val.mem "vlerp_2" i.val=
      (candidate66Execution M right).val.mem "candidate_vlerp_2" i.val := by
  have r0 : left.mem "vto_copy_2" (i.val)=right.mem "candidate_vto_copy_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original20Execution,candidate66Execution]
  rw [dense_at 512 "vlerp_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair20_same

theorem pair20_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original20.surfaceBody left=some lout)
    (re : run (model M) candidate66.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_2" i.val=right.mem "candidate_vto_copy_2" i.val)
    (i : Fin 512) : lout.mem "vlerp_2" i.val=rout.mem "candidate_vlerp_2" i.val := by
  have el : lout=(original20Execution M left).val := Option.some.inj (le.symm.trans (original20Execution M left).property)
  have er : rout=(candidate66Execution M right).val := Option.some.inj (re.symm.trans (candidate66Execution M right).property)
  rw [el,er]
  exact pair20_same M left right h0 i
#axiomsClean pair20_same_run

theorem pair21_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original21Execution M left).val.mem "vmul_5" i.val=
      (candidate98Execution M right).val.mem "candidate_vmul_34" i.val := by
  simp only [original21Execution,candidate98Execution]
  rw [dense_at 512 "vmul_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_34" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair21_same

theorem pair21_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original21.surfaceBody left=some lout)
    (re : run (model M) candidate98.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_5" i.val=rout.mem "candidate_vmul_34" i.val := by
  have el : lout=(original21Execution M left).val := Option.some.inj (le.symm.trans (original21Execution M left).property)
  have er : rout=(candidate98Execution M right).val := Option.some.inj (re.symm.trans (candidate98Execution M right).property)
  rw [el,er]
  exact pair21_same M left right  i
#axiomsClean pair21_same_run

theorem pair22_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_5" i.val=right.mem "candidate_vmul_34" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_2" i.val=right.mem "candidate_vto_copy_2" i.val)
    (i : Fin 512) :
    (original22Execution M left).val.mem "vaddcmul_2" i.val=
      (candidate130Execution M right).val.mem "candidate_vaddcmul_2" i.val := by
  have r0 : left.mem "vmul_5" (i.val)=right.mem "candidate_vmul_34" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_2" (i.val)=right.mem "candidate_vto_copy_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original22Execution,candidate130Execution]
  rw [dense_at 512 "vaddcmul_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair22_same

theorem pair22_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original22.surfaceBody left=some lout)
    (re : run (model M) candidate130.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_5" i.val=right.mem "candidate_vmul_34" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_2" i.val=right.mem "candidate_vto_copy_2" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_2" i.val=rout.mem "candidate_vaddcmul_2" i.val := by
  have el : lout=(original22Execution M left).val := Option.some.inj (le.symm.trans (original22Execution M left).property)
  have er : rout=(candidate130Execution M right).val := Option.some.inj (re.symm.trans (candidate130Execution M right).property)
  rw [el,er]
  exact pair22_same M left right h0 h1 i
#axiomsClean pair22_same_run

theorem pair23_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_2" i.val=right.mem "candidate_vaddcmul_2" i.val)
    (i : Fin 512) :
    (original23Execution M left).val.mem "vsqrt_2" i.val=
      (candidate162Execution M right).val.mem "candidate_vsqrt_2" i.val := by
  have r0 : left.mem "vaddcmul_2" (i.val)=right.mem "candidate_vaddcmul_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original23Execution,candidate162Execution]
  rw [dense_at 512 "vsqrt_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair23_same

theorem pair23_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original23.surfaceBody left=some lout)
    (re : run (model M) candidate162.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_2" i.val=right.mem "candidate_vaddcmul_2" i.val)
    (i : Fin 512) : lout.mem "vsqrt_2" i.val=rout.mem "candidate_vsqrt_2" i.val := by
  have el : lout=(original23Execution M left).val := Option.some.inj (le.symm.trans (original23Execution M left).property)
  have er : rout=(candidate162Execution M right).val := Option.some.inj (re.symm.trans (candidate162Execution M right).property)
  rw [el,er]
  exact pair23_same M left right h0 i
#axiomsClean pair23_same_run

theorem pair24_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_2" i.val=right.mem "candidate_vsqrt_2" i.val)
    (i : Fin 512) :
    (original24Execution M left).val.mem "vdiv_2" i.val=
      (candidate194Execution M right).val.mem "candidate_vdiv_2" i.val := by
  have r0 : left.mem "vsqrt_2" (i.val)=right.mem "candidate_vsqrt_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original24Execution,candidate194Execution]
  rw [dense_at 512 "vdiv_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair24_same

theorem pair24_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original24.surfaceBody left=some lout)
    (re : run (model M) candidate194.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_2" i.val=right.mem "candidate_vsqrt_2" i.val)
    (i : Fin 512) : lout.mem "vdiv_2" i.val=rout.mem "candidate_vdiv_2" i.val := by
  have el : lout=(original24Execution M left).val := Option.some.inj (le.symm.trans (original24Execution M left).property)
  have er : rout=(candidate194Execution M right).val := Option.some.inj (re.symm.trans (candidate194Execution M right).property)
  rw [el,er]
  exact pair24_same M left right h0 i
#axiomsClean pair24_same_run

theorem pair25_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_2" i.val=right.mem "candidate_vdiv_2" i.val)
    (i : Fin 512) :
    (original25Execution M left).val.mem "vadd_2" i.val=
      (candidate226Execution M right).val.mem "candidate_vadd_2" i.val := by
  have r0 : left.mem "vdiv_2" (i.val)=right.mem "candidate_vdiv_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original25Execution,candidate226Execution]
  rw [dense_at 512 "vadd_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair25_same

theorem pair25_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original25.surfaceBody left=some lout)
    (re : run (model M) candidate226.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_2" i.val=right.mem "candidate_vdiv_2" i.val)
    (i : Fin 512) : lout.mem "vadd_2" i.val=rout.mem "candidate_vadd_2" i.val := by
  have el : lout=(original25Execution M left).val := Option.some.inj (le.symm.trans (original25Execution M left).property)
  have er : rout=(candidate226Execution M right).val := Option.some.inj (re.symm.trans (candidate226Execution M right).property)
  rw [el,er]
  exact pair25_same M left right h0 i
#axiomsClean pair25_same_run

theorem pair26_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_4" i.val=right.mem "candidate_vmul_2" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_2" i.val=right.mem "candidate_vlerp_2" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_2" i.val=right.mem "candidate_vadd_2" i.val)
    (i : Fin 512) :
    (original26Execution M left).val.mem "vaddcdiv_2" i.val=
      (candidate258Execution M right).val.mem "candidate_vaddcdiv_2" i.val := by
  have r0 : left.mem "vmul_4" (i.val)=right.mem "candidate_vmul_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_2" (i.val)=right.mem "candidate_vlerp_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_2" (i.val)=right.mem "candidate_vadd_2" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original26Execution,candidate258Execution]
  rw [dense_at 512 "vaddcdiv_2" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_2" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair26_same

theorem pair26_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original26.surfaceBody left=some lout)
    (re : run (model M) candidate258.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_4" i.val=right.mem "candidate_vmul_2" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_2" i.val=right.mem "candidate_vlerp_2" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_2" i.val=right.mem "candidate_vadd_2" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_2" i.val=rout.mem "candidate_vaddcdiv_2" i.val := by
  have el : lout=(original26Execution M left).val := Option.some.inj (le.symm.trans (original26Execution M left).property)
  have er : rout=(candidate258Execution M right).val := Option.some.inj (re.symm.trans (candidate258Execution M right).property)
  rw [el,er]
  exact pair26_same M left right h0 h1 h2 i
#axiomsClean pair26_same_run

theorem pair27_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original27Execution M left).val.mem "vto_copy_3" i.val=
      (candidate3Execution M right).val.mem "candidate_vto_copy_3" i.val := by
  have r0 : left.mem "input0" ((i.val + 1536))=right.mem "input0" ((i.val + 1536)) := by
    have bound : (i.val + 1536)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original27Execution,candidate3Execution]
  rw [dense_at 512 "vto_copy_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair27_same

theorem pair27_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original27.surfaceBody left=some lout)
    (re : run (model M) candidate3.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_3" i.val=rout.mem "candidate_vto_copy_3" i.val := by
  have el : lout=(original27Execution M left).val := Option.some.inj (le.symm.trans (original27Execution M left).property)
  have er : rout=(candidate3Execution M right).val := Option.some.inj (re.symm.trans (candidate3Execution M right).property)
  rw [el,er]
  exact pair27_same M left right h0 i
#axiomsClean pair27_same_run

theorem pair28_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original28Execution M left).val.mem "vmul_6" i.val=
      (candidate35Execution M right).val.mem "candidate_vmul_3" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 1536))=right.mem "parameter0" ((i.val + 1536)) := by
    have bound : (i.val + 1536)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original28Execution,candidate35Execution]
  rw [dense_at 512 "vmul_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair28_same

theorem pair28_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original28.surfaceBody left=some lout)
    (re : run (model M) candidate35.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_6" i.val=rout.mem "candidate_vmul_3" i.val := by
  have el : lout=(original28Execution M left).val := Option.some.inj (le.symm.trans (original28Execution M left).property)
  have er : rout=(candidate35Execution M right).val := Option.some.inj (re.symm.trans (candidate35Execution M right).property)
  rw [el,er]
  exact pair28_same M left right h0 i
#axiomsClean pair28_same_run

theorem pair29_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_3" i.val=right.mem "candidate_vto_copy_3" i.val)
    (i : Fin 512) :
    (original29Execution M left).val.mem "vlerp_3" i.val=
      (candidate67Execution M right).val.mem "candidate_vlerp_3" i.val := by
  have r0 : left.mem "vto_copy_3" (i.val)=right.mem "candidate_vto_copy_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original29Execution,candidate67Execution]
  rw [dense_at 512 "vlerp_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair29_same

theorem pair29_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original29.surfaceBody left=some lout)
    (re : run (model M) candidate67.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_3" i.val=right.mem "candidate_vto_copy_3" i.val)
    (i : Fin 512) : lout.mem "vlerp_3" i.val=rout.mem "candidate_vlerp_3" i.val := by
  have el : lout=(original29Execution M left).val := Option.some.inj (le.symm.trans (original29Execution M left).property)
  have er : rout=(candidate67Execution M right).val := Option.some.inj (re.symm.trans (candidate67Execution M right).property)
  rw [el,er]
  exact pair29_same M left right h0 i
#axiomsClean pair29_same_run

theorem pair30_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original30Execution M left).val.mem "vmul_7" i.val=
      (candidate99Execution M right).val.mem "candidate_vmul_35" i.val := by
  simp only [original30Execution,candidate99Execution]
  rw [dense_at 512 "vmul_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_35" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair30_same

theorem pair30_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original30.surfaceBody left=some lout)
    (re : run (model M) candidate99.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_7" i.val=rout.mem "candidate_vmul_35" i.val := by
  have el : lout=(original30Execution M left).val := Option.some.inj (le.symm.trans (original30Execution M left).property)
  have er : rout=(candidate99Execution M right).val := Option.some.inj (re.symm.trans (candidate99Execution M right).property)
  rw [el,er]
  exact pair30_same M left right  i
#axiomsClean pair30_same_run

theorem pair31_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_7" i.val=right.mem "candidate_vmul_35" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_3" i.val=right.mem "candidate_vto_copy_3" i.val)
    (i : Fin 512) :
    (original31Execution M left).val.mem "vaddcmul_3" i.val=
      (candidate131Execution M right).val.mem "candidate_vaddcmul_3" i.val := by
  have r0 : left.mem "vmul_7" (i.val)=right.mem "candidate_vmul_35" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_3" (i.val)=right.mem "candidate_vto_copy_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original31Execution,candidate131Execution]
  rw [dense_at 512 "vaddcmul_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair31_same

theorem pair31_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original31.surfaceBody left=some lout)
    (re : run (model M) candidate131.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_7" i.val=right.mem "candidate_vmul_35" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_3" i.val=right.mem "candidate_vto_copy_3" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_3" i.val=rout.mem "candidate_vaddcmul_3" i.val := by
  have el : lout=(original31Execution M left).val := Option.some.inj (le.symm.trans (original31Execution M left).property)
  have er : rout=(candidate131Execution M right).val := Option.some.inj (re.symm.trans (candidate131Execution M right).property)
  rw [el,er]
  exact pair31_same M left right h0 h1 i
#axiomsClean pair31_same_run

theorem pair32_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_3" i.val=right.mem "candidate_vaddcmul_3" i.val)
    (i : Fin 512) :
    (original32Execution M left).val.mem "vsqrt_3" i.val=
      (candidate163Execution M right).val.mem "candidate_vsqrt_3" i.val := by
  have r0 : left.mem "vaddcmul_3" (i.val)=right.mem "candidate_vaddcmul_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original32Execution,candidate163Execution]
  rw [dense_at 512 "vsqrt_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair32_same

theorem pair32_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original32.surfaceBody left=some lout)
    (re : run (model M) candidate163.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_3" i.val=right.mem "candidate_vaddcmul_3" i.val)
    (i : Fin 512) : lout.mem "vsqrt_3" i.val=rout.mem "candidate_vsqrt_3" i.val := by
  have el : lout=(original32Execution M left).val := Option.some.inj (le.symm.trans (original32Execution M left).property)
  have er : rout=(candidate163Execution M right).val := Option.some.inj (re.symm.trans (candidate163Execution M right).property)
  rw [el,er]
  exact pair32_same M left right h0 i
#axiomsClean pair32_same_run

theorem pair33_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_3" i.val=right.mem "candidate_vsqrt_3" i.val)
    (i : Fin 512) :
    (original33Execution M left).val.mem "vdiv_3" i.val=
      (candidate195Execution M right).val.mem "candidate_vdiv_3" i.val := by
  have r0 : left.mem "vsqrt_3" (i.val)=right.mem "candidate_vsqrt_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original33Execution,candidate195Execution]
  rw [dense_at 512 "vdiv_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair33_same

theorem pair33_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original33.surfaceBody left=some lout)
    (re : run (model M) candidate195.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_3" i.val=right.mem "candidate_vsqrt_3" i.val)
    (i : Fin 512) : lout.mem "vdiv_3" i.val=rout.mem "candidate_vdiv_3" i.val := by
  have el : lout=(original33Execution M left).val := Option.some.inj (le.symm.trans (original33Execution M left).property)
  have er : rout=(candidate195Execution M right).val := Option.some.inj (re.symm.trans (candidate195Execution M right).property)
  rw [el,er]
  exact pair33_same M left right h0 i
#axiomsClean pair33_same_run

theorem pair34_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_3" i.val=right.mem "candidate_vdiv_3" i.val)
    (i : Fin 512) :
    (original34Execution M left).val.mem "vadd_3" i.val=
      (candidate227Execution M right).val.mem "candidate_vadd_3" i.val := by
  have r0 : left.mem "vdiv_3" (i.val)=right.mem "candidate_vdiv_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original34Execution,candidate227Execution]
  rw [dense_at 512 "vadd_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair34_same

theorem pair34_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original34.surfaceBody left=some lout)
    (re : run (model M) candidate227.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_3" i.val=right.mem "candidate_vdiv_3" i.val)
    (i : Fin 512) : lout.mem "vadd_3" i.val=rout.mem "candidate_vadd_3" i.val := by
  have el : lout=(original34Execution M left).val := Option.some.inj (le.symm.trans (original34Execution M left).property)
  have er : rout=(candidate227Execution M right).val := Option.some.inj (re.symm.trans (candidate227Execution M right).property)
  rw [el,er]
  exact pair34_same M left right h0 i
#axiomsClean pair34_same_run

theorem pair35_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_6" i.val=right.mem "candidate_vmul_3" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_3" i.val=right.mem "candidate_vlerp_3" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_3" i.val=right.mem "candidate_vadd_3" i.val)
    (i : Fin 512) :
    (original35Execution M left).val.mem "vaddcdiv_3" i.val=
      (candidate259Execution M right).val.mem "candidate_vaddcdiv_3" i.val := by
  have r0 : left.mem "vmul_6" (i.val)=right.mem "candidate_vmul_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_3" (i.val)=right.mem "candidate_vlerp_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_3" (i.val)=right.mem "candidate_vadd_3" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original35Execution,candidate259Execution]
  rw [dense_at 512 "vaddcdiv_3" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_3" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair35_same

theorem pair35_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original35.surfaceBody left=some lout)
    (re : run (model M) candidate259.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_6" i.val=right.mem "candidate_vmul_3" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_3" i.val=right.mem "candidate_vlerp_3" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_3" i.val=right.mem "candidate_vadd_3" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_3" i.val=rout.mem "candidate_vaddcdiv_3" i.val := by
  have el : lout=(original35Execution M left).val := Option.some.inj (le.symm.trans (original35Execution M left).property)
  have er : rout=(candidate259Execution M right).val := Option.some.inj (re.symm.trans (candidate259Execution M right).property)
  rw [el,er]
  exact pair35_same M left right h0 h1 h2 i
#axiomsClean pair35_same_run

theorem pair36_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original36Execution M left).val.mem "vto_copy_4" i.val=
      (candidate4Execution M right).val.mem "candidate_vto_copy_4" i.val := by
  have r0 : left.mem "input0" ((i.val + 2048))=right.mem "input0" ((i.val + 2048)) := by
    have bound : (i.val + 2048)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original36Execution,candidate4Execution]
  rw [dense_at 512 "vto_copy_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair36_same

theorem pair36_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original36.surfaceBody left=some lout)
    (re : run (model M) candidate4.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_4" i.val=rout.mem "candidate_vto_copy_4" i.val := by
  have el : lout=(original36Execution M left).val := Option.some.inj (le.symm.trans (original36Execution M left).property)
  have er : rout=(candidate4Execution M right).val := Option.some.inj (re.symm.trans (candidate4Execution M right).property)
  rw [el,er]
  exact pair36_same M left right h0 i
#axiomsClean pair36_same_run

theorem pair37_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original37Execution M left).val.mem "vmul_8" i.val=
      (candidate36Execution M right).val.mem "candidate_vmul_4" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 2048))=right.mem "parameter0" ((i.val + 2048)) := by
    have bound : (i.val + 2048)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original37Execution,candidate36Execution]
  rw [dense_at 512 "vmul_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair37_same

theorem pair37_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original37.surfaceBody left=some lout)
    (re : run (model M) candidate36.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_8" i.val=rout.mem "candidate_vmul_4" i.val := by
  have el : lout=(original37Execution M left).val := Option.some.inj (le.symm.trans (original37Execution M left).property)
  have er : rout=(candidate36Execution M right).val := Option.some.inj (re.symm.trans (candidate36Execution M right).property)
  rw [el,er]
  exact pair37_same M left right h0 i
#axiomsClean pair37_same_run

theorem pair38_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_4" i.val=right.mem "candidate_vto_copy_4" i.val)
    (i : Fin 512) :
    (original38Execution M left).val.mem "vlerp_4" i.val=
      (candidate68Execution M right).val.mem "candidate_vlerp_4" i.val := by
  have r0 : left.mem "vto_copy_4" (i.val)=right.mem "candidate_vto_copy_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original38Execution,candidate68Execution]
  rw [dense_at 512 "vlerp_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair38_same

theorem pair38_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original38.surfaceBody left=some lout)
    (re : run (model M) candidate68.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_4" i.val=right.mem "candidate_vto_copy_4" i.val)
    (i : Fin 512) : lout.mem "vlerp_4" i.val=rout.mem "candidate_vlerp_4" i.val := by
  have el : lout=(original38Execution M left).val := Option.some.inj (le.symm.trans (original38Execution M left).property)
  have er : rout=(candidate68Execution M right).val := Option.some.inj (re.symm.trans (candidate68Execution M right).property)
  rw [el,er]
  exact pair38_same M left right h0 i
#axiomsClean pair38_same_run

theorem pair39_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original39Execution M left).val.mem "vmul_9" i.val=
      (candidate100Execution M right).val.mem "candidate_vmul_36" i.val := by
  simp only [original39Execution,candidate100Execution]
  rw [dense_at 512 "vmul_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_36" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair39_same

theorem pair39_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original39.surfaceBody left=some lout)
    (re : run (model M) candidate100.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_9" i.val=rout.mem "candidate_vmul_36" i.val := by
  have el : lout=(original39Execution M left).val := Option.some.inj (le.symm.trans (original39Execution M left).property)
  have er : rout=(candidate100Execution M right).val := Option.some.inj (re.symm.trans (candidate100Execution M right).property)
  rw [el,er]
  exact pair39_same M left right  i
#axiomsClean pair39_same_run

theorem pair40_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_9" i.val=right.mem "candidate_vmul_36" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_4" i.val=right.mem "candidate_vto_copy_4" i.val)
    (i : Fin 512) :
    (original40Execution M left).val.mem "vaddcmul_4" i.val=
      (candidate132Execution M right).val.mem "candidate_vaddcmul_4" i.val := by
  have r0 : left.mem "vmul_9" (i.val)=right.mem "candidate_vmul_36" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_4" (i.val)=right.mem "candidate_vto_copy_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original40Execution,candidate132Execution]
  rw [dense_at 512 "vaddcmul_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair40_same

theorem pair40_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original40.surfaceBody left=some lout)
    (re : run (model M) candidate132.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_9" i.val=right.mem "candidate_vmul_36" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_4" i.val=right.mem "candidate_vto_copy_4" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_4" i.val=rout.mem "candidate_vaddcmul_4" i.val := by
  have el : lout=(original40Execution M left).val := Option.some.inj (le.symm.trans (original40Execution M left).property)
  have er : rout=(candidate132Execution M right).val := Option.some.inj (re.symm.trans (candidate132Execution M right).property)
  rw [el,er]
  exact pair40_same M left right h0 h1 i
#axiomsClean pair40_same_run

theorem pair41_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_4" i.val=right.mem "candidate_vaddcmul_4" i.val)
    (i : Fin 512) :
    (original41Execution M left).val.mem "vsqrt_4" i.val=
      (candidate164Execution M right).val.mem "candidate_vsqrt_4" i.val := by
  have r0 : left.mem "vaddcmul_4" (i.val)=right.mem "candidate_vaddcmul_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original41Execution,candidate164Execution]
  rw [dense_at 512 "vsqrt_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair41_same

theorem pair41_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original41.surfaceBody left=some lout)
    (re : run (model M) candidate164.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_4" i.val=right.mem "candidate_vaddcmul_4" i.val)
    (i : Fin 512) : lout.mem "vsqrt_4" i.val=rout.mem "candidate_vsqrt_4" i.val := by
  have el : lout=(original41Execution M left).val := Option.some.inj (le.symm.trans (original41Execution M left).property)
  have er : rout=(candidate164Execution M right).val := Option.some.inj (re.symm.trans (candidate164Execution M right).property)
  rw [el,er]
  exact pair41_same M left right h0 i
#axiomsClean pair41_same_run

theorem pair42_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_4" i.val=right.mem "candidate_vsqrt_4" i.val)
    (i : Fin 512) :
    (original42Execution M left).val.mem "vdiv_4" i.val=
      (candidate196Execution M right).val.mem "candidate_vdiv_4" i.val := by
  have r0 : left.mem "vsqrt_4" (i.val)=right.mem "candidate_vsqrt_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original42Execution,candidate196Execution]
  rw [dense_at 512 "vdiv_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair42_same

theorem pair42_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original42.surfaceBody left=some lout)
    (re : run (model M) candidate196.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_4" i.val=right.mem "candidate_vsqrt_4" i.val)
    (i : Fin 512) : lout.mem "vdiv_4" i.val=rout.mem "candidate_vdiv_4" i.val := by
  have el : lout=(original42Execution M left).val := Option.some.inj (le.symm.trans (original42Execution M left).property)
  have er : rout=(candidate196Execution M right).val := Option.some.inj (re.symm.trans (candidate196Execution M right).property)
  rw [el,er]
  exact pair42_same M left right h0 i
#axiomsClean pair42_same_run

theorem pair43_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_4" i.val=right.mem "candidate_vdiv_4" i.val)
    (i : Fin 512) :
    (original43Execution M left).val.mem "vadd_4" i.val=
      (candidate228Execution M right).val.mem "candidate_vadd_4" i.val := by
  have r0 : left.mem "vdiv_4" (i.val)=right.mem "candidate_vdiv_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original43Execution,candidate228Execution]
  rw [dense_at 512 "vadd_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair43_same

theorem pair43_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original43.surfaceBody left=some lout)
    (re : run (model M) candidate228.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_4" i.val=right.mem "candidate_vdiv_4" i.val)
    (i : Fin 512) : lout.mem "vadd_4" i.val=rout.mem "candidate_vadd_4" i.val := by
  have el : lout=(original43Execution M left).val := Option.some.inj (le.symm.trans (original43Execution M left).property)
  have er : rout=(candidate228Execution M right).val := Option.some.inj (re.symm.trans (candidate228Execution M right).property)
  rw [el,er]
  exact pair43_same M left right h0 i
#axiomsClean pair43_same_run

theorem pair44_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_8" i.val=right.mem "candidate_vmul_4" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_4" i.val=right.mem "candidate_vlerp_4" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_4" i.val=right.mem "candidate_vadd_4" i.val)
    (i : Fin 512) :
    (original44Execution M left).val.mem "vaddcdiv_4" i.val=
      (candidate260Execution M right).val.mem "candidate_vaddcdiv_4" i.val := by
  have r0 : left.mem "vmul_8" (i.val)=right.mem "candidate_vmul_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_4" (i.val)=right.mem "candidate_vlerp_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_4" (i.val)=right.mem "candidate_vadd_4" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original44Execution,candidate260Execution]
  rw [dense_at 512 "vaddcdiv_4" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_4" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair44_same

theorem pair44_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original44.surfaceBody left=some lout)
    (re : run (model M) candidate260.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_8" i.val=right.mem "candidate_vmul_4" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_4" i.val=right.mem "candidate_vlerp_4" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_4" i.val=right.mem "candidate_vadd_4" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_4" i.val=rout.mem "candidate_vaddcdiv_4" i.val := by
  have el : lout=(original44Execution M left).val := Option.some.inj (le.symm.trans (original44Execution M left).property)
  have er : rout=(candidate260Execution M right).val := Option.some.inj (re.symm.trans (candidate260Execution M right).property)
  rw [el,er]
  exact pair44_same M left right h0 h1 h2 i
#axiomsClean pair44_same_run

theorem pair45_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original45Execution M left).val.mem "vto_copy_5" i.val=
      (candidate5Execution M right).val.mem "candidate_vto_copy_5" i.val := by
  have r0 : left.mem "input0" ((i.val + 2560))=right.mem "input0" ((i.val + 2560)) := by
    have bound : (i.val + 2560)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original45Execution,candidate5Execution]
  rw [dense_at 512 "vto_copy_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair45_same

theorem pair45_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original45.surfaceBody left=some lout)
    (re : run (model M) candidate5.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_5" i.val=rout.mem "candidate_vto_copy_5" i.val := by
  have el : lout=(original45Execution M left).val := Option.some.inj (le.symm.trans (original45Execution M left).property)
  have er : rout=(candidate5Execution M right).val := Option.some.inj (re.symm.trans (candidate5Execution M right).property)
  rw [el,er]
  exact pair45_same M left right h0 i
#axiomsClean pair45_same_run

theorem pair46_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original46Execution M left).val.mem "vmul_10" i.val=
      (candidate37Execution M right).val.mem "candidate_vmul_5" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 2560))=right.mem "parameter0" ((i.val + 2560)) := by
    have bound : (i.val + 2560)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original46Execution,candidate37Execution]
  rw [dense_at 512 "vmul_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair46_same

theorem pair46_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original46.surfaceBody left=some lout)
    (re : run (model M) candidate37.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_10" i.val=rout.mem "candidate_vmul_5" i.val := by
  have el : lout=(original46Execution M left).val := Option.some.inj (le.symm.trans (original46Execution M left).property)
  have er : rout=(candidate37Execution M right).val := Option.some.inj (re.symm.trans (candidate37Execution M right).property)
  rw [el,er]
  exact pair46_same M left right h0 i
#axiomsClean pair46_same_run

theorem pair47_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_5" i.val=right.mem "candidate_vto_copy_5" i.val)
    (i : Fin 512) :
    (original47Execution M left).val.mem "vlerp_5" i.val=
      (candidate69Execution M right).val.mem "candidate_vlerp_5" i.val := by
  have r0 : left.mem "vto_copy_5" (i.val)=right.mem "candidate_vto_copy_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original47Execution,candidate69Execution]
  rw [dense_at 512 "vlerp_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair47_same

theorem pair47_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original47.surfaceBody left=some lout)
    (re : run (model M) candidate69.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_5" i.val=right.mem "candidate_vto_copy_5" i.val)
    (i : Fin 512) : lout.mem "vlerp_5" i.val=rout.mem "candidate_vlerp_5" i.val := by
  have el : lout=(original47Execution M left).val := Option.some.inj (le.symm.trans (original47Execution M left).property)
  have er : rout=(candidate69Execution M right).val := Option.some.inj (re.symm.trans (candidate69Execution M right).property)
  rw [el,er]
  exact pair47_same M left right h0 i
#axiomsClean pair47_same_run

theorem pair48_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original48Execution M left).val.mem "vmul_11" i.val=
      (candidate101Execution M right).val.mem "candidate_vmul_37" i.val := by
  simp only [original48Execution,candidate101Execution]
  rw [dense_at 512 "vmul_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_37" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair48_same

theorem pair48_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original48.surfaceBody left=some lout)
    (re : run (model M) candidate101.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_11" i.val=rout.mem "candidate_vmul_37" i.val := by
  have el : lout=(original48Execution M left).val := Option.some.inj (le.symm.trans (original48Execution M left).property)
  have er : rout=(candidate101Execution M right).val := Option.some.inj (re.symm.trans (candidate101Execution M right).property)
  rw [el,er]
  exact pair48_same M left right  i
#axiomsClean pair48_same_run

theorem pair49_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_11" i.val=right.mem "candidate_vmul_37" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_5" i.val=right.mem "candidate_vto_copy_5" i.val)
    (i : Fin 512) :
    (original49Execution M left).val.mem "vaddcmul_5" i.val=
      (candidate133Execution M right).val.mem "candidate_vaddcmul_5" i.val := by
  have r0 : left.mem "vmul_11" (i.val)=right.mem "candidate_vmul_37" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_5" (i.val)=right.mem "candidate_vto_copy_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original49Execution,candidate133Execution]
  rw [dense_at 512 "vaddcmul_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair49_same

theorem pair49_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original49.surfaceBody left=some lout)
    (re : run (model M) candidate133.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_11" i.val=right.mem "candidate_vmul_37" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_5" i.val=right.mem "candidate_vto_copy_5" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_5" i.val=rout.mem "candidate_vaddcmul_5" i.val := by
  have el : lout=(original49Execution M left).val := Option.some.inj (le.symm.trans (original49Execution M left).property)
  have er : rout=(candidate133Execution M right).val := Option.some.inj (re.symm.trans (candidate133Execution M right).property)
  rw [el,er]
  exact pair49_same M left right h0 h1 i
#axiomsClean pair49_same_run

theorem pair50_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_5" i.val=right.mem "candidate_vaddcmul_5" i.val)
    (i : Fin 512) :
    (original50Execution M left).val.mem "vsqrt_5" i.val=
      (candidate165Execution M right).val.mem "candidate_vsqrt_5" i.val := by
  have r0 : left.mem "vaddcmul_5" (i.val)=right.mem "candidate_vaddcmul_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original50Execution,candidate165Execution]
  rw [dense_at 512 "vsqrt_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair50_same

theorem pair50_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original50.surfaceBody left=some lout)
    (re : run (model M) candidate165.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_5" i.val=right.mem "candidate_vaddcmul_5" i.val)
    (i : Fin 512) : lout.mem "vsqrt_5" i.val=rout.mem "candidate_vsqrt_5" i.val := by
  have el : lout=(original50Execution M left).val := Option.some.inj (le.symm.trans (original50Execution M left).property)
  have er : rout=(candidate165Execution M right).val := Option.some.inj (re.symm.trans (candidate165Execution M right).property)
  rw [el,er]
  exact pair50_same M left right h0 i
#axiomsClean pair50_same_run

theorem pair51_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_5" i.val=right.mem "candidate_vsqrt_5" i.val)
    (i : Fin 512) :
    (original51Execution M left).val.mem "vdiv_5" i.val=
      (candidate197Execution M right).val.mem "candidate_vdiv_5" i.val := by
  have r0 : left.mem "vsqrt_5" (i.val)=right.mem "candidate_vsqrt_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original51Execution,candidate197Execution]
  rw [dense_at 512 "vdiv_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair51_same

theorem pair51_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original51.surfaceBody left=some lout)
    (re : run (model M) candidate197.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_5" i.val=right.mem "candidate_vsqrt_5" i.val)
    (i : Fin 512) : lout.mem "vdiv_5" i.val=rout.mem "candidate_vdiv_5" i.val := by
  have el : lout=(original51Execution M left).val := Option.some.inj (le.symm.trans (original51Execution M left).property)
  have er : rout=(candidate197Execution M right).val := Option.some.inj (re.symm.trans (candidate197Execution M right).property)
  rw [el,er]
  exact pair51_same M left right h0 i
#axiomsClean pair51_same_run

theorem pair52_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_5" i.val=right.mem "candidate_vdiv_5" i.val)
    (i : Fin 512) :
    (original52Execution M left).val.mem "vadd_5" i.val=
      (candidate229Execution M right).val.mem "candidate_vadd_5" i.val := by
  have r0 : left.mem "vdiv_5" (i.val)=right.mem "candidate_vdiv_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original52Execution,candidate229Execution]
  rw [dense_at 512 "vadd_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair52_same

theorem pair52_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original52.surfaceBody left=some lout)
    (re : run (model M) candidate229.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_5" i.val=right.mem "candidate_vdiv_5" i.val)
    (i : Fin 512) : lout.mem "vadd_5" i.val=rout.mem "candidate_vadd_5" i.val := by
  have el : lout=(original52Execution M left).val := Option.some.inj (le.symm.trans (original52Execution M left).property)
  have er : rout=(candidate229Execution M right).val := Option.some.inj (re.symm.trans (candidate229Execution M right).property)
  rw [el,er]
  exact pair52_same M left right h0 i
#axiomsClean pair52_same_run

theorem pair53_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_10" i.val=right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_5" i.val=right.mem "candidate_vlerp_5" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_5" i.val=right.mem "candidate_vadd_5" i.val)
    (i : Fin 512) :
    (original53Execution M left).val.mem "vaddcdiv_5" i.val=
      (candidate261Execution M right).val.mem "candidate_vaddcdiv_5" i.val := by
  have r0 : left.mem "vmul_10" (i.val)=right.mem "candidate_vmul_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_5" (i.val)=right.mem "candidate_vlerp_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_5" (i.val)=right.mem "candidate_vadd_5" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original53Execution,candidate261Execution]
  rw [dense_at 512 "vaddcdiv_5" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_5" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair53_same

theorem pair53_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original53.surfaceBody left=some lout)
    (re : run (model M) candidate261.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_10" i.val=right.mem "candidate_vmul_5" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_5" i.val=right.mem "candidate_vlerp_5" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_5" i.val=right.mem "candidate_vadd_5" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_5" i.val=rout.mem "candidate_vaddcdiv_5" i.val := by
  have el : lout=(original53Execution M left).val := Option.some.inj (le.symm.trans (original53Execution M left).property)
  have er : rout=(candidate261Execution M right).val := Option.some.inj (re.symm.trans (candidate261Execution M right).property)
  rw [el,er]
  exact pair53_same M left right h0 h1 h2 i
#axiomsClean pair53_same_run

theorem pair54_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original54Execution M left).val.mem "vto_copy_6" i.val=
      (candidate6Execution M right).val.mem "candidate_vto_copy_6" i.val := by
  have r0 : left.mem "input0" ((i.val + 3072))=right.mem "input0" ((i.val + 3072)) := by
    have bound : (i.val + 3072)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original54Execution,candidate6Execution]
  rw [dense_at 512 "vto_copy_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair54_same

theorem pair54_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original54.surfaceBody left=some lout)
    (re : run (model M) candidate6.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_6" i.val=rout.mem "candidate_vto_copy_6" i.val := by
  have el : lout=(original54Execution M left).val := Option.some.inj (le.symm.trans (original54Execution M left).property)
  have er : rout=(candidate6Execution M right).val := Option.some.inj (re.symm.trans (candidate6Execution M right).property)
  rw [el,er]
  exact pair54_same M left right h0 i
#axiomsClean pair54_same_run

theorem pair55_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original55Execution M left).val.mem "vmul_12" i.val=
      (candidate38Execution M right).val.mem "candidate_vmul_6" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 3072))=right.mem "parameter0" ((i.val + 3072)) := by
    have bound : (i.val + 3072)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original55Execution,candidate38Execution]
  rw [dense_at 512 "vmul_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair55_same

theorem pair55_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original55.surfaceBody left=some lout)
    (re : run (model M) candidate38.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_12" i.val=rout.mem "candidate_vmul_6" i.val := by
  have el : lout=(original55Execution M left).val := Option.some.inj (le.symm.trans (original55Execution M left).property)
  have er : rout=(candidate38Execution M right).val := Option.some.inj (re.symm.trans (candidate38Execution M right).property)
  rw [el,er]
  exact pair55_same M left right h0 i
#axiomsClean pair55_same_run

theorem pair56_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_6" i.val=right.mem "candidate_vto_copy_6" i.val)
    (i : Fin 512) :
    (original56Execution M left).val.mem "vlerp_6" i.val=
      (candidate70Execution M right).val.mem "candidate_vlerp_6" i.val := by
  have r0 : left.mem "vto_copy_6" (i.val)=right.mem "candidate_vto_copy_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original56Execution,candidate70Execution]
  rw [dense_at 512 "vlerp_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair56_same

theorem pair56_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original56.surfaceBody left=some lout)
    (re : run (model M) candidate70.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_6" i.val=right.mem "candidate_vto_copy_6" i.val)
    (i : Fin 512) : lout.mem "vlerp_6" i.val=rout.mem "candidate_vlerp_6" i.val := by
  have el : lout=(original56Execution M left).val := Option.some.inj (le.symm.trans (original56Execution M left).property)
  have er : rout=(candidate70Execution M right).val := Option.some.inj (re.symm.trans (candidate70Execution M right).property)
  rw [el,er]
  exact pair56_same M left right h0 i
#axiomsClean pair56_same_run

theorem pair57_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original57Execution M left).val.mem "vmul_13" i.val=
      (candidate102Execution M right).val.mem "candidate_vmul_38" i.val := by
  simp only [original57Execution,candidate102Execution]
  rw [dense_at 512 "vmul_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_38" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair57_same

theorem pair57_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original57.surfaceBody left=some lout)
    (re : run (model M) candidate102.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_13" i.val=rout.mem "candidate_vmul_38" i.val := by
  have el : lout=(original57Execution M left).val := Option.some.inj (le.symm.trans (original57Execution M left).property)
  have er : rout=(candidate102Execution M right).val := Option.some.inj (re.symm.trans (candidate102Execution M right).property)
  rw [el,er]
  exact pair57_same M left right  i
#axiomsClean pair57_same_run

theorem pair58_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_13" i.val=right.mem "candidate_vmul_38" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_6" i.val=right.mem "candidate_vto_copy_6" i.val)
    (i : Fin 512) :
    (original58Execution M left).val.mem "vaddcmul_6" i.val=
      (candidate134Execution M right).val.mem "candidate_vaddcmul_6" i.val := by
  have r0 : left.mem "vmul_13" (i.val)=right.mem "candidate_vmul_38" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_6" (i.val)=right.mem "candidate_vto_copy_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original58Execution,candidate134Execution]
  rw [dense_at 512 "vaddcmul_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair58_same

theorem pair58_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original58.surfaceBody left=some lout)
    (re : run (model M) candidate134.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_13" i.val=right.mem "candidate_vmul_38" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_6" i.val=right.mem "candidate_vto_copy_6" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_6" i.val=rout.mem "candidate_vaddcmul_6" i.val := by
  have el : lout=(original58Execution M left).val := Option.some.inj (le.symm.trans (original58Execution M left).property)
  have er : rout=(candidate134Execution M right).val := Option.some.inj (re.symm.trans (candidate134Execution M right).property)
  rw [el,er]
  exact pair58_same M left right h0 h1 i
#axiomsClean pair58_same_run

theorem pair59_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_6" i.val=right.mem "candidate_vaddcmul_6" i.val)
    (i : Fin 512) :
    (original59Execution M left).val.mem "vsqrt_6" i.val=
      (candidate166Execution M right).val.mem "candidate_vsqrt_6" i.val := by
  have r0 : left.mem "vaddcmul_6" (i.val)=right.mem "candidate_vaddcmul_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original59Execution,candidate166Execution]
  rw [dense_at 512 "vsqrt_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair59_same

theorem pair59_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original59.surfaceBody left=some lout)
    (re : run (model M) candidate166.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_6" i.val=right.mem "candidate_vaddcmul_6" i.val)
    (i : Fin 512) : lout.mem "vsqrt_6" i.val=rout.mem "candidate_vsqrt_6" i.val := by
  have el : lout=(original59Execution M left).val := Option.some.inj (le.symm.trans (original59Execution M left).property)
  have er : rout=(candidate166Execution M right).val := Option.some.inj (re.symm.trans (candidate166Execution M right).property)
  rw [el,er]
  exact pair59_same M left right h0 i
#axiomsClean pair59_same_run

theorem pair60_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_6" i.val=right.mem "candidate_vsqrt_6" i.val)
    (i : Fin 512) :
    (original60Execution M left).val.mem "vdiv_6" i.val=
      (candidate198Execution M right).val.mem "candidate_vdiv_6" i.val := by
  have r0 : left.mem "vsqrt_6" (i.val)=right.mem "candidate_vsqrt_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original60Execution,candidate198Execution]
  rw [dense_at 512 "vdiv_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair60_same

theorem pair60_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original60.surfaceBody left=some lout)
    (re : run (model M) candidate198.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_6" i.val=right.mem "candidate_vsqrt_6" i.val)
    (i : Fin 512) : lout.mem "vdiv_6" i.val=rout.mem "candidate_vdiv_6" i.val := by
  have el : lout=(original60Execution M left).val := Option.some.inj (le.symm.trans (original60Execution M left).property)
  have er : rout=(candidate198Execution M right).val := Option.some.inj (re.symm.trans (candidate198Execution M right).property)
  rw [el,er]
  exact pair60_same M left right h0 i
#axiomsClean pair60_same_run

theorem pair61_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_6" i.val=right.mem "candidate_vdiv_6" i.val)
    (i : Fin 512) :
    (original61Execution M left).val.mem "vadd_6" i.val=
      (candidate230Execution M right).val.mem "candidate_vadd_6" i.val := by
  have r0 : left.mem "vdiv_6" (i.val)=right.mem "candidate_vdiv_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original61Execution,candidate230Execution]
  rw [dense_at 512 "vadd_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair61_same

theorem pair61_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original61.surfaceBody left=some lout)
    (re : run (model M) candidate230.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_6" i.val=right.mem "candidate_vdiv_6" i.val)
    (i : Fin 512) : lout.mem "vadd_6" i.val=rout.mem "candidate_vadd_6" i.val := by
  have el : lout=(original61Execution M left).val := Option.some.inj (le.symm.trans (original61Execution M left).property)
  have er : rout=(candidate230Execution M right).val := Option.some.inj (re.symm.trans (candidate230Execution M right).property)
  rw [el,er]
  exact pair61_same M left right h0 i
#axiomsClean pair61_same_run

theorem pair62_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_12" i.val=right.mem "candidate_vmul_6" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_6" i.val=right.mem "candidate_vlerp_6" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_6" i.val=right.mem "candidate_vadd_6" i.val)
    (i : Fin 512) :
    (original62Execution M left).val.mem "vaddcdiv_6" i.val=
      (candidate262Execution M right).val.mem "candidate_vaddcdiv_6" i.val := by
  have r0 : left.mem "vmul_12" (i.val)=right.mem "candidate_vmul_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_6" (i.val)=right.mem "candidate_vlerp_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_6" (i.val)=right.mem "candidate_vadd_6" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original62Execution,candidate262Execution]
  rw [dense_at 512 "vaddcdiv_6" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_6" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair62_same

theorem pair62_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original62.surfaceBody left=some lout)
    (re : run (model M) candidate262.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_12" i.val=right.mem "candidate_vmul_6" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_6" i.val=right.mem "candidate_vlerp_6" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_6" i.val=right.mem "candidate_vadd_6" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_6" i.val=rout.mem "candidate_vaddcdiv_6" i.val := by
  have el : lout=(original62Execution M left).val := Option.some.inj (le.symm.trans (original62Execution M left).property)
  have er : rout=(candidate262Execution M right).val := Option.some.inj (re.symm.trans (candidate262Execution M right).property)
  rw [el,er]
  exact pair62_same M left right h0 h1 h2 i
#axiomsClean pair62_same_run

theorem pair63_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original63Execution M left).val.mem "vto_copy_7" i.val=
      (candidate7Execution M right).val.mem "candidate_vto_copy_7" i.val := by
  have r0 : left.mem "input0" ((i.val + 3584))=right.mem "input0" ((i.val + 3584)) := by
    have bound : (i.val + 3584)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original63Execution,candidate7Execution]
  rw [dense_at 512 "vto_copy_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair63_same

theorem pair63_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original63.surfaceBody left=some lout)
    (re : run (model M) candidate7.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_7" i.val=rout.mem "candidate_vto_copy_7" i.val := by
  have el : lout=(original63Execution M left).val := Option.some.inj (le.symm.trans (original63Execution M left).property)
  have er : rout=(candidate7Execution M right).val := Option.some.inj (re.symm.trans (candidate7Execution M right).property)
  rw [el,er]
  exact pair63_same M left right h0 i
#axiomsClean pair63_same_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
