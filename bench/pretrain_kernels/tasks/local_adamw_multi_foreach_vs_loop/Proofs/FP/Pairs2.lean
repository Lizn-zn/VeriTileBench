import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages2
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages1
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages2
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages3
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages4
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages0
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem pair128_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_14" i.val=right.mem "candidate_vto_copy_14" i.val)
    (i : Fin 512) :
    (original128Execution M left).val.mem "vlerp_14" i.val=
      (candidate78Execution M right).val.mem "candidate_vlerp_14" i.val := by
  have r0 : left.mem "vto_copy_14" (i.val)=right.mem "candidate_vto_copy_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original128Execution,candidate78Execution]
  rw [dense_at 512 "vlerp_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair128_same

theorem pair128_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original128.surfaceBody left=some lout)
    (re : run (model M) candidate78.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_14" i.val=right.mem "candidate_vto_copy_14" i.val)
    (i : Fin 512) : lout.mem "vlerp_14" i.val=rout.mem "candidate_vlerp_14" i.val := by
  have el : lout=(original128Execution M left).val := Option.some.inj (le.symm.trans (original128Execution M left).property)
  have er : rout=(candidate78Execution M right).val := Option.some.inj (re.symm.trans (candidate78Execution M right).property)
  rw [el,er]
  exact pair128_same M left right h0 i
#axiomsClean pair128_same_run

theorem pair129_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original129Execution M left).val.mem "vmul_29" i.val=
      (candidate110Execution M right).val.mem "candidate_vmul_46" i.val := by
  simp only [original129Execution,candidate110Execution]
  rw [dense_at 512 "vmul_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_46" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair129_same

theorem pair129_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original129.surfaceBody left=some lout)
    (re : run (model M) candidate110.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_29" i.val=rout.mem "candidate_vmul_46" i.val := by
  have el : lout=(original129Execution M left).val := Option.some.inj (le.symm.trans (original129Execution M left).property)
  have er : rout=(candidate110Execution M right).val := Option.some.inj (re.symm.trans (candidate110Execution M right).property)
  rw [el,er]
  exact pair129_same M left right  i
#axiomsClean pair129_same_run

theorem pair130_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_29" i.val=right.mem "candidate_vmul_46" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_14" i.val=right.mem "candidate_vto_copy_14" i.val)
    (i : Fin 512) :
    (original130Execution M left).val.mem "vaddcmul_14" i.val=
      (candidate142Execution M right).val.mem "candidate_vaddcmul_14" i.val := by
  have r0 : left.mem "vmul_29" (i.val)=right.mem "candidate_vmul_46" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_14" (i.val)=right.mem "candidate_vto_copy_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original130Execution,candidate142Execution]
  rw [dense_at 512 "vaddcmul_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair130_same

theorem pair130_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original130.surfaceBody left=some lout)
    (re : run (model M) candidate142.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_29" i.val=right.mem "candidate_vmul_46" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_14" i.val=right.mem "candidate_vto_copy_14" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_14" i.val=rout.mem "candidate_vaddcmul_14" i.val := by
  have el : lout=(original130Execution M left).val := Option.some.inj (le.symm.trans (original130Execution M left).property)
  have er : rout=(candidate142Execution M right).val := Option.some.inj (re.symm.trans (candidate142Execution M right).property)
  rw [el,er]
  exact pair130_same M left right h0 h1 i
#axiomsClean pair130_same_run

theorem pair131_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_14" i.val=right.mem "candidate_vaddcmul_14" i.val)
    (i : Fin 512) :
    (original131Execution M left).val.mem "vsqrt_14" i.val=
      (candidate174Execution M right).val.mem "candidate_vsqrt_14" i.val := by
  have r0 : left.mem "vaddcmul_14" (i.val)=right.mem "candidate_vaddcmul_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original131Execution,candidate174Execution]
  rw [dense_at 512 "vsqrt_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair131_same

theorem pair131_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original131.surfaceBody left=some lout)
    (re : run (model M) candidate174.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_14" i.val=right.mem "candidate_vaddcmul_14" i.val)
    (i : Fin 512) : lout.mem "vsqrt_14" i.val=rout.mem "candidate_vsqrt_14" i.val := by
  have el : lout=(original131Execution M left).val := Option.some.inj (le.symm.trans (original131Execution M left).property)
  have er : rout=(candidate174Execution M right).val := Option.some.inj (re.symm.trans (candidate174Execution M right).property)
  rw [el,er]
  exact pair131_same M left right h0 i
#axiomsClean pair131_same_run

theorem pair132_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_14" i.val=right.mem "candidate_vsqrt_14" i.val)
    (i : Fin 512) :
    (original132Execution M left).val.mem "vdiv_14" i.val=
      (candidate206Execution M right).val.mem "candidate_vdiv_14" i.val := by
  have r0 : left.mem "vsqrt_14" (i.val)=right.mem "candidate_vsqrt_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original132Execution,candidate206Execution]
  rw [dense_at 512 "vdiv_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair132_same

theorem pair132_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original132.surfaceBody left=some lout)
    (re : run (model M) candidate206.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_14" i.val=right.mem "candidate_vsqrt_14" i.val)
    (i : Fin 512) : lout.mem "vdiv_14" i.val=rout.mem "candidate_vdiv_14" i.val := by
  have el : lout=(original132Execution M left).val := Option.some.inj (le.symm.trans (original132Execution M left).property)
  have er : rout=(candidate206Execution M right).val := Option.some.inj (re.symm.trans (candidate206Execution M right).property)
  rw [el,er]
  exact pair132_same M left right h0 i
#axiomsClean pair132_same_run

theorem pair133_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_14" i.val=right.mem "candidate_vdiv_14" i.val)
    (i : Fin 512) :
    (original133Execution M left).val.mem "vadd_14" i.val=
      (candidate238Execution M right).val.mem "candidate_vadd_14" i.val := by
  have r0 : left.mem "vdiv_14" (i.val)=right.mem "candidate_vdiv_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original133Execution,candidate238Execution]
  rw [dense_at 512 "vadd_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair133_same

theorem pair133_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original133.surfaceBody left=some lout)
    (re : run (model M) candidate238.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_14" i.val=right.mem "candidate_vdiv_14" i.val)
    (i : Fin 512) : lout.mem "vadd_14" i.val=rout.mem "candidate_vadd_14" i.val := by
  have el : lout=(original133Execution M left).val := Option.some.inj (le.symm.trans (original133Execution M left).property)
  have er : rout=(candidate238Execution M right).val := Option.some.inj (re.symm.trans (candidate238Execution M right).property)
  rw [el,er]
  exact pair133_same M left right h0 i
#axiomsClean pair133_same_run

theorem pair134_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_28" i.val=right.mem "candidate_vmul_14" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_14" i.val=right.mem "candidate_vlerp_14" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_14" i.val=right.mem "candidate_vadd_14" i.val)
    (i : Fin 512) :
    (original134Execution M left).val.mem "vaddcdiv_14" i.val=
      (candidate270Execution M right).val.mem "candidate_vaddcdiv_14" i.val := by
  have r0 : left.mem "vmul_28" (i.val)=right.mem "candidate_vmul_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_14" (i.val)=right.mem "candidate_vlerp_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_14" (i.val)=right.mem "candidate_vadd_14" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original134Execution,candidate270Execution]
  rw [dense_at 512 "vaddcdiv_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair134_same

theorem pair134_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original134.surfaceBody left=some lout)
    (re : run (model M) candidate270.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_28" i.val=right.mem "candidate_vmul_14" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_14" i.val=right.mem "candidate_vlerp_14" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_14" i.val=right.mem "candidate_vadd_14" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_14" i.val=rout.mem "candidate_vaddcdiv_14" i.val := by
  have el : lout=(original134Execution M left).val := Option.some.inj (le.symm.trans (original134Execution M left).property)
  have er : rout=(candidate270Execution M right).val := Option.some.inj (re.symm.trans (candidate270Execution M right).property)
  rw [el,er]
  exact pair134_same M left right h0 h1 h2 i
#axiomsClean pair134_same_run

theorem pair135_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original135Execution M left).val.mem "vto_copy_15" i.val=
      (candidate15Execution M right).val.mem "candidate_vto_copy_15" i.val := by
  have r0 : left.mem "input0" ((i.val + 7680))=right.mem "input0" ((i.val + 7680)) := by
    have bound : (i.val + 7680)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original135Execution,candidate15Execution]
  rw [dense_at 512 "vto_copy_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair135_same

theorem pair135_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original135.surfaceBody left=some lout)
    (re : run (model M) candidate15.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_15" i.val=rout.mem "candidate_vto_copy_15" i.val := by
  have el : lout=(original135Execution M left).val := Option.some.inj (le.symm.trans (original135Execution M left).property)
  have er : rout=(candidate15Execution M right).val := Option.some.inj (re.symm.trans (candidate15Execution M right).property)
  rw [el,er]
  exact pair135_same M left right h0 i
#axiomsClean pair135_same_run

theorem pair136_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original136Execution M left).val.mem "vmul_30" i.val=
      (candidate47Execution M right).val.mem "candidate_vmul_15" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 7680))=right.mem "parameter0" ((i.val + 7680)) := by
    have bound : (i.val + 7680)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original136Execution,candidate47Execution]
  rw [dense_at 512 "vmul_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair136_same

theorem pair136_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original136.surfaceBody left=some lout)
    (re : run (model M) candidate47.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_30" i.val=rout.mem "candidate_vmul_15" i.val := by
  have el : lout=(original136Execution M left).val := Option.some.inj (le.symm.trans (original136Execution M left).property)
  have er : rout=(candidate47Execution M right).val := Option.some.inj (re.symm.trans (candidate47Execution M right).property)
  rw [el,er]
  exact pair136_same M left right h0 i
#axiomsClean pair136_same_run

theorem pair137_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_15" i.val=right.mem "candidate_vto_copy_15" i.val)
    (i : Fin 512) :
    (original137Execution M left).val.mem "vlerp_15" i.val=
      (candidate79Execution M right).val.mem "candidate_vlerp_15" i.val := by
  have r0 : left.mem "vto_copy_15" (i.val)=right.mem "candidate_vto_copy_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original137Execution,candidate79Execution]
  rw [dense_at 512 "vlerp_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair137_same

theorem pair137_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original137.surfaceBody left=some lout)
    (re : run (model M) candidate79.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_15" i.val=right.mem "candidate_vto_copy_15" i.val)
    (i : Fin 512) : lout.mem "vlerp_15" i.val=rout.mem "candidate_vlerp_15" i.val := by
  have el : lout=(original137Execution M left).val := Option.some.inj (le.symm.trans (original137Execution M left).property)
  have er : rout=(candidate79Execution M right).val := Option.some.inj (re.symm.trans (candidate79Execution M right).property)
  rw [el,er]
  exact pair137_same M left right h0 i
#axiomsClean pair137_same_run

theorem pair138_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original138Execution M left).val.mem "vmul_31" i.val=
      (candidate111Execution M right).val.mem "candidate_vmul_47" i.val := by
  simp only [original138Execution,candidate111Execution]
  rw [dense_at 512 "vmul_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_47" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair138_same

theorem pair138_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original138.surfaceBody left=some lout)
    (re : run (model M) candidate111.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_31" i.val=rout.mem "candidate_vmul_47" i.val := by
  have el : lout=(original138Execution M left).val := Option.some.inj (le.symm.trans (original138Execution M left).property)
  have er : rout=(candidate111Execution M right).val := Option.some.inj (re.symm.trans (candidate111Execution M right).property)
  rw [el,er]
  exact pair138_same M left right  i
#axiomsClean pair138_same_run

theorem pair139_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_31" i.val=right.mem "candidate_vmul_47" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_15" i.val=right.mem "candidate_vto_copy_15" i.val)
    (i : Fin 512) :
    (original139Execution M left).val.mem "vaddcmul_15" i.val=
      (candidate143Execution M right).val.mem "candidate_vaddcmul_15" i.val := by
  have r0 : left.mem "vmul_31" (i.val)=right.mem "candidate_vmul_47" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_15" (i.val)=right.mem "candidate_vto_copy_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original139Execution,candidate143Execution]
  rw [dense_at 512 "vaddcmul_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair139_same

theorem pair139_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original139.surfaceBody left=some lout)
    (re : run (model M) candidate143.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_31" i.val=right.mem "candidate_vmul_47" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_15" i.val=right.mem "candidate_vto_copy_15" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_15" i.val=rout.mem "candidate_vaddcmul_15" i.val := by
  have el : lout=(original139Execution M left).val := Option.some.inj (le.symm.trans (original139Execution M left).property)
  have er : rout=(candidate143Execution M right).val := Option.some.inj (re.symm.trans (candidate143Execution M right).property)
  rw [el,er]
  exact pair139_same M left right h0 h1 i
#axiomsClean pair139_same_run

theorem pair140_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_15" i.val=right.mem "candidate_vaddcmul_15" i.val)
    (i : Fin 512) :
    (original140Execution M left).val.mem "vsqrt_15" i.val=
      (candidate175Execution M right).val.mem "candidate_vsqrt_15" i.val := by
  have r0 : left.mem "vaddcmul_15" (i.val)=right.mem "candidate_vaddcmul_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original140Execution,candidate175Execution]
  rw [dense_at 512 "vsqrt_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair140_same

theorem pair140_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original140.surfaceBody left=some lout)
    (re : run (model M) candidate175.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_15" i.val=right.mem "candidate_vaddcmul_15" i.val)
    (i : Fin 512) : lout.mem "vsqrt_15" i.val=rout.mem "candidate_vsqrt_15" i.val := by
  have el : lout=(original140Execution M left).val := Option.some.inj (le.symm.trans (original140Execution M left).property)
  have er : rout=(candidate175Execution M right).val := Option.some.inj (re.symm.trans (candidate175Execution M right).property)
  rw [el,er]
  exact pair140_same M left right h0 i
#axiomsClean pair140_same_run

theorem pair141_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_15" i.val=right.mem "candidate_vsqrt_15" i.val)
    (i : Fin 512) :
    (original141Execution M left).val.mem "vdiv_15" i.val=
      (candidate207Execution M right).val.mem "candidate_vdiv_15" i.val := by
  have r0 : left.mem "vsqrt_15" (i.val)=right.mem "candidate_vsqrt_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original141Execution,candidate207Execution]
  rw [dense_at 512 "vdiv_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair141_same

theorem pair141_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original141.surfaceBody left=some lout)
    (re : run (model M) candidate207.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_15" i.val=right.mem "candidate_vsqrt_15" i.val)
    (i : Fin 512) : lout.mem "vdiv_15" i.val=rout.mem "candidate_vdiv_15" i.val := by
  have el : lout=(original141Execution M left).val := Option.some.inj (le.symm.trans (original141Execution M left).property)
  have er : rout=(candidate207Execution M right).val := Option.some.inj (re.symm.trans (candidate207Execution M right).property)
  rw [el,er]
  exact pair141_same M left right h0 i
#axiomsClean pair141_same_run

theorem pair142_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_15" i.val=right.mem "candidate_vdiv_15" i.val)
    (i : Fin 512) :
    (original142Execution M left).val.mem "vadd_15" i.val=
      (candidate239Execution M right).val.mem "candidate_vadd_15" i.val := by
  have r0 : left.mem "vdiv_15" (i.val)=right.mem "candidate_vdiv_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original142Execution,candidate239Execution]
  rw [dense_at 512 "vadd_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair142_same

theorem pair142_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original142.surfaceBody left=some lout)
    (re : run (model M) candidate239.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_15" i.val=right.mem "candidate_vdiv_15" i.val)
    (i : Fin 512) : lout.mem "vadd_15" i.val=rout.mem "candidate_vadd_15" i.val := by
  have el : lout=(original142Execution M left).val := Option.some.inj (le.symm.trans (original142Execution M left).property)
  have er : rout=(candidate239Execution M right).val := Option.some.inj (re.symm.trans (candidate239Execution M right).property)
  rw [el,er]
  exact pair142_same M left right h0 i
#axiomsClean pair142_same_run

theorem pair143_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_30" i.val=right.mem "candidate_vmul_15" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_15" i.val=right.mem "candidate_vlerp_15" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_15" i.val=right.mem "candidate_vadd_15" i.val)
    (i : Fin 512) :
    (original143Execution M left).val.mem "vaddcdiv_15" i.val=
      (candidate271Execution M right).val.mem "candidate_vaddcdiv_15" i.val := by
  have r0 : left.mem "vmul_30" (i.val)=right.mem "candidate_vmul_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_15" (i.val)=right.mem "candidate_vlerp_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_15" (i.val)=right.mem "candidate_vadd_15" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original143Execution,candidate271Execution]
  rw [dense_at 512 "vaddcdiv_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_15" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair143_same

theorem pair143_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original143.surfaceBody left=some lout)
    (re : run (model M) candidate271.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_30" i.val=right.mem "candidate_vmul_15" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_15" i.val=right.mem "candidate_vlerp_15" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_15" i.val=right.mem "candidate_vadd_15" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_15" i.val=rout.mem "candidate_vaddcdiv_15" i.val := by
  have el : lout=(original143Execution M left).val := Option.some.inj (le.symm.trans (original143Execution M left).property)
  have er : rout=(candidate271Execution M right).val := Option.some.inj (re.symm.trans (candidate271Execution M right).property)
  rw [el,er]
  exact pair143_same M left right h0 h1 h2 i
#axiomsClean pair143_same_run

theorem pair144_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original144Execution M left).val.mem "vto_copy_16" i.val=
      (candidate16Execution M right).val.mem "candidate_vto_copy_16" i.val := by
  have r0 : left.mem "input0" ((i.val + 8192))=right.mem "input0" ((i.val + 8192)) := by
    have bound : (i.val + 8192)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original144Execution,candidate16Execution]
  rw [dense_at 512 "vto_copy_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair144_same

theorem pair144_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original144.surfaceBody left=some lout)
    (re : run (model M) candidate16.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_16" i.val=rout.mem "candidate_vto_copy_16" i.val := by
  have el : lout=(original144Execution M left).val := Option.some.inj (le.symm.trans (original144Execution M left).property)
  have er : rout=(candidate16Execution M right).val := Option.some.inj (re.symm.trans (candidate16Execution M right).property)
  rw [el,er]
  exact pair144_same M left right h0 i
#axiomsClean pair144_same_run

theorem pair145_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original145Execution M left).val.mem "vmul_32" i.val=
      (candidate48Execution M right).val.mem "candidate_vmul_16" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 8192))=right.mem "parameter0" ((i.val + 8192)) := by
    have bound : (i.val + 8192)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original145Execution,candidate48Execution]
  rw [dense_at 512 "vmul_32" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair145_same

theorem pair145_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original145.surfaceBody left=some lout)
    (re : run (model M) candidate48.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_32" i.val=rout.mem "candidate_vmul_16" i.val := by
  have el : lout=(original145Execution M left).val := Option.some.inj (le.symm.trans (original145Execution M left).property)
  have er : rout=(candidate48Execution M right).val := Option.some.inj (re.symm.trans (candidate48Execution M right).property)
  rw [el,er]
  exact pair145_same M left right h0 i
#axiomsClean pair145_same_run

theorem pair146_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_16" i.val=right.mem "candidate_vto_copy_16" i.val)
    (i : Fin 512) :
    (original146Execution M left).val.mem "vlerp_16" i.val=
      (candidate80Execution M right).val.mem "candidate_vlerp_16" i.val := by
  have r0 : left.mem "vto_copy_16" (i.val)=right.mem "candidate_vto_copy_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original146Execution,candidate80Execution]
  rw [dense_at 512 "vlerp_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair146_same

theorem pair146_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original146.surfaceBody left=some lout)
    (re : run (model M) candidate80.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_16" i.val=right.mem "candidate_vto_copy_16" i.val)
    (i : Fin 512) : lout.mem "vlerp_16" i.val=rout.mem "candidate_vlerp_16" i.val := by
  have el : lout=(original146Execution M left).val := Option.some.inj (le.symm.trans (original146Execution M left).property)
  have er : rout=(candidate80Execution M right).val := Option.some.inj (re.symm.trans (candidate80Execution M right).property)
  rw [el,er]
  exact pair146_same M left right h0 i
#axiomsClean pair146_same_run

theorem pair147_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original147Execution M left).val.mem "vmul_33" i.val=
      (candidate112Execution M right).val.mem "candidate_vmul_48" i.val := by
  simp only [original147Execution,candidate112Execution]
  rw [dense_at 512 "vmul_33" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_48" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair147_same

theorem pair147_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original147.surfaceBody left=some lout)
    (re : run (model M) candidate112.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_33" i.val=rout.mem "candidate_vmul_48" i.val := by
  have el : lout=(original147Execution M left).val := Option.some.inj (le.symm.trans (original147Execution M left).property)
  have er : rout=(candidate112Execution M right).val := Option.some.inj (re.symm.trans (candidate112Execution M right).property)
  rw [el,er]
  exact pair147_same M left right  i
#axiomsClean pair147_same_run

theorem pair148_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_33" i.val=right.mem "candidate_vmul_48" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_16" i.val=right.mem "candidate_vto_copy_16" i.val)
    (i : Fin 512) :
    (original148Execution M left).val.mem "vaddcmul_16" i.val=
      (candidate144Execution M right).val.mem "candidate_vaddcmul_16" i.val := by
  have r0 : left.mem "vmul_33" (i.val)=right.mem "candidate_vmul_48" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_16" (i.val)=right.mem "candidate_vto_copy_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original148Execution,candidate144Execution]
  rw [dense_at 512 "vaddcmul_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair148_same

theorem pair148_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original148.surfaceBody left=some lout)
    (re : run (model M) candidate144.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_33" i.val=right.mem "candidate_vmul_48" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_16" i.val=right.mem "candidate_vto_copy_16" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_16" i.val=rout.mem "candidate_vaddcmul_16" i.val := by
  have el : lout=(original148Execution M left).val := Option.some.inj (le.symm.trans (original148Execution M left).property)
  have er : rout=(candidate144Execution M right).val := Option.some.inj (re.symm.trans (candidate144Execution M right).property)
  rw [el,er]
  exact pair148_same M left right h0 h1 i
#axiomsClean pair148_same_run

theorem pair149_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_16" i.val=right.mem "candidate_vaddcmul_16" i.val)
    (i : Fin 512) :
    (original149Execution M left).val.mem "vsqrt_16" i.val=
      (candidate176Execution M right).val.mem "candidate_vsqrt_16" i.val := by
  have r0 : left.mem "vaddcmul_16" (i.val)=right.mem "candidate_vaddcmul_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original149Execution,candidate176Execution]
  rw [dense_at 512 "vsqrt_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair149_same

theorem pair149_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original149.surfaceBody left=some lout)
    (re : run (model M) candidate176.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_16" i.val=right.mem "candidate_vaddcmul_16" i.val)
    (i : Fin 512) : lout.mem "vsqrt_16" i.val=rout.mem "candidate_vsqrt_16" i.val := by
  have el : lout=(original149Execution M left).val := Option.some.inj (le.symm.trans (original149Execution M left).property)
  have er : rout=(candidate176Execution M right).val := Option.some.inj (re.symm.trans (candidate176Execution M right).property)
  rw [el,er]
  exact pair149_same M left right h0 i
#axiomsClean pair149_same_run

theorem pair150_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_16" i.val=right.mem "candidate_vsqrt_16" i.val)
    (i : Fin 512) :
    (original150Execution M left).val.mem "vdiv_16" i.val=
      (candidate208Execution M right).val.mem "candidate_vdiv_16" i.val := by
  have r0 : left.mem "vsqrt_16" (i.val)=right.mem "candidate_vsqrt_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original150Execution,candidate208Execution]
  rw [dense_at 512 "vdiv_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair150_same

theorem pair150_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original150.surfaceBody left=some lout)
    (re : run (model M) candidate208.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_16" i.val=right.mem "candidate_vsqrt_16" i.val)
    (i : Fin 512) : lout.mem "vdiv_16" i.val=rout.mem "candidate_vdiv_16" i.val := by
  have el : lout=(original150Execution M left).val := Option.some.inj (le.symm.trans (original150Execution M left).property)
  have er : rout=(candidate208Execution M right).val := Option.some.inj (re.symm.trans (candidate208Execution M right).property)
  rw [el,er]
  exact pair150_same M left right h0 i
#axiomsClean pair150_same_run

theorem pair151_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_16" i.val=right.mem "candidate_vdiv_16" i.val)
    (i : Fin 512) :
    (original151Execution M left).val.mem "vadd_16" i.val=
      (candidate240Execution M right).val.mem "candidate_vadd_16" i.val := by
  have r0 : left.mem "vdiv_16" (i.val)=right.mem "candidate_vdiv_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original151Execution,candidate240Execution]
  rw [dense_at 512 "vadd_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair151_same

theorem pair151_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original151.surfaceBody left=some lout)
    (re : run (model M) candidate240.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_16" i.val=right.mem "candidate_vdiv_16" i.val)
    (i : Fin 512) : lout.mem "vadd_16" i.val=rout.mem "candidate_vadd_16" i.val := by
  have el : lout=(original151Execution M left).val := Option.some.inj (le.symm.trans (original151Execution M left).property)
  have er : rout=(candidate240Execution M right).val := Option.some.inj (re.symm.trans (candidate240Execution M right).property)
  rw [el,er]
  exact pair151_same M left right h0 i
#axiomsClean pair151_same_run

theorem pair152_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_32" i.val=right.mem "candidate_vmul_16" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_16" i.val=right.mem "candidate_vlerp_16" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_16" i.val=right.mem "candidate_vadd_16" i.val)
    (i : Fin 512) :
    (original152Execution M left).val.mem "vaddcdiv_16" i.val=
      (candidate272Execution M right).val.mem "candidate_vaddcdiv_16" i.val := by
  have r0 : left.mem "vmul_32" (i.val)=right.mem "candidate_vmul_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_16" (i.val)=right.mem "candidate_vlerp_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_16" (i.val)=right.mem "candidate_vadd_16" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original152Execution,candidate272Execution]
  rw [dense_at 512 "vaddcdiv_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_16" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair152_same

theorem pair152_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original152.surfaceBody left=some lout)
    (re : run (model M) candidate272.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_32" i.val=right.mem "candidate_vmul_16" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_16" i.val=right.mem "candidate_vlerp_16" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_16" i.val=right.mem "candidate_vadd_16" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_16" i.val=rout.mem "candidate_vaddcdiv_16" i.val := by
  have el : lout=(original152Execution M left).val := Option.some.inj (le.symm.trans (original152Execution M left).property)
  have er : rout=(candidate272Execution M right).val := Option.some.inj (re.symm.trans (candidate272Execution M right).property)
  rw [el,er]
  exact pair152_same M left right h0 h1 h2 i
#axiomsClean pair152_same_run

theorem pair153_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original153Execution M left).val.mem "vto_copy_17" i.val=
      (candidate17Execution M right).val.mem "candidate_vto_copy_17" i.val := by
  have r0 : left.mem "input0" ((i.val + 8704))=right.mem "input0" ((i.val + 8704)) := by
    have bound : (i.val + 8704)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original153Execution,candidate17Execution]
  rw [dense_at 512 "vto_copy_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair153_same

theorem pair153_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original153.surfaceBody left=some lout)
    (re : run (model M) candidate17.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_17" i.val=rout.mem "candidate_vto_copy_17" i.val := by
  have el : lout=(original153Execution M left).val := Option.some.inj (le.symm.trans (original153Execution M left).property)
  have er : rout=(candidate17Execution M right).val := Option.some.inj (re.symm.trans (candidate17Execution M right).property)
  rw [el,er]
  exact pair153_same M left right h0 i
#axiomsClean pair153_same_run

theorem pair154_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original154Execution M left).val.mem "vmul_34" i.val=
      (candidate49Execution M right).val.mem "candidate_vmul_17" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 8704))=right.mem "parameter0" ((i.val + 8704)) := by
    have bound : (i.val + 8704)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original154Execution,candidate49Execution]
  rw [dense_at 512 "vmul_34" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair154_same

theorem pair154_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original154.surfaceBody left=some lout)
    (re : run (model M) candidate49.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_34" i.val=rout.mem "candidate_vmul_17" i.val := by
  have el : lout=(original154Execution M left).val := Option.some.inj (le.symm.trans (original154Execution M left).property)
  have er : rout=(candidate49Execution M right).val := Option.some.inj (re.symm.trans (candidate49Execution M right).property)
  rw [el,er]
  exact pair154_same M left right h0 i
#axiomsClean pair154_same_run

theorem pair155_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_17" i.val=right.mem "candidate_vto_copy_17" i.val)
    (i : Fin 512) :
    (original155Execution M left).val.mem "vlerp_17" i.val=
      (candidate81Execution M right).val.mem "candidate_vlerp_17" i.val := by
  have r0 : left.mem "vto_copy_17" (i.val)=right.mem "candidate_vto_copy_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original155Execution,candidate81Execution]
  rw [dense_at 512 "vlerp_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair155_same

theorem pair155_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original155.surfaceBody left=some lout)
    (re : run (model M) candidate81.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_17" i.val=right.mem "candidate_vto_copy_17" i.val)
    (i : Fin 512) : lout.mem "vlerp_17" i.val=rout.mem "candidate_vlerp_17" i.val := by
  have el : lout=(original155Execution M left).val := Option.some.inj (le.symm.trans (original155Execution M left).property)
  have er : rout=(candidate81Execution M right).val := Option.some.inj (re.symm.trans (candidate81Execution M right).property)
  rw [el,er]
  exact pair155_same M left right h0 i
#axiomsClean pair155_same_run

theorem pair156_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original156Execution M left).val.mem "vmul_35" i.val=
      (candidate113Execution M right).val.mem "candidate_vmul_49" i.val := by
  simp only [original156Execution,candidate113Execution]
  rw [dense_at 512 "vmul_35" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_49" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair156_same

theorem pair156_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original156.surfaceBody left=some lout)
    (re : run (model M) candidate113.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_35" i.val=rout.mem "candidate_vmul_49" i.val := by
  have el : lout=(original156Execution M left).val := Option.some.inj (le.symm.trans (original156Execution M left).property)
  have er : rout=(candidate113Execution M right).val := Option.some.inj (re.symm.trans (candidate113Execution M right).property)
  rw [el,er]
  exact pair156_same M left right  i
#axiomsClean pair156_same_run

theorem pair157_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_35" i.val=right.mem "candidate_vmul_49" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_17" i.val=right.mem "candidate_vto_copy_17" i.val)
    (i : Fin 512) :
    (original157Execution M left).val.mem "vaddcmul_17" i.val=
      (candidate145Execution M right).val.mem "candidate_vaddcmul_17" i.val := by
  have r0 : left.mem "vmul_35" (i.val)=right.mem "candidate_vmul_49" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_17" (i.val)=right.mem "candidate_vto_copy_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original157Execution,candidate145Execution]
  rw [dense_at 512 "vaddcmul_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair157_same

theorem pair157_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original157.surfaceBody left=some lout)
    (re : run (model M) candidate145.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_35" i.val=right.mem "candidate_vmul_49" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_17" i.val=right.mem "candidate_vto_copy_17" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_17" i.val=rout.mem "candidate_vaddcmul_17" i.val := by
  have el : lout=(original157Execution M left).val := Option.some.inj (le.symm.trans (original157Execution M left).property)
  have er : rout=(candidate145Execution M right).val := Option.some.inj (re.symm.trans (candidate145Execution M right).property)
  rw [el,er]
  exact pair157_same M left right h0 h1 i
#axiomsClean pair157_same_run

theorem pair158_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_17" i.val=right.mem "candidate_vaddcmul_17" i.val)
    (i : Fin 512) :
    (original158Execution M left).val.mem "vsqrt_17" i.val=
      (candidate177Execution M right).val.mem "candidate_vsqrt_17" i.val := by
  have r0 : left.mem "vaddcmul_17" (i.val)=right.mem "candidate_vaddcmul_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original158Execution,candidate177Execution]
  rw [dense_at 512 "vsqrt_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair158_same

theorem pair158_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original158.surfaceBody left=some lout)
    (re : run (model M) candidate177.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_17" i.val=right.mem "candidate_vaddcmul_17" i.val)
    (i : Fin 512) : lout.mem "vsqrt_17" i.val=rout.mem "candidate_vsqrt_17" i.val := by
  have el : lout=(original158Execution M left).val := Option.some.inj (le.symm.trans (original158Execution M left).property)
  have er : rout=(candidate177Execution M right).val := Option.some.inj (re.symm.trans (candidate177Execution M right).property)
  rw [el,er]
  exact pair158_same M left right h0 i
#axiomsClean pair158_same_run

theorem pair159_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_17" i.val=right.mem "candidate_vsqrt_17" i.val)
    (i : Fin 512) :
    (original159Execution M left).val.mem "vdiv_17" i.val=
      (candidate209Execution M right).val.mem "candidate_vdiv_17" i.val := by
  have r0 : left.mem "vsqrt_17" (i.val)=right.mem "candidate_vsqrt_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original159Execution,candidate209Execution]
  rw [dense_at 512 "vdiv_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair159_same

theorem pair159_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original159.surfaceBody left=some lout)
    (re : run (model M) candidate209.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_17" i.val=right.mem "candidate_vsqrt_17" i.val)
    (i : Fin 512) : lout.mem "vdiv_17" i.val=rout.mem "candidate_vdiv_17" i.val := by
  have el : lout=(original159Execution M left).val := Option.some.inj (le.symm.trans (original159Execution M left).property)
  have er : rout=(candidate209Execution M right).val := Option.some.inj (re.symm.trans (candidate209Execution M right).property)
  rw [el,er]
  exact pair159_same M left right h0 i
#axiomsClean pair159_same_run

theorem pair160_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_17" i.val=right.mem "candidate_vdiv_17" i.val)
    (i : Fin 512) :
    (original160Execution M left).val.mem "vadd_17" i.val=
      (candidate241Execution M right).val.mem "candidate_vadd_17" i.val := by
  have r0 : left.mem "vdiv_17" (i.val)=right.mem "candidate_vdiv_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original160Execution,candidate241Execution]
  rw [dense_at 512 "vadd_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair160_same

theorem pair160_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original160.surfaceBody left=some lout)
    (re : run (model M) candidate241.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_17" i.val=right.mem "candidate_vdiv_17" i.val)
    (i : Fin 512) : lout.mem "vadd_17" i.val=rout.mem "candidate_vadd_17" i.val := by
  have el : lout=(original160Execution M left).val := Option.some.inj (le.symm.trans (original160Execution M left).property)
  have er : rout=(candidate241Execution M right).val := Option.some.inj (re.symm.trans (candidate241Execution M right).property)
  rw [el,er]
  exact pair160_same M left right h0 i
#axiomsClean pair160_same_run

theorem pair161_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_34" i.val=right.mem "candidate_vmul_17" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_17" i.val=right.mem "candidate_vlerp_17" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_17" i.val=right.mem "candidate_vadd_17" i.val)
    (i : Fin 512) :
    (original161Execution M left).val.mem "vaddcdiv_17" i.val=
      (candidate273Execution M right).val.mem "candidate_vaddcdiv_17" i.val := by
  have r0 : left.mem "vmul_34" (i.val)=right.mem "candidate_vmul_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_17" (i.val)=right.mem "candidate_vlerp_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_17" (i.val)=right.mem "candidate_vadd_17" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original161Execution,candidate273Execution]
  rw [dense_at 512 "vaddcdiv_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_17" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair161_same

theorem pair161_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original161.surfaceBody left=some lout)
    (re : run (model M) candidate273.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_34" i.val=right.mem "candidate_vmul_17" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_17" i.val=right.mem "candidate_vlerp_17" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_17" i.val=right.mem "candidate_vadd_17" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_17" i.val=rout.mem "candidate_vaddcdiv_17" i.val := by
  have el : lout=(original161Execution M left).val := Option.some.inj (le.symm.trans (original161Execution M left).property)
  have er : rout=(candidate273Execution M right).val := Option.some.inj (re.symm.trans (candidate273Execution M right).property)
  rw [el,er]
  exact pair161_same M left right h0 h1 h2 i
#axiomsClean pair161_same_run

theorem pair162_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original162Execution M left).val.mem "vto_copy_18" i.val=
      (candidate18Execution M right).val.mem "candidate_vto_copy_18" i.val := by
  have r0 : left.mem "input0" ((i.val + 9216))=right.mem "input0" ((i.val + 9216)) := by
    have bound : (i.val + 9216)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original162Execution,candidate18Execution]
  rw [dense_at 512 "vto_copy_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair162_same

theorem pair162_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original162.surfaceBody left=some lout)
    (re : run (model M) candidate18.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_18" i.val=rout.mem "candidate_vto_copy_18" i.val := by
  have el : lout=(original162Execution M left).val := Option.some.inj (le.symm.trans (original162Execution M left).property)
  have er : rout=(candidate18Execution M right).val := Option.some.inj (re.symm.trans (candidate18Execution M right).property)
  rw [el,er]
  exact pair162_same M left right h0 i
#axiomsClean pair162_same_run

theorem pair163_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original163Execution M left).val.mem "vmul_36" i.val=
      (candidate50Execution M right).val.mem "candidate_vmul_18" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 9216))=right.mem "parameter0" ((i.val + 9216)) := by
    have bound : (i.val + 9216)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original163Execution,candidate50Execution]
  rw [dense_at 512 "vmul_36" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair163_same

theorem pair163_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original163.surfaceBody left=some lout)
    (re : run (model M) candidate50.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_36" i.val=rout.mem "candidate_vmul_18" i.val := by
  have el : lout=(original163Execution M left).val := Option.some.inj (le.symm.trans (original163Execution M left).property)
  have er : rout=(candidate50Execution M right).val := Option.some.inj (re.symm.trans (candidate50Execution M right).property)
  rw [el,er]
  exact pair163_same M left right h0 i
#axiomsClean pair163_same_run

theorem pair164_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_18" i.val=right.mem "candidate_vto_copy_18" i.val)
    (i : Fin 512) :
    (original164Execution M left).val.mem "vlerp_18" i.val=
      (candidate82Execution M right).val.mem "candidate_vlerp_18" i.val := by
  have r0 : left.mem "vto_copy_18" (i.val)=right.mem "candidate_vto_copy_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original164Execution,candidate82Execution]
  rw [dense_at 512 "vlerp_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair164_same

theorem pair164_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original164.surfaceBody left=some lout)
    (re : run (model M) candidate82.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_18" i.val=right.mem "candidate_vto_copy_18" i.val)
    (i : Fin 512) : lout.mem "vlerp_18" i.val=rout.mem "candidate_vlerp_18" i.val := by
  have el : lout=(original164Execution M left).val := Option.some.inj (le.symm.trans (original164Execution M left).property)
  have er : rout=(candidate82Execution M right).val := Option.some.inj (re.symm.trans (candidate82Execution M right).property)
  rw [el,er]
  exact pair164_same M left right h0 i
#axiomsClean pair164_same_run

theorem pair165_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original165Execution M left).val.mem "vmul_37" i.val=
      (candidate114Execution M right).val.mem "candidate_vmul_50" i.val := by
  simp only [original165Execution,candidate114Execution]
  rw [dense_at 512 "vmul_37" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_50" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair165_same

theorem pair165_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original165.surfaceBody left=some lout)
    (re : run (model M) candidate114.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_37" i.val=rout.mem "candidate_vmul_50" i.val := by
  have el : lout=(original165Execution M left).val := Option.some.inj (le.symm.trans (original165Execution M left).property)
  have er : rout=(candidate114Execution M right).val := Option.some.inj (re.symm.trans (candidate114Execution M right).property)
  rw [el,er]
  exact pair165_same M left right  i
#axiomsClean pair165_same_run

theorem pair166_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_37" i.val=right.mem "candidate_vmul_50" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_18" i.val=right.mem "candidate_vto_copy_18" i.val)
    (i : Fin 512) :
    (original166Execution M left).val.mem "vaddcmul_18" i.val=
      (candidate146Execution M right).val.mem "candidate_vaddcmul_18" i.val := by
  have r0 : left.mem "vmul_37" (i.val)=right.mem "candidate_vmul_50" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_18" (i.val)=right.mem "candidate_vto_copy_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original166Execution,candidate146Execution]
  rw [dense_at 512 "vaddcmul_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair166_same

theorem pair166_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original166.surfaceBody left=some lout)
    (re : run (model M) candidate146.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_37" i.val=right.mem "candidate_vmul_50" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_18" i.val=right.mem "candidate_vto_copy_18" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_18" i.val=rout.mem "candidate_vaddcmul_18" i.val := by
  have el : lout=(original166Execution M left).val := Option.some.inj (le.symm.trans (original166Execution M left).property)
  have er : rout=(candidate146Execution M right).val := Option.some.inj (re.symm.trans (candidate146Execution M right).property)
  rw [el,er]
  exact pair166_same M left right h0 h1 i
#axiomsClean pair166_same_run

theorem pair167_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_18" i.val=right.mem "candidate_vaddcmul_18" i.val)
    (i : Fin 512) :
    (original167Execution M left).val.mem "vsqrt_18" i.val=
      (candidate178Execution M right).val.mem "candidate_vsqrt_18" i.val := by
  have r0 : left.mem "vaddcmul_18" (i.val)=right.mem "candidate_vaddcmul_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original167Execution,candidate178Execution]
  rw [dense_at 512 "vsqrt_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair167_same

theorem pair167_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original167.surfaceBody left=some lout)
    (re : run (model M) candidate178.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_18" i.val=right.mem "candidate_vaddcmul_18" i.val)
    (i : Fin 512) : lout.mem "vsqrt_18" i.val=rout.mem "candidate_vsqrt_18" i.val := by
  have el : lout=(original167Execution M left).val := Option.some.inj (le.symm.trans (original167Execution M left).property)
  have er : rout=(candidate178Execution M right).val := Option.some.inj (re.symm.trans (candidate178Execution M right).property)
  rw [el,er]
  exact pair167_same M left right h0 i
#axiomsClean pair167_same_run

theorem pair168_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_18" i.val=right.mem "candidate_vsqrt_18" i.val)
    (i : Fin 512) :
    (original168Execution M left).val.mem "vdiv_18" i.val=
      (candidate210Execution M right).val.mem "candidate_vdiv_18" i.val := by
  have r0 : left.mem "vsqrt_18" (i.val)=right.mem "candidate_vsqrt_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original168Execution,candidate210Execution]
  rw [dense_at 512 "vdiv_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair168_same

theorem pair168_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original168.surfaceBody left=some lout)
    (re : run (model M) candidate210.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_18" i.val=right.mem "candidate_vsqrt_18" i.val)
    (i : Fin 512) : lout.mem "vdiv_18" i.val=rout.mem "candidate_vdiv_18" i.val := by
  have el : lout=(original168Execution M left).val := Option.some.inj (le.symm.trans (original168Execution M left).property)
  have er : rout=(candidate210Execution M right).val := Option.some.inj (re.symm.trans (candidate210Execution M right).property)
  rw [el,er]
  exact pair168_same M left right h0 i
#axiomsClean pair168_same_run

theorem pair169_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_18" i.val=right.mem "candidate_vdiv_18" i.val)
    (i : Fin 512) :
    (original169Execution M left).val.mem "vadd_18" i.val=
      (candidate242Execution M right).val.mem "candidate_vadd_18" i.val := by
  have r0 : left.mem "vdiv_18" (i.val)=right.mem "candidate_vdiv_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original169Execution,candidate242Execution]
  rw [dense_at 512 "vadd_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair169_same

theorem pair169_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original169.surfaceBody left=some lout)
    (re : run (model M) candidate242.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_18" i.val=right.mem "candidate_vdiv_18" i.val)
    (i : Fin 512) : lout.mem "vadd_18" i.val=rout.mem "candidate_vadd_18" i.val := by
  have el : lout=(original169Execution M left).val := Option.some.inj (le.symm.trans (original169Execution M left).property)
  have er : rout=(candidate242Execution M right).val := Option.some.inj (re.symm.trans (candidate242Execution M right).property)
  rw [el,er]
  exact pair169_same M left right h0 i
#axiomsClean pair169_same_run

theorem pair170_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_36" i.val=right.mem "candidate_vmul_18" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_18" i.val=right.mem "candidate_vlerp_18" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_18" i.val=right.mem "candidate_vadd_18" i.val)
    (i : Fin 512) :
    (original170Execution M left).val.mem "vaddcdiv_18" i.val=
      (candidate274Execution M right).val.mem "candidate_vaddcdiv_18" i.val := by
  have r0 : left.mem "vmul_36" (i.val)=right.mem "candidate_vmul_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_18" (i.val)=right.mem "candidate_vlerp_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_18" (i.val)=right.mem "candidate_vadd_18" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original170Execution,candidate274Execution]
  rw [dense_at 512 "vaddcdiv_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_18" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair170_same

theorem pair170_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original170.surfaceBody left=some lout)
    (re : run (model M) candidate274.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_36" i.val=right.mem "candidate_vmul_18" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_18" i.val=right.mem "candidate_vlerp_18" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_18" i.val=right.mem "candidate_vadd_18" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_18" i.val=rout.mem "candidate_vaddcdiv_18" i.val := by
  have el : lout=(original170Execution M left).val := Option.some.inj (le.symm.trans (original170Execution M left).property)
  have er : rout=(candidate274Execution M right).val := Option.some.inj (re.symm.trans (candidate274Execution M right).property)
  rw [el,er]
  exact pair170_same M left right h0 h1 h2 i
#axiomsClean pair170_same_run

theorem pair171_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original171Execution M left).val.mem "vto_copy_19" i.val=
      (candidate19Execution M right).val.mem "candidate_vto_copy_19" i.val := by
  have r0 : left.mem "input0" ((i.val + 9728))=right.mem "input0" ((i.val + 9728)) := by
    have bound : (i.val + 9728)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original171Execution,candidate19Execution]
  rw [dense_at 512 "vto_copy_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair171_same

theorem pair171_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original171.surfaceBody left=some lout)
    (re : run (model M) candidate19.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_19" i.val=rout.mem "candidate_vto_copy_19" i.val := by
  have el : lout=(original171Execution M left).val := Option.some.inj (le.symm.trans (original171Execution M left).property)
  have er : rout=(candidate19Execution M right).val := Option.some.inj (re.symm.trans (candidate19Execution M right).property)
  rw [el,er]
  exact pair171_same M left right h0 i
#axiomsClean pair171_same_run

theorem pair172_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original172Execution M left).val.mem "vmul_38" i.val=
      (candidate51Execution M right).val.mem "candidate_vmul_19" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 9728))=right.mem "parameter0" ((i.val + 9728)) := by
    have bound : (i.val + 9728)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original172Execution,candidate51Execution]
  rw [dense_at 512 "vmul_38" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair172_same

theorem pair172_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original172.surfaceBody left=some lout)
    (re : run (model M) candidate51.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_38" i.val=rout.mem "candidate_vmul_19" i.val := by
  have el : lout=(original172Execution M left).val := Option.some.inj (le.symm.trans (original172Execution M left).property)
  have er : rout=(candidate51Execution M right).val := Option.some.inj (re.symm.trans (candidate51Execution M right).property)
  rw [el,er]
  exact pair172_same M left right h0 i
#axiomsClean pair172_same_run

theorem pair173_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_19" i.val=right.mem "candidate_vto_copy_19" i.val)
    (i : Fin 512) :
    (original173Execution M left).val.mem "vlerp_19" i.val=
      (candidate83Execution M right).val.mem "candidate_vlerp_19" i.val := by
  have r0 : left.mem "vto_copy_19" (i.val)=right.mem "candidate_vto_copy_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original173Execution,candidate83Execution]
  rw [dense_at 512 "vlerp_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair173_same

theorem pair173_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original173.surfaceBody left=some lout)
    (re : run (model M) candidate83.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_19" i.val=right.mem "candidate_vto_copy_19" i.val)
    (i : Fin 512) : lout.mem "vlerp_19" i.val=rout.mem "candidate_vlerp_19" i.val := by
  have el : lout=(original173Execution M left).val := Option.some.inj (le.symm.trans (original173Execution M left).property)
  have er : rout=(candidate83Execution M right).val := Option.some.inj (re.symm.trans (candidate83Execution M right).property)
  rw [el,er]
  exact pair173_same M left right h0 i
#axiomsClean pair173_same_run

theorem pair174_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original174Execution M left).val.mem "vmul_39" i.val=
      (candidate115Execution M right).val.mem "candidate_vmul_51" i.val := by
  simp only [original174Execution,candidate115Execution]
  rw [dense_at 512 "vmul_39" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_51" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair174_same

theorem pair174_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original174.surfaceBody left=some lout)
    (re : run (model M) candidate115.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_39" i.val=rout.mem "candidate_vmul_51" i.val := by
  have el : lout=(original174Execution M left).val := Option.some.inj (le.symm.trans (original174Execution M left).property)
  have er : rout=(candidate115Execution M right).val := Option.some.inj (re.symm.trans (candidate115Execution M right).property)
  rw [el,er]
  exact pair174_same M left right  i
#axiomsClean pair174_same_run

theorem pair175_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_39" i.val=right.mem "candidate_vmul_51" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_19" i.val=right.mem "candidate_vto_copy_19" i.val)
    (i : Fin 512) :
    (original175Execution M left).val.mem "vaddcmul_19" i.val=
      (candidate147Execution M right).val.mem "candidate_vaddcmul_19" i.val := by
  have r0 : left.mem "vmul_39" (i.val)=right.mem "candidate_vmul_51" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_19" (i.val)=right.mem "candidate_vto_copy_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original175Execution,candidate147Execution]
  rw [dense_at 512 "vaddcmul_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair175_same

theorem pair175_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original175.surfaceBody left=some lout)
    (re : run (model M) candidate147.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_39" i.val=right.mem "candidate_vmul_51" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_19" i.val=right.mem "candidate_vto_copy_19" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_19" i.val=rout.mem "candidate_vaddcmul_19" i.val := by
  have el : lout=(original175Execution M left).val := Option.some.inj (le.symm.trans (original175Execution M left).property)
  have er : rout=(candidate147Execution M right).val := Option.some.inj (re.symm.trans (candidate147Execution M right).property)
  rw [el,er]
  exact pair175_same M left right h0 h1 i
#axiomsClean pair175_same_run

theorem pair176_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_19" i.val=right.mem "candidate_vaddcmul_19" i.val)
    (i : Fin 512) :
    (original176Execution M left).val.mem "vsqrt_19" i.val=
      (candidate179Execution M right).val.mem "candidate_vsqrt_19" i.val := by
  have r0 : left.mem "vaddcmul_19" (i.val)=right.mem "candidate_vaddcmul_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original176Execution,candidate179Execution]
  rw [dense_at 512 "vsqrt_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair176_same

theorem pair176_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original176.surfaceBody left=some lout)
    (re : run (model M) candidate179.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_19" i.val=right.mem "candidate_vaddcmul_19" i.val)
    (i : Fin 512) : lout.mem "vsqrt_19" i.val=rout.mem "candidate_vsqrt_19" i.val := by
  have el : lout=(original176Execution M left).val := Option.some.inj (le.symm.trans (original176Execution M left).property)
  have er : rout=(candidate179Execution M right).val := Option.some.inj (re.symm.trans (candidate179Execution M right).property)
  rw [el,er]
  exact pair176_same M left right h0 i
#axiomsClean pair176_same_run

theorem pair177_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_19" i.val=right.mem "candidate_vsqrt_19" i.val)
    (i : Fin 512) :
    (original177Execution M left).val.mem "vdiv_19" i.val=
      (candidate211Execution M right).val.mem "candidate_vdiv_19" i.val := by
  have r0 : left.mem "vsqrt_19" (i.val)=right.mem "candidate_vsqrt_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original177Execution,candidate211Execution]
  rw [dense_at 512 "vdiv_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair177_same

theorem pair177_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original177.surfaceBody left=some lout)
    (re : run (model M) candidate211.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_19" i.val=right.mem "candidate_vsqrt_19" i.val)
    (i : Fin 512) : lout.mem "vdiv_19" i.val=rout.mem "candidate_vdiv_19" i.val := by
  have el : lout=(original177Execution M left).val := Option.some.inj (le.symm.trans (original177Execution M left).property)
  have er : rout=(candidate211Execution M right).val := Option.some.inj (re.symm.trans (candidate211Execution M right).property)
  rw [el,er]
  exact pair177_same M left right h0 i
#axiomsClean pair177_same_run

theorem pair178_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_19" i.val=right.mem "candidate_vdiv_19" i.val)
    (i : Fin 512) :
    (original178Execution M left).val.mem "vadd_19" i.val=
      (candidate243Execution M right).val.mem "candidate_vadd_19" i.val := by
  have r0 : left.mem "vdiv_19" (i.val)=right.mem "candidate_vdiv_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original178Execution,candidate243Execution]
  rw [dense_at 512 "vadd_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair178_same

theorem pair178_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original178.surfaceBody left=some lout)
    (re : run (model M) candidate243.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_19" i.val=right.mem "candidate_vdiv_19" i.val)
    (i : Fin 512) : lout.mem "vadd_19" i.val=rout.mem "candidate_vadd_19" i.val := by
  have el : lout=(original178Execution M left).val := Option.some.inj (le.symm.trans (original178Execution M left).property)
  have er : rout=(candidate243Execution M right).val := Option.some.inj (re.symm.trans (candidate243Execution M right).property)
  rw [el,er]
  exact pair178_same M left right h0 i
#axiomsClean pair178_same_run

theorem pair179_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_38" i.val=right.mem "candidate_vmul_19" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_19" i.val=right.mem "candidate_vlerp_19" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_19" i.val=right.mem "candidate_vadd_19" i.val)
    (i : Fin 512) :
    (original179Execution M left).val.mem "vaddcdiv_19" i.val=
      (candidate275Execution M right).val.mem "candidate_vaddcdiv_19" i.val := by
  have r0 : left.mem "vmul_38" (i.val)=right.mem "candidate_vmul_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_19" (i.val)=right.mem "candidate_vlerp_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_19" (i.val)=right.mem "candidate_vadd_19" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original179Execution,candidate275Execution]
  rw [dense_at 512 "vaddcdiv_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_19" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair179_same

theorem pair179_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original179.surfaceBody left=some lout)
    (re : run (model M) candidate275.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_38" i.val=right.mem "candidate_vmul_19" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_19" i.val=right.mem "candidate_vlerp_19" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_19" i.val=right.mem "candidate_vadd_19" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_19" i.val=rout.mem "candidate_vaddcdiv_19" i.val := by
  have el : lout=(original179Execution M left).val := Option.some.inj (le.symm.trans (original179Execution M left).property)
  have er : rout=(candidate275Execution M right).val := Option.some.inj (re.symm.trans (candidate275Execution M right).property)
  rw [el,er]
  exact pair179_same M left right h0 h1 h2 i
#axiomsClean pair179_same_run

theorem pair180_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original180Execution M left).val.mem "vto_copy_20" i.val=
      (candidate20Execution M right).val.mem "candidate_vto_copy_20" i.val := by
  have r0 : left.mem "input0" ((i.val + 10240))=right.mem "input0" ((i.val + 10240)) := by
    have bound : (i.val + 10240)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original180Execution,candidate20Execution]
  rw [dense_at 512 "vto_copy_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair180_same

theorem pair180_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original180.surfaceBody left=some lout)
    (re : run (model M) candidate20.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_20" i.val=rout.mem "candidate_vto_copy_20" i.val := by
  have el : lout=(original180Execution M left).val := Option.some.inj (le.symm.trans (original180Execution M left).property)
  have er : rout=(candidate20Execution M right).val := Option.some.inj (re.symm.trans (candidate20Execution M right).property)
  rw [el,er]
  exact pair180_same M left right h0 i
#axiomsClean pair180_same_run

theorem pair181_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original181Execution M left).val.mem "vmul_40" i.val=
      (candidate52Execution M right).val.mem "candidate_vmul_20" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 10240))=right.mem "parameter0" ((i.val + 10240)) := by
    have bound : (i.val + 10240)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original181Execution,candidate52Execution]
  rw [dense_at 512 "vmul_40" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair181_same

theorem pair181_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original181.surfaceBody left=some lout)
    (re : run (model M) candidate52.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_40" i.val=rout.mem "candidate_vmul_20" i.val := by
  have el : lout=(original181Execution M left).val := Option.some.inj (le.symm.trans (original181Execution M left).property)
  have er : rout=(candidate52Execution M right).val := Option.some.inj (re.symm.trans (candidate52Execution M right).property)
  rw [el,er]
  exact pair181_same M left right h0 i
#axiomsClean pair181_same_run

theorem pair182_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_20" i.val=right.mem "candidate_vto_copy_20" i.val)
    (i : Fin 512) :
    (original182Execution M left).val.mem "vlerp_20" i.val=
      (candidate84Execution M right).val.mem "candidate_vlerp_20" i.val := by
  have r0 : left.mem "vto_copy_20" (i.val)=right.mem "candidate_vto_copy_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original182Execution,candidate84Execution]
  rw [dense_at 512 "vlerp_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair182_same

theorem pair182_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original182.surfaceBody left=some lout)
    (re : run (model M) candidate84.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_20" i.val=right.mem "candidate_vto_copy_20" i.val)
    (i : Fin 512) : lout.mem "vlerp_20" i.val=rout.mem "candidate_vlerp_20" i.val := by
  have el : lout=(original182Execution M left).val := Option.some.inj (le.symm.trans (original182Execution M left).property)
  have er : rout=(candidate84Execution M right).val := Option.some.inj (re.symm.trans (candidate84Execution M right).property)
  rw [el,er]
  exact pair182_same M left right h0 i
#axiomsClean pair182_same_run

theorem pair183_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original183Execution M left).val.mem "vmul_41" i.val=
      (candidate116Execution M right).val.mem "candidate_vmul_52" i.val := by
  simp only [original183Execution,candidate116Execution]
  rw [dense_at 512 "vmul_41" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_52" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair183_same

theorem pair183_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original183.surfaceBody left=some lout)
    (re : run (model M) candidate116.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_41" i.val=rout.mem "candidate_vmul_52" i.val := by
  have el : lout=(original183Execution M left).val := Option.some.inj (le.symm.trans (original183Execution M left).property)
  have er : rout=(candidate116Execution M right).val := Option.some.inj (re.symm.trans (candidate116Execution M right).property)
  rw [el,er]
  exact pair183_same M left right  i
#axiomsClean pair183_same_run

theorem pair184_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_41" i.val=right.mem "candidate_vmul_52" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_20" i.val=right.mem "candidate_vto_copy_20" i.val)
    (i : Fin 512) :
    (original184Execution M left).val.mem "vaddcmul_20" i.val=
      (candidate148Execution M right).val.mem "candidate_vaddcmul_20" i.val := by
  have r0 : left.mem "vmul_41" (i.val)=right.mem "candidate_vmul_52" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_20" (i.val)=right.mem "candidate_vto_copy_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original184Execution,candidate148Execution]
  rw [dense_at 512 "vaddcmul_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair184_same

theorem pair184_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original184.surfaceBody left=some lout)
    (re : run (model M) candidate148.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_41" i.val=right.mem "candidate_vmul_52" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_20" i.val=right.mem "candidate_vto_copy_20" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_20" i.val=rout.mem "candidate_vaddcmul_20" i.val := by
  have el : lout=(original184Execution M left).val := Option.some.inj (le.symm.trans (original184Execution M left).property)
  have er : rout=(candidate148Execution M right).val := Option.some.inj (re.symm.trans (candidate148Execution M right).property)
  rw [el,er]
  exact pair184_same M left right h0 h1 i
#axiomsClean pair184_same_run

theorem pair185_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_20" i.val=right.mem "candidate_vaddcmul_20" i.val)
    (i : Fin 512) :
    (original185Execution M left).val.mem "vsqrt_20" i.val=
      (candidate180Execution M right).val.mem "candidate_vsqrt_20" i.val := by
  have r0 : left.mem "vaddcmul_20" (i.val)=right.mem "candidate_vaddcmul_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original185Execution,candidate180Execution]
  rw [dense_at 512 "vsqrt_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair185_same

theorem pair185_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original185.surfaceBody left=some lout)
    (re : run (model M) candidate180.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_20" i.val=right.mem "candidate_vaddcmul_20" i.val)
    (i : Fin 512) : lout.mem "vsqrt_20" i.val=rout.mem "candidate_vsqrt_20" i.val := by
  have el : lout=(original185Execution M left).val := Option.some.inj (le.symm.trans (original185Execution M left).property)
  have er : rout=(candidate180Execution M right).val := Option.some.inj (re.symm.trans (candidate180Execution M right).property)
  rw [el,er]
  exact pair185_same M left right h0 i
#axiomsClean pair185_same_run

theorem pair186_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_20" i.val=right.mem "candidate_vsqrt_20" i.val)
    (i : Fin 512) :
    (original186Execution M left).val.mem "vdiv_20" i.val=
      (candidate212Execution M right).val.mem "candidate_vdiv_20" i.val := by
  have r0 : left.mem "vsqrt_20" (i.val)=right.mem "candidate_vsqrt_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original186Execution,candidate212Execution]
  rw [dense_at 512 "vdiv_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair186_same

theorem pair186_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original186.surfaceBody left=some lout)
    (re : run (model M) candidate212.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_20" i.val=right.mem "candidate_vsqrt_20" i.val)
    (i : Fin 512) : lout.mem "vdiv_20" i.val=rout.mem "candidate_vdiv_20" i.val := by
  have el : lout=(original186Execution M left).val := Option.some.inj (le.symm.trans (original186Execution M left).property)
  have er : rout=(candidate212Execution M right).val := Option.some.inj (re.symm.trans (candidate212Execution M right).property)
  rw [el,er]
  exact pair186_same M left right h0 i
#axiomsClean pair186_same_run

theorem pair187_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_20" i.val=right.mem "candidate_vdiv_20" i.val)
    (i : Fin 512) :
    (original187Execution M left).val.mem "vadd_20" i.val=
      (candidate244Execution M right).val.mem "candidate_vadd_20" i.val := by
  have r0 : left.mem "vdiv_20" (i.val)=right.mem "candidate_vdiv_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original187Execution,candidate244Execution]
  rw [dense_at 512 "vadd_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair187_same

theorem pair187_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original187.surfaceBody left=some lout)
    (re : run (model M) candidate244.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_20" i.val=right.mem "candidate_vdiv_20" i.val)
    (i : Fin 512) : lout.mem "vadd_20" i.val=rout.mem "candidate_vadd_20" i.val := by
  have el : lout=(original187Execution M left).val := Option.some.inj (le.symm.trans (original187Execution M left).property)
  have er : rout=(candidate244Execution M right).val := Option.some.inj (re.symm.trans (candidate244Execution M right).property)
  rw [el,er]
  exact pair187_same M left right h0 i
#axiomsClean pair187_same_run

theorem pair188_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_40" i.val=right.mem "candidate_vmul_20" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_20" i.val=right.mem "candidate_vlerp_20" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_20" i.val=right.mem "candidate_vadd_20" i.val)
    (i : Fin 512) :
    (original188Execution M left).val.mem "vaddcdiv_20" i.val=
      (candidate276Execution M right).val.mem "candidate_vaddcdiv_20" i.val := by
  have r0 : left.mem "vmul_40" (i.val)=right.mem "candidate_vmul_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_20" (i.val)=right.mem "candidate_vlerp_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_20" (i.val)=right.mem "candidate_vadd_20" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original188Execution,candidate276Execution]
  rw [dense_at 512 "vaddcdiv_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_20" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair188_same

theorem pair188_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original188.surfaceBody left=some lout)
    (re : run (model M) candidate276.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_40" i.val=right.mem "candidate_vmul_20" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_20" i.val=right.mem "candidate_vlerp_20" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_20" i.val=right.mem "candidate_vadd_20" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_20" i.val=rout.mem "candidate_vaddcdiv_20" i.val := by
  have el : lout=(original188Execution M left).val := Option.some.inj (le.symm.trans (original188Execution M left).property)
  have er : rout=(candidate276Execution M right).val := Option.some.inj (re.symm.trans (candidate276Execution M right).property)
  rw [el,er]
  exact pair188_same M left right h0 h1 h2 i
#axiomsClean pair188_same_run

theorem pair189_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original189Execution M left).val.mem "vto_copy_21" i.val=
      (candidate21Execution M right).val.mem "candidate_vto_copy_21" i.val := by
  have r0 : left.mem "input0" ((i.val + 10752))=right.mem "input0" ((i.val + 10752)) := by
    have bound : (i.val + 10752)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original189Execution,candidate21Execution]
  rw [dense_at 512 "vto_copy_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair189_same

theorem pair189_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original189.surfaceBody left=some lout)
    (re : run (model M) candidate21.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_21" i.val=rout.mem "candidate_vto_copy_21" i.val := by
  have el : lout=(original189Execution M left).val := Option.some.inj (le.symm.trans (original189Execution M left).property)
  have er : rout=(candidate21Execution M right).val := Option.some.inj (re.symm.trans (candidate21Execution M right).property)
  rw [el,er]
  exact pair189_same M left right h0 i
#axiomsClean pair189_same_run

theorem pair190_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original190Execution M left).val.mem "vmul_42" i.val=
      (candidate53Execution M right).val.mem "candidate_vmul_21" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 10752))=right.mem "parameter0" ((i.val + 10752)) := by
    have bound : (i.val + 10752)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original190Execution,candidate53Execution]
  rw [dense_at 512 "vmul_42" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair190_same

theorem pair190_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original190.surfaceBody left=some lout)
    (re : run (model M) candidate53.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_42" i.val=rout.mem "candidate_vmul_21" i.val := by
  have el : lout=(original190Execution M left).val := Option.some.inj (le.symm.trans (original190Execution M left).property)
  have er : rout=(candidate53Execution M right).val := Option.some.inj (re.symm.trans (candidate53Execution M right).property)
  rw [el,er]
  exact pair190_same M left right h0 i
#axiomsClean pair190_same_run

theorem pair191_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_21" i.val=right.mem "candidate_vto_copy_21" i.val)
    (i : Fin 512) :
    (original191Execution M left).val.mem "vlerp_21" i.val=
      (candidate85Execution M right).val.mem "candidate_vlerp_21" i.val := by
  have r0 : left.mem "vto_copy_21" (i.val)=right.mem "candidate_vto_copy_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original191Execution,candidate85Execution]
  rw [dense_at 512 "vlerp_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair191_same

theorem pair191_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original191.surfaceBody left=some lout)
    (re : run (model M) candidate85.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_21" i.val=right.mem "candidate_vto_copy_21" i.val)
    (i : Fin 512) : lout.mem "vlerp_21" i.val=rout.mem "candidate_vlerp_21" i.val := by
  have el : lout=(original191Execution M left).val := Option.some.inj (le.symm.trans (original191Execution M left).property)
  have er : rout=(candidate85Execution M right).val := Option.some.inj (re.symm.trans (candidate85Execution M right).property)
  rw [el,er]
  exact pair191_same M left right h0 i
#axiomsClean pair191_same_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
