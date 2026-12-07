import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages1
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

theorem pair64_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original64Execution M left).val.mem "vmul_14" i.val=
      (candidate39Execution M right).val.mem "candidate_vmul_7" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 3584))=right.mem "parameter0" ((i.val + 3584)) := by
    have bound : (i.val + 3584)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original64Execution,candidate39Execution]
  rw [dense_at 512 "vmul_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair64_same

theorem pair64_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original64.surfaceBody left=some lout)
    (re : run (model M) candidate39.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_14" i.val=rout.mem "candidate_vmul_7" i.val := by
  have el : lout=(original64Execution M left).val := Option.some.inj (le.symm.trans (original64Execution M left).property)
  have er : rout=(candidate39Execution M right).val := Option.some.inj (re.symm.trans (candidate39Execution M right).property)
  rw [el,er]
  exact pair64_same M left right h0 i
#axiomsClean pair64_same_run

theorem pair65_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_7" i.val=right.mem "candidate_vto_copy_7" i.val)
    (i : Fin 512) :
    (original65Execution M left).val.mem "vlerp_7" i.val=
      (candidate71Execution M right).val.mem "candidate_vlerp_7" i.val := by
  have r0 : left.mem "vto_copy_7" (i.val)=right.mem "candidate_vto_copy_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original65Execution,candidate71Execution]
  rw [dense_at 512 "vlerp_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair65_same

theorem pair65_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original65.surfaceBody left=some lout)
    (re : run (model M) candidate71.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_7" i.val=right.mem "candidate_vto_copy_7" i.val)
    (i : Fin 512) : lout.mem "vlerp_7" i.val=rout.mem "candidate_vlerp_7" i.val := by
  have el : lout=(original65Execution M left).val := Option.some.inj (le.symm.trans (original65Execution M left).property)
  have er : rout=(candidate71Execution M right).val := Option.some.inj (re.symm.trans (candidate71Execution M right).property)
  rw [el,er]
  exact pair65_same M left right h0 i
#axiomsClean pair65_same_run

theorem pair66_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original66Execution M left).val.mem "vmul_15" i.val=
      (candidate103Execution M right).val.mem "candidate_vmul_39" i.val := by
  simp only [original66Execution,candidate103Execution]
  rw [dense_at 512 "vmul_15" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_39" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair66_same

theorem pair66_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original66.surfaceBody left=some lout)
    (re : run (model M) candidate103.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_15" i.val=rout.mem "candidate_vmul_39" i.val := by
  have el : lout=(original66Execution M left).val := Option.some.inj (le.symm.trans (original66Execution M left).property)
  have er : rout=(candidate103Execution M right).val := Option.some.inj (re.symm.trans (candidate103Execution M right).property)
  rw [el,er]
  exact pair66_same M left right  i
#axiomsClean pair66_same_run

theorem pair67_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_15" i.val=right.mem "candidate_vmul_39" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_7" i.val=right.mem "candidate_vto_copy_7" i.val)
    (i : Fin 512) :
    (original67Execution M left).val.mem "vaddcmul_7" i.val=
      (candidate135Execution M right).val.mem "candidate_vaddcmul_7" i.val := by
  have r0 : left.mem "vmul_15" (i.val)=right.mem "candidate_vmul_39" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_7" (i.val)=right.mem "candidate_vto_copy_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original67Execution,candidate135Execution]
  rw [dense_at 512 "vaddcmul_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair67_same

theorem pair67_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original67.surfaceBody left=some lout)
    (re : run (model M) candidate135.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_15" i.val=right.mem "candidate_vmul_39" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_7" i.val=right.mem "candidate_vto_copy_7" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_7" i.val=rout.mem "candidate_vaddcmul_7" i.val := by
  have el : lout=(original67Execution M left).val := Option.some.inj (le.symm.trans (original67Execution M left).property)
  have er : rout=(candidate135Execution M right).val := Option.some.inj (re.symm.trans (candidate135Execution M right).property)
  rw [el,er]
  exact pair67_same M left right h0 h1 i
#axiomsClean pair67_same_run

theorem pair68_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_7" i.val=right.mem "candidate_vaddcmul_7" i.val)
    (i : Fin 512) :
    (original68Execution M left).val.mem "vsqrt_7" i.val=
      (candidate167Execution M right).val.mem "candidate_vsqrt_7" i.val := by
  have r0 : left.mem "vaddcmul_7" (i.val)=right.mem "candidate_vaddcmul_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original68Execution,candidate167Execution]
  rw [dense_at 512 "vsqrt_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair68_same

theorem pair68_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original68.surfaceBody left=some lout)
    (re : run (model M) candidate167.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_7" i.val=right.mem "candidate_vaddcmul_7" i.val)
    (i : Fin 512) : lout.mem "vsqrt_7" i.val=rout.mem "candidate_vsqrt_7" i.val := by
  have el : lout=(original68Execution M left).val := Option.some.inj (le.symm.trans (original68Execution M left).property)
  have er : rout=(candidate167Execution M right).val := Option.some.inj (re.symm.trans (candidate167Execution M right).property)
  rw [el,er]
  exact pair68_same M left right h0 i
#axiomsClean pair68_same_run

theorem pair69_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_7" i.val=right.mem "candidate_vsqrt_7" i.val)
    (i : Fin 512) :
    (original69Execution M left).val.mem "vdiv_7" i.val=
      (candidate199Execution M right).val.mem "candidate_vdiv_7" i.val := by
  have r0 : left.mem "vsqrt_7" (i.val)=right.mem "candidate_vsqrt_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original69Execution,candidate199Execution]
  rw [dense_at 512 "vdiv_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair69_same

theorem pair69_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original69.surfaceBody left=some lout)
    (re : run (model M) candidate199.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_7" i.val=right.mem "candidate_vsqrt_7" i.val)
    (i : Fin 512) : lout.mem "vdiv_7" i.val=rout.mem "candidate_vdiv_7" i.val := by
  have el : lout=(original69Execution M left).val := Option.some.inj (le.symm.trans (original69Execution M left).property)
  have er : rout=(candidate199Execution M right).val := Option.some.inj (re.symm.trans (candidate199Execution M right).property)
  rw [el,er]
  exact pair69_same M left right h0 i
#axiomsClean pair69_same_run

theorem pair70_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_7" i.val=right.mem "candidate_vdiv_7" i.val)
    (i : Fin 512) :
    (original70Execution M left).val.mem "vadd_7" i.val=
      (candidate231Execution M right).val.mem "candidate_vadd_7" i.val := by
  have r0 : left.mem "vdiv_7" (i.val)=right.mem "candidate_vdiv_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original70Execution,candidate231Execution]
  rw [dense_at 512 "vadd_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair70_same

theorem pair70_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original70.surfaceBody left=some lout)
    (re : run (model M) candidate231.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_7" i.val=right.mem "candidate_vdiv_7" i.val)
    (i : Fin 512) : lout.mem "vadd_7" i.val=rout.mem "candidate_vadd_7" i.val := by
  have el : lout=(original70Execution M left).val := Option.some.inj (le.symm.trans (original70Execution M left).property)
  have er : rout=(candidate231Execution M right).val := Option.some.inj (re.symm.trans (candidate231Execution M right).property)
  rw [el,er]
  exact pair70_same M left right h0 i
#axiomsClean pair70_same_run

theorem pair71_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_14" i.val=right.mem "candidate_vmul_7" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_7" i.val=right.mem "candidate_vlerp_7" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_7" i.val=right.mem "candidate_vadd_7" i.val)
    (i : Fin 512) :
    (original71Execution M left).val.mem "vaddcdiv_7" i.val=
      (candidate263Execution M right).val.mem "candidate_vaddcdiv_7" i.val := by
  have r0 : left.mem "vmul_14" (i.val)=right.mem "candidate_vmul_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_7" (i.val)=right.mem "candidate_vlerp_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_7" (i.val)=right.mem "candidate_vadd_7" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original71Execution,candidate263Execution]
  rw [dense_at 512 "vaddcdiv_7" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_7" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair71_same

theorem pair71_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original71.surfaceBody left=some lout)
    (re : run (model M) candidate263.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_14" i.val=right.mem "candidate_vmul_7" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_7" i.val=right.mem "candidate_vlerp_7" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_7" i.val=right.mem "candidate_vadd_7" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_7" i.val=rout.mem "candidate_vaddcdiv_7" i.val := by
  have el : lout=(original71Execution M left).val := Option.some.inj (le.symm.trans (original71Execution M left).property)
  have er : rout=(candidate263Execution M right).val := Option.some.inj (re.symm.trans (candidate263Execution M right).property)
  rw [el,er]
  exact pair71_same M left right h0 h1 h2 i
#axiomsClean pair71_same_run

theorem pair72_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original72Execution M left).val.mem "vto_copy_8" i.val=
      (candidate8Execution M right).val.mem "candidate_vto_copy_8" i.val := by
  have r0 : left.mem "input0" ((i.val + 4096))=right.mem "input0" ((i.val + 4096)) := by
    have bound : (i.val + 4096)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original72Execution,candidate8Execution]
  rw [dense_at 512 "vto_copy_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair72_same

theorem pair72_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original72.surfaceBody left=some lout)
    (re : run (model M) candidate8.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_8" i.val=rout.mem "candidate_vto_copy_8" i.val := by
  have el : lout=(original72Execution M left).val := Option.some.inj (le.symm.trans (original72Execution M left).property)
  have er : rout=(candidate8Execution M right).val := Option.some.inj (re.symm.trans (candidate8Execution M right).property)
  rw [el,er]
  exact pair72_same M left right h0 i
#axiomsClean pair72_same_run

theorem pair73_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original73Execution M left).val.mem "vmul_16" i.val=
      (candidate40Execution M right).val.mem "candidate_vmul_8" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 4096))=right.mem "parameter0" ((i.val + 4096)) := by
    have bound : (i.val + 4096)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original73Execution,candidate40Execution]
  rw [dense_at 512 "vmul_16" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair73_same

theorem pair73_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original73.surfaceBody left=some lout)
    (re : run (model M) candidate40.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_16" i.val=rout.mem "candidate_vmul_8" i.val := by
  have el : lout=(original73Execution M left).val := Option.some.inj (le.symm.trans (original73Execution M left).property)
  have er : rout=(candidate40Execution M right).val := Option.some.inj (re.symm.trans (candidate40Execution M right).property)
  rw [el,er]
  exact pair73_same M left right h0 i
#axiomsClean pair73_same_run

theorem pair74_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_8" i.val=right.mem "candidate_vto_copy_8" i.val)
    (i : Fin 512) :
    (original74Execution M left).val.mem "vlerp_8" i.val=
      (candidate72Execution M right).val.mem "candidate_vlerp_8" i.val := by
  have r0 : left.mem "vto_copy_8" (i.val)=right.mem "candidate_vto_copy_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original74Execution,candidate72Execution]
  rw [dense_at 512 "vlerp_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair74_same

theorem pair74_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original74.surfaceBody left=some lout)
    (re : run (model M) candidate72.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_8" i.val=right.mem "candidate_vto_copy_8" i.val)
    (i : Fin 512) : lout.mem "vlerp_8" i.val=rout.mem "candidate_vlerp_8" i.val := by
  have el : lout=(original74Execution M left).val := Option.some.inj (le.symm.trans (original74Execution M left).property)
  have er : rout=(candidate72Execution M right).val := Option.some.inj (re.symm.trans (candidate72Execution M right).property)
  rw [el,er]
  exact pair74_same M left right h0 i
#axiomsClean pair74_same_run

theorem pair75_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original75Execution M left).val.mem "vmul_17" i.val=
      (candidate104Execution M right).val.mem "candidate_vmul_40" i.val := by
  simp only [original75Execution,candidate104Execution]
  rw [dense_at 512 "vmul_17" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_40" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair75_same

theorem pair75_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original75.surfaceBody left=some lout)
    (re : run (model M) candidate104.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_17" i.val=rout.mem "candidate_vmul_40" i.val := by
  have el : lout=(original75Execution M left).val := Option.some.inj (le.symm.trans (original75Execution M left).property)
  have er : rout=(candidate104Execution M right).val := Option.some.inj (re.symm.trans (candidate104Execution M right).property)
  rw [el,er]
  exact pair75_same M left right  i
#axiomsClean pair75_same_run

theorem pair76_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_17" i.val=right.mem "candidate_vmul_40" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_8" i.val=right.mem "candidate_vto_copy_8" i.val)
    (i : Fin 512) :
    (original76Execution M left).val.mem "vaddcmul_8" i.val=
      (candidate136Execution M right).val.mem "candidate_vaddcmul_8" i.val := by
  have r0 : left.mem "vmul_17" (i.val)=right.mem "candidate_vmul_40" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_8" (i.val)=right.mem "candidate_vto_copy_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original76Execution,candidate136Execution]
  rw [dense_at 512 "vaddcmul_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair76_same

theorem pair76_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original76.surfaceBody left=some lout)
    (re : run (model M) candidate136.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_17" i.val=right.mem "candidate_vmul_40" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_8" i.val=right.mem "candidate_vto_copy_8" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_8" i.val=rout.mem "candidate_vaddcmul_8" i.val := by
  have el : lout=(original76Execution M left).val := Option.some.inj (le.symm.trans (original76Execution M left).property)
  have er : rout=(candidate136Execution M right).val := Option.some.inj (re.symm.trans (candidate136Execution M right).property)
  rw [el,er]
  exact pair76_same M left right h0 h1 i
#axiomsClean pair76_same_run

theorem pair77_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_8" i.val=right.mem "candidate_vaddcmul_8" i.val)
    (i : Fin 512) :
    (original77Execution M left).val.mem "vsqrt_8" i.val=
      (candidate168Execution M right).val.mem "candidate_vsqrt_8" i.val := by
  have r0 : left.mem "vaddcmul_8" (i.val)=right.mem "candidate_vaddcmul_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original77Execution,candidate168Execution]
  rw [dense_at 512 "vsqrt_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair77_same

theorem pair77_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original77.surfaceBody left=some lout)
    (re : run (model M) candidate168.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_8" i.val=right.mem "candidate_vaddcmul_8" i.val)
    (i : Fin 512) : lout.mem "vsqrt_8" i.val=rout.mem "candidate_vsqrt_8" i.val := by
  have el : lout=(original77Execution M left).val := Option.some.inj (le.symm.trans (original77Execution M left).property)
  have er : rout=(candidate168Execution M right).val := Option.some.inj (re.symm.trans (candidate168Execution M right).property)
  rw [el,er]
  exact pair77_same M left right h0 i
#axiomsClean pair77_same_run

theorem pair78_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_8" i.val=right.mem "candidate_vsqrt_8" i.val)
    (i : Fin 512) :
    (original78Execution M left).val.mem "vdiv_8" i.val=
      (candidate200Execution M right).val.mem "candidate_vdiv_8" i.val := by
  have r0 : left.mem "vsqrt_8" (i.val)=right.mem "candidate_vsqrt_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original78Execution,candidate200Execution]
  rw [dense_at 512 "vdiv_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair78_same

theorem pair78_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original78.surfaceBody left=some lout)
    (re : run (model M) candidate200.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_8" i.val=right.mem "candidate_vsqrt_8" i.val)
    (i : Fin 512) : lout.mem "vdiv_8" i.val=rout.mem "candidate_vdiv_8" i.val := by
  have el : lout=(original78Execution M left).val := Option.some.inj (le.symm.trans (original78Execution M left).property)
  have er : rout=(candidate200Execution M right).val := Option.some.inj (re.symm.trans (candidate200Execution M right).property)
  rw [el,er]
  exact pair78_same M left right h0 i
#axiomsClean pair78_same_run

theorem pair79_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_8" i.val=right.mem "candidate_vdiv_8" i.val)
    (i : Fin 512) :
    (original79Execution M left).val.mem "vadd_8" i.val=
      (candidate232Execution M right).val.mem "candidate_vadd_8" i.val := by
  have r0 : left.mem "vdiv_8" (i.val)=right.mem "candidate_vdiv_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original79Execution,candidate232Execution]
  rw [dense_at 512 "vadd_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair79_same

theorem pair79_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original79.surfaceBody left=some lout)
    (re : run (model M) candidate232.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_8" i.val=right.mem "candidate_vdiv_8" i.val)
    (i : Fin 512) : lout.mem "vadd_8" i.val=rout.mem "candidate_vadd_8" i.val := by
  have el : lout=(original79Execution M left).val := Option.some.inj (le.symm.trans (original79Execution M left).property)
  have er : rout=(candidate232Execution M right).val := Option.some.inj (re.symm.trans (candidate232Execution M right).property)
  rw [el,er]
  exact pair79_same M left right h0 i
#axiomsClean pair79_same_run

theorem pair80_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_16" i.val=right.mem "candidate_vmul_8" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_8" i.val=right.mem "candidate_vlerp_8" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_8" i.val=right.mem "candidate_vadd_8" i.val)
    (i : Fin 512) :
    (original80Execution M left).val.mem "vaddcdiv_8" i.val=
      (candidate264Execution M right).val.mem "candidate_vaddcdiv_8" i.val := by
  have r0 : left.mem "vmul_16" (i.val)=right.mem "candidate_vmul_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_8" (i.val)=right.mem "candidate_vlerp_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_8" (i.val)=right.mem "candidate_vadd_8" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original80Execution,candidate264Execution]
  rw [dense_at 512 "vaddcdiv_8" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_8" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair80_same

theorem pair80_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original80.surfaceBody left=some lout)
    (re : run (model M) candidate264.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_16" i.val=right.mem "candidate_vmul_8" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_8" i.val=right.mem "candidate_vlerp_8" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_8" i.val=right.mem "candidate_vadd_8" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_8" i.val=rout.mem "candidate_vaddcdiv_8" i.val := by
  have el : lout=(original80Execution M left).val := Option.some.inj (le.symm.trans (original80Execution M left).property)
  have er : rout=(candidate264Execution M right).val := Option.some.inj (re.symm.trans (candidate264Execution M right).property)
  rw [el,er]
  exact pair80_same M left right h0 h1 h2 i
#axiomsClean pair80_same_run

theorem pair81_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original81Execution M left).val.mem "vto_copy_9" i.val=
      (candidate9Execution M right).val.mem "candidate_vto_copy_9" i.val := by
  have r0 : left.mem "input0" ((i.val + 4608))=right.mem "input0" ((i.val + 4608)) := by
    have bound : (i.val + 4608)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original81Execution,candidate9Execution]
  rw [dense_at 512 "vto_copy_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair81_same

theorem pair81_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original81.surfaceBody left=some lout)
    (re : run (model M) candidate9.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_9" i.val=rout.mem "candidate_vto_copy_9" i.val := by
  have el : lout=(original81Execution M left).val := Option.some.inj (le.symm.trans (original81Execution M left).property)
  have er : rout=(candidate9Execution M right).val := Option.some.inj (re.symm.trans (candidate9Execution M right).property)
  rw [el,er]
  exact pair81_same M left right h0 i
#axiomsClean pair81_same_run

theorem pair82_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original82Execution M left).val.mem "vmul_18" i.val=
      (candidate41Execution M right).val.mem "candidate_vmul_9" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 4608))=right.mem "parameter0" ((i.val + 4608)) := by
    have bound : (i.val + 4608)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original82Execution,candidate41Execution]
  rw [dense_at 512 "vmul_18" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair82_same

theorem pair82_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original82.surfaceBody left=some lout)
    (re : run (model M) candidate41.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_18" i.val=rout.mem "candidate_vmul_9" i.val := by
  have el : lout=(original82Execution M left).val := Option.some.inj (le.symm.trans (original82Execution M left).property)
  have er : rout=(candidate41Execution M right).val := Option.some.inj (re.symm.trans (candidate41Execution M right).property)
  rw [el,er]
  exact pair82_same M left right h0 i
#axiomsClean pair82_same_run

theorem pair83_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_9" i.val=right.mem "candidate_vto_copy_9" i.val)
    (i : Fin 512) :
    (original83Execution M left).val.mem "vlerp_9" i.val=
      (candidate73Execution M right).val.mem "candidate_vlerp_9" i.val := by
  have r0 : left.mem "vto_copy_9" (i.val)=right.mem "candidate_vto_copy_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original83Execution,candidate73Execution]
  rw [dense_at 512 "vlerp_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair83_same

theorem pair83_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original83.surfaceBody left=some lout)
    (re : run (model M) candidate73.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_9" i.val=right.mem "candidate_vto_copy_9" i.val)
    (i : Fin 512) : lout.mem "vlerp_9" i.val=rout.mem "candidate_vlerp_9" i.val := by
  have el : lout=(original83Execution M left).val := Option.some.inj (le.symm.trans (original83Execution M left).property)
  have er : rout=(candidate73Execution M right).val := Option.some.inj (re.symm.trans (candidate73Execution M right).property)
  rw [el,er]
  exact pair83_same M left right h0 i
#axiomsClean pair83_same_run

theorem pair84_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original84Execution M left).val.mem "vmul_19" i.val=
      (candidate105Execution M right).val.mem "candidate_vmul_41" i.val := by
  simp only [original84Execution,candidate105Execution]
  rw [dense_at 512 "vmul_19" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_41" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair84_same

theorem pair84_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original84.surfaceBody left=some lout)
    (re : run (model M) candidate105.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_19" i.val=rout.mem "candidate_vmul_41" i.val := by
  have el : lout=(original84Execution M left).val := Option.some.inj (le.symm.trans (original84Execution M left).property)
  have er : rout=(candidate105Execution M right).val := Option.some.inj (re.symm.trans (candidate105Execution M right).property)
  rw [el,er]
  exact pair84_same M left right  i
#axiomsClean pair84_same_run

theorem pair85_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_19" i.val=right.mem "candidate_vmul_41" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_9" i.val=right.mem "candidate_vto_copy_9" i.val)
    (i : Fin 512) :
    (original85Execution M left).val.mem "vaddcmul_9" i.val=
      (candidate137Execution M right).val.mem "candidate_vaddcmul_9" i.val := by
  have r0 : left.mem "vmul_19" (i.val)=right.mem "candidate_vmul_41" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_9" (i.val)=right.mem "candidate_vto_copy_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original85Execution,candidate137Execution]
  rw [dense_at 512 "vaddcmul_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair85_same

theorem pair85_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original85.surfaceBody left=some lout)
    (re : run (model M) candidate137.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_19" i.val=right.mem "candidate_vmul_41" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_9" i.val=right.mem "candidate_vto_copy_9" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_9" i.val=rout.mem "candidate_vaddcmul_9" i.val := by
  have el : lout=(original85Execution M left).val := Option.some.inj (le.symm.trans (original85Execution M left).property)
  have er : rout=(candidate137Execution M right).val := Option.some.inj (re.symm.trans (candidate137Execution M right).property)
  rw [el,er]
  exact pair85_same M left right h0 h1 i
#axiomsClean pair85_same_run

theorem pair86_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_9" i.val=right.mem "candidate_vaddcmul_9" i.val)
    (i : Fin 512) :
    (original86Execution M left).val.mem "vsqrt_9" i.val=
      (candidate169Execution M right).val.mem "candidate_vsqrt_9" i.val := by
  have r0 : left.mem "vaddcmul_9" (i.val)=right.mem "candidate_vaddcmul_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original86Execution,candidate169Execution]
  rw [dense_at 512 "vsqrt_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair86_same

theorem pair86_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original86.surfaceBody left=some lout)
    (re : run (model M) candidate169.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_9" i.val=right.mem "candidate_vaddcmul_9" i.val)
    (i : Fin 512) : lout.mem "vsqrt_9" i.val=rout.mem "candidate_vsqrt_9" i.val := by
  have el : lout=(original86Execution M left).val := Option.some.inj (le.symm.trans (original86Execution M left).property)
  have er : rout=(candidate169Execution M right).val := Option.some.inj (re.symm.trans (candidate169Execution M right).property)
  rw [el,er]
  exact pair86_same M left right h0 i
#axiomsClean pair86_same_run

theorem pair87_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_9" i.val=right.mem "candidate_vsqrt_9" i.val)
    (i : Fin 512) :
    (original87Execution M left).val.mem "vdiv_9" i.val=
      (candidate201Execution M right).val.mem "candidate_vdiv_9" i.val := by
  have r0 : left.mem "vsqrt_9" (i.val)=right.mem "candidate_vsqrt_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original87Execution,candidate201Execution]
  rw [dense_at 512 "vdiv_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair87_same

theorem pair87_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original87.surfaceBody left=some lout)
    (re : run (model M) candidate201.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_9" i.val=right.mem "candidate_vsqrt_9" i.val)
    (i : Fin 512) : lout.mem "vdiv_9" i.val=rout.mem "candidate_vdiv_9" i.val := by
  have el : lout=(original87Execution M left).val := Option.some.inj (le.symm.trans (original87Execution M left).property)
  have er : rout=(candidate201Execution M right).val := Option.some.inj (re.symm.trans (candidate201Execution M right).property)
  rw [el,er]
  exact pair87_same M left right h0 i
#axiomsClean pair87_same_run

theorem pair88_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_9" i.val=right.mem "candidate_vdiv_9" i.val)
    (i : Fin 512) :
    (original88Execution M left).val.mem "vadd_9" i.val=
      (candidate233Execution M right).val.mem "candidate_vadd_9" i.val := by
  have r0 : left.mem "vdiv_9" (i.val)=right.mem "candidate_vdiv_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original88Execution,candidate233Execution]
  rw [dense_at 512 "vadd_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair88_same

theorem pair88_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original88.surfaceBody left=some lout)
    (re : run (model M) candidate233.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_9" i.val=right.mem "candidate_vdiv_9" i.val)
    (i : Fin 512) : lout.mem "vadd_9" i.val=rout.mem "candidate_vadd_9" i.val := by
  have el : lout=(original88Execution M left).val := Option.some.inj (le.symm.trans (original88Execution M left).property)
  have er : rout=(candidate233Execution M right).val := Option.some.inj (re.symm.trans (candidate233Execution M right).property)
  rw [el,er]
  exact pair88_same M left right h0 i
#axiomsClean pair88_same_run

theorem pair89_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_18" i.val=right.mem "candidate_vmul_9" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_9" i.val=right.mem "candidate_vlerp_9" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_9" i.val=right.mem "candidate_vadd_9" i.val)
    (i : Fin 512) :
    (original89Execution M left).val.mem "vaddcdiv_9" i.val=
      (candidate265Execution M right).val.mem "candidate_vaddcdiv_9" i.val := by
  have r0 : left.mem "vmul_18" (i.val)=right.mem "candidate_vmul_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_9" (i.val)=right.mem "candidate_vlerp_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_9" (i.val)=right.mem "candidate_vadd_9" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original89Execution,candidate265Execution]
  rw [dense_at 512 "vaddcdiv_9" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_9" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair89_same

theorem pair89_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original89.surfaceBody left=some lout)
    (re : run (model M) candidate265.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_18" i.val=right.mem "candidate_vmul_9" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_9" i.val=right.mem "candidate_vlerp_9" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_9" i.val=right.mem "candidate_vadd_9" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_9" i.val=rout.mem "candidate_vaddcdiv_9" i.val := by
  have el : lout=(original89Execution M left).val := Option.some.inj (le.symm.trans (original89Execution M left).property)
  have er : rout=(candidate265Execution M right).val := Option.some.inj (re.symm.trans (candidate265Execution M right).property)
  rw [el,er]
  exact pair89_same M left right h0 h1 h2 i
#axiomsClean pair89_same_run

theorem pair90_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original90Execution M left).val.mem "vto_copy_10" i.val=
      (candidate10Execution M right).val.mem "candidate_vto_copy_10" i.val := by
  have r0 : left.mem "input0" ((i.val + 5120))=right.mem "input0" ((i.val + 5120)) := by
    have bound : (i.val + 5120)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original90Execution,candidate10Execution]
  rw [dense_at 512 "vto_copy_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair90_same

theorem pair90_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original90.surfaceBody left=some lout)
    (re : run (model M) candidate10.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_10" i.val=rout.mem "candidate_vto_copy_10" i.val := by
  have el : lout=(original90Execution M left).val := Option.some.inj (le.symm.trans (original90Execution M left).property)
  have er : rout=(candidate10Execution M right).val := Option.some.inj (re.symm.trans (candidate10Execution M right).property)
  rw [el,er]
  exact pair90_same M left right h0 i
#axiomsClean pair90_same_run

theorem pair91_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original91Execution M left).val.mem "vmul_20" i.val=
      (candidate42Execution M right).val.mem "candidate_vmul_10" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 5120))=right.mem "parameter0" ((i.val + 5120)) := by
    have bound : (i.val + 5120)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original91Execution,candidate42Execution]
  rw [dense_at 512 "vmul_20" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair91_same

theorem pair91_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original91.surfaceBody left=some lout)
    (re : run (model M) candidate42.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_20" i.val=rout.mem "candidate_vmul_10" i.val := by
  have el : lout=(original91Execution M left).val := Option.some.inj (le.symm.trans (original91Execution M left).property)
  have er : rout=(candidate42Execution M right).val := Option.some.inj (re.symm.trans (candidate42Execution M right).property)
  rw [el,er]
  exact pair91_same M left right h0 i
#axiomsClean pair91_same_run

theorem pair92_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_10" i.val=right.mem "candidate_vto_copy_10" i.val)
    (i : Fin 512) :
    (original92Execution M left).val.mem "vlerp_10" i.val=
      (candidate74Execution M right).val.mem "candidate_vlerp_10" i.val := by
  have r0 : left.mem "vto_copy_10" (i.val)=right.mem "candidate_vto_copy_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original92Execution,candidate74Execution]
  rw [dense_at 512 "vlerp_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair92_same

theorem pair92_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original92.surfaceBody left=some lout)
    (re : run (model M) candidate74.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_10" i.val=right.mem "candidate_vto_copy_10" i.val)
    (i : Fin 512) : lout.mem "vlerp_10" i.val=rout.mem "candidate_vlerp_10" i.val := by
  have el : lout=(original92Execution M left).val := Option.some.inj (le.symm.trans (original92Execution M left).property)
  have er : rout=(candidate74Execution M right).val := Option.some.inj (re.symm.trans (candidate74Execution M right).property)
  rw [el,er]
  exact pair92_same M left right h0 i
#axiomsClean pair92_same_run

theorem pair93_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original93Execution M left).val.mem "vmul_21" i.val=
      (candidate106Execution M right).val.mem "candidate_vmul_42" i.val := by
  simp only [original93Execution,candidate106Execution]
  rw [dense_at 512 "vmul_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_42" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair93_same

theorem pair93_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original93.surfaceBody left=some lout)
    (re : run (model M) candidate106.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_21" i.val=rout.mem "candidate_vmul_42" i.val := by
  have el : lout=(original93Execution M left).val := Option.some.inj (le.symm.trans (original93Execution M left).property)
  have er : rout=(candidate106Execution M right).val := Option.some.inj (re.symm.trans (candidate106Execution M right).property)
  rw [el,er]
  exact pair93_same M left right  i
#axiomsClean pair93_same_run

theorem pair94_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_21" i.val=right.mem "candidate_vmul_42" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_10" i.val=right.mem "candidate_vto_copy_10" i.val)
    (i : Fin 512) :
    (original94Execution M left).val.mem "vaddcmul_10" i.val=
      (candidate138Execution M right).val.mem "candidate_vaddcmul_10" i.val := by
  have r0 : left.mem "vmul_21" (i.val)=right.mem "candidate_vmul_42" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_10" (i.val)=right.mem "candidate_vto_copy_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original94Execution,candidate138Execution]
  rw [dense_at 512 "vaddcmul_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair94_same

theorem pair94_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original94.surfaceBody left=some lout)
    (re : run (model M) candidate138.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_21" i.val=right.mem "candidate_vmul_42" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_10" i.val=right.mem "candidate_vto_copy_10" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_10" i.val=rout.mem "candidate_vaddcmul_10" i.val := by
  have el : lout=(original94Execution M left).val := Option.some.inj (le.symm.trans (original94Execution M left).property)
  have er : rout=(candidate138Execution M right).val := Option.some.inj (re.symm.trans (candidate138Execution M right).property)
  rw [el,er]
  exact pair94_same M left right h0 h1 i
#axiomsClean pair94_same_run

theorem pair95_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_10" i.val=right.mem "candidate_vaddcmul_10" i.val)
    (i : Fin 512) :
    (original95Execution M left).val.mem "vsqrt_10" i.val=
      (candidate170Execution M right).val.mem "candidate_vsqrt_10" i.val := by
  have r0 : left.mem "vaddcmul_10" (i.val)=right.mem "candidate_vaddcmul_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original95Execution,candidate170Execution]
  rw [dense_at 512 "vsqrt_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair95_same

theorem pair95_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original95.surfaceBody left=some lout)
    (re : run (model M) candidate170.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_10" i.val=right.mem "candidate_vaddcmul_10" i.val)
    (i : Fin 512) : lout.mem "vsqrt_10" i.val=rout.mem "candidate_vsqrt_10" i.val := by
  have el : lout=(original95Execution M left).val := Option.some.inj (le.symm.trans (original95Execution M left).property)
  have er : rout=(candidate170Execution M right).val := Option.some.inj (re.symm.trans (candidate170Execution M right).property)
  rw [el,er]
  exact pair95_same M left right h0 i
#axiomsClean pair95_same_run

theorem pair96_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_10" i.val=right.mem "candidate_vsqrt_10" i.val)
    (i : Fin 512) :
    (original96Execution M left).val.mem "vdiv_10" i.val=
      (candidate202Execution M right).val.mem "candidate_vdiv_10" i.val := by
  have r0 : left.mem "vsqrt_10" (i.val)=right.mem "candidate_vsqrt_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original96Execution,candidate202Execution]
  rw [dense_at 512 "vdiv_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair96_same

theorem pair96_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original96.surfaceBody left=some lout)
    (re : run (model M) candidate202.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_10" i.val=right.mem "candidate_vsqrt_10" i.val)
    (i : Fin 512) : lout.mem "vdiv_10" i.val=rout.mem "candidate_vdiv_10" i.val := by
  have el : lout=(original96Execution M left).val := Option.some.inj (le.symm.trans (original96Execution M left).property)
  have er : rout=(candidate202Execution M right).val := Option.some.inj (re.symm.trans (candidate202Execution M right).property)
  rw [el,er]
  exact pair96_same M left right h0 i
#axiomsClean pair96_same_run

theorem pair97_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_10" i.val=right.mem "candidate_vdiv_10" i.val)
    (i : Fin 512) :
    (original97Execution M left).val.mem "vadd_10" i.val=
      (candidate234Execution M right).val.mem "candidate_vadd_10" i.val := by
  have r0 : left.mem "vdiv_10" (i.val)=right.mem "candidate_vdiv_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original97Execution,candidate234Execution]
  rw [dense_at 512 "vadd_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair97_same

theorem pair97_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original97.surfaceBody left=some lout)
    (re : run (model M) candidate234.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_10" i.val=right.mem "candidate_vdiv_10" i.val)
    (i : Fin 512) : lout.mem "vadd_10" i.val=rout.mem "candidate_vadd_10" i.val := by
  have el : lout=(original97Execution M left).val := Option.some.inj (le.symm.trans (original97Execution M left).property)
  have er : rout=(candidate234Execution M right).val := Option.some.inj (re.symm.trans (candidate234Execution M right).property)
  rw [el,er]
  exact pair97_same M left right h0 i
#axiomsClean pair97_same_run

theorem pair98_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_20" i.val=right.mem "candidate_vmul_10" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_10" i.val=right.mem "candidate_vlerp_10" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_10" i.val=right.mem "candidate_vadd_10" i.val)
    (i : Fin 512) :
    (original98Execution M left).val.mem "vaddcdiv_10" i.val=
      (candidate266Execution M right).val.mem "candidate_vaddcdiv_10" i.val := by
  have r0 : left.mem "vmul_20" (i.val)=right.mem "candidate_vmul_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_10" (i.val)=right.mem "candidate_vlerp_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_10" (i.val)=right.mem "candidate_vadd_10" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original98Execution,candidate266Execution]
  rw [dense_at 512 "vaddcdiv_10" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_10" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair98_same

theorem pair98_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original98.surfaceBody left=some lout)
    (re : run (model M) candidate266.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_20" i.val=right.mem "candidate_vmul_10" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_10" i.val=right.mem "candidate_vlerp_10" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_10" i.val=right.mem "candidate_vadd_10" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_10" i.val=rout.mem "candidate_vaddcdiv_10" i.val := by
  have el : lout=(original98Execution M left).val := Option.some.inj (le.symm.trans (original98Execution M left).property)
  have er : rout=(candidate266Execution M right).val := Option.some.inj (re.symm.trans (candidate266Execution M right).property)
  rw [el,er]
  exact pair98_same M left right h0 h1 h2 i
#axiomsClean pair98_same_run

theorem pair99_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original99Execution M left).val.mem "vto_copy_11" i.val=
      (candidate11Execution M right).val.mem "candidate_vto_copy_11" i.val := by
  have r0 : left.mem "input0" ((i.val + 5632))=right.mem "input0" ((i.val + 5632)) := by
    have bound : (i.val + 5632)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original99Execution,candidate11Execution]
  rw [dense_at 512 "vto_copy_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair99_same

theorem pair99_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original99.surfaceBody left=some lout)
    (re : run (model M) candidate11.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_11" i.val=rout.mem "candidate_vto_copy_11" i.val := by
  have el : lout=(original99Execution M left).val := Option.some.inj (le.symm.trans (original99Execution M left).property)
  have er : rout=(candidate11Execution M right).val := Option.some.inj (re.symm.trans (candidate11Execution M right).property)
  rw [el,er]
  exact pair99_same M left right h0 i
#axiomsClean pair99_same_run

theorem pair100_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original100Execution M left).val.mem "vmul_22" i.val=
      (candidate43Execution M right).val.mem "candidate_vmul_11" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 5632))=right.mem "parameter0" ((i.val + 5632)) := by
    have bound : (i.val + 5632)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original100Execution,candidate43Execution]
  rw [dense_at 512 "vmul_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair100_same

theorem pair100_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original100.surfaceBody left=some lout)
    (re : run (model M) candidate43.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_22" i.val=rout.mem "candidate_vmul_11" i.val := by
  have el : lout=(original100Execution M left).val := Option.some.inj (le.symm.trans (original100Execution M left).property)
  have er : rout=(candidate43Execution M right).val := Option.some.inj (re.symm.trans (candidate43Execution M right).property)
  rw [el,er]
  exact pair100_same M left right h0 i
#axiomsClean pair100_same_run

theorem pair101_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_11" i.val=right.mem "candidate_vto_copy_11" i.val)
    (i : Fin 512) :
    (original101Execution M left).val.mem "vlerp_11" i.val=
      (candidate75Execution M right).val.mem "candidate_vlerp_11" i.val := by
  have r0 : left.mem "vto_copy_11" (i.val)=right.mem "candidate_vto_copy_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original101Execution,candidate75Execution]
  rw [dense_at 512 "vlerp_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair101_same

theorem pair101_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original101.surfaceBody left=some lout)
    (re : run (model M) candidate75.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_11" i.val=right.mem "candidate_vto_copy_11" i.val)
    (i : Fin 512) : lout.mem "vlerp_11" i.val=rout.mem "candidate_vlerp_11" i.val := by
  have el : lout=(original101Execution M left).val := Option.some.inj (le.symm.trans (original101Execution M left).property)
  have er : rout=(candidate75Execution M right).val := Option.some.inj (re.symm.trans (candidate75Execution M right).property)
  rw [el,er]
  exact pair101_same M left right h0 i
#axiomsClean pair101_same_run

theorem pair102_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original102Execution M left).val.mem "vmul_23" i.val=
      (candidate107Execution M right).val.mem "candidate_vmul_43" i.val := by
  simp only [original102Execution,candidate107Execution]
  rw [dense_at 512 "vmul_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_43" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair102_same

theorem pair102_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original102.surfaceBody left=some lout)
    (re : run (model M) candidate107.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_23" i.val=rout.mem "candidate_vmul_43" i.val := by
  have el : lout=(original102Execution M left).val := Option.some.inj (le.symm.trans (original102Execution M left).property)
  have er : rout=(candidate107Execution M right).val := Option.some.inj (re.symm.trans (candidate107Execution M right).property)
  rw [el,er]
  exact pair102_same M left right  i
#axiomsClean pair102_same_run

theorem pair103_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_23" i.val=right.mem "candidate_vmul_43" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_11" i.val=right.mem "candidate_vto_copy_11" i.val)
    (i : Fin 512) :
    (original103Execution M left).val.mem "vaddcmul_11" i.val=
      (candidate139Execution M right).val.mem "candidate_vaddcmul_11" i.val := by
  have r0 : left.mem "vmul_23" (i.val)=right.mem "candidate_vmul_43" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_11" (i.val)=right.mem "candidate_vto_copy_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original103Execution,candidate139Execution]
  rw [dense_at 512 "vaddcmul_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair103_same

theorem pair103_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original103.surfaceBody left=some lout)
    (re : run (model M) candidate139.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_23" i.val=right.mem "candidate_vmul_43" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_11" i.val=right.mem "candidate_vto_copy_11" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_11" i.val=rout.mem "candidate_vaddcmul_11" i.val := by
  have el : lout=(original103Execution M left).val := Option.some.inj (le.symm.trans (original103Execution M left).property)
  have er : rout=(candidate139Execution M right).val := Option.some.inj (re.symm.trans (candidate139Execution M right).property)
  rw [el,er]
  exact pair103_same M left right h0 h1 i
#axiomsClean pair103_same_run

theorem pair104_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_11" i.val=right.mem "candidate_vaddcmul_11" i.val)
    (i : Fin 512) :
    (original104Execution M left).val.mem "vsqrt_11" i.val=
      (candidate171Execution M right).val.mem "candidate_vsqrt_11" i.val := by
  have r0 : left.mem "vaddcmul_11" (i.val)=right.mem "candidate_vaddcmul_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original104Execution,candidate171Execution]
  rw [dense_at 512 "vsqrt_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair104_same

theorem pair104_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original104.surfaceBody left=some lout)
    (re : run (model M) candidate171.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_11" i.val=right.mem "candidate_vaddcmul_11" i.val)
    (i : Fin 512) : lout.mem "vsqrt_11" i.val=rout.mem "candidate_vsqrt_11" i.val := by
  have el : lout=(original104Execution M left).val := Option.some.inj (le.symm.trans (original104Execution M left).property)
  have er : rout=(candidate171Execution M right).val := Option.some.inj (re.symm.trans (candidate171Execution M right).property)
  rw [el,er]
  exact pair104_same M left right h0 i
#axiomsClean pair104_same_run

theorem pair105_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_11" i.val=right.mem "candidate_vsqrt_11" i.val)
    (i : Fin 512) :
    (original105Execution M left).val.mem "vdiv_11" i.val=
      (candidate203Execution M right).val.mem "candidate_vdiv_11" i.val := by
  have r0 : left.mem "vsqrt_11" (i.val)=right.mem "candidate_vsqrt_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original105Execution,candidate203Execution]
  rw [dense_at 512 "vdiv_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair105_same

theorem pair105_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original105.surfaceBody left=some lout)
    (re : run (model M) candidate203.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_11" i.val=right.mem "candidate_vsqrt_11" i.val)
    (i : Fin 512) : lout.mem "vdiv_11" i.val=rout.mem "candidate_vdiv_11" i.val := by
  have el : lout=(original105Execution M left).val := Option.some.inj (le.symm.trans (original105Execution M left).property)
  have er : rout=(candidate203Execution M right).val := Option.some.inj (re.symm.trans (candidate203Execution M right).property)
  rw [el,er]
  exact pair105_same M left right h0 i
#axiomsClean pair105_same_run

theorem pair106_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_11" i.val=right.mem "candidate_vdiv_11" i.val)
    (i : Fin 512) :
    (original106Execution M left).val.mem "vadd_11" i.val=
      (candidate235Execution M right).val.mem "candidate_vadd_11" i.val := by
  have r0 : left.mem "vdiv_11" (i.val)=right.mem "candidate_vdiv_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original106Execution,candidate235Execution]
  rw [dense_at 512 "vadd_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair106_same

theorem pair106_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original106.surfaceBody left=some lout)
    (re : run (model M) candidate235.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_11" i.val=right.mem "candidate_vdiv_11" i.val)
    (i : Fin 512) : lout.mem "vadd_11" i.val=rout.mem "candidate_vadd_11" i.val := by
  have el : lout=(original106Execution M left).val := Option.some.inj (le.symm.trans (original106Execution M left).property)
  have er : rout=(candidate235Execution M right).val := Option.some.inj (re.symm.trans (candidate235Execution M right).property)
  rw [el,er]
  exact pair106_same M left right h0 i
#axiomsClean pair106_same_run

theorem pair107_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_22" i.val=right.mem "candidate_vmul_11" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_11" i.val=right.mem "candidate_vlerp_11" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_11" i.val=right.mem "candidate_vadd_11" i.val)
    (i : Fin 512) :
    (original107Execution M left).val.mem "vaddcdiv_11" i.val=
      (candidate267Execution M right).val.mem "candidate_vaddcdiv_11" i.val := by
  have r0 : left.mem "vmul_22" (i.val)=right.mem "candidate_vmul_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_11" (i.val)=right.mem "candidate_vlerp_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_11" (i.val)=right.mem "candidate_vadd_11" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original107Execution,candidate267Execution]
  rw [dense_at 512 "vaddcdiv_11" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_11" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair107_same

theorem pair107_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original107.surfaceBody left=some lout)
    (re : run (model M) candidate267.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_22" i.val=right.mem "candidate_vmul_11" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_11" i.val=right.mem "candidate_vlerp_11" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_11" i.val=right.mem "candidate_vadd_11" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_11" i.val=rout.mem "candidate_vaddcdiv_11" i.val := by
  have el : lout=(original107Execution M left).val := Option.some.inj (le.symm.trans (original107Execution M left).property)
  have er : rout=(candidate267Execution M right).val := Option.some.inj (re.symm.trans (candidate267Execution M right).property)
  rw [el,er]
  exact pair107_same M left right h0 h1 h2 i
#axiomsClean pair107_same_run

theorem pair108_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original108Execution M left).val.mem "vto_copy_12" i.val=
      (candidate12Execution M right).val.mem "candidate_vto_copy_12" i.val := by
  have r0 : left.mem "input0" ((i.val + 6144))=right.mem "input0" ((i.val + 6144)) := by
    have bound : (i.val + 6144)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original108Execution,candidate12Execution]
  rw [dense_at 512 "vto_copy_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair108_same

theorem pair108_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original108.surfaceBody left=some lout)
    (re : run (model M) candidate12.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_12" i.val=rout.mem "candidate_vto_copy_12" i.val := by
  have el : lout=(original108Execution M left).val := Option.some.inj (le.symm.trans (original108Execution M left).property)
  have er : rout=(candidate12Execution M right).val := Option.some.inj (re.symm.trans (candidate12Execution M right).property)
  rw [el,er]
  exact pair108_same M left right h0 i
#axiomsClean pair108_same_run

theorem pair109_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original109Execution M left).val.mem "vmul_24" i.val=
      (candidate44Execution M right).val.mem "candidate_vmul_12" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 6144))=right.mem "parameter0" ((i.val + 6144)) := by
    have bound : (i.val + 6144)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original109Execution,candidate44Execution]
  rw [dense_at 512 "vmul_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair109_same

theorem pair109_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original109.surfaceBody left=some lout)
    (re : run (model M) candidate44.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_24" i.val=rout.mem "candidate_vmul_12" i.val := by
  have el : lout=(original109Execution M left).val := Option.some.inj (le.symm.trans (original109Execution M left).property)
  have er : rout=(candidate44Execution M right).val := Option.some.inj (re.symm.trans (candidate44Execution M right).property)
  rw [el,er]
  exact pair109_same M left right h0 i
#axiomsClean pair109_same_run

theorem pair110_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_12" i.val=right.mem "candidate_vto_copy_12" i.val)
    (i : Fin 512) :
    (original110Execution M left).val.mem "vlerp_12" i.val=
      (candidate76Execution M right).val.mem "candidate_vlerp_12" i.val := by
  have r0 : left.mem "vto_copy_12" (i.val)=right.mem "candidate_vto_copy_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original110Execution,candidate76Execution]
  rw [dense_at 512 "vlerp_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair110_same

theorem pair110_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original110.surfaceBody left=some lout)
    (re : run (model M) candidate76.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_12" i.val=right.mem "candidate_vto_copy_12" i.val)
    (i : Fin 512) : lout.mem "vlerp_12" i.val=rout.mem "candidate_vlerp_12" i.val := by
  have el : lout=(original110Execution M left).val := Option.some.inj (le.symm.trans (original110Execution M left).property)
  have er : rout=(candidate76Execution M right).val := Option.some.inj (re.symm.trans (candidate76Execution M right).property)
  rw [el,er]
  exact pair110_same M left right h0 i
#axiomsClean pair110_same_run

theorem pair111_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original111Execution M left).val.mem "vmul_25" i.val=
      (candidate108Execution M right).val.mem "candidate_vmul_44" i.val := by
  simp only [original111Execution,candidate108Execution]
  rw [dense_at 512 "vmul_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_44" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair111_same

theorem pair111_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original111.surfaceBody left=some lout)
    (re : run (model M) candidate108.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_25" i.val=rout.mem "candidate_vmul_44" i.val := by
  have el : lout=(original111Execution M left).val := Option.some.inj (le.symm.trans (original111Execution M left).property)
  have er : rout=(candidate108Execution M right).val := Option.some.inj (re.symm.trans (candidate108Execution M right).property)
  rw [el,er]
  exact pair111_same M left right  i
#axiomsClean pair111_same_run

theorem pair112_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_25" i.val=right.mem "candidate_vmul_44" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_12" i.val=right.mem "candidate_vto_copy_12" i.val)
    (i : Fin 512) :
    (original112Execution M left).val.mem "vaddcmul_12" i.val=
      (candidate140Execution M right).val.mem "candidate_vaddcmul_12" i.val := by
  have r0 : left.mem "vmul_25" (i.val)=right.mem "candidate_vmul_44" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_12" (i.val)=right.mem "candidate_vto_copy_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original112Execution,candidate140Execution]
  rw [dense_at 512 "vaddcmul_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair112_same

theorem pair112_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original112.surfaceBody left=some lout)
    (re : run (model M) candidate140.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_25" i.val=right.mem "candidate_vmul_44" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_12" i.val=right.mem "candidate_vto_copy_12" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_12" i.val=rout.mem "candidate_vaddcmul_12" i.val := by
  have el : lout=(original112Execution M left).val := Option.some.inj (le.symm.trans (original112Execution M left).property)
  have er : rout=(candidate140Execution M right).val := Option.some.inj (re.symm.trans (candidate140Execution M right).property)
  rw [el,er]
  exact pair112_same M left right h0 h1 i
#axiomsClean pair112_same_run

theorem pair113_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_12" i.val=right.mem "candidate_vaddcmul_12" i.val)
    (i : Fin 512) :
    (original113Execution M left).val.mem "vsqrt_12" i.val=
      (candidate172Execution M right).val.mem "candidate_vsqrt_12" i.val := by
  have r0 : left.mem "vaddcmul_12" (i.val)=right.mem "candidate_vaddcmul_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original113Execution,candidate172Execution]
  rw [dense_at 512 "vsqrt_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair113_same

theorem pair113_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original113.surfaceBody left=some lout)
    (re : run (model M) candidate172.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_12" i.val=right.mem "candidate_vaddcmul_12" i.val)
    (i : Fin 512) : lout.mem "vsqrt_12" i.val=rout.mem "candidate_vsqrt_12" i.val := by
  have el : lout=(original113Execution M left).val := Option.some.inj (le.symm.trans (original113Execution M left).property)
  have er : rout=(candidate172Execution M right).val := Option.some.inj (re.symm.trans (candidate172Execution M right).property)
  rw [el,er]
  exact pair113_same M left right h0 i
#axiomsClean pair113_same_run

theorem pair114_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_12" i.val=right.mem "candidate_vsqrt_12" i.val)
    (i : Fin 512) :
    (original114Execution M left).val.mem "vdiv_12" i.val=
      (candidate204Execution M right).val.mem "candidate_vdiv_12" i.val := by
  have r0 : left.mem "vsqrt_12" (i.val)=right.mem "candidate_vsqrt_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original114Execution,candidate204Execution]
  rw [dense_at 512 "vdiv_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair114_same

theorem pair114_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original114.surfaceBody left=some lout)
    (re : run (model M) candidate204.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_12" i.val=right.mem "candidate_vsqrt_12" i.val)
    (i : Fin 512) : lout.mem "vdiv_12" i.val=rout.mem "candidate_vdiv_12" i.val := by
  have el : lout=(original114Execution M left).val := Option.some.inj (le.symm.trans (original114Execution M left).property)
  have er : rout=(candidate204Execution M right).val := Option.some.inj (re.symm.trans (candidate204Execution M right).property)
  rw [el,er]
  exact pair114_same M left right h0 i
#axiomsClean pair114_same_run

theorem pair115_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_12" i.val=right.mem "candidate_vdiv_12" i.val)
    (i : Fin 512) :
    (original115Execution M left).val.mem "vadd_12" i.val=
      (candidate236Execution M right).val.mem "candidate_vadd_12" i.val := by
  have r0 : left.mem "vdiv_12" (i.val)=right.mem "candidate_vdiv_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original115Execution,candidate236Execution]
  rw [dense_at 512 "vadd_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair115_same

theorem pair115_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original115.surfaceBody left=some lout)
    (re : run (model M) candidate236.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_12" i.val=right.mem "candidate_vdiv_12" i.val)
    (i : Fin 512) : lout.mem "vadd_12" i.val=rout.mem "candidate_vadd_12" i.val := by
  have el : lout=(original115Execution M left).val := Option.some.inj (le.symm.trans (original115Execution M left).property)
  have er : rout=(candidate236Execution M right).val := Option.some.inj (re.symm.trans (candidate236Execution M right).property)
  rw [el,er]
  exact pair115_same M left right h0 i
#axiomsClean pair115_same_run

theorem pair116_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_24" i.val=right.mem "candidate_vmul_12" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_12" i.val=right.mem "candidate_vlerp_12" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_12" i.val=right.mem "candidate_vadd_12" i.val)
    (i : Fin 512) :
    (original116Execution M left).val.mem "vaddcdiv_12" i.val=
      (candidate268Execution M right).val.mem "candidate_vaddcdiv_12" i.val := by
  have r0 : left.mem "vmul_24" (i.val)=right.mem "candidate_vmul_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_12" (i.val)=right.mem "candidate_vlerp_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_12" (i.val)=right.mem "candidate_vadd_12" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original116Execution,candidate268Execution]
  rw [dense_at 512 "vaddcdiv_12" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_12" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair116_same

theorem pair116_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original116.surfaceBody left=some lout)
    (re : run (model M) candidate268.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_24" i.val=right.mem "candidate_vmul_12" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_12" i.val=right.mem "candidate_vlerp_12" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_12" i.val=right.mem "candidate_vadd_12" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_12" i.val=rout.mem "candidate_vaddcdiv_12" i.val := by
  have el : lout=(original116Execution M left).val := Option.some.inj (le.symm.trans (original116Execution M left).property)
  have er : rout=(candidate268Execution M right).val := Option.some.inj (re.symm.trans (candidate268Execution M right).property)
  rw [el,er]
  exact pair116_same M left right h0 h1 h2 i
#axiomsClean pair116_same_run

theorem pair117_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original117Execution M left).val.mem "vto_copy_13" i.val=
      (candidate13Execution M right).val.mem "candidate_vto_copy_13" i.val := by
  have r0 : left.mem "input0" ((i.val + 6656))=right.mem "input0" ((i.val + 6656)) := by
    have bound : (i.val + 6656)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original117Execution,candidate13Execution]
  rw [dense_at 512 "vto_copy_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair117_same

theorem pair117_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original117.surfaceBody left=some lout)
    (re : run (model M) candidate13.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_13" i.val=rout.mem "candidate_vto_copy_13" i.val := by
  have el : lout=(original117Execution M left).val := Option.some.inj (le.symm.trans (original117Execution M left).property)
  have er : rout=(candidate13Execution M right).val := Option.some.inj (re.symm.trans (candidate13Execution M right).property)
  rw [el,er]
  exact pair117_same M left right h0 i
#axiomsClean pair117_same_run

theorem pair118_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original118Execution M left).val.mem "vmul_26" i.val=
      (candidate45Execution M right).val.mem "candidate_vmul_13" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 6656))=right.mem "parameter0" ((i.val + 6656)) := by
    have bound : (i.val + 6656)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original118Execution,candidate45Execution]
  rw [dense_at 512 "vmul_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair118_same

theorem pair118_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original118.surfaceBody left=some lout)
    (re : run (model M) candidate45.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_26" i.val=rout.mem "candidate_vmul_13" i.val := by
  have el : lout=(original118Execution M left).val := Option.some.inj (le.symm.trans (original118Execution M left).property)
  have er : rout=(candidate45Execution M right).val := Option.some.inj (re.symm.trans (candidate45Execution M right).property)
  rw [el,er]
  exact pair118_same M left right h0 i
#axiomsClean pair118_same_run

theorem pair119_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_13" i.val=right.mem "candidate_vto_copy_13" i.val)
    (i : Fin 512) :
    (original119Execution M left).val.mem "vlerp_13" i.val=
      (candidate77Execution M right).val.mem "candidate_vlerp_13" i.val := by
  have r0 : left.mem "vto_copy_13" (i.val)=right.mem "candidate_vto_copy_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original119Execution,candidate77Execution]
  rw [dense_at 512 "vlerp_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair119_same

theorem pair119_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original119.surfaceBody left=some lout)
    (re : run (model M) candidate77.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_13" i.val=right.mem "candidate_vto_copy_13" i.val)
    (i : Fin 512) : lout.mem "vlerp_13" i.val=rout.mem "candidate_vlerp_13" i.val := by
  have el : lout=(original119Execution M left).val := Option.some.inj (le.symm.trans (original119Execution M left).property)
  have er : rout=(candidate77Execution M right).val := Option.some.inj (re.symm.trans (candidate77Execution M right).property)
  rw [el,er]
  exact pair119_same M left right h0 i
#axiomsClean pair119_same_run

theorem pair120_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original120Execution M left).val.mem "vmul_27" i.val=
      (candidate109Execution M right).val.mem "candidate_vmul_45" i.val := by
  simp only [original120Execution,candidate109Execution]
  rw [dense_at 512 "vmul_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_45" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair120_same

theorem pair120_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original120.surfaceBody left=some lout)
    (re : run (model M) candidate109.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_27" i.val=rout.mem "candidate_vmul_45" i.val := by
  have el : lout=(original120Execution M left).val := Option.some.inj (le.symm.trans (original120Execution M left).property)
  have er : rout=(candidate109Execution M right).val := Option.some.inj (re.symm.trans (candidate109Execution M right).property)
  rw [el,er]
  exact pair120_same M left right  i
#axiomsClean pair120_same_run

theorem pair121_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_27" i.val=right.mem "candidate_vmul_45" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_13" i.val=right.mem "candidate_vto_copy_13" i.val)
    (i : Fin 512) :
    (original121Execution M left).val.mem "vaddcmul_13" i.val=
      (candidate141Execution M right).val.mem "candidate_vaddcmul_13" i.val := by
  have r0 : left.mem "vmul_27" (i.val)=right.mem "candidate_vmul_45" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_13" (i.val)=right.mem "candidate_vto_copy_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original121Execution,candidate141Execution]
  rw [dense_at 512 "vaddcmul_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair121_same

theorem pair121_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original121.surfaceBody left=some lout)
    (re : run (model M) candidate141.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_27" i.val=right.mem "candidate_vmul_45" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_13" i.val=right.mem "candidate_vto_copy_13" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_13" i.val=rout.mem "candidate_vaddcmul_13" i.val := by
  have el : lout=(original121Execution M left).val := Option.some.inj (le.symm.trans (original121Execution M left).property)
  have er : rout=(candidate141Execution M right).val := Option.some.inj (re.symm.trans (candidate141Execution M right).property)
  rw [el,er]
  exact pair121_same M left right h0 h1 i
#axiomsClean pair121_same_run

theorem pair122_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_13" i.val=right.mem "candidate_vaddcmul_13" i.val)
    (i : Fin 512) :
    (original122Execution M left).val.mem "vsqrt_13" i.val=
      (candidate173Execution M right).val.mem "candidate_vsqrt_13" i.val := by
  have r0 : left.mem "vaddcmul_13" (i.val)=right.mem "candidate_vaddcmul_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original122Execution,candidate173Execution]
  rw [dense_at 512 "vsqrt_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair122_same

theorem pair122_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original122.surfaceBody left=some lout)
    (re : run (model M) candidate173.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_13" i.val=right.mem "candidate_vaddcmul_13" i.val)
    (i : Fin 512) : lout.mem "vsqrt_13" i.val=rout.mem "candidate_vsqrt_13" i.val := by
  have el : lout=(original122Execution M left).val := Option.some.inj (le.symm.trans (original122Execution M left).property)
  have er : rout=(candidate173Execution M right).val := Option.some.inj (re.symm.trans (candidate173Execution M right).property)
  rw [el,er]
  exact pair122_same M left right h0 i
#axiomsClean pair122_same_run

theorem pair123_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_13" i.val=right.mem "candidate_vsqrt_13" i.val)
    (i : Fin 512) :
    (original123Execution M left).val.mem "vdiv_13" i.val=
      (candidate205Execution M right).val.mem "candidate_vdiv_13" i.val := by
  have r0 : left.mem "vsqrt_13" (i.val)=right.mem "candidate_vsqrt_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original123Execution,candidate205Execution]
  rw [dense_at 512 "vdiv_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair123_same

theorem pair123_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original123.surfaceBody left=some lout)
    (re : run (model M) candidate205.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_13" i.val=right.mem "candidate_vsqrt_13" i.val)
    (i : Fin 512) : lout.mem "vdiv_13" i.val=rout.mem "candidate_vdiv_13" i.val := by
  have el : lout=(original123Execution M left).val := Option.some.inj (le.symm.trans (original123Execution M left).property)
  have er : rout=(candidate205Execution M right).val := Option.some.inj (re.symm.trans (candidate205Execution M right).property)
  rw [el,er]
  exact pair123_same M left right h0 i
#axiomsClean pair123_same_run

theorem pair124_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_13" i.val=right.mem "candidate_vdiv_13" i.val)
    (i : Fin 512) :
    (original124Execution M left).val.mem "vadd_13" i.val=
      (candidate237Execution M right).val.mem "candidate_vadd_13" i.val := by
  have r0 : left.mem "vdiv_13" (i.val)=right.mem "candidate_vdiv_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original124Execution,candidate237Execution]
  rw [dense_at 512 "vadd_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair124_same

theorem pair124_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original124.surfaceBody left=some lout)
    (re : run (model M) candidate237.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_13" i.val=right.mem "candidate_vdiv_13" i.val)
    (i : Fin 512) : lout.mem "vadd_13" i.val=rout.mem "candidate_vadd_13" i.val := by
  have el : lout=(original124Execution M left).val := Option.some.inj (le.symm.trans (original124Execution M left).property)
  have er : rout=(candidate237Execution M right).val := Option.some.inj (re.symm.trans (candidate237Execution M right).property)
  rw [el,er]
  exact pair124_same M left right h0 i
#axiomsClean pair124_same_run

theorem pair125_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_26" i.val=right.mem "candidate_vmul_13" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_13" i.val=right.mem "candidate_vlerp_13" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_13" i.val=right.mem "candidate_vadd_13" i.val)
    (i : Fin 512) :
    (original125Execution M left).val.mem "vaddcdiv_13" i.val=
      (candidate269Execution M right).val.mem "candidate_vaddcdiv_13" i.val := by
  have r0 : left.mem "vmul_26" (i.val)=right.mem "candidate_vmul_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_13" (i.val)=right.mem "candidate_vlerp_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_13" (i.val)=right.mem "candidate_vadd_13" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original125Execution,candidate269Execution]
  rw [dense_at 512 "vaddcdiv_13" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_13" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair125_same

theorem pair125_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original125.surfaceBody left=some lout)
    (re : run (model M) candidate269.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_26" i.val=right.mem "candidate_vmul_13" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_13" i.val=right.mem "candidate_vlerp_13" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_13" i.val=right.mem "candidate_vadd_13" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_13" i.val=rout.mem "candidate_vaddcdiv_13" i.val := by
  have el : lout=(original125Execution M left).val := Option.some.inj (le.symm.trans (original125Execution M left).property)
  have er : rout=(candidate269Execution M right).val := Option.some.inj (re.symm.trans (candidate269Execution M right).property)
  rw [el,er]
  exact pair125_same M left right h0 h1 h2 i
#axiomsClean pair125_same_run

theorem pair126_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original126Execution M left).val.mem "vto_copy_14" i.val=
      (candidate14Execution M right).val.mem "candidate_vto_copy_14" i.val := by
  have r0 : left.mem "input0" ((i.val + 7168))=right.mem "input0" ((i.val + 7168)) := by
    have bound : (i.val + 7168)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original126Execution,candidate14Execution]
  rw [dense_at 512 "vto_copy_14" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair126_same

theorem pair126_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original126.surfaceBody left=some lout)
    (re : run (model M) candidate14.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_14" i.val=rout.mem "candidate_vto_copy_14" i.val := by
  have el : lout=(original126Execution M left).val := Option.some.inj (le.symm.trans (original126Execution M left).property)
  have er : rout=(candidate14Execution M right).val := Option.some.inj (re.symm.trans (candidate14Execution M right).property)
  rw [el,er]
  exact pair126_same M left right h0 i
#axiomsClean pair126_same_run

theorem pair127_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original127Execution M left).val.mem "vmul_28" i.val=
      (candidate46Execution M right).val.mem "candidate_vmul_14" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 7168))=right.mem "parameter0" ((i.val + 7168)) := by
    have bound : (i.val + 7168)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original127Execution,candidate46Execution]
  rw [dense_at 512 "vmul_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_14" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair127_same

theorem pair127_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original127.surfaceBody left=some lout)
    (re : run (model M) candidate46.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_28" i.val=rout.mem "candidate_vmul_14" i.val := by
  have el : lout=(original127Execution M left).val := Option.some.inj (le.symm.trans (original127Execution M left).property)
  have er : rout=(candidate46Execution M right).val := Option.some.inj (re.symm.trans (candidate46Execution M right).property)
  rw [el,er]
  exact pair127_same M left right h0 i
#axiomsClean pair127_same_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
