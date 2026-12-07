import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages3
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

theorem pair192_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original192Execution M left).val.mem "vmul_43" i.val=
      (candidate117Execution M right).val.mem "candidate_vmul_53" i.val := by
  simp only [original192Execution,candidate117Execution]
  rw [dense_at 512 "vmul_43" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_53" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair192_same

theorem pair192_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original192.surfaceBody left=some lout)
    (re : run (model M) candidate117.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_43" i.val=rout.mem "candidate_vmul_53" i.val := by
  have el : lout=(original192Execution M left).val := Option.some.inj (le.symm.trans (original192Execution M left).property)
  have er : rout=(candidate117Execution M right).val := Option.some.inj (re.symm.trans (candidate117Execution M right).property)
  rw [el,er]
  exact pair192_same M left right  i
#axiomsClean pair192_same_run

theorem pair193_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_43" i.val=right.mem "candidate_vmul_53" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_21" i.val=right.mem "candidate_vto_copy_21" i.val)
    (i : Fin 512) :
    (original193Execution M left).val.mem "vaddcmul_21" i.val=
      (candidate149Execution M right).val.mem "candidate_vaddcmul_21" i.val := by
  have r0 : left.mem "vmul_43" (i.val)=right.mem "candidate_vmul_53" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_21" (i.val)=right.mem "candidate_vto_copy_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original193Execution,candidate149Execution]
  rw [dense_at 512 "vaddcmul_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair193_same

theorem pair193_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original193.surfaceBody left=some lout)
    (re : run (model M) candidate149.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_43" i.val=right.mem "candidate_vmul_53" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_21" i.val=right.mem "candidate_vto_copy_21" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_21" i.val=rout.mem "candidate_vaddcmul_21" i.val := by
  have el : lout=(original193Execution M left).val := Option.some.inj (le.symm.trans (original193Execution M left).property)
  have er : rout=(candidate149Execution M right).val := Option.some.inj (re.symm.trans (candidate149Execution M right).property)
  rw [el,er]
  exact pair193_same M left right h0 h1 i
#axiomsClean pair193_same_run

theorem pair194_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_21" i.val=right.mem "candidate_vaddcmul_21" i.val)
    (i : Fin 512) :
    (original194Execution M left).val.mem "vsqrt_21" i.val=
      (candidate181Execution M right).val.mem "candidate_vsqrt_21" i.val := by
  have r0 : left.mem "vaddcmul_21" (i.val)=right.mem "candidate_vaddcmul_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original194Execution,candidate181Execution]
  rw [dense_at 512 "vsqrt_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair194_same

theorem pair194_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original194.surfaceBody left=some lout)
    (re : run (model M) candidate181.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_21" i.val=right.mem "candidate_vaddcmul_21" i.val)
    (i : Fin 512) : lout.mem "vsqrt_21" i.val=rout.mem "candidate_vsqrt_21" i.val := by
  have el : lout=(original194Execution M left).val := Option.some.inj (le.symm.trans (original194Execution M left).property)
  have er : rout=(candidate181Execution M right).val := Option.some.inj (re.symm.trans (candidate181Execution M right).property)
  rw [el,er]
  exact pair194_same M left right h0 i
#axiomsClean pair194_same_run

theorem pair195_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_21" i.val=right.mem "candidate_vsqrt_21" i.val)
    (i : Fin 512) :
    (original195Execution M left).val.mem "vdiv_21" i.val=
      (candidate213Execution M right).val.mem "candidate_vdiv_21" i.val := by
  have r0 : left.mem "vsqrt_21" (i.val)=right.mem "candidate_vsqrt_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original195Execution,candidate213Execution]
  rw [dense_at 512 "vdiv_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair195_same

theorem pair195_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original195.surfaceBody left=some lout)
    (re : run (model M) candidate213.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_21" i.val=right.mem "candidate_vsqrt_21" i.val)
    (i : Fin 512) : lout.mem "vdiv_21" i.val=rout.mem "candidate_vdiv_21" i.val := by
  have el : lout=(original195Execution M left).val := Option.some.inj (le.symm.trans (original195Execution M left).property)
  have er : rout=(candidate213Execution M right).val := Option.some.inj (re.symm.trans (candidate213Execution M right).property)
  rw [el,er]
  exact pair195_same M left right h0 i
#axiomsClean pair195_same_run

theorem pair196_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_21" i.val=right.mem "candidate_vdiv_21" i.val)
    (i : Fin 512) :
    (original196Execution M left).val.mem "vadd_21" i.val=
      (candidate245Execution M right).val.mem "candidate_vadd_21" i.val := by
  have r0 : left.mem "vdiv_21" (i.val)=right.mem "candidate_vdiv_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original196Execution,candidate245Execution]
  rw [dense_at 512 "vadd_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair196_same

theorem pair196_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original196.surfaceBody left=some lout)
    (re : run (model M) candidate245.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_21" i.val=right.mem "candidate_vdiv_21" i.val)
    (i : Fin 512) : lout.mem "vadd_21" i.val=rout.mem "candidate_vadd_21" i.val := by
  have el : lout=(original196Execution M left).val := Option.some.inj (le.symm.trans (original196Execution M left).property)
  have er : rout=(candidate245Execution M right).val := Option.some.inj (re.symm.trans (candidate245Execution M right).property)
  rw [el,er]
  exact pair196_same M left right h0 i
#axiomsClean pair196_same_run

theorem pair197_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_42" i.val=right.mem "candidate_vmul_21" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_21" i.val=right.mem "candidate_vlerp_21" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_21" i.val=right.mem "candidate_vadd_21" i.val)
    (i : Fin 512) :
    (original197Execution M left).val.mem "vaddcdiv_21" i.val=
      (candidate277Execution M right).val.mem "candidate_vaddcdiv_21" i.val := by
  have r0 : left.mem "vmul_42" (i.val)=right.mem "candidate_vmul_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_21" (i.val)=right.mem "candidate_vlerp_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_21" (i.val)=right.mem "candidate_vadd_21" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original197Execution,candidate277Execution]
  rw [dense_at 512 "vaddcdiv_21" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_21" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair197_same

theorem pair197_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original197.surfaceBody left=some lout)
    (re : run (model M) candidate277.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_42" i.val=right.mem "candidate_vmul_21" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_21" i.val=right.mem "candidate_vlerp_21" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_21" i.val=right.mem "candidate_vadd_21" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_21" i.val=rout.mem "candidate_vaddcdiv_21" i.val := by
  have el : lout=(original197Execution M left).val := Option.some.inj (le.symm.trans (original197Execution M left).property)
  have er : rout=(candidate277Execution M right).val := Option.some.inj (re.symm.trans (candidate277Execution M right).property)
  rw [el,er]
  exact pair197_same M left right h0 h1 h2 i
#axiomsClean pair197_same_run

theorem pair198_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original198Execution M left).val.mem "vto_copy_22" i.val=
      (candidate22Execution M right).val.mem "candidate_vto_copy_22" i.val := by
  have r0 : left.mem "input0" ((i.val + 11264))=right.mem "input0" ((i.val + 11264)) := by
    have bound : (i.val + 11264)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original198Execution,candidate22Execution]
  rw [dense_at 512 "vto_copy_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair198_same

theorem pair198_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original198.surfaceBody left=some lout)
    (re : run (model M) candidate22.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_22" i.val=rout.mem "candidate_vto_copy_22" i.val := by
  have el : lout=(original198Execution M left).val := Option.some.inj (le.symm.trans (original198Execution M left).property)
  have er : rout=(candidate22Execution M right).val := Option.some.inj (re.symm.trans (candidate22Execution M right).property)
  rw [el,er]
  exact pair198_same M left right h0 i
#axiomsClean pair198_same_run

theorem pair199_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original199Execution M left).val.mem "vmul_44" i.val=
      (candidate54Execution M right).val.mem "candidate_vmul_22" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 11264))=right.mem "parameter0" ((i.val + 11264)) := by
    have bound : (i.val + 11264)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original199Execution,candidate54Execution]
  rw [dense_at 512 "vmul_44" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair199_same

theorem pair199_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original199.surfaceBody left=some lout)
    (re : run (model M) candidate54.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_44" i.val=rout.mem "candidate_vmul_22" i.val := by
  have el : lout=(original199Execution M left).val := Option.some.inj (le.symm.trans (original199Execution M left).property)
  have er : rout=(candidate54Execution M right).val := Option.some.inj (re.symm.trans (candidate54Execution M right).property)
  rw [el,er]
  exact pair199_same M left right h0 i
#axiomsClean pair199_same_run

theorem pair200_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_22" i.val=right.mem "candidate_vto_copy_22" i.val)
    (i : Fin 512) :
    (original200Execution M left).val.mem "vlerp_22" i.val=
      (candidate86Execution M right).val.mem "candidate_vlerp_22" i.val := by
  have r0 : left.mem "vto_copy_22" (i.val)=right.mem "candidate_vto_copy_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original200Execution,candidate86Execution]
  rw [dense_at 512 "vlerp_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair200_same

theorem pair200_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original200.surfaceBody left=some lout)
    (re : run (model M) candidate86.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_22" i.val=right.mem "candidate_vto_copy_22" i.val)
    (i : Fin 512) : lout.mem "vlerp_22" i.val=rout.mem "candidate_vlerp_22" i.val := by
  have el : lout=(original200Execution M left).val := Option.some.inj (le.symm.trans (original200Execution M left).property)
  have er : rout=(candidate86Execution M right).val := Option.some.inj (re.symm.trans (candidate86Execution M right).property)
  rw [el,er]
  exact pair200_same M left right h0 i
#axiomsClean pair200_same_run

theorem pair201_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original201Execution M left).val.mem "vmul_45" i.val=
      (candidate118Execution M right).val.mem "candidate_vmul_54" i.val := by
  simp only [original201Execution,candidate118Execution]
  rw [dense_at 512 "vmul_45" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_54" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair201_same

theorem pair201_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original201.surfaceBody left=some lout)
    (re : run (model M) candidate118.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_45" i.val=rout.mem "candidate_vmul_54" i.val := by
  have el : lout=(original201Execution M left).val := Option.some.inj (le.symm.trans (original201Execution M left).property)
  have er : rout=(candidate118Execution M right).val := Option.some.inj (re.symm.trans (candidate118Execution M right).property)
  rw [el,er]
  exact pair201_same M left right  i
#axiomsClean pair201_same_run

theorem pair202_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_45" i.val=right.mem "candidate_vmul_54" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_22" i.val=right.mem "candidate_vto_copy_22" i.val)
    (i : Fin 512) :
    (original202Execution M left).val.mem "vaddcmul_22" i.val=
      (candidate150Execution M right).val.mem "candidate_vaddcmul_22" i.val := by
  have r0 : left.mem "vmul_45" (i.val)=right.mem "candidate_vmul_54" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_22" (i.val)=right.mem "candidate_vto_copy_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original202Execution,candidate150Execution]
  rw [dense_at 512 "vaddcmul_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair202_same

theorem pair202_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original202.surfaceBody left=some lout)
    (re : run (model M) candidate150.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_45" i.val=right.mem "candidate_vmul_54" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_22" i.val=right.mem "candidate_vto_copy_22" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_22" i.val=rout.mem "candidate_vaddcmul_22" i.val := by
  have el : lout=(original202Execution M left).val := Option.some.inj (le.symm.trans (original202Execution M left).property)
  have er : rout=(candidate150Execution M right).val := Option.some.inj (re.symm.trans (candidate150Execution M right).property)
  rw [el,er]
  exact pair202_same M left right h0 h1 i
#axiomsClean pair202_same_run

theorem pair203_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_22" i.val=right.mem "candidate_vaddcmul_22" i.val)
    (i : Fin 512) :
    (original203Execution M left).val.mem "vsqrt_22" i.val=
      (candidate182Execution M right).val.mem "candidate_vsqrt_22" i.val := by
  have r0 : left.mem "vaddcmul_22" (i.val)=right.mem "candidate_vaddcmul_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original203Execution,candidate182Execution]
  rw [dense_at 512 "vsqrt_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair203_same

theorem pair203_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original203.surfaceBody left=some lout)
    (re : run (model M) candidate182.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_22" i.val=right.mem "candidate_vaddcmul_22" i.val)
    (i : Fin 512) : lout.mem "vsqrt_22" i.val=rout.mem "candidate_vsqrt_22" i.val := by
  have el : lout=(original203Execution M left).val := Option.some.inj (le.symm.trans (original203Execution M left).property)
  have er : rout=(candidate182Execution M right).val := Option.some.inj (re.symm.trans (candidate182Execution M right).property)
  rw [el,er]
  exact pair203_same M left right h0 i
#axiomsClean pair203_same_run

theorem pair204_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_22" i.val=right.mem "candidate_vsqrt_22" i.val)
    (i : Fin 512) :
    (original204Execution M left).val.mem "vdiv_22" i.val=
      (candidate214Execution M right).val.mem "candidate_vdiv_22" i.val := by
  have r0 : left.mem "vsqrt_22" (i.val)=right.mem "candidate_vsqrt_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original204Execution,candidate214Execution]
  rw [dense_at 512 "vdiv_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair204_same

theorem pair204_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original204.surfaceBody left=some lout)
    (re : run (model M) candidate214.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_22" i.val=right.mem "candidate_vsqrt_22" i.val)
    (i : Fin 512) : lout.mem "vdiv_22" i.val=rout.mem "candidate_vdiv_22" i.val := by
  have el : lout=(original204Execution M left).val := Option.some.inj (le.symm.trans (original204Execution M left).property)
  have er : rout=(candidate214Execution M right).val := Option.some.inj (re.symm.trans (candidate214Execution M right).property)
  rw [el,er]
  exact pair204_same M left right h0 i
#axiomsClean pair204_same_run

theorem pair205_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_22" i.val=right.mem "candidate_vdiv_22" i.val)
    (i : Fin 512) :
    (original205Execution M left).val.mem "vadd_22" i.val=
      (candidate246Execution M right).val.mem "candidate_vadd_22" i.val := by
  have r0 : left.mem "vdiv_22" (i.val)=right.mem "candidate_vdiv_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original205Execution,candidate246Execution]
  rw [dense_at 512 "vadd_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair205_same

theorem pair205_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original205.surfaceBody left=some lout)
    (re : run (model M) candidate246.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_22" i.val=right.mem "candidate_vdiv_22" i.val)
    (i : Fin 512) : lout.mem "vadd_22" i.val=rout.mem "candidate_vadd_22" i.val := by
  have el : lout=(original205Execution M left).val := Option.some.inj (le.symm.trans (original205Execution M left).property)
  have er : rout=(candidate246Execution M right).val := Option.some.inj (re.symm.trans (candidate246Execution M right).property)
  rw [el,er]
  exact pair205_same M left right h0 i
#axiomsClean pair205_same_run

theorem pair206_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_44" i.val=right.mem "candidate_vmul_22" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_22" i.val=right.mem "candidate_vlerp_22" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_22" i.val=right.mem "candidate_vadd_22" i.val)
    (i : Fin 512) :
    (original206Execution M left).val.mem "vaddcdiv_22" i.val=
      (candidate278Execution M right).val.mem "candidate_vaddcdiv_22" i.val := by
  have r0 : left.mem "vmul_44" (i.val)=right.mem "candidate_vmul_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_22" (i.val)=right.mem "candidate_vlerp_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_22" (i.val)=right.mem "candidate_vadd_22" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original206Execution,candidate278Execution]
  rw [dense_at 512 "vaddcdiv_22" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_22" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair206_same

theorem pair206_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original206.surfaceBody left=some lout)
    (re : run (model M) candidate278.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_44" i.val=right.mem "candidate_vmul_22" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_22" i.val=right.mem "candidate_vlerp_22" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_22" i.val=right.mem "candidate_vadd_22" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_22" i.val=rout.mem "candidate_vaddcdiv_22" i.val := by
  have el : lout=(original206Execution M left).val := Option.some.inj (le.symm.trans (original206Execution M left).property)
  have er : rout=(candidate278Execution M right).val := Option.some.inj (re.symm.trans (candidate278Execution M right).property)
  rw [el,er]
  exact pair206_same M left right h0 h1 h2 i
#axiomsClean pair206_same_run

theorem pair207_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original207Execution M left).val.mem "vto_copy_23" i.val=
      (candidate23Execution M right).val.mem "candidate_vto_copy_23" i.val := by
  have r0 : left.mem "input0" ((i.val + 11776))=right.mem "input0" ((i.val + 11776)) := by
    have bound : (i.val + 11776)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original207Execution,candidate23Execution]
  rw [dense_at 512 "vto_copy_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair207_same

theorem pair207_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original207.surfaceBody left=some lout)
    (re : run (model M) candidate23.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_23" i.val=rout.mem "candidate_vto_copy_23" i.val := by
  have el : lout=(original207Execution M left).val := Option.some.inj (le.symm.trans (original207Execution M left).property)
  have er : rout=(candidate23Execution M right).val := Option.some.inj (re.symm.trans (candidate23Execution M right).property)
  rw [el,er]
  exact pair207_same M left right h0 i
#axiomsClean pair207_same_run

theorem pair208_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original208Execution M left).val.mem "vmul_46" i.val=
      (candidate55Execution M right).val.mem "candidate_vmul_23" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 11776))=right.mem "parameter0" ((i.val + 11776)) := by
    have bound : (i.val + 11776)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original208Execution,candidate55Execution]
  rw [dense_at 512 "vmul_46" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair208_same

theorem pair208_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original208.surfaceBody left=some lout)
    (re : run (model M) candidate55.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_46" i.val=rout.mem "candidate_vmul_23" i.val := by
  have el : lout=(original208Execution M left).val := Option.some.inj (le.symm.trans (original208Execution M left).property)
  have er : rout=(candidate55Execution M right).val := Option.some.inj (re.symm.trans (candidate55Execution M right).property)
  rw [el,er]
  exact pair208_same M left right h0 i
#axiomsClean pair208_same_run

theorem pair209_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_23" i.val=right.mem "candidate_vto_copy_23" i.val)
    (i : Fin 512) :
    (original209Execution M left).val.mem "vlerp_23" i.val=
      (candidate87Execution M right).val.mem "candidate_vlerp_23" i.val := by
  have r0 : left.mem "vto_copy_23" (i.val)=right.mem "candidate_vto_copy_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original209Execution,candidate87Execution]
  rw [dense_at 512 "vlerp_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair209_same

theorem pair209_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original209.surfaceBody left=some lout)
    (re : run (model M) candidate87.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_23" i.val=right.mem "candidate_vto_copy_23" i.val)
    (i : Fin 512) : lout.mem "vlerp_23" i.val=rout.mem "candidate_vlerp_23" i.val := by
  have el : lout=(original209Execution M left).val := Option.some.inj (le.symm.trans (original209Execution M left).property)
  have er : rout=(candidate87Execution M right).val := Option.some.inj (re.symm.trans (candidate87Execution M right).property)
  rw [el,er]
  exact pair209_same M left right h0 i
#axiomsClean pair209_same_run

theorem pair210_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original210Execution M left).val.mem "vmul_47" i.val=
      (candidate119Execution M right).val.mem "candidate_vmul_55" i.val := by
  simp only [original210Execution,candidate119Execution]
  rw [dense_at 512 "vmul_47" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_55" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair210_same

theorem pair210_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original210.surfaceBody left=some lout)
    (re : run (model M) candidate119.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_47" i.val=rout.mem "candidate_vmul_55" i.val := by
  have el : lout=(original210Execution M left).val := Option.some.inj (le.symm.trans (original210Execution M left).property)
  have er : rout=(candidate119Execution M right).val := Option.some.inj (re.symm.trans (candidate119Execution M right).property)
  rw [el,er]
  exact pair210_same M left right  i
#axiomsClean pair210_same_run

theorem pair211_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_47" i.val=right.mem "candidate_vmul_55" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_23" i.val=right.mem "candidate_vto_copy_23" i.val)
    (i : Fin 512) :
    (original211Execution M left).val.mem "vaddcmul_23" i.val=
      (candidate151Execution M right).val.mem "candidate_vaddcmul_23" i.val := by
  have r0 : left.mem "vmul_47" (i.val)=right.mem "candidate_vmul_55" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_23" (i.val)=right.mem "candidate_vto_copy_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original211Execution,candidate151Execution]
  rw [dense_at 512 "vaddcmul_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair211_same

theorem pair211_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original211.surfaceBody left=some lout)
    (re : run (model M) candidate151.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_47" i.val=right.mem "candidate_vmul_55" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_23" i.val=right.mem "candidate_vto_copy_23" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_23" i.val=rout.mem "candidate_vaddcmul_23" i.val := by
  have el : lout=(original211Execution M left).val := Option.some.inj (le.symm.trans (original211Execution M left).property)
  have er : rout=(candidate151Execution M right).val := Option.some.inj (re.symm.trans (candidate151Execution M right).property)
  rw [el,er]
  exact pair211_same M left right h0 h1 i
#axiomsClean pair211_same_run

theorem pair212_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_23" i.val=right.mem "candidate_vaddcmul_23" i.val)
    (i : Fin 512) :
    (original212Execution M left).val.mem "vsqrt_23" i.val=
      (candidate183Execution M right).val.mem "candidate_vsqrt_23" i.val := by
  have r0 : left.mem "vaddcmul_23" (i.val)=right.mem "candidate_vaddcmul_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original212Execution,candidate183Execution]
  rw [dense_at 512 "vsqrt_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair212_same

theorem pair212_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original212.surfaceBody left=some lout)
    (re : run (model M) candidate183.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_23" i.val=right.mem "candidate_vaddcmul_23" i.val)
    (i : Fin 512) : lout.mem "vsqrt_23" i.val=rout.mem "candidate_vsqrt_23" i.val := by
  have el : lout=(original212Execution M left).val := Option.some.inj (le.symm.trans (original212Execution M left).property)
  have er : rout=(candidate183Execution M right).val := Option.some.inj (re.symm.trans (candidate183Execution M right).property)
  rw [el,er]
  exact pair212_same M left right h0 i
#axiomsClean pair212_same_run

theorem pair213_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_23" i.val=right.mem "candidate_vsqrt_23" i.val)
    (i : Fin 512) :
    (original213Execution M left).val.mem "vdiv_23" i.val=
      (candidate215Execution M right).val.mem "candidate_vdiv_23" i.val := by
  have r0 : left.mem "vsqrt_23" (i.val)=right.mem "candidate_vsqrt_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original213Execution,candidate215Execution]
  rw [dense_at 512 "vdiv_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair213_same

theorem pair213_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original213.surfaceBody left=some lout)
    (re : run (model M) candidate215.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_23" i.val=right.mem "candidate_vsqrt_23" i.val)
    (i : Fin 512) : lout.mem "vdiv_23" i.val=rout.mem "candidate_vdiv_23" i.val := by
  have el : lout=(original213Execution M left).val := Option.some.inj (le.symm.trans (original213Execution M left).property)
  have er : rout=(candidate215Execution M right).val := Option.some.inj (re.symm.trans (candidate215Execution M right).property)
  rw [el,er]
  exact pair213_same M left right h0 i
#axiomsClean pair213_same_run

theorem pair214_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_23" i.val=right.mem "candidate_vdiv_23" i.val)
    (i : Fin 512) :
    (original214Execution M left).val.mem "vadd_23" i.val=
      (candidate247Execution M right).val.mem "candidate_vadd_23" i.val := by
  have r0 : left.mem "vdiv_23" (i.val)=right.mem "candidate_vdiv_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original214Execution,candidate247Execution]
  rw [dense_at 512 "vadd_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair214_same

theorem pair214_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original214.surfaceBody left=some lout)
    (re : run (model M) candidate247.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_23" i.val=right.mem "candidate_vdiv_23" i.val)
    (i : Fin 512) : lout.mem "vadd_23" i.val=rout.mem "candidate_vadd_23" i.val := by
  have el : lout=(original214Execution M left).val := Option.some.inj (le.symm.trans (original214Execution M left).property)
  have er : rout=(candidate247Execution M right).val := Option.some.inj (re.symm.trans (candidate247Execution M right).property)
  rw [el,er]
  exact pair214_same M left right h0 i
#axiomsClean pair214_same_run

theorem pair215_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_46" i.val=right.mem "candidate_vmul_23" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_23" i.val=right.mem "candidate_vlerp_23" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_23" i.val=right.mem "candidate_vadd_23" i.val)
    (i : Fin 512) :
    (original215Execution M left).val.mem "vaddcdiv_23" i.val=
      (candidate279Execution M right).val.mem "candidate_vaddcdiv_23" i.val := by
  have r0 : left.mem "vmul_46" (i.val)=right.mem "candidate_vmul_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_23" (i.val)=right.mem "candidate_vlerp_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_23" (i.val)=right.mem "candidate_vadd_23" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original215Execution,candidate279Execution]
  rw [dense_at 512 "vaddcdiv_23" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_23" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair215_same

theorem pair215_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original215.surfaceBody left=some lout)
    (re : run (model M) candidate279.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_46" i.val=right.mem "candidate_vmul_23" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_23" i.val=right.mem "candidate_vlerp_23" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_23" i.val=right.mem "candidate_vadd_23" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_23" i.val=rout.mem "candidate_vaddcdiv_23" i.val := by
  have el : lout=(original215Execution M left).val := Option.some.inj (le.symm.trans (original215Execution M left).property)
  have er : rout=(candidate279Execution M right).val := Option.some.inj (re.symm.trans (candidate279Execution M right).property)
  rw [el,er]
  exact pair215_same M left right h0 h1 h2 i
#axiomsClean pair215_same_run

theorem pair216_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original216Execution M left).val.mem "vto_copy_24" i.val=
      (candidate24Execution M right).val.mem "candidate_vto_copy_24" i.val := by
  have r0 : left.mem "input0" ((i.val + 12288))=right.mem "input0" ((i.val + 12288)) := by
    have bound : (i.val + 12288)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original216Execution,candidate24Execution]
  rw [dense_at 512 "vto_copy_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair216_same

theorem pair216_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original216.surfaceBody left=some lout)
    (re : run (model M) candidate24.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_24" i.val=rout.mem "candidate_vto_copy_24" i.val := by
  have el : lout=(original216Execution M left).val := Option.some.inj (le.symm.trans (original216Execution M left).property)
  have er : rout=(candidate24Execution M right).val := Option.some.inj (re.symm.trans (candidate24Execution M right).property)
  rw [el,er]
  exact pair216_same M left right h0 i
#axiomsClean pair216_same_run

theorem pair217_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original217Execution M left).val.mem "vmul_48" i.val=
      (candidate56Execution M right).val.mem "candidate_vmul_24" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 12288))=right.mem "parameter0" ((i.val + 12288)) := by
    have bound : (i.val + 12288)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original217Execution,candidate56Execution]
  rw [dense_at 512 "vmul_48" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair217_same

theorem pair217_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original217.surfaceBody left=some lout)
    (re : run (model M) candidate56.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_48" i.val=rout.mem "candidate_vmul_24" i.val := by
  have el : lout=(original217Execution M left).val := Option.some.inj (le.symm.trans (original217Execution M left).property)
  have er : rout=(candidate56Execution M right).val := Option.some.inj (re.symm.trans (candidate56Execution M right).property)
  rw [el,er]
  exact pair217_same M left right h0 i
#axiomsClean pair217_same_run

theorem pair218_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_24" i.val=right.mem "candidate_vto_copy_24" i.val)
    (i : Fin 512) :
    (original218Execution M left).val.mem "vlerp_24" i.val=
      (candidate88Execution M right).val.mem "candidate_vlerp_24" i.val := by
  have r0 : left.mem "vto_copy_24" (i.val)=right.mem "candidate_vto_copy_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original218Execution,candidate88Execution]
  rw [dense_at 512 "vlerp_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair218_same

theorem pair218_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original218.surfaceBody left=some lout)
    (re : run (model M) candidate88.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_24" i.val=right.mem "candidate_vto_copy_24" i.val)
    (i : Fin 512) : lout.mem "vlerp_24" i.val=rout.mem "candidate_vlerp_24" i.val := by
  have el : lout=(original218Execution M left).val := Option.some.inj (le.symm.trans (original218Execution M left).property)
  have er : rout=(candidate88Execution M right).val := Option.some.inj (re.symm.trans (candidate88Execution M right).property)
  rw [el,er]
  exact pair218_same M left right h0 i
#axiomsClean pair218_same_run

theorem pair219_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original219Execution M left).val.mem "vmul_49" i.val=
      (candidate120Execution M right).val.mem "candidate_vmul_56" i.val := by
  simp only [original219Execution,candidate120Execution]
  rw [dense_at 512 "vmul_49" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_56" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair219_same

theorem pair219_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original219.surfaceBody left=some lout)
    (re : run (model M) candidate120.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_49" i.val=rout.mem "candidate_vmul_56" i.val := by
  have el : lout=(original219Execution M left).val := Option.some.inj (le.symm.trans (original219Execution M left).property)
  have er : rout=(candidate120Execution M right).val := Option.some.inj (re.symm.trans (candidate120Execution M right).property)
  rw [el,er]
  exact pair219_same M left right  i
#axiomsClean pair219_same_run

theorem pair220_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_49" i.val=right.mem "candidate_vmul_56" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_24" i.val=right.mem "candidate_vto_copy_24" i.val)
    (i : Fin 512) :
    (original220Execution M left).val.mem "vaddcmul_24" i.val=
      (candidate152Execution M right).val.mem "candidate_vaddcmul_24" i.val := by
  have r0 : left.mem "vmul_49" (i.val)=right.mem "candidate_vmul_56" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_24" (i.val)=right.mem "candidate_vto_copy_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original220Execution,candidate152Execution]
  rw [dense_at 512 "vaddcmul_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair220_same

theorem pair220_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original220.surfaceBody left=some lout)
    (re : run (model M) candidate152.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_49" i.val=right.mem "candidate_vmul_56" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_24" i.val=right.mem "candidate_vto_copy_24" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_24" i.val=rout.mem "candidate_vaddcmul_24" i.val := by
  have el : lout=(original220Execution M left).val := Option.some.inj (le.symm.trans (original220Execution M left).property)
  have er : rout=(candidate152Execution M right).val := Option.some.inj (re.symm.trans (candidate152Execution M right).property)
  rw [el,er]
  exact pair220_same M left right h0 h1 i
#axiomsClean pair220_same_run

theorem pair221_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_24" i.val=right.mem "candidate_vaddcmul_24" i.val)
    (i : Fin 512) :
    (original221Execution M left).val.mem "vsqrt_24" i.val=
      (candidate184Execution M right).val.mem "candidate_vsqrt_24" i.val := by
  have r0 : left.mem "vaddcmul_24" (i.val)=right.mem "candidate_vaddcmul_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original221Execution,candidate184Execution]
  rw [dense_at 512 "vsqrt_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair221_same

theorem pair221_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original221.surfaceBody left=some lout)
    (re : run (model M) candidate184.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_24" i.val=right.mem "candidate_vaddcmul_24" i.val)
    (i : Fin 512) : lout.mem "vsqrt_24" i.val=rout.mem "candidate_vsqrt_24" i.val := by
  have el : lout=(original221Execution M left).val := Option.some.inj (le.symm.trans (original221Execution M left).property)
  have er : rout=(candidate184Execution M right).val := Option.some.inj (re.symm.trans (candidate184Execution M right).property)
  rw [el,er]
  exact pair221_same M left right h0 i
#axiomsClean pair221_same_run

theorem pair222_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_24" i.val=right.mem "candidate_vsqrt_24" i.val)
    (i : Fin 512) :
    (original222Execution M left).val.mem "vdiv_24" i.val=
      (candidate216Execution M right).val.mem "candidate_vdiv_24" i.val := by
  have r0 : left.mem "vsqrt_24" (i.val)=right.mem "candidate_vsqrt_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original222Execution,candidate216Execution]
  rw [dense_at 512 "vdiv_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair222_same

theorem pair222_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original222.surfaceBody left=some lout)
    (re : run (model M) candidate216.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_24" i.val=right.mem "candidate_vsqrt_24" i.val)
    (i : Fin 512) : lout.mem "vdiv_24" i.val=rout.mem "candidate_vdiv_24" i.val := by
  have el : lout=(original222Execution M left).val := Option.some.inj (le.symm.trans (original222Execution M left).property)
  have er : rout=(candidate216Execution M right).val := Option.some.inj (re.symm.trans (candidate216Execution M right).property)
  rw [el,er]
  exact pair222_same M left right h0 i
#axiomsClean pair222_same_run

theorem pair223_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_24" i.val=right.mem "candidate_vdiv_24" i.val)
    (i : Fin 512) :
    (original223Execution M left).val.mem "vadd_24" i.val=
      (candidate248Execution M right).val.mem "candidate_vadd_24" i.val := by
  have r0 : left.mem "vdiv_24" (i.val)=right.mem "candidate_vdiv_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original223Execution,candidate248Execution]
  rw [dense_at 512 "vadd_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair223_same

theorem pair223_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original223.surfaceBody left=some lout)
    (re : run (model M) candidate248.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_24" i.val=right.mem "candidate_vdiv_24" i.val)
    (i : Fin 512) : lout.mem "vadd_24" i.val=rout.mem "candidate_vadd_24" i.val := by
  have el : lout=(original223Execution M left).val := Option.some.inj (le.symm.trans (original223Execution M left).property)
  have er : rout=(candidate248Execution M right).val := Option.some.inj (re.symm.trans (candidate248Execution M right).property)
  rw [el,er]
  exact pair223_same M left right h0 i
#axiomsClean pair223_same_run

theorem pair224_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_48" i.val=right.mem "candidate_vmul_24" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_24" i.val=right.mem "candidate_vlerp_24" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_24" i.val=right.mem "candidate_vadd_24" i.val)
    (i : Fin 512) :
    (original224Execution M left).val.mem "vaddcdiv_24" i.val=
      (candidate280Execution M right).val.mem "candidate_vaddcdiv_24" i.val := by
  have r0 : left.mem "vmul_48" (i.val)=right.mem "candidate_vmul_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_24" (i.val)=right.mem "candidate_vlerp_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_24" (i.val)=right.mem "candidate_vadd_24" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original224Execution,candidate280Execution]
  rw [dense_at 512 "vaddcdiv_24" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_24" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair224_same

theorem pair224_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original224.surfaceBody left=some lout)
    (re : run (model M) candidate280.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_48" i.val=right.mem "candidate_vmul_24" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_24" i.val=right.mem "candidate_vlerp_24" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_24" i.val=right.mem "candidate_vadd_24" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_24" i.val=rout.mem "candidate_vaddcdiv_24" i.val := by
  have el : lout=(original224Execution M left).val := Option.some.inj (le.symm.trans (original224Execution M left).property)
  have er : rout=(candidate280Execution M right).val := Option.some.inj (re.symm.trans (candidate280Execution M right).property)
  rw [el,er]
  exact pair224_same M left right h0 h1 h2 i
#axiomsClean pair224_same_run

theorem pair225_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original225Execution M left).val.mem "vto_copy_25" i.val=
      (candidate25Execution M right).val.mem "candidate_vto_copy_25" i.val := by
  have r0 : left.mem "input0" ((i.val + 12800))=right.mem "input0" ((i.val + 12800)) := by
    have bound : (i.val + 12800)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original225Execution,candidate25Execution]
  rw [dense_at 512 "vto_copy_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair225_same

theorem pair225_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original225.surfaceBody left=some lout)
    (re : run (model M) candidate25.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_25" i.val=rout.mem "candidate_vto_copy_25" i.val := by
  have el : lout=(original225Execution M left).val := Option.some.inj (le.symm.trans (original225Execution M left).property)
  have er : rout=(candidate25Execution M right).val := Option.some.inj (re.symm.trans (candidate25Execution M right).property)
  rw [el,er]
  exact pair225_same M left right h0 i
#axiomsClean pair225_same_run

theorem pair226_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original226Execution M left).val.mem "vmul_50" i.val=
      (candidate57Execution M right).val.mem "candidate_vmul_25" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 12800))=right.mem "parameter0" ((i.val + 12800)) := by
    have bound : (i.val + 12800)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original226Execution,candidate57Execution]
  rw [dense_at 512 "vmul_50" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair226_same

theorem pair226_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original226.surfaceBody left=some lout)
    (re : run (model M) candidate57.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_50" i.val=rout.mem "candidate_vmul_25" i.val := by
  have el : lout=(original226Execution M left).val := Option.some.inj (le.symm.trans (original226Execution M left).property)
  have er : rout=(candidate57Execution M right).val := Option.some.inj (re.symm.trans (candidate57Execution M right).property)
  rw [el,er]
  exact pair226_same M left right h0 i
#axiomsClean pair226_same_run

theorem pair227_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_25" i.val=right.mem "candidate_vto_copy_25" i.val)
    (i : Fin 512) :
    (original227Execution M left).val.mem "vlerp_25" i.val=
      (candidate89Execution M right).val.mem "candidate_vlerp_25" i.val := by
  have r0 : left.mem "vto_copy_25" (i.val)=right.mem "candidate_vto_copy_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original227Execution,candidate89Execution]
  rw [dense_at 512 "vlerp_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair227_same

theorem pair227_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original227.surfaceBody left=some lout)
    (re : run (model M) candidate89.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_25" i.val=right.mem "candidate_vto_copy_25" i.val)
    (i : Fin 512) : lout.mem "vlerp_25" i.val=rout.mem "candidate_vlerp_25" i.val := by
  have el : lout=(original227Execution M left).val := Option.some.inj (le.symm.trans (original227Execution M left).property)
  have er : rout=(candidate89Execution M right).val := Option.some.inj (re.symm.trans (candidate89Execution M right).property)
  rw [el,er]
  exact pair227_same M left right h0 i
#axiomsClean pair227_same_run

theorem pair228_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original228Execution M left).val.mem "vmul_51" i.val=
      (candidate121Execution M right).val.mem "candidate_vmul_57" i.val := by
  simp only [original228Execution,candidate121Execution]
  rw [dense_at 512 "vmul_51" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_57" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair228_same

theorem pair228_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original228.surfaceBody left=some lout)
    (re : run (model M) candidate121.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_51" i.val=rout.mem "candidate_vmul_57" i.val := by
  have el : lout=(original228Execution M left).val := Option.some.inj (le.symm.trans (original228Execution M left).property)
  have er : rout=(candidate121Execution M right).val := Option.some.inj (re.symm.trans (candidate121Execution M right).property)
  rw [el,er]
  exact pair228_same M left right  i
#axiomsClean pair228_same_run

theorem pair229_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_51" i.val=right.mem "candidate_vmul_57" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_25" i.val=right.mem "candidate_vto_copy_25" i.val)
    (i : Fin 512) :
    (original229Execution M left).val.mem "vaddcmul_25" i.val=
      (candidate153Execution M right).val.mem "candidate_vaddcmul_25" i.val := by
  have r0 : left.mem "vmul_51" (i.val)=right.mem "candidate_vmul_57" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_25" (i.val)=right.mem "candidate_vto_copy_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original229Execution,candidate153Execution]
  rw [dense_at 512 "vaddcmul_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair229_same

theorem pair229_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original229.surfaceBody left=some lout)
    (re : run (model M) candidate153.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_51" i.val=right.mem "candidate_vmul_57" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_25" i.val=right.mem "candidate_vto_copy_25" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_25" i.val=rout.mem "candidate_vaddcmul_25" i.val := by
  have el : lout=(original229Execution M left).val := Option.some.inj (le.symm.trans (original229Execution M left).property)
  have er : rout=(candidate153Execution M right).val := Option.some.inj (re.symm.trans (candidate153Execution M right).property)
  rw [el,er]
  exact pair229_same M left right h0 h1 i
#axiomsClean pair229_same_run

theorem pair230_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_25" i.val=right.mem "candidate_vaddcmul_25" i.val)
    (i : Fin 512) :
    (original230Execution M left).val.mem "vsqrt_25" i.val=
      (candidate185Execution M right).val.mem "candidate_vsqrt_25" i.val := by
  have r0 : left.mem "vaddcmul_25" (i.val)=right.mem "candidate_vaddcmul_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original230Execution,candidate185Execution]
  rw [dense_at 512 "vsqrt_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair230_same

theorem pair230_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original230.surfaceBody left=some lout)
    (re : run (model M) candidate185.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_25" i.val=right.mem "candidate_vaddcmul_25" i.val)
    (i : Fin 512) : lout.mem "vsqrt_25" i.val=rout.mem "candidate_vsqrt_25" i.val := by
  have el : lout=(original230Execution M left).val := Option.some.inj (le.symm.trans (original230Execution M left).property)
  have er : rout=(candidate185Execution M right).val := Option.some.inj (re.symm.trans (candidate185Execution M right).property)
  rw [el,er]
  exact pair230_same M left right h0 i
#axiomsClean pair230_same_run

theorem pair231_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_25" i.val=right.mem "candidate_vsqrt_25" i.val)
    (i : Fin 512) :
    (original231Execution M left).val.mem "vdiv_25" i.val=
      (candidate217Execution M right).val.mem "candidate_vdiv_25" i.val := by
  have r0 : left.mem "vsqrt_25" (i.val)=right.mem "candidate_vsqrt_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original231Execution,candidate217Execution]
  rw [dense_at 512 "vdiv_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair231_same

theorem pair231_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original231.surfaceBody left=some lout)
    (re : run (model M) candidate217.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_25" i.val=right.mem "candidate_vsqrt_25" i.val)
    (i : Fin 512) : lout.mem "vdiv_25" i.val=rout.mem "candidate_vdiv_25" i.val := by
  have el : lout=(original231Execution M left).val := Option.some.inj (le.symm.trans (original231Execution M left).property)
  have er : rout=(candidate217Execution M right).val := Option.some.inj (re.symm.trans (candidate217Execution M right).property)
  rw [el,er]
  exact pair231_same M left right h0 i
#axiomsClean pair231_same_run

theorem pair232_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_25" i.val=right.mem "candidate_vdiv_25" i.val)
    (i : Fin 512) :
    (original232Execution M left).val.mem "vadd_25" i.val=
      (candidate249Execution M right).val.mem "candidate_vadd_25" i.val := by
  have r0 : left.mem "vdiv_25" (i.val)=right.mem "candidate_vdiv_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original232Execution,candidate249Execution]
  rw [dense_at 512 "vadd_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair232_same

theorem pair232_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original232.surfaceBody left=some lout)
    (re : run (model M) candidate249.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_25" i.val=right.mem "candidate_vdiv_25" i.val)
    (i : Fin 512) : lout.mem "vadd_25" i.val=rout.mem "candidate_vadd_25" i.val := by
  have el : lout=(original232Execution M left).val := Option.some.inj (le.symm.trans (original232Execution M left).property)
  have er : rout=(candidate249Execution M right).val := Option.some.inj (re.symm.trans (candidate249Execution M right).property)
  rw [el,er]
  exact pair232_same M left right h0 i
#axiomsClean pair232_same_run

theorem pair233_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_50" i.val=right.mem "candidate_vmul_25" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_25" i.val=right.mem "candidate_vlerp_25" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_25" i.val=right.mem "candidate_vadd_25" i.val)
    (i : Fin 512) :
    (original233Execution M left).val.mem "vaddcdiv_25" i.val=
      (candidate281Execution M right).val.mem "candidate_vaddcdiv_25" i.val := by
  have r0 : left.mem "vmul_50" (i.val)=right.mem "candidate_vmul_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_25" (i.val)=right.mem "candidate_vlerp_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_25" (i.val)=right.mem "candidate_vadd_25" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original233Execution,candidate281Execution]
  rw [dense_at 512 "vaddcdiv_25" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_25" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair233_same

theorem pair233_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original233.surfaceBody left=some lout)
    (re : run (model M) candidate281.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_50" i.val=right.mem "candidate_vmul_25" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_25" i.val=right.mem "candidate_vlerp_25" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_25" i.val=right.mem "candidate_vadd_25" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_25" i.val=rout.mem "candidate_vaddcdiv_25" i.val := by
  have el : lout=(original233Execution M left).val := Option.some.inj (le.symm.trans (original233Execution M left).property)
  have er : rout=(candidate281Execution M right).val := Option.some.inj (re.symm.trans (candidate281Execution M right).property)
  rw [el,er]
  exact pair233_same M left right h0 h1 h2 i
#axiomsClean pair233_same_run

theorem pair234_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original234Execution M left).val.mem "vto_copy_26" i.val=
      (candidate26Execution M right).val.mem "candidate_vto_copy_26" i.val := by
  have r0 : left.mem "input0" ((i.val + 13312))=right.mem "input0" ((i.val + 13312)) := by
    have bound : (i.val + 13312)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original234Execution,candidate26Execution]
  rw [dense_at 512 "vto_copy_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair234_same

theorem pair234_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original234.surfaceBody left=some lout)
    (re : run (model M) candidate26.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_26" i.val=rout.mem "candidate_vto_copy_26" i.val := by
  have el : lout=(original234Execution M left).val := Option.some.inj (le.symm.trans (original234Execution M left).property)
  have er : rout=(candidate26Execution M right).val := Option.some.inj (re.symm.trans (candidate26Execution M right).property)
  rw [el,er]
  exact pair234_same M left right h0 i
#axiomsClean pair234_same_run

theorem pair235_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original235Execution M left).val.mem "vmul_52" i.val=
      (candidate58Execution M right).val.mem "candidate_vmul_26" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 13312))=right.mem "parameter0" ((i.val + 13312)) := by
    have bound : (i.val + 13312)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original235Execution,candidate58Execution]
  rw [dense_at 512 "vmul_52" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair235_same

theorem pair235_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original235.surfaceBody left=some lout)
    (re : run (model M) candidate58.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_52" i.val=rout.mem "candidate_vmul_26" i.val := by
  have el : lout=(original235Execution M left).val := Option.some.inj (le.symm.trans (original235Execution M left).property)
  have er : rout=(candidate58Execution M right).val := Option.some.inj (re.symm.trans (candidate58Execution M right).property)
  rw [el,er]
  exact pair235_same M left right h0 i
#axiomsClean pair235_same_run

theorem pair236_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_26" i.val=right.mem "candidate_vto_copy_26" i.val)
    (i : Fin 512) :
    (original236Execution M left).val.mem "vlerp_26" i.val=
      (candidate90Execution M right).val.mem "candidate_vlerp_26" i.val := by
  have r0 : left.mem "vto_copy_26" (i.val)=right.mem "candidate_vto_copy_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original236Execution,candidate90Execution]
  rw [dense_at 512 "vlerp_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair236_same

theorem pair236_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original236.surfaceBody left=some lout)
    (re : run (model M) candidate90.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_26" i.val=right.mem "candidate_vto_copy_26" i.val)
    (i : Fin 512) : lout.mem "vlerp_26" i.val=rout.mem "candidate_vlerp_26" i.val := by
  have el : lout=(original236Execution M left).val := Option.some.inj (le.symm.trans (original236Execution M left).property)
  have er : rout=(candidate90Execution M right).val := Option.some.inj (re.symm.trans (candidate90Execution M right).property)
  rw [el,er]
  exact pair236_same M left right h0 i
#axiomsClean pair236_same_run

theorem pair237_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original237Execution M left).val.mem "vmul_53" i.val=
      (candidate122Execution M right).val.mem "candidate_vmul_58" i.val := by
  simp only [original237Execution,candidate122Execution]
  rw [dense_at 512 "vmul_53" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_58" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair237_same

theorem pair237_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original237.surfaceBody left=some lout)
    (re : run (model M) candidate122.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_53" i.val=rout.mem "candidate_vmul_58" i.val := by
  have el : lout=(original237Execution M left).val := Option.some.inj (le.symm.trans (original237Execution M left).property)
  have er : rout=(candidate122Execution M right).val := Option.some.inj (re.symm.trans (candidate122Execution M right).property)
  rw [el,er]
  exact pair237_same M left right  i
#axiomsClean pair237_same_run

theorem pair238_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_53" i.val=right.mem "candidate_vmul_58" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_26" i.val=right.mem "candidate_vto_copy_26" i.val)
    (i : Fin 512) :
    (original238Execution M left).val.mem "vaddcmul_26" i.val=
      (candidate154Execution M right).val.mem "candidate_vaddcmul_26" i.val := by
  have r0 : left.mem "vmul_53" (i.val)=right.mem "candidate_vmul_58" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_26" (i.val)=right.mem "candidate_vto_copy_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original238Execution,candidate154Execution]
  rw [dense_at 512 "vaddcmul_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair238_same

theorem pair238_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original238.surfaceBody left=some lout)
    (re : run (model M) candidate154.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_53" i.val=right.mem "candidate_vmul_58" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_26" i.val=right.mem "candidate_vto_copy_26" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_26" i.val=rout.mem "candidate_vaddcmul_26" i.val := by
  have el : lout=(original238Execution M left).val := Option.some.inj (le.symm.trans (original238Execution M left).property)
  have er : rout=(candidate154Execution M right).val := Option.some.inj (re.symm.trans (candidate154Execution M right).property)
  rw [el,er]
  exact pair238_same M left right h0 h1 i
#axiomsClean pair238_same_run

theorem pair239_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_26" i.val=right.mem "candidate_vaddcmul_26" i.val)
    (i : Fin 512) :
    (original239Execution M left).val.mem "vsqrt_26" i.val=
      (candidate186Execution M right).val.mem "candidate_vsqrt_26" i.val := by
  have r0 : left.mem "vaddcmul_26" (i.val)=right.mem "candidate_vaddcmul_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original239Execution,candidate186Execution]
  rw [dense_at 512 "vsqrt_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair239_same

theorem pair239_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original239.surfaceBody left=some lout)
    (re : run (model M) candidate186.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_26" i.val=right.mem "candidate_vaddcmul_26" i.val)
    (i : Fin 512) : lout.mem "vsqrt_26" i.val=rout.mem "candidate_vsqrt_26" i.val := by
  have el : lout=(original239Execution M left).val := Option.some.inj (le.symm.trans (original239Execution M left).property)
  have er : rout=(candidate186Execution M right).val := Option.some.inj (re.symm.trans (candidate186Execution M right).property)
  rw [el,er]
  exact pair239_same M left right h0 i
#axiomsClean pair239_same_run

theorem pair240_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_26" i.val=right.mem "candidate_vsqrt_26" i.val)
    (i : Fin 512) :
    (original240Execution M left).val.mem "vdiv_26" i.val=
      (candidate218Execution M right).val.mem "candidate_vdiv_26" i.val := by
  have r0 : left.mem "vsqrt_26" (i.val)=right.mem "candidate_vsqrt_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original240Execution,candidate218Execution]
  rw [dense_at 512 "vdiv_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair240_same

theorem pair240_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original240.surfaceBody left=some lout)
    (re : run (model M) candidate218.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_26" i.val=right.mem "candidate_vsqrt_26" i.val)
    (i : Fin 512) : lout.mem "vdiv_26" i.val=rout.mem "candidate_vdiv_26" i.val := by
  have el : lout=(original240Execution M left).val := Option.some.inj (le.symm.trans (original240Execution M left).property)
  have er : rout=(candidate218Execution M right).val := Option.some.inj (re.symm.trans (candidate218Execution M right).property)
  rw [el,er]
  exact pair240_same M left right h0 i
#axiomsClean pair240_same_run

theorem pair241_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_26" i.val=right.mem "candidate_vdiv_26" i.val)
    (i : Fin 512) :
    (original241Execution M left).val.mem "vadd_26" i.val=
      (candidate250Execution M right).val.mem "candidate_vadd_26" i.val := by
  have r0 : left.mem "vdiv_26" (i.val)=right.mem "candidate_vdiv_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original241Execution,candidate250Execution]
  rw [dense_at 512 "vadd_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair241_same

theorem pair241_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original241.surfaceBody left=some lout)
    (re : run (model M) candidate250.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_26" i.val=right.mem "candidate_vdiv_26" i.val)
    (i : Fin 512) : lout.mem "vadd_26" i.val=rout.mem "candidate_vadd_26" i.val := by
  have el : lout=(original241Execution M left).val := Option.some.inj (le.symm.trans (original241Execution M left).property)
  have er : rout=(candidate250Execution M right).val := Option.some.inj (re.symm.trans (candidate250Execution M right).property)
  rw [el,er]
  exact pair241_same M left right h0 i
#axiomsClean pair241_same_run

theorem pair242_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_52" i.val=right.mem "candidate_vmul_26" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_26" i.val=right.mem "candidate_vlerp_26" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_26" i.val=right.mem "candidate_vadd_26" i.val)
    (i : Fin 512) :
    (original242Execution M left).val.mem "vaddcdiv_26" i.val=
      (candidate282Execution M right).val.mem "candidate_vaddcdiv_26" i.val := by
  have r0 : left.mem "vmul_52" (i.val)=right.mem "candidate_vmul_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_26" (i.val)=right.mem "candidate_vlerp_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_26" (i.val)=right.mem "candidate_vadd_26" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original242Execution,candidate282Execution]
  rw [dense_at 512 "vaddcdiv_26" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_26" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair242_same

theorem pair242_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original242.surfaceBody left=some lout)
    (re : run (model M) candidate282.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_52" i.val=right.mem "candidate_vmul_26" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_26" i.val=right.mem "candidate_vlerp_26" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_26" i.val=right.mem "candidate_vadd_26" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_26" i.val=rout.mem "candidate_vaddcdiv_26" i.val := by
  have el : lout=(original242Execution M left).val := Option.some.inj (le.symm.trans (original242Execution M left).property)
  have er : rout=(candidate282Execution M right).val := Option.some.inj (re.symm.trans (candidate282Execution M right).property)
  rw [el,er]
  exact pair242_same M left right h0 h1 h2 i
#axiomsClean pair242_same_run

theorem pair243_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original243Execution M left).val.mem "vto_copy_27" i.val=
      (candidate27Execution M right).val.mem "candidate_vto_copy_27" i.val := by
  have r0 : left.mem "input0" ((i.val + 13824))=right.mem "input0" ((i.val + 13824)) := by
    have bound : (i.val + 13824)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original243Execution,candidate27Execution]
  rw [dense_at 512 "vto_copy_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair243_same

theorem pair243_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original243.surfaceBody left=some lout)
    (re : run (model M) candidate27.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_27" i.val=rout.mem "candidate_vto_copy_27" i.val := by
  have el : lout=(original243Execution M left).val := Option.some.inj (le.symm.trans (original243Execution M left).property)
  have er : rout=(candidate27Execution M right).val := Option.some.inj (re.symm.trans (candidate27Execution M right).property)
  rw [el,er]
  exact pair243_same M left right h0 i
#axiomsClean pair243_same_run

theorem pair244_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original244Execution M left).val.mem "vmul_54" i.val=
      (candidate59Execution M right).val.mem "candidate_vmul_27" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 13824))=right.mem "parameter0" ((i.val + 13824)) := by
    have bound : (i.val + 13824)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original244Execution,candidate59Execution]
  rw [dense_at 512 "vmul_54" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair244_same

theorem pair244_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original244.surfaceBody left=some lout)
    (re : run (model M) candidate59.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_54" i.val=rout.mem "candidate_vmul_27" i.val := by
  have el : lout=(original244Execution M left).val := Option.some.inj (le.symm.trans (original244Execution M left).property)
  have er : rout=(candidate59Execution M right).val := Option.some.inj (re.symm.trans (candidate59Execution M right).property)
  rw [el,er]
  exact pair244_same M left right h0 i
#axiomsClean pair244_same_run

theorem pair245_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_27" i.val=right.mem "candidate_vto_copy_27" i.val)
    (i : Fin 512) :
    (original245Execution M left).val.mem "vlerp_27" i.val=
      (candidate91Execution M right).val.mem "candidate_vlerp_27" i.val := by
  have r0 : left.mem "vto_copy_27" (i.val)=right.mem "candidate_vto_copy_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original245Execution,candidate91Execution]
  rw [dense_at 512 "vlerp_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair245_same

theorem pair245_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original245.surfaceBody left=some lout)
    (re : run (model M) candidate91.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_27" i.val=right.mem "candidate_vto_copy_27" i.val)
    (i : Fin 512) : lout.mem "vlerp_27" i.val=rout.mem "candidate_vlerp_27" i.val := by
  have el : lout=(original245Execution M left).val := Option.some.inj (le.symm.trans (original245Execution M left).property)
  have er : rout=(candidate91Execution M right).val := Option.some.inj (re.symm.trans (candidate91Execution M right).property)
  rw [el,er]
  exact pair245_same M left right h0 i
#axiomsClean pair245_same_run

theorem pair246_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original246Execution M left).val.mem "vmul_55" i.val=
      (candidate123Execution M right).val.mem "candidate_vmul_59" i.val := by
  simp only [original246Execution,candidate123Execution]
  rw [dense_at 512 "vmul_55" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_59" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair246_same

theorem pair246_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original246.surfaceBody left=some lout)
    (re : run (model M) candidate123.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_55" i.val=rout.mem "candidate_vmul_59" i.val := by
  have el : lout=(original246Execution M left).val := Option.some.inj (le.symm.trans (original246Execution M left).property)
  have er : rout=(candidate123Execution M right).val := Option.some.inj (re.symm.trans (candidate123Execution M right).property)
  rw [el,er]
  exact pair246_same M left right  i
#axiomsClean pair246_same_run

theorem pair247_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_55" i.val=right.mem "candidate_vmul_59" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_27" i.val=right.mem "candidate_vto_copy_27" i.val)
    (i : Fin 512) :
    (original247Execution M left).val.mem "vaddcmul_27" i.val=
      (candidate155Execution M right).val.mem "candidate_vaddcmul_27" i.val := by
  have r0 : left.mem "vmul_55" (i.val)=right.mem "candidate_vmul_59" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_27" (i.val)=right.mem "candidate_vto_copy_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original247Execution,candidate155Execution]
  rw [dense_at 512 "vaddcmul_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair247_same

theorem pair247_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original247.surfaceBody left=some lout)
    (re : run (model M) candidate155.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_55" i.val=right.mem "candidate_vmul_59" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_27" i.val=right.mem "candidate_vto_copy_27" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_27" i.val=rout.mem "candidate_vaddcmul_27" i.val := by
  have el : lout=(original247Execution M left).val := Option.some.inj (le.symm.trans (original247Execution M left).property)
  have er : rout=(candidate155Execution M right).val := Option.some.inj (re.symm.trans (candidate155Execution M right).property)
  rw [el,er]
  exact pair247_same M left right h0 h1 i
#axiomsClean pair247_same_run

theorem pair248_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_27" i.val=right.mem "candidate_vaddcmul_27" i.val)
    (i : Fin 512) :
    (original248Execution M left).val.mem "vsqrt_27" i.val=
      (candidate187Execution M right).val.mem "candidate_vsqrt_27" i.val := by
  have r0 : left.mem "vaddcmul_27" (i.val)=right.mem "candidate_vaddcmul_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original248Execution,candidate187Execution]
  rw [dense_at 512 "vsqrt_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair248_same

theorem pair248_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original248.surfaceBody left=some lout)
    (re : run (model M) candidate187.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_27" i.val=right.mem "candidate_vaddcmul_27" i.val)
    (i : Fin 512) : lout.mem "vsqrt_27" i.val=rout.mem "candidate_vsqrt_27" i.val := by
  have el : lout=(original248Execution M left).val := Option.some.inj (le.symm.trans (original248Execution M left).property)
  have er : rout=(candidate187Execution M right).val := Option.some.inj (re.symm.trans (candidate187Execution M right).property)
  rw [el,er]
  exact pair248_same M left right h0 i
#axiomsClean pair248_same_run

theorem pair249_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_27" i.val=right.mem "candidate_vsqrt_27" i.val)
    (i : Fin 512) :
    (original249Execution M left).val.mem "vdiv_27" i.val=
      (candidate219Execution M right).val.mem "candidate_vdiv_27" i.val := by
  have r0 : left.mem "vsqrt_27" (i.val)=right.mem "candidate_vsqrt_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original249Execution,candidate219Execution]
  rw [dense_at 512 "vdiv_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair249_same

theorem pair249_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original249.surfaceBody left=some lout)
    (re : run (model M) candidate219.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_27" i.val=right.mem "candidate_vsqrt_27" i.val)
    (i : Fin 512) : lout.mem "vdiv_27" i.val=rout.mem "candidate_vdiv_27" i.val := by
  have el : lout=(original249Execution M left).val := Option.some.inj (le.symm.trans (original249Execution M left).property)
  have er : rout=(candidate219Execution M right).val := Option.some.inj (re.symm.trans (candidate219Execution M right).property)
  rw [el,er]
  exact pair249_same M left right h0 i
#axiomsClean pair249_same_run

theorem pair250_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_27" i.val=right.mem "candidate_vdiv_27" i.val)
    (i : Fin 512) :
    (original250Execution M left).val.mem "vadd_27" i.val=
      (candidate251Execution M right).val.mem "candidate_vadd_27" i.val := by
  have r0 : left.mem "vdiv_27" (i.val)=right.mem "candidate_vdiv_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original250Execution,candidate251Execution]
  rw [dense_at 512 "vadd_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair250_same

theorem pair250_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original250.surfaceBody left=some lout)
    (re : run (model M) candidate251.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_27" i.val=right.mem "candidate_vdiv_27" i.val)
    (i : Fin 512) : lout.mem "vadd_27" i.val=rout.mem "candidate_vadd_27" i.val := by
  have el : lout=(original250Execution M left).val := Option.some.inj (le.symm.trans (original250Execution M left).property)
  have er : rout=(candidate251Execution M right).val := Option.some.inj (re.symm.trans (candidate251Execution M right).property)
  rw [el,er]
  exact pair250_same M left right h0 i
#axiomsClean pair250_same_run

theorem pair251_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_54" i.val=right.mem "candidate_vmul_27" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_27" i.val=right.mem "candidate_vlerp_27" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_27" i.val=right.mem "candidate_vadd_27" i.val)
    (i : Fin 512) :
    (original251Execution M left).val.mem "vaddcdiv_27" i.val=
      (candidate283Execution M right).val.mem "candidate_vaddcdiv_27" i.val := by
  have r0 : left.mem "vmul_54" (i.val)=right.mem "candidate_vmul_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_27" (i.val)=right.mem "candidate_vlerp_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_27" (i.val)=right.mem "candidate_vadd_27" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original251Execution,candidate283Execution]
  rw [dense_at 512 "vaddcdiv_27" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_27" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair251_same

theorem pair251_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original251.surfaceBody left=some lout)
    (re : run (model M) candidate283.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_54" i.val=right.mem "candidate_vmul_27" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_27" i.val=right.mem "candidate_vlerp_27" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_27" i.val=right.mem "candidate_vadd_27" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_27" i.val=rout.mem "candidate_vaddcdiv_27" i.val := by
  have el : lout=(original251Execution M left).val := Option.some.inj (le.symm.trans (original251Execution M left).property)
  have er : rout=(candidate283Execution M right).val := Option.some.inj (re.symm.trans (candidate283Execution M right).property)
  rw [el,er]
  exact pair251_same M left right h0 h1 h2 i
#axiomsClean pair251_same_run

theorem pair252_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original252Execution M left).val.mem "vto_copy_28" i.val=
      (candidate28Execution M right).val.mem "candidate_vto_copy_28" i.val := by
  have r0 : left.mem "input0" ((i.val + 14336))=right.mem "input0" ((i.val + 14336)) := by
    have bound : (i.val + 14336)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original252Execution,candidate28Execution]
  rw [dense_at 512 "vto_copy_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair252_same

theorem pair252_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original252.surfaceBody left=some lout)
    (re : run (model M) candidate28.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_28" i.val=rout.mem "candidate_vto_copy_28" i.val := by
  have el : lout=(original252Execution M left).val := Option.some.inj (le.symm.trans (original252Execution M left).property)
  have er : rout=(candidate28Execution M right).val := Option.some.inj (re.symm.trans (candidate28Execution M right).property)
  rw [el,er]
  exact pair252_same M left right h0 i
#axiomsClean pair252_same_run

theorem pair253_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original253Execution M left).val.mem "vmul_56" i.val=
      (candidate60Execution M right).val.mem "candidate_vmul_28" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 14336))=right.mem "parameter0" ((i.val + 14336)) := by
    have bound : (i.val + 14336)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original253Execution,candidate60Execution]
  rw [dense_at 512 "vmul_56" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair253_same

theorem pair253_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original253.surfaceBody left=some lout)
    (re : run (model M) candidate60.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_56" i.val=rout.mem "candidate_vmul_28" i.val := by
  have el : lout=(original253Execution M left).val := Option.some.inj (le.symm.trans (original253Execution M left).property)
  have er : rout=(candidate60Execution M right).val := Option.some.inj (re.symm.trans (candidate60Execution M right).property)
  rw [el,er]
  exact pair253_same M left right h0 i
#axiomsClean pair253_same_run

theorem pair254_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_28" i.val=right.mem "candidate_vto_copy_28" i.val)
    (i : Fin 512) :
    (original254Execution M left).val.mem "vlerp_28" i.val=
      (candidate92Execution M right).val.mem "candidate_vlerp_28" i.val := by
  have r0 : left.mem "vto_copy_28" (i.val)=right.mem "candidate_vto_copy_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original254Execution,candidate92Execution]
  rw [dense_at 512 "vlerp_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair254_same

theorem pair254_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original254.surfaceBody left=some lout)
    (re : run (model M) candidate92.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_28" i.val=right.mem "candidate_vto_copy_28" i.val)
    (i : Fin 512) : lout.mem "vlerp_28" i.val=rout.mem "candidate_vlerp_28" i.val := by
  have el : lout=(original254Execution M left).val := Option.some.inj (le.symm.trans (original254Execution M left).property)
  have er : rout=(candidate92Execution M right).val := Option.some.inj (re.symm.trans (candidate92Execution M right).property)
  rw [el,er]
  exact pair254_same M left right h0 i
#axiomsClean pair254_same_run

theorem pair255_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original255Execution M left).val.mem "vmul_57" i.val=
      (candidate124Execution M right).val.mem "candidate_vmul_60" i.val := by
  simp only [original255Execution,candidate124Execution]
  rw [dense_at 512 "vmul_57" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_60" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair255_same

theorem pair255_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original255.surfaceBody left=some lout)
    (re : run (model M) candidate124.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_57" i.val=rout.mem "candidate_vmul_60" i.val := by
  have el : lout=(original255Execution M left).val := Option.some.inj (le.symm.trans (original255Execution M left).property)
  have er : rout=(candidate124Execution M right).val := Option.some.inj (re.symm.trans (candidate124Execution M right).property)
  rw [el,er]
  exact pair255_same M left right  i
#axiomsClean pair255_same_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
