import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.OriginalStages4
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages2
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages3
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages4
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages0
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.CandidateStages1
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

theorem pair256_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_57" i.val=right.mem "candidate_vmul_60" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_28" i.val=right.mem "candidate_vto_copy_28" i.val)
    (i : Fin 512) :
    (original256Execution M left).val.mem "vaddcmul_28" i.val=
      (candidate156Execution M right).val.mem "candidate_vaddcmul_28" i.val := by
  have r0 : left.mem "vmul_57" (i.val)=right.mem "candidate_vmul_60" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_28" (i.val)=right.mem "candidate_vto_copy_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original256Execution,candidate156Execution]
  rw [dense_at 512 "vaddcmul_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair256_same

theorem pair256_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original256.surfaceBody left=some lout)
    (re : run (model M) candidate156.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_57" i.val=right.mem "candidate_vmul_60" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_28" i.val=right.mem "candidate_vto_copy_28" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_28" i.val=rout.mem "candidate_vaddcmul_28" i.val := by
  have el : lout=(original256Execution M left).val := Option.some.inj (le.symm.trans (original256Execution M left).property)
  have er : rout=(candidate156Execution M right).val := Option.some.inj (re.symm.trans (candidate156Execution M right).property)
  rw [el,er]
  exact pair256_same M left right h0 h1 i
#axiomsClean pair256_same_run

theorem pair257_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_28" i.val=right.mem "candidate_vaddcmul_28" i.val)
    (i : Fin 512) :
    (original257Execution M left).val.mem "vsqrt_28" i.val=
      (candidate188Execution M right).val.mem "candidate_vsqrt_28" i.val := by
  have r0 : left.mem "vaddcmul_28" (i.val)=right.mem "candidate_vaddcmul_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original257Execution,candidate188Execution]
  rw [dense_at 512 "vsqrt_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair257_same

theorem pair257_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original257.surfaceBody left=some lout)
    (re : run (model M) candidate188.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_28" i.val=right.mem "candidate_vaddcmul_28" i.val)
    (i : Fin 512) : lout.mem "vsqrt_28" i.val=rout.mem "candidate_vsqrt_28" i.val := by
  have el : lout=(original257Execution M left).val := Option.some.inj (le.symm.trans (original257Execution M left).property)
  have er : rout=(candidate188Execution M right).val := Option.some.inj (re.symm.trans (candidate188Execution M right).property)
  rw [el,er]
  exact pair257_same M left right h0 i
#axiomsClean pair257_same_run

theorem pair258_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_28" i.val=right.mem "candidate_vsqrt_28" i.val)
    (i : Fin 512) :
    (original258Execution M left).val.mem "vdiv_28" i.val=
      (candidate220Execution M right).val.mem "candidate_vdiv_28" i.val := by
  have r0 : left.mem "vsqrt_28" (i.val)=right.mem "candidate_vsqrt_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original258Execution,candidate220Execution]
  rw [dense_at 512 "vdiv_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair258_same

theorem pair258_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original258.surfaceBody left=some lout)
    (re : run (model M) candidate220.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_28" i.val=right.mem "candidate_vsqrt_28" i.val)
    (i : Fin 512) : lout.mem "vdiv_28" i.val=rout.mem "candidate_vdiv_28" i.val := by
  have el : lout=(original258Execution M left).val := Option.some.inj (le.symm.trans (original258Execution M left).property)
  have er : rout=(candidate220Execution M right).val := Option.some.inj (re.symm.trans (candidate220Execution M right).property)
  rw [el,er]
  exact pair258_same M left right h0 i
#axiomsClean pair258_same_run

theorem pair259_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_28" i.val=right.mem "candidate_vdiv_28" i.val)
    (i : Fin 512) :
    (original259Execution M left).val.mem "vadd_28" i.val=
      (candidate252Execution M right).val.mem "candidate_vadd_28" i.val := by
  have r0 : left.mem "vdiv_28" (i.val)=right.mem "candidate_vdiv_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original259Execution,candidate252Execution]
  rw [dense_at 512 "vadd_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair259_same

theorem pair259_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original259.surfaceBody left=some lout)
    (re : run (model M) candidate252.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_28" i.val=right.mem "candidate_vdiv_28" i.val)
    (i : Fin 512) : lout.mem "vadd_28" i.val=rout.mem "candidate_vadd_28" i.val := by
  have el : lout=(original259Execution M left).val := Option.some.inj (le.symm.trans (original259Execution M left).property)
  have er : rout=(candidate252Execution M right).val := Option.some.inj (re.symm.trans (candidate252Execution M right).property)
  rw [el,er]
  exact pair259_same M left right h0 i
#axiomsClean pair259_same_run

theorem pair260_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_56" i.val=right.mem "candidate_vmul_28" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_28" i.val=right.mem "candidate_vlerp_28" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_28" i.val=right.mem "candidate_vadd_28" i.val)
    (i : Fin 512) :
    (original260Execution M left).val.mem "vaddcdiv_28" i.val=
      (candidate284Execution M right).val.mem "candidate_vaddcdiv_28" i.val := by
  have r0 : left.mem "vmul_56" (i.val)=right.mem "candidate_vmul_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_28" (i.val)=right.mem "candidate_vlerp_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_28" (i.val)=right.mem "candidate_vadd_28" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original260Execution,candidate284Execution]
  rw [dense_at 512 "vaddcdiv_28" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_28" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair260_same

theorem pair260_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original260.surfaceBody left=some lout)
    (re : run (model M) candidate284.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_56" i.val=right.mem "candidate_vmul_28" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_28" i.val=right.mem "candidate_vlerp_28" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_28" i.val=right.mem "candidate_vadd_28" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_28" i.val=rout.mem "candidate_vaddcdiv_28" i.val := by
  have el : lout=(original260Execution M left).val := Option.some.inj (le.symm.trans (original260Execution M left).property)
  have er : rout=(candidate284Execution M right).val := Option.some.inj (re.symm.trans (candidate284Execution M right).property)
  rw [el,er]
  exact pair260_same M left right h0 h1 h2 i
#axiomsClean pair260_same_run

theorem pair261_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original261Execution M left).val.mem "vto_copy_29" i.val=
      (candidate29Execution M right).val.mem "candidate_vto_copy_29" i.val := by
  have r0 : left.mem "input0" ((i.val + 14848))=right.mem "input0" ((i.val + 14848)) := by
    have bound : (i.val + 14848)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original261Execution,candidate29Execution]
  rw [dense_at 512 "vto_copy_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair261_same

theorem pair261_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original261.surfaceBody left=some lout)
    (re : run (model M) candidate29.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_29" i.val=rout.mem "candidate_vto_copy_29" i.val := by
  have el : lout=(original261Execution M left).val := Option.some.inj (le.symm.trans (original261Execution M left).property)
  have er : rout=(candidate29Execution M right).val := Option.some.inj (re.symm.trans (candidate29Execution M right).property)
  rw [el,er]
  exact pair261_same M left right h0 i
#axiomsClean pair261_same_run

theorem pair262_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original262Execution M left).val.mem "vmul_58" i.val=
      (candidate61Execution M right).val.mem "candidate_vmul_29" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 14848))=right.mem "parameter0" ((i.val + 14848)) := by
    have bound : (i.val + 14848)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original262Execution,candidate61Execution]
  rw [dense_at 512 "vmul_58" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair262_same

theorem pair262_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original262.surfaceBody left=some lout)
    (re : run (model M) candidate61.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_58" i.val=rout.mem "candidate_vmul_29" i.val := by
  have el : lout=(original262Execution M left).val := Option.some.inj (le.symm.trans (original262Execution M left).property)
  have er : rout=(candidate61Execution M right).val := Option.some.inj (re.symm.trans (candidate61Execution M right).property)
  rw [el,er]
  exact pair262_same M left right h0 i
#axiomsClean pair262_same_run

theorem pair263_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_29" i.val=right.mem "candidate_vto_copy_29" i.val)
    (i : Fin 512) :
    (original263Execution M left).val.mem "vlerp_29" i.val=
      (candidate93Execution M right).val.mem "candidate_vlerp_29" i.val := by
  have r0 : left.mem "vto_copy_29" (i.val)=right.mem "candidate_vto_copy_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original263Execution,candidate93Execution]
  rw [dense_at 512 "vlerp_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair263_same

theorem pair263_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original263.surfaceBody left=some lout)
    (re : run (model M) candidate93.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_29" i.val=right.mem "candidate_vto_copy_29" i.val)
    (i : Fin 512) : lout.mem "vlerp_29" i.val=rout.mem "candidate_vlerp_29" i.val := by
  have el : lout=(original263Execution M left).val := Option.some.inj (le.symm.trans (original263Execution M left).property)
  have er : rout=(candidate93Execution M right).val := Option.some.inj (re.symm.trans (candidate93Execution M right).property)
  rw [el,er]
  exact pair263_same M left right h0 i
#axiomsClean pair263_same_run

theorem pair264_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original264Execution M left).val.mem "vmul_59" i.val=
      (candidate125Execution M right).val.mem "candidate_vmul_61" i.val := by
  simp only [original264Execution,candidate125Execution]
  rw [dense_at 512 "vmul_59" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_61" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair264_same

theorem pair264_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original264.surfaceBody left=some lout)
    (re : run (model M) candidate125.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_59" i.val=rout.mem "candidate_vmul_61" i.val := by
  have el : lout=(original264Execution M left).val := Option.some.inj (le.symm.trans (original264Execution M left).property)
  have er : rout=(candidate125Execution M right).val := Option.some.inj (re.symm.trans (candidate125Execution M right).property)
  rw [el,er]
  exact pair264_same M left right  i
#axiomsClean pair264_same_run

theorem pair265_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_59" i.val=right.mem "candidate_vmul_61" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_29" i.val=right.mem "candidate_vto_copy_29" i.val)
    (i : Fin 512) :
    (original265Execution M left).val.mem "vaddcmul_29" i.val=
      (candidate157Execution M right).val.mem "candidate_vaddcmul_29" i.val := by
  have r0 : left.mem "vmul_59" (i.val)=right.mem "candidate_vmul_61" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_29" (i.val)=right.mem "candidate_vto_copy_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original265Execution,candidate157Execution]
  rw [dense_at 512 "vaddcmul_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair265_same

theorem pair265_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original265.surfaceBody left=some lout)
    (re : run (model M) candidate157.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_59" i.val=right.mem "candidate_vmul_61" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_29" i.val=right.mem "candidate_vto_copy_29" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_29" i.val=rout.mem "candidate_vaddcmul_29" i.val := by
  have el : lout=(original265Execution M left).val := Option.some.inj (le.symm.trans (original265Execution M left).property)
  have er : rout=(candidate157Execution M right).val := Option.some.inj (re.symm.trans (candidate157Execution M right).property)
  rw [el,er]
  exact pair265_same M left right h0 h1 i
#axiomsClean pair265_same_run

theorem pair266_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_29" i.val=right.mem "candidate_vaddcmul_29" i.val)
    (i : Fin 512) :
    (original266Execution M left).val.mem "vsqrt_29" i.val=
      (candidate189Execution M right).val.mem "candidate_vsqrt_29" i.val := by
  have r0 : left.mem "vaddcmul_29" (i.val)=right.mem "candidate_vaddcmul_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original266Execution,candidate189Execution]
  rw [dense_at 512 "vsqrt_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair266_same

theorem pair266_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original266.surfaceBody left=some lout)
    (re : run (model M) candidate189.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_29" i.val=right.mem "candidate_vaddcmul_29" i.val)
    (i : Fin 512) : lout.mem "vsqrt_29" i.val=rout.mem "candidate_vsqrt_29" i.val := by
  have el : lout=(original266Execution M left).val := Option.some.inj (le.symm.trans (original266Execution M left).property)
  have er : rout=(candidate189Execution M right).val := Option.some.inj (re.symm.trans (candidate189Execution M right).property)
  rw [el,er]
  exact pair266_same M left right h0 i
#axiomsClean pair266_same_run

theorem pair267_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_29" i.val=right.mem "candidate_vsqrt_29" i.val)
    (i : Fin 512) :
    (original267Execution M left).val.mem "vdiv_29" i.val=
      (candidate221Execution M right).val.mem "candidate_vdiv_29" i.val := by
  have r0 : left.mem "vsqrt_29" (i.val)=right.mem "candidate_vsqrt_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original267Execution,candidate221Execution]
  rw [dense_at 512 "vdiv_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair267_same

theorem pair267_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original267.surfaceBody left=some lout)
    (re : run (model M) candidate221.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_29" i.val=right.mem "candidate_vsqrt_29" i.val)
    (i : Fin 512) : lout.mem "vdiv_29" i.val=rout.mem "candidate_vdiv_29" i.val := by
  have el : lout=(original267Execution M left).val := Option.some.inj (le.symm.trans (original267Execution M left).property)
  have er : rout=(candidate221Execution M right).val := Option.some.inj (re.symm.trans (candidate221Execution M right).property)
  rw [el,er]
  exact pair267_same M left right h0 i
#axiomsClean pair267_same_run

theorem pair268_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_29" i.val=right.mem "candidate_vdiv_29" i.val)
    (i : Fin 512) :
    (original268Execution M left).val.mem "vadd_29" i.val=
      (candidate253Execution M right).val.mem "candidate_vadd_29" i.val := by
  have r0 : left.mem "vdiv_29" (i.val)=right.mem "candidate_vdiv_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original268Execution,candidate253Execution]
  rw [dense_at 512 "vadd_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair268_same

theorem pair268_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original268.surfaceBody left=some lout)
    (re : run (model M) candidate253.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_29" i.val=right.mem "candidate_vdiv_29" i.val)
    (i : Fin 512) : lout.mem "vadd_29" i.val=rout.mem "candidate_vadd_29" i.val := by
  have el : lout=(original268Execution M left).val := Option.some.inj (le.symm.trans (original268Execution M left).property)
  have er : rout=(candidate253Execution M right).val := Option.some.inj (re.symm.trans (candidate253Execution M right).property)
  rw [el,er]
  exact pair268_same M left right h0 i
#axiomsClean pair268_same_run

theorem pair269_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_58" i.val=right.mem "candidate_vmul_29" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_29" i.val=right.mem "candidate_vlerp_29" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_29" i.val=right.mem "candidate_vadd_29" i.val)
    (i : Fin 512) :
    (original269Execution M left).val.mem "vaddcdiv_29" i.val=
      (candidate285Execution M right).val.mem "candidate_vaddcdiv_29" i.val := by
  have r0 : left.mem "vmul_58" (i.val)=right.mem "candidate_vmul_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_29" (i.val)=right.mem "candidate_vlerp_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_29" (i.val)=right.mem "candidate_vadd_29" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original269Execution,candidate285Execution]
  rw [dense_at 512 "vaddcdiv_29" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_29" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair269_same

theorem pair269_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original269.surfaceBody left=some lout)
    (re : run (model M) candidate285.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_58" i.val=right.mem "candidate_vmul_29" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_29" i.val=right.mem "candidate_vlerp_29" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_29" i.val=right.mem "candidate_vadd_29" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_29" i.val=rout.mem "candidate_vaddcdiv_29" i.val := by
  have el : lout=(original269Execution M left).val := Option.some.inj (le.symm.trans (original269Execution M left).property)
  have er : rout=(candidate285Execution M right).val := Option.some.inj (re.symm.trans (candidate285Execution M right).property)
  rw [el,er]
  exact pair269_same M left right h0 h1 h2 i
#axiomsClean pair269_same_run

theorem pair270_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original270Execution M left).val.mem "vto_copy_30" i.val=
      (candidate30Execution M right).val.mem "candidate_vto_copy_30" i.val := by
  have r0 : left.mem "input0" ((i.val + 15360))=right.mem "input0" ((i.val + 15360)) := by
    have bound : (i.val + 15360)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original270Execution,candidate30Execution]
  rw [dense_at 512 "vto_copy_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair270_same

theorem pair270_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original270.surfaceBody left=some lout)
    (re : run (model M) candidate30.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_30" i.val=rout.mem "candidate_vto_copy_30" i.val := by
  have el : lout=(original270Execution M left).val := Option.some.inj (le.symm.trans (original270Execution M left).property)
  have er : rout=(candidate30Execution M right).val := Option.some.inj (re.symm.trans (candidate30Execution M right).property)
  rw [el,er]
  exact pair270_same M left right h0 i
#axiomsClean pair270_same_run

theorem pair271_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original271Execution M left).val.mem "vmul_60" i.val=
      (candidate62Execution M right).val.mem "candidate_vmul_30" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 15360))=right.mem "parameter0" ((i.val + 15360)) := by
    have bound : (i.val + 15360)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original271Execution,candidate62Execution]
  rw [dense_at 512 "vmul_60" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair271_same

theorem pair271_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original271.surfaceBody left=some lout)
    (re : run (model M) candidate62.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_60" i.val=rout.mem "candidate_vmul_30" i.val := by
  have el : lout=(original271Execution M left).val := Option.some.inj (le.symm.trans (original271Execution M left).property)
  have er : rout=(candidate62Execution M right).val := Option.some.inj (re.symm.trans (candidate62Execution M right).property)
  rw [el,er]
  exact pair271_same M left right h0 i
#axiomsClean pair271_same_run

theorem pair272_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_30" i.val=right.mem "candidate_vto_copy_30" i.val)
    (i : Fin 512) :
    (original272Execution M left).val.mem "vlerp_30" i.val=
      (candidate94Execution M right).val.mem "candidate_vlerp_30" i.val := by
  have r0 : left.mem "vto_copy_30" (i.val)=right.mem "candidate_vto_copy_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original272Execution,candidate94Execution]
  rw [dense_at 512 "vlerp_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair272_same

theorem pair272_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original272.surfaceBody left=some lout)
    (re : run (model M) candidate94.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_30" i.val=right.mem "candidate_vto_copy_30" i.val)
    (i : Fin 512) : lout.mem "vlerp_30" i.val=rout.mem "candidate_vlerp_30" i.val := by
  have el : lout=(original272Execution M left).val := Option.some.inj (le.symm.trans (original272Execution M left).property)
  have er : rout=(candidate94Execution M right).val := Option.some.inj (re.symm.trans (candidate94Execution M right).property)
  rw [el,er]
  exact pair272_same M left right h0 i
#axiomsClean pair272_same_run

theorem pair273_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original273Execution M left).val.mem "vmul_61" i.val=
      (candidate126Execution M right).val.mem "candidate_vmul_62" i.val := by
  simp only [original273Execution,candidate126Execution]
  rw [dense_at 512 "vmul_61" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_62" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair273_same

theorem pair273_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original273.surfaceBody left=some lout)
    (re : run (model M) candidate126.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_61" i.val=rout.mem "candidate_vmul_62" i.val := by
  have el : lout=(original273Execution M left).val := Option.some.inj (le.symm.trans (original273Execution M left).property)
  have er : rout=(candidate126Execution M right).val := Option.some.inj (re.symm.trans (candidate126Execution M right).property)
  rw [el,er]
  exact pair273_same M left right  i
#axiomsClean pair273_same_run

theorem pair274_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_61" i.val=right.mem "candidate_vmul_62" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_30" i.val=right.mem "candidate_vto_copy_30" i.val)
    (i : Fin 512) :
    (original274Execution M left).val.mem "vaddcmul_30" i.val=
      (candidate158Execution M right).val.mem "candidate_vaddcmul_30" i.val := by
  have r0 : left.mem "vmul_61" (i.val)=right.mem "candidate_vmul_62" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_30" (i.val)=right.mem "candidate_vto_copy_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original274Execution,candidate158Execution]
  rw [dense_at 512 "vaddcmul_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair274_same

theorem pair274_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original274.surfaceBody left=some lout)
    (re : run (model M) candidate158.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_61" i.val=right.mem "candidate_vmul_62" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_30" i.val=right.mem "candidate_vto_copy_30" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_30" i.val=rout.mem "candidate_vaddcmul_30" i.val := by
  have el : lout=(original274Execution M left).val := Option.some.inj (le.symm.trans (original274Execution M left).property)
  have er : rout=(candidate158Execution M right).val := Option.some.inj (re.symm.trans (candidate158Execution M right).property)
  rw [el,er]
  exact pair274_same M left right h0 h1 i
#axiomsClean pair274_same_run

theorem pair275_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_30" i.val=right.mem "candidate_vaddcmul_30" i.val)
    (i : Fin 512) :
    (original275Execution M left).val.mem "vsqrt_30" i.val=
      (candidate190Execution M right).val.mem "candidate_vsqrt_30" i.val := by
  have r0 : left.mem "vaddcmul_30" (i.val)=right.mem "candidate_vaddcmul_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original275Execution,candidate190Execution]
  rw [dense_at 512 "vsqrt_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair275_same

theorem pair275_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original275.surfaceBody left=some lout)
    (re : run (model M) candidate190.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_30" i.val=right.mem "candidate_vaddcmul_30" i.val)
    (i : Fin 512) : lout.mem "vsqrt_30" i.val=rout.mem "candidate_vsqrt_30" i.val := by
  have el : lout=(original275Execution M left).val := Option.some.inj (le.symm.trans (original275Execution M left).property)
  have er : rout=(candidate190Execution M right).val := Option.some.inj (re.symm.trans (candidate190Execution M right).property)
  rw [el,er]
  exact pair275_same M left right h0 i
#axiomsClean pair275_same_run

theorem pair276_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_30" i.val=right.mem "candidate_vsqrt_30" i.val)
    (i : Fin 512) :
    (original276Execution M left).val.mem "vdiv_30" i.val=
      (candidate222Execution M right).val.mem "candidate_vdiv_30" i.val := by
  have r0 : left.mem "vsqrt_30" (i.val)=right.mem "candidate_vsqrt_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original276Execution,candidate222Execution]
  rw [dense_at 512 "vdiv_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair276_same

theorem pair276_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original276.surfaceBody left=some lout)
    (re : run (model M) candidate222.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_30" i.val=right.mem "candidate_vsqrt_30" i.val)
    (i : Fin 512) : lout.mem "vdiv_30" i.val=rout.mem "candidate_vdiv_30" i.val := by
  have el : lout=(original276Execution M left).val := Option.some.inj (le.symm.trans (original276Execution M left).property)
  have er : rout=(candidate222Execution M right).val := Option.some.inj (re.symm.trans (candidate222Execution M right).property)
  rw [el,er]
  exact pair276_same M left right h0 i
#axiomsClean pair276_same_run

theorem pair277_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_30" i.val=right.mem "candidate_vdiv_30" i.val)
    (i : Fin 512) :
    (original277Execution M left).val.mem "vadd_30" i.val=
      (candidate254Execution M right).val.mem "candidate_vadd_30" i.val := by
  have r0 : left.mem "vdiv_30" (i.val)=right.mem "candidate_vdiv_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original277Execution,candidate254Execution]
  rw [dense_at 512 "vadd_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair277_same

theorem pair277_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original277.surfaceBody left=some lout)
    (re : run (model M) candidate254.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_30" i.val=right.mem "candidate_vdiv_30" i.val)
    (i : Fin 512) : lout.mem "vadd_30" i.val=rout.mem "candidate_vadd_30" i.val := by
  have el : lout=(original277Execution M left).val := Option.some.inj (le.symm.trans (original277Execution M left).property)
  have er : rout=(candidate254Execution M right).val := Option.some.inj (re.symm.trans (candidate254Execution M right).property)
  rw [el,er]
  exact pair277_same M left right h0 i
#axiomsClean pair277_same_run

theorem pair278_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_60" i.val=right.mem "candidate_vmul_30" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_30" i.val=right.mem "candidate_vlerp_30" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_30" i.val=right.mem "candidate_vadd_30" i.val)
    (i : Fin 512) :
    (original278Execution M left).val.mem "vaddcdiv_30" i.val=
      (candidate286Execution M right).val.mem "candidate_vaddcdiv_30" i.val := by
  have r0 : left.mem "vmul_60" (i.val)=right.mem "candidate_vmul_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_30" (i.val)=right.mem "candidate_vlerp_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_30" (i.val)=right.mem "candidate_vadd_30" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original278Execution,candidate286Execution]
  rw [dense_at 512 "vaddcdiv_30" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_30" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair278_same

theorem pair278_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original278.surfaceBody left=some lout)
    (re : run (model M) candidate286.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_60" i.val=right.mem "candidate_vmul_30" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_30" i.val=right.mem "candidate_vlerp_30" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_30" i.val=right.mem "candidate_vadd_30" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_30" i.val=rout.mem "candidate_vaddcdiv_30" i.val := by
  have el : lout=(original278Execution M left).val := Option.some.inj (le.symm.trans (original278Execution M left).property)
  have er : rout=(candidate286Execution M right).val := Option.some.inj (re.symm.trans (candidate286Execution M right).property)
  rw [el,er]
  exact pair278_same M left right h0 h1 h2 i
#axiomsClean pair278_same_run

theorem pair279_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) :
    (original279Execution M left).val.mem "vto_copy_31" i.val=
      (candidate31Execution M right).val.mem "candidate_vto_copy_31" i.val := by
  have r0 : left.mem "input0" ((i.val + 15872))=right.mem "input0" ((i.val + 15872)) := by
    have bound : (i.val + 15872)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original279Execution,candidate31Execution]
  rw [dense_at 512 "vto_copy_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vto_copy_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair279_same

theorem pair279_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original279.surfaceBody left=some lout)
    (re : run (model M) candidate31.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "input0" i.val=right.mem "input0" i.val)
    (i : Fin 512) : lout.mem "vto_copy_31" i.val=rout.mem "candidate_vto_copy_31" i.val := by
  have el : lout=(original279Execution M left).val := Option.some.inj (le.symm.trans (original279Execution M left).property)
  have er : rout=(candidate31Execution M right).val := Option.some.inj (re.symm.trans (candidate31Execution M right).property)
  rw [el,er]
  exact pair279_same M left right h0 i
#axiomsClean pair279_same_run

theorem pair280_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) :
    (original280Execution M left).val.mem "vmul_62" i.val=
      (candidate63Execution M right).val.mem "candidate_vmul_31" i.val := by
  have r0 : left.mem "parameter0" ((i.val + 15872))=right.mem "parameter0" ((i.val + 15872)) := by
    have bound : (i.val + 15872)<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original280Execution,candidate63Execution]
  rw [dense_at 512 "vmul_62" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair280_same

theorem pair280_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original280.surfaceBody left=some lout)
    (re : run (model M) candidate63.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "parameter0" i.val=right.mem "parameter0" i.val)
    (i : Fin 512) : lout.mem "vmul_62" i.val=rout.mem "candidate_vmul_31" i.val := by
  have el : lout=(original280Execution M left).val := Option.some.inj (le.symm.trans (original280Execution M left).property)
  have er : rout=(candidate63Execution M right).val := Option.some.inj (re.symm.trans (candidate63Execution M right).property)
  rw [el,er]
  exact pair280_same M left right h0 i
#axiomsClean pair280_same_run

theorem pair281_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_31" i.val=right.mem "candidate_vto_copy_31" i.val)
    (i : Fin 512) :
    (original281Execution M left).val.mem "vlerp_31" i.val=
      (candidate95Execution M right).val.mem "candidate_vlerp_31" i.val := by
  have r0 : left.mem "vto_copy_31" (i.val)=right.mem "candidate_vto_copy_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original281Execution,candidate95Execution]
  rw [dense_at 512 "vlerp_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vlerp_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair281_same

theorem pair281_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original281.surfaceBody left=some lout)
    (re : run (model M) candidate95.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vto_copy_31" i.val=right.mem "candidate_vto_copy_31" i.val)
    (i : Fin 512) : lout.mem "vlerp_31" i.val=rout.mem "candidate_vlerp_31" i.val := by
  have el : lout=(original281Execution M left).val := Option.some.inj (le.symm.trans (original281Execution M left).property)
  have er : rout=(candidate95Execution M right).val := Option.some.inj (re.symm.trans (candidate95Execution M right).property)
  rw [el,er]
  exact pair281_same M left right h0 i
#axiomsClean pair281_same_run

theorem pair282_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (i : Fin 512) :
    (original282Execution M left).val.mem "vmul_63" i.val=
      (candidate127Execution M right).val.mem "candidate_vmul_63" i.val := by
  simp only [original282Execution,candidate127Execution]
  rw [dense_at 512 "vmul_63" _ _ i.val i.isLt,
    dense_at 512 "candidate_vmul_63" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try rfl
#axiomsClean pair282_same

theorem pair282_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original282.surfaceBody left=some lout)
    (re : run (model M) candidate127.surfaceBody right=some rout)
    (i : Fin 512) : lout.mem "vmul_63" i.val=rout.mem "candidate_vmul_63" i.val := by
  have el : lout=(original282Execution M left).val := Option.some.inj (le.symm.trans (original282Execution M left).property)
  have er : rout=(candidate127Execution M right).val := Option.some.inj (re.symm.trans (candidate127Execution M right).property)
  rw [el,er]
  exact pair282_same M left right  i
#axiomsClean pair282_same_run

theorem pair283_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_63" i.val=right.mem "candidate_vmul_63" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_31" i.val=right.mem "candidate_vto_copy_31" i.val)
    (i : Fin 512) :
    (original283Execution M left).val.mem "vaddcmul_31" i.val=
      (candidate159Execution M right).val.mem "candidate_vaddcmul_31" i.val := by
  have r0 : left.mem "vmul_63" (i.val)=right.mem "candidate_vmul_63" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vto_copy_31" (i.val)=right.mem "candidate_vto_copy_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  simp only [original283Execution,candidate159Execution]
  rw [dense_at 512 "vaddcmul_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcmul_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1]
  try rfl
#axiomsClean pair283_same

theorem pair283_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original283.surfaceBody left=some lout)
    (re : run (model M) candidate159.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_63" i.val=right.mem "candidate_vmul_63" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vto_copy_31" i.val=right.mem "candidate_vto_copy_31" i.val)
    (i : Fin 512) : lout.mem "vaddcmul_31" i.val=rout.mem "candidate_vaddcmul_31" i.val := by
  have el : lout=(original283Execution M left).val := Option.some.inj (le.symm.trans (original283Execution M left).property)
  have er : rout=(candidate159Execution M right).val := Option.some.inj (re.symm.trans (candidate159Execution M right).property)
  rw [el,er]
  exact pair283_same M left right h0 h1 i
#axiomsClean pair283_same_run

theorem pair284_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_31" i.val=right.mem "candidate_vaddcmul_31" i.val)
    (i : Fin 512) :
    (original284Execution M left).val.mem "vsqrt_31" i.val=
      (candidate191Execution M right).val.mem "candidate_vsqrt_31" i.val := by
  have r0 : left.mem "vaddcmul_31" (i.val)=right.mem "candidate_vaddcmul_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original284Execution,candidate191Execution]
  rw [dense_at 512 "vsqrt_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vsqrt_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair284_same

theorem pair284_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original284.surfaceBody left=some lout)
    (re : run (model M) candidate191.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcmul_31" i.val=right.mem "candidate_vaddcmul_31" i.val)
    (i : Fin 512) : lout.mem "vsqrt_31" i.val=rout.mem "candidate_vsqrt_31" i.val := by
  have el : lout=(original284Execution M left).val := Option.some.inj (le.symm.trans (original284Execution M left).property)
  have er : rout=(candidate191Execution M right).val := Option.some.inj (re.symm.trans (candidate191Execution M right).property)
  rw [el,er]
  exact pair284_same M left right h0 i
#axiomsClean pair284_same_run

theorem pair285_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_31" i.val=right.mem "candidate_vsqrt_31" i.val)
    (i : Fin 512) :
    (original285Execution M left).val.mem "vdiv_31" i.val=
      (candidate223Execution M right).val.mem "candidate_vdiv_31" i.val := by
  have r0 : left.mem "vsqrt_31" (i.val)=right.mem "candidate_vsqrt_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original285Execution,candidate223Execution]
  rw [dense_at 512 "vdiv_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vdiv_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair285_same

theorem pair285_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original285.surfaceBody left=some lout)
    (re : run (model M) candidate223.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vsqrt_31" i.val=right.mem "candidate_vsqrt_31" i.val)
    (i : Fin 512) : lout.mem "vdiv_31" i.val=rout.mem "candidate_vdiv_31" i.val := by
  have el : lout=(original285Execution M left).val := Option.some.inj (le.symm.trans (original285Execution M left).property)
  have er : rout=(candidate223Execution M right).val := Option.some.inj (re.symm.trans (candidate223Execution M right).property)
  rw [el,er]
  exact pair285_same M left right h0 i
#axiomsClean pair285_same_run

theorem pair286_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_31" i.val=right.mem "candidate_vdiv_31" i.val)
    (i : Fin 512) :
    (original286Execution M left).val.mem "vadd_31" i.val=
      (candidate255Execution M right).val.mem "candidate_vadd_31" i.val := by
  have r0 : left.mem "vdiv_31" (i.val)=right.mem "candidate_vdiv_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original286Execution,candidate255Execution]
  rw [dense_at 512 "vadd_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vadd_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair286_same

theorem pair286_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original286.surfaceBody left=some lout)
    (re : run (model M) candidate255.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vdiv_31" i.val=right.mem "candidate_vdiv_31" i.val)
    (i : Fin 512) : lout.mem "vadd_31" i.val=rout.mem "candidate_vadd_31" i.val := by
  have el : lout=(original286Execution M left).val := Option.some.inj (le.symm.trans (original286Execution M left).property)
  have er : rout=(candidate255Execution M right).val := Option.some.inj (re.symm.trans (candidate255Execution M right).property)
  rw [el,er]
  exact pair286_same M left right h0 i
#axiomsClean pair286_same_run

theorem pair287_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vmul_62" i.val=right.mem "candidate_vmul_31" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_31" i.val=right.mem "candidate_vlerp_31" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_31" i.val=right.mem "candidate_vadd_31" i.val)
    (i : Fin 512) :
    (original287Execution M left).val.mem "vaddcdiv_31" i.val=
      (candidate287Execution M right).val.mem "candidate_vaddcdiv_31" i.val := by
  have r0 : left.mem "vmul_62" (i.val)=right.mem "candidate_vmul_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vlerp_31" (i.val)=right.mem "candidate_vlerp_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vadd_31" (i.val)=right.mem "candidate_vadd_31" (i.val) := by
    have bound : i.val<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  simp only [original287Execution,candidate287Execution]
  rw [dense_at 512 "vaddcdiv_31" _ _ i.val i.isLt,
    dense_at 512 "candidate_vaddcdiv_31" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2]
  try rfl
#axiomsClean pair287_same

theorem pair287_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original287.surfaceBody left=some lout)
    (re : run (model M) candidate287.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vmul_62" i.val=right.mem "candidate_vmul_31" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vlerp_31" i.val=right.mem "candidate_vlerp_31" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vadd_31" i.val=right.mem "candidate_vadd_31" i.val)
    (i : Fin 512) : lout.mem "vaddcdiv_31" i.val=rout.mem "candidate_vaddcdiv_31" i.val := by
  have el : lout=(original287Execution M left).val := Option.some.inj (le.symm.trans (original287Execution M left).property)
  have er : rout=(candidate287Execution M right).val := Option.some.inj (re.symm.trans (candidate287Execution M right).property)
  rw [el,er]
  exact pair287_same M left right h0 h1 h2 i
#axiomsClean pair287_same_run

theorem pair288_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 512, left.mem "vaddcdiv" i.val=right.mem "candidate_vaddcdiv" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vaddcdiv_1" i.val=right.mem "candidate_vaddcdiv_1" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vaddcdiv_2" i.val=right.mem "candidate_vaddcdiv_2" i.val)
    (h3 : ∀ i : Fin 512, left.mem "vaddcdiv_3" i.val=right.mem "candidate_vaddcdiv_3" i.val)
    (h4 : ∀ i : Fin 512, left.mem "vaddcdiv_4" i.val=right.mem "candidate_vaddcdiv_4" i.val)
    (h5 : ∀ i : Fin 512, left.mem "vaddcdiv_5" i.val=right.mem "candidate_vaddcdiv_5" i.val)
    (h6 : ∀ i : Fin 512, left.mem "vaddcdiv_6" i.val=right.mem "candidate_vaddcdiv_6" i.val)
    (h7 : ∀ i : Fin 512, left.mem "vaddcdiv_7" i.val=right.mem "candidate_vaddcdiv_7" i.val)
    (h8 : ∀ i : Fin 512, left.mem "vaddcdiv_8" i.val=right.mem "candidate_vaddcdiv_8" i.val)
    (h9 : ∀ i : Fin 512, left.mem "vaddcdiv_9" i.val=right.mem "candidate_vaddcdiv_9" i.val)
    (h10 : ∀ i : Fin 512, left.mem "vaddcdiv_10" i.val=right.mem "candidate_vaddcdiv_10" i.val)
    (h11 : ∀ i : Fin 512, left.mem "vaddcdiv_11" i.val=right.mem "candidate_vaddcdiv_11" i.val)
    (h12 : ∀ i : Fin 512, left.mem "vaddcdiv_12" i.val=right.mem "candidate_vaddcdiv_12" i.val)
    (h13 : ∀ i : Fin 512, left.mem "vaddcdiv_13" i.val=right.mem "candidate_vaddcdiv_13" i.val)
    (h14 : ∀ i : Fin 512, left.mem "vaddcdiv_14" i.val=right.mem "candidate_vaddcdiv_14" i.val)
    (h15 : ∀ i : Fin 512, left.mem "vaddcdiv_15" i.val=right.mem "candidate_vaddcdiv_15" i.val)
    (h16 : ∀ i : Fin 512, left.mem "vaddcdiv_16" i.val=right.mem "candidate_vaddcdiv_16" i.val)
    (h17 : ∀ i : Fin 512, left.mem "vaddcdiv_17" i.val=right.mem "candidate_vaddcdiv_17" i.val)
    (h18 : ∀ i : Fin 512, left.mem "vaddcdiv_18" i.val=right.mem "candidate_vaddcdiv_18" i.val)
    (h19 : ∀ i : Fin 512, left.mem "vaddcdiv_19" i.val=right.mem "candidate_vaddcdiv_19" i.val)
    (h20 : ∀ i : Fin 512, left.mem "vaddcdiv_20" i.val=right.mem "candidate_vaddcdiv_20" i.val)
    (h21 : ∀ i : Fin 512, left.mem "vaddcdiv_21" i.val=right.mem "candidate_vaddcdiv_21" i.val)
    (h22 : ∀ i : Fin 512, left.mem "vaddcdiv_22" i.val=right.mem "candidate_vaddcdiv_22" i.val)
    (h23 : ∀ i : Fin 512, left.mem "vaddcdiv_23" i.val=right.mem "candidate_vaddcdiv_23" i.val)
    (h24 : ∀ i : Fin 512, left.mem "vaddcdiv_24" i.val=right.mem "candidate_vaddcdiv_24" i.val)
    (h25 : ∀ i : Fin 512, left.mem "vaddcdiv_25" i.val=right.mem "candidate_vaddcdiv_25" i.val)
    (h26 : ∀ i : Fin 512, left.mem "vaddcdiv_26" i.val=right.mem "candidate_vaddcdiv_26" i.val)
    (h27 : ∀ i : Fin 512, left.mem "vaddcdiv_27" i.val=right.mem "candidate_vaddcdiv_27" i.val)
    (h28 : ∀ i : Fin 512, left.mem "vaddcdiv_28" i.val=right.mem "candidate_vaddcdiv_28" i.val)
    (h29 : ∀ i : Fin 512, left.mem "vaddcdiv_29" i.val=right.mem "candidate_vaddcdiv_29" i.val)
    (h30 : ∀ i : Fin 512, left.mem "vaddcdiv_30" i.val=right.mem "candidate_vaddcdiv_30" i.val)
    (h31 : ∀ i : Fin 512, left.mem "vaddcdiv_31" i.val=right.mem "candidate_vaddcdiv_31" i.val)
    (i : Fin 16384) :
    (original288Execution M left).val.mem "vstack" i.val=
      (candidate288Execution M right).val.mem "candidate_vstack" i.val := by
  have r0 : left.mem "vaddcdiv" ((i.val % 512))=right.mem "candidate_vaddcdiv" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  have r1 : left.mem "vaddcdiv_1" ((i.val % 512))=right.mem "candidate_vaddcdiv_1" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h1 ⟨_,bound⟩
  have r2 : left.mem "vaddcdiv_2" ((i.val % 512))=right.mem "candidate_vaddcdiv_2" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h2 ⟨_,bound⟩
  have r3 : left.mem "vaddcdiv_3" ((i.val % 512))=right.mem "candidate_vaddcdiv_3" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h3 ⟨_,bound⟩
  have r4 : left.mem "vaddcdiv_4" ((i.val % 512))=right.mem "candidate_vaddcdiv_4" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h4 ⟨_,bound⟩
  have r5 : left.mem "vaddcdiv_5" ((i.val % 512))=right.mem "candidate_vaddcdiv_5" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h5 ⟨_,bound⟩
  have r6 : left.mem "vaddcdiv_6" ((i.val % 512))=right.mem "candidate_vaddcdiv_6" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h6 ⟨_,bound⟩
  have r7 : left.mem "vaddcdiv_7" ((i.val % 512))=right.mem "candidate_vaddcdiv_7" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h7 ⟨_,bound⟩
  have r8 : left.mem "vaddcdiv_8" ((i.val % 512))=right.mem "candidate_vaddcdiv_8" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h8 ⟨_,bound⟩
  have r9 : left.mem "vaddcdiv_9" ((i.val % 512))=right.mem "candidate_vaddcdiv_9" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h9 ⟨_,bound⟩
  have r10 : left.mem "vaddcdiv_10" ((i.val % 512))=right.mem "candidate_vaddcdiv_10" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h10 ⟨_,bound⟩
  have r11 : left.mem "vaddcdiv_11" ((i.val % 512))=right.mem "candidate_vaddcdiv_11" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h11 ⟨_,bound⟩
  have r12 : left.mem "vaddcdiv_12" ((i.val % 512))=right.mem "candidate_vaddcdiv_12" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h12 ⟨_,bound⟩
  have r13 : left.mem "vaddcdiv_13" ((i.val % 512))=right.mem "candidate_vaddcdiv_13" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h13 ⟨_,bound⟩
  have r14 : left.mem "vaddcdiv_14" ((i.val % 512))=right.mem "candidate_vaddcdiv_14" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h14 ⟨_,bound⟩
  have r15 : left.mem "vaddcdiv_15" ((i.val % 512))=right.mem "candidate_vaddcdiv_15" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h15 ⟨_,bound⟩
  have r16 : left.mem "vaddcdiv_16" ((i.val % 512))=right.mem "candidate_vaddcdiv_16" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h16 ⟨_,bound⟩
  have r17 : left.mem "vaddcdiv_17" ((i.val % 512))=right.mem "candidate_vaddcdiv_17" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h17 ⟨_,bound⟩
  have r18 : left.mem "vaddcdiv_18" ((i.val % 512))=right.mem "candidate_vaddcdiv_18" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h18 ⟨_,bound⟩
  have r19 : left.mem "vaddcdiv_19" ((i.val % 512))=right.mem "candidate_vaddcdiv_19" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h19 ⟨_,bound⟩
  have r20 : left.mem "vaddcdiv_20" ((i.val % 512))=right.mem "candidate_vaddcdiv_20" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h20 ⟨_,bound⟩
  have r21 : left.mem "vaddcdiv_21" ((i.val % 512))=right.mem "candidate_vaddcdiv_21" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h21 ⟨_,bound⟩
  have r22 : left.mem "vaddcdiv_22" ((i.val % 512))=right.mem "candidate_vaddcdiv_22" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h22 ⟨_,bound⟩
  have r23 : left.mem "vaddcdiv_23" ((i.val % 512))=right.mem "candidate_vaddcdiv_23" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h23 ⟨_,bound⟩
  have r24 : left.mem "vaddcdiv_24" ((i.val % 512))=right.mem "candidate_vaddcdiv_24" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h24 ⟨_,bound⟩
  have r25 : left.mem "vaddcdiv_25" ((i.val % 512))=right.mem "candidate_vaddcdiv_25" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h25 ⟨_,bound⟩
  have r26 : left.mem "vaddcdiv_26" ((i.val % 512))=right.mem "candidate_vaddcdiv_26" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h26 ⟨_,bound⟩
  have r27 : left.mem "vaddcdiv_27" ((i.val % 512))=right.mem "candidate_vaddcdiv_27" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h27 ⟨_,bound⟩
  have r28 : left.mem "vaddcdiv_28" ((i.val % 512))=right.mem "candidate_vaddcdiv_28" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h28 ⟨_,bound⟩
  have r29 : left.mem "vaddcdiv_29" ((i.val % 512))=right.mem "candidate_vaddcdiv_29" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h29 ⟨_,bound⟩
  have r30 : left.mem "vaddcdiv_30" ((i.val % 512))=right.mem "candidate_vaddcdiv_30" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h30 ⟨_,bound⟩
  have r31 : left.mem "vaddcdiv_31" ((i.val % 512))=right.mem "candidate_vaddcdiv_31" ((i.val % 512)) := by
    have bound : (i.val % 512)<512 := by have hi:=i.isLt;omega
    exact h31 ⟨_,bound⟩
  simp only [original288Execution,candidate288Execution]
  rw [dense_at 16384 "vstack" _ _ i.val i.isLt,
    dense_at 16384 "candidate_vstack" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0,r1,r2,r3,r4,r5,r6,r7,r8,r9,r10,r11,r12,r13,r14,r15,r16,r17,r18,r19,r20,r21,r22,r23,r24,r25,r26,r27,r28,r29,r30,r31]
  try rfl
#axiomsClean pair288_same

theorem pair288_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original288.surfaceBody left=some lout)
    (re : run (model M) candidate288.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 512, left.mem "vaddcdiv" i.val=right.mem "candidate_vaddcdiv" i.val)
    (h1 : ∀ i : Fin 512, left.mem "vaddcdiv_1" i.val=right.mem "candidate_vaddcdiv_1" i.val)
    (h2 : ∀ i : Fin 512, left.mem "vaddcdiv_2" i.val=right.mem "candidate_vaddcdiv_2" i.val)
    (h3 : ∀ i : Fin 512, left.mem "vaddcdiv_3" i.val=right.mem "candidate_vaddcdiv_3" i.val)
    (h4 : ∀ i : Fin 512, left.mem "vaddcdiv_4" i.val=right.mem "candidate_vaddcdiv_4" i.val)
    (h5 : ∀ i : Fin 512, left.mem "vaddcdiv_5" i.val=right.mem "candidate_vaddcdiv_5" i.val)
    (h6 : ∀ i : Fin 512, left.mem "vaddcdiv_6" i.val=right.mem "candidate_vaddcdiv_6" i.val)
    (h7 : ∀ i : Fin 512, left.mem "vaddcdiv_7" i.val=right.mem "candidate_vaddcdiv_7" i.val)
    (h8 : ∀ i : Fin 512, left.mem "vaddcdiv_8" i.val=right.mem "candidate_vaddcdiv_8" i.val)
    (h9 : ∀ i : Fin 512, left.mem "vaddcdiv_9" i.val=right.mem "candidate_vaddcdiv_9" i.val)
    (h10 : ∀ i : Fin 512, left.mem "vaddcdiv_10" i.val=right.mem "candidate_vaddcdiv_10" i.val)
    (h11 : ∀ i : Fin 512, left.mem "vaddcdiv_11" i.val=right.mem "candidate_vaddcdiv_11" i.val)
    (h12 : ∀ i : Fin 512, left.mem "vaddcdiv_12" i.val=right.mem "candidate_vaddcdiv_12" i.val)
    (h13 : ∀ i : Fin 512, left.mem "vaddcdiv_13" i.val=right.mem "candidate_vaddcdiv_13" i.val)
    (h14 : ∀ i : Fin 512, left.mem "vaddcdiv_14" i.val=right.mem "candidate_vaddcdiv_14" i.val)
    (h15 : ∀ i : Fin 512, left.mem "vaddcdiv_15" i.val=right.mem "candidate_vaddcdiv_15" i.val)
    (h16 : ∀ i : Fin 512, left.mem "vaddcdiv_16" i.val=right.mem "candidate_vaddcdiv_16" i.val)
    (h17 : ∀ i : Fin 512, left.mem "vaddcdiv_17" i.val=right.mem "candidate_vaddcdiv_17" i.val)
    (h18 : ∀ i : Fin 512, left.mem "vaddcdiv_18" i.val=right.mem "candidate_vaddcdiv_18" i.val)
    (h19 : ∀ i : Fin 512, left.mem "vaddcdiv_19" i.val=right.mem "candidate_vaddcdiv_19" i.val)
    (h20 : ∀ i : Fin 512, left.mem "vaddcdiv_20" i.val=right.mem "candidate_vaddcdiv_20" i.val)
    (h21 : ∀ i : Fin 512, left.mem "vaddcdiv_21" i.val=right.mem "candidate_vaddcdiv_21" i.val)
    (h22 : ∀ i : Fin 512, left.mem "vaddcdiv_22" i.val=right.mem "candidate_vaddcdiv_22" i.val)
    (h23 : ∀ i : Fin 512, left.mem "vaddcdiv_23" i.val=right.mem "candidate_vaddcdiv_23" i.val)
    (h24 : ∀ i : Fin 512, left.mem "vaddcdiv_24" i.val=right.mem "candidate_vaddcdiv_24" i.val)
    (h25 : ∀ i : Fin 512, left.mem "vaddcdiv_25" i.val=right.mem "candidate_vaddcdiv_25" i.val)
    (h26 : ∀ i : Fin 512, left.mem "vaddcdiv_26" i.val=right.mem "candidate_vaddcdiv_26" i.val)
    (h27 : ∀ i : Fin 512, left.mem "vaddcdiv_27" i.val=right.mem "candidate_vaddcdiv_27" i.val)
    (h28 : ∀ i : Fin 512, left.mem "vaddcdiv_28" i.val=right.mem "candidate_vaddcdiv_28" i.val)
    (h29 : ∀ i : Fin 512, left.mem "vaddcdiv_29" i.val=right.mem "candidate_vaddcdiv_29" i.val)
    (h30 : ∀ i : Fin 512, left.mem "vaddcdiv_30" i.val=right.mem "candidate_vaddcdiv_30" i.val)
    (h31 : ∀ i : Fin 512, left.mem "vaddcdiv_31" i.val=right.mem "candidate_vaddcdiv_31" i.val)
    (i : Fin 16384) : lout.mem "vstack" i.val=rout.mem "candidate_vstack" i.val := by
  have el : lout=(original288Execution M left).val := Option.some.inj (le.symm.trans (original288Execution M left).property)
  have er : rout=(candidate288Execution M right).val := Option.some.inj (re.symm.trans (candidate288Execution M right).property)
  rw [el,er]
  exact pair288_same M left right h0 h1 h2 h3 h4 h5 h6 h7 h8 h9 h10 h11 h12 h13 h14 h15 h16 h17 h18 h19 h20 h21 h22 h23 h24 h25 h26 h27 h28 h29 h30 h31 i
#axiomsClean pair288_same_run

theorem pair289_same {α : Type} [Inhabited α] (M : Algebra α) (left right : State α)
    (h0 : ∀ i : Fin 16384, left.mem "vstack" i.val=right.mem "candidate_vstack" i.val)
    (i : Fin 16384) :
    (original289Execution M left).val.mem "out" i.val=
      (candidate289Execution M right).val.mem "out" i.val := by
  have r0 : left.mem "vstack" (((((i.val / 512) % 32) * 512) + (i.val % 512)))=right.mem "candidate_vstack" (((((i.val / 512) % 32) * 512) + (i.val % 512))) := by
    have bound : ((((i.val / 512) % 32) * 512) + (i.val % 512))<16384 := by have hi:=i.isLt;omega
    exact h0 ⟨_,bound⟩
  simp only [original289Execution,candidate289Execution]
  rw [dense_at 16384 "out" _ _ i.val i.isLt,
    dense_at 16384 "out" _ _ i.val i.isLt]
  try simp only [ofFloat,toFloat,integralMod,Broadcast.leftIndex,Broadcast.rightIndex,id_eq]
  try simp only [r0]
  try rfl
#axiomsClean pair289_same

theorem pair289_same_run {α : Type} [Inhabited α] (M : Algebra α)
    (left right lout rout : State α)
    (le : run (model M) original289.surfaceBody left=some lout)
    (re : run (model M) candidate289.surfaceBody right=some rout)
    (h0 : ∀ i : Fin 16384, left.mem "vstack" i.val=right.mem "candidate_vstack" i.val)
    (i : Fin 16384) : lout.mem "out" i.val=rout.mem "out" i.val := by
  have el : lout=(original289Execution M left).val := Option.some.inj (le.symm.trans (original289Execution M left).property)
  have er : rout=(candidate289Execution M right).val := Option.some.inj (re.symm.trans (candidate289Execution M right).property)
  rw [el,er]
  exact pair289_same M left right h0 i
#axiomsClean pair289_same_run

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
