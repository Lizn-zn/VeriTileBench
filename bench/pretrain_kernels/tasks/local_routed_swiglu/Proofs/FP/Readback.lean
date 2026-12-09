import bench.pretrain_kernels.tasks.local_routed_swiglu.Proofs.FP.ExecutionStage

namespace VeriTile.Triton.FP.RoutedSwiGLU
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
open VeriTile.Triton.FP.RotaryPair (Carrier)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 12000000
set_option linter.unusedSimpArgs false


def outputValue (M : Algebra Carrier) (candidate : Bool) (gate up weight : Carrier) : Carrier :=
  let p := some ComputeDType.fp32
  let gate := M.cast p .bf16 .real gate
  let sigma := M.unary p .sigmoid gate
  let silu := M.binary (if candidate then none else p) .real .mul gate sigma
  let product :=
    if candidate then
      M.cast none .bf16 .bf16 (M.binary none .bf16 .mul (M.cast none .real .bf16 silu) up)
    else
      M.cast none .real .bf16 (M.fp32Load (M.cast p .real .real
        (M.binary p .real .mul (M.cast p .real .real silu) (M.cast p .bf16 .real up))))
  M.cast none .bf16 .bf16 (M.binary none .bf16 .mul product weight)

theorem original_at_zero (M : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier) :
    (originalExecution M n initial).val.mem "out" 0 =
      Cell.mk .bf16 (outputValue M Bool.false
        ((initial.mem "input0" 0).read .bf16) ((initial.mem "input0" 640).read .bf16)
        ((initial.mem "input1" 0).read .bf16)) := by
  simp only [originalExecution]
  rw [dense_at n "out" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "vmul_1" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "vto_copy_2" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "vmul" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "vto_copy_1" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_other n "vto_copy_1" _ _ "vsilu" 0 (by decide)]
  rw [dense_at n "vsilu" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "vto_copy" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  try rw [dense_other n "vto_copy_2" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "vmul" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "vto_copy_1" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "vsilu" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "vto_copy" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "vsilu" _ _ "input0" 640 (by decide)]
  try rw [dense_other n "vto_copy" _ _ "input0" 640 (by decide)]
  rfl

theorem candidate_at_zero (M : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier) :
    (candidateExecution M n initial).val.mem "out" 0 =
      Cell.mk .bf16 (outputValue M Bool.true
        ((initial.mem "input0" 0).read .bf16) ((initial.mem "input0" 640).read .bf16)
        ((initial.mem "input1" 0).read .bf16)) := by
  simp only [candidateExecution]
  rw [dense_at n "out" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "candidate_vmul_1" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "candidate_vmul" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  rw [dense_at n "candidate_vsilu" _ _ 0 positive]
  simp only [ofFloat,toFloat,integralMod,numeric,numericLt,numericLe,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,
    Cell.read_same,id_eq]
  try rw [dense_other n "candidate_vmul" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "candidate_vsilu" _ _ "input1" 0 (by decide)]
  try rw [dense_other n "candidate_vsilu" _ _ "input0" 640 (by decide)]
  rfl

#axiomsClean original_at_zero
#axiomsClean candidate_at_zero
end
end VeriTile.Triton.FP.RoutedSwiGLU
