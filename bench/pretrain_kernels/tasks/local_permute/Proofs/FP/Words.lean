import bench.pretrain_kernels.tasks.local_permute.Proofs.FP.Source
import VeriTile.Triton.Float.ScalarOps
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.PermutePair
open VeriTile Triton FP.Structural
noncomputable section

structure Word where
  bf : FP.Value .bf16
  f32 : FP.Value .fp32
  binary64 : BitVec 64

def minus64 : BitVec 64 := 0x8000000000000000
def minus16 : FP.Value .bf16 := FP.Value.zero .bf16 Bool.true
def plus16 : FP.Value .bf16 := FP.Value.zero .bf16

def store16 (w : FP.Value .bf16) : Word := ⟨w,FP.cast .fp32 .ieeeValue w,0⟩
def store32 (w : FP.Value .fp32) : Word := ⟨FP.cast .bf16 .ieeeValue w,w,0⟩
def negativeInput : Word := ⟨minus16,FP.Value.zero .fp32 Bool.true,minus64⟩
instance : Inhabited Word := ⟨store16 plus16⟩

def castZero (rest : Algebra Word) (p : Option ComputeDType)
    (src dst : FloatDType) (x : Word) : Word :=
  if src=dst then x else
  match src,dst with
  | .real,.bf16 =>
      if x.binary64=minus64 then store16 minus16
      else if x.binary64=0 then store16 plus16
      else rest.cast p src dst x
  | .fp32,.bf16 => store16 (FP.cast .bf16 .ieeeValue x.f32)
  | _,_ => rest.cast p src dst x

/-- Only signed zeros are read from the FP64 input on this witness.
FP32 comparisons and the BF16 accumulation use ordered IEEE predicates and addition. -/
def profile (rest : Algebra Word) : Algebra Word :=
  {rest with
    literal := fun p d x =>
      if x=0 then if d=.bf16 then store16 plus16 else store32 (FP.Value.zero .fp32)
      else rest.literal p d x
    cast := castZero rest
    binary := fun p dtype op x y =>
      match dtype,op with
      | .bf16,.add => store16 (FP.add .ieeeValue x.bf y.bf)
      | _,_ => rest.binary p dtype op x y
    compareEq := fun _ _=>some (fun x y=>FP.eq .ieeeValue x.f32 y.f32)
    compareLt := fun _ _=>some (fun x y=>FP.lt .ieeeValue x.f32 y.f32)
    fp32Load := id}

def sample : State Word where
  mem := fun r _=>Cell.mk .real (if r="input0" then negativeInput else store32 (FP.Value.zero .fp32))
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun dtype _ _=>defaultValue dtype

theorem signedZeroAddition : FP.add .ieeeValue plus16 minus16=plus16 := by kernel_decide
theorem initialWord (i : Nat) : (sample.mem "input0" i).read .real=negativeInput := rfl
theorem fp64_narrow (rest : Algebra Word) (p : Option ComputeDType) :
    (profile rest).cast p .real .bf16 negativeInput=store16 minus16 := by
  simp [profile,castZero,negativeInput,show FloatDType.real≠.bf16 by decide]

theorem output_words_differ : Cell.mk .bf16 (store16 minus16) ≠ Cell.mk .bf16 (store16 plus16) := by
  intro same
  have eq := congrArg (fun c : Cell Word=>(c.read .bf16).bf) same
  exact (show minus16≠plus16 from by kernel_decide) eq

#axiomsClean signedZeroAddition
#axiomsClean fp64_narrow
#axiomsClean output_words_differ
end
end VeriTile.Triton.FP.PermutePair
