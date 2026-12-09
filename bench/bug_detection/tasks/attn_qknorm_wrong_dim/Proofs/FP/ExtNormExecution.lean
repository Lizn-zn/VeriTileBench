import bench.support.FP.Lemmas.QKNormDimension.ExtFormula
import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtModel
import bench.support.FP.Rounded.Model

namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 2500000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 5000

structure QueryRegs (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) : Prop where
  setup : Ready rest s
  kv : s.regs .nat [] "kv"=some (fun _=>head)
  headIndex : s.regs .nat [] "head"=some (fun _=>head)
  allh : candidate=Bool.true → s.regs .nat [2048] "allh"=some (fun i=>i.1.val)
  query : s.regs .bf16 [16,128] "q"=some (normalizedQuery rest candidate s.mem head)

structure KeyRegs (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) : Prop where
  setup : Ready rest s
  kv : s.regs .nat [] "kv"=some (fun _=>head)
  headIndex : s.regs .nat [] "head"=some (fun _=>head)
  query : s.regs .bf16 [16,128] "q"=some (normalizedQuery rest candidate s.mem head)
  key : s.regs .bf16 [128,16] "k"=some (normalizedKey rest candidate s.mem head)

private theorem compose {M : Algebra Ext} {a b : List ComputeStmt} {initial mid final : State Ext}
    (before : run M a initial=some mid) (after : run M b mid=some final) :
    run M (a++b) initial=some final := by
  rw [run_append,before]
  exact after

def queryLoadCode (candidate : Bool) :=
  (queryCode candidate 16 16 128).take (if candidate then 7 else 4)

def queryComputeCode (candidate : Bool) :=
  (queryCode candidate 16 16 128).drop (if candidate then 7 else 4)

theorem query_split (candidate : Bool) :
    queryCode candidate 16 16 128=queryLoadCode candidate++queryComputeCode candidate :=
  (List.take_append_drop (if candidate then 7 else 4) _).symm

structure QueryLoaded (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) : Prop where
  tile : s.regs .real [16,128] "q"=some (loadedQuery rest s.mem head)
  weight : s.regs .real [128] "qw"=some (fun i=>loadedWeight rest "qw" s.mem i.1)
  all : candidate=Bool.true → s.regs .real [16,2048] "allq"=some (allQueries rest s.mem)

def queryLoad (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : Ready rest s) :
    {t : State Ext // run (profile rest) (queryLoadCode candidate) (s.setReg "head" .nat [] (fun _=>head))=some t} := by
  cases candidate
  · refine ⟨?_,?_⟩
    swap
    simp [queryLoadCode,queryCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      ready.r,ready.j,ready.h,ready.scale,integralFloorDiv,Nat.div_one,integralMod] <;> rfl
  · refine ⟨?_,?_⟩
    swap
    simp [queryLoadCode,queryCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      ready.r,ready.j,ready.h,ready.scale,integralFloorDiv,Nat.div_one,integralMod] <;> rfl

theorem query_loaded (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : Ready rest s) :
    QueryLoaded rest candidate head (queryLoad rest candidate head s ready).val := by
  cases candidate
  · constructor
    · simp [queryLoad,State.setReg,loadedQuery,widen,OnExt.qValues,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv] <;> rfl
    · simp [queryLoad,State.setReg,loadedWeight,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl
    · intro impossible; cases impossible
  · constructor
    · simp [queryLoad,State.setReg,loadedQuery,widen,OnExt.qValues,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv] <;> rfl
    · simp [queryLoad,State.setReg,loadedWeight,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl
    · intro _
      simp [queryLoad,State.setReg,allQueries,widen,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl

def queryComputeWith (M : Algebra Ext) (candidate : Bool) (s : State Ext)
    (tile : Values Ext .real [16,128]) (weights : Values Ext .real [128]) (wide : Values Ext .real [16,2048])
    (tileReg : s.regs .real [16,128] "q"=some tile)
    (weightReg : s.regs .real [128] "qw"=some weights)
    (wideReg : candidate=Bool.true → s.regs .real [16,2048] "allq"=some wide) :
    {t : State Ext // run M (queryComputeCode candidate) s=some t} := by
  cases candidate
  · refine ⟨?_,?_⟩
    swap
    simp [queryComputeCode,queryCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      tileReg,weightReg] <;> rfl
  · have all := wideReg rfl
    refine ⟨?_,?_⟩
    swap
    simp [queryComputeCode,queryCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      tileReg,weightReg,all] <;> rfl

def queryCompute (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (given : QueryLoaded rest candidate head s) :
    {t : State Ext // run (profile rest) (queryComputeCode candidate) s=some t} :=
  queryComputeWith (profile rest) candidate s (loadedQuery rest s.mem head)
    (fun i=>loadedWeight rest "qw" s.mem i.1) (allQueries rest s.mem)
    given.tile given.weight given.all

def queryStage (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : Ready rest s) :
    {t : State Ext // run (profile rest) (queryCode candidate 16 16 128) (s.setReg "head" .nat [] (fun _=>head))=some t} := by
  let first := queryLoad rest candidate head s ready
  let last := queryCompute rest candidate head first.val (query_loaded rest candidate head s ready)
  refine ⟨last.val,?_⟩
  rw [query_split]
  exact compose first.property last.property

theorem query_memory (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : Ready rest s) :
    (queryStage rest candidate head s ready).val.mem=s.mem := by
  cases candidate <;> rfl

theorem query_registers (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : Ready rest s) :
    QueryRegs rest candidate head (queryStage rest candidate head s ready).val := by
  cases candidate
  · constructor
    · constructor <;> simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,ready.r,ready.j,ready.h,ready.scale]
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.div_one]
      funext i
      change head/1=head
      exact Nat.div_one head
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.div_one]
    · intro impossible; cases impossible
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,normalizedQuery,loadedQuery,OnExt.qValues,
        loadedWeight,widen,applyNorm,inverse,queryTotal,square,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl
  · constructor
    · constructor <;> simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,ready.r,ready.j,ready.h,ready.scale]
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.div_one]
      funext i
      change head/1=head
      exact Nat.div_one head
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.div_one]
    · intro _
      simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,bop,Broadcast.leftIndex,Broadcast.rightIndex,Nat.div_one]
    · simp [queryStage,queryLoad,queryCompute,queryComputeWith,State.setReg,normalizedQuery,loadedQuery,OnExt.qValues,
        loadedWeight,allQueries,widen,applyNorm,inverse,queryTotal,square,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl

def keyLoadCode (candidate : Bool) :=
  (keyCode candidate 16 16 128).take (if candidate then 5 else 3)

def keyComputeCode (candidate : Bool) :=
  (keyCode candidate 16 16 128).drop (if candidate then 5 else 3)

theorem key_split (candidate : Bool) :
    keyCode candidate 16 16 128=keyLoadCode candidate++keyComputeCode candidate :=
  (List.take_append_drop (if candidate then 5 else 3) _).symm

structure KeyLoaded (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) : Prop where
  tile : s.regs .real [128,16] "k"=some (loadedKey rest s.mem head)
  weight : s.regs .real [128] "kw"=some (fun i=>loadedWeight rest "kw" s.mem i.1)
  all : candidate=Bool.true → s.regs .real [2048,16] "allk"=some (allKeys rest s.mem)

def keyLoad (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : QueryRegs rest candidate head s) :
    {t : State Ext // run (profile rest) (keyLoadCode candidate) s=some t} := by
  cases candidate
  · refine ⟨?_,?_⟩
    swap
    simp [keyLoadCode,keyCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      ready.setup.r,ready.setup.j,ready.setup.h,ready.kv,integralFloorDiv,Nat.div_one,integralMod] <;> rfl
  · have allh := ready.allh rfl
    refine ⟨?_,?_⟩
    swap
    simp [keyLoadCode,keyCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      ready.setup.r,ready.setup.j,ready.setup.h,ready.kv,integralFloorDiv,Nat.div_one,integralMod,allh] <;> rfl

theorem key_loaded (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : QueryRegs rest candidate head s) :
    KeyLoaded rest candidate head (keyLoad rest candidate head s ready).val := by
  cases candidate
  · constructor
    · simp [keyLoad,State.setReg,loadedKey,widen,OnExt.kValues,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv] <;> rfl
    · simp [keyLoad,State.setReg,loadedWeight,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl
    · intro impossible; cases impossible
  · constructor
    · simp [keyLoad,State.setReg,loadedKey,widen,OnExt.kValues,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv] <;> rfl
    · simp [keyLoad,State.setReg,loadedWeight,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop] <;> rfl
    · intro _
      simp [keyLoad,State.setReg,allKeys,widen,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl

def keyComputeWith (M : Algebra Ext) (candidate : Bool) (s : State Ext)
    (tile : Values Ext .real [128,16]) (weights : Values Ext .real [128]) (wide : Values Ext .real [2048,16])
    (tileReg : s.regs .real [128,16] "k"=some tile)
    (weightReg : s.regs .real [128] "kw"=some weights)
    (wideReg : candidate=Bool.true → s.regs .real [2048,16] "allk"=some wide) :
    {t : State Ext // run M (keyComputeCode candidate) s=some t} := by
  cases candidate
  · refine ⟨?_,?_⟩
    swap
    simp [keyComputeCode,keyCode,headBody,source,originalSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      tileReg,weightReg] <;> rfl
  · have all := wideReg rfl
    refine ⟨?_,?_⟩
    swap
    simp [keyComputeCode,keyCode,headBody,source,candidateSource,ComputeKernel.surfaceBody,run,step,
      evalExpr,evalComputeOp,evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,
      ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,TileShape.axisDim,
      tileReg,weightReg,all] <;> rfl

def keyCompute (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (given : KeyLoaded rest candidate head s) :
    {t : State Ext // run (profile rest) (keyComputeCode candidate) s=some t} :=
  keyComputeWith (profile rest) candidate s (loadedKey rest s.mem head)
    (fun i=>loadedWeight rest "kw" s.mem i.1) (allKeys rest s.mem)
    given.tile given.weight given.all

def keyStage (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : QueryRegs rest candidate head s) :
    {t : State Ext // run (profile rest) (keyCode candidate 16 16 128) s=some t} := by
  let first := keyLoad rest candidate head s ready
  let last := keyCompute rest candidate head first.val (key_loaded rest candidate head s ready)
  refine ⟨last.val,?_⟩
  rw [key_split]
  exact compose first.property last.property

theorem key_memory (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext) (ready : QueryRegs rest candidate head s) :
    (keyStage rest candidate head s ready).val.mem=s.mem := by
  cases candidate <;> rfl

theorem key_registers (rest : Algebra Ext) (candidate : Bool) (head : Nat) (s : State Ext)
    (ready : QueryRegs rest candidate head s) :
    KeyRegs rest candidate head (keyStage rest candidate head s ready).val := by
  cases candidate
  · constructor
    · constructor <;> simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.kv]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.headIndex]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.query]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,normalizedKey,loadedKey,OnExt.kValues,
        loadedWeight,widen,applyNorm,inverse,keyTotal,square,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl
  · constructor
    · constructor <;> simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.setup.r,ready.setup.j,ready.setup.h,ready.setup.scale]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.kv]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.headIndex]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,ready.query]
    · simp [keyStage,keyLoad,keyCompute,keyComputeWith,State.setReg,normalizedKey,loadedKey,OnExt.kValues,
        loadedWeight,allKeys,widen,applyNorm,inverse,keyTotal,square,ofFloat,toFloat,
        Broadcast.leftIndex,Broadcast.rightIndex,bop,integralFloorDiv,integralMod] <;> rfl

#axiomsClean query_registers
#axiomsClean key_registers
end
end VeriTile.Triton.FP.QKNormDimension.Rounded
