import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.Model
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MaskFill.Profile

namespace VeriTile.Triton.FP.OnlineSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17500
set_option maxHeartbeats 9500000
set_option linter.unusedSimpArgs false

def valueWord (key : Nat) := if key=0 then sample16 else zero16

structure SampleMemory (mem : RegionName → Nat → Cell Carrier) : Prop where
  q : ∀ n, mem "q" n=Cell.mk .bf16 (value16 zero16)
  k : ∀ n, mem "k" n=Cell.mk .bf16 (value16 zero16)
  v : ∀ n, mem "v" n=Cell.mk .bf16 (value16 (valueWord (n/128%64)))

theorem value_input (mem : RegionName → Nat → Cell Carrier) (sample : SampleMemory mem)
    (head : Nat) (row : Fin 64) (col : Fin 128) :
    Generic.vValues mem 64 128 head (row,col,PUnit.unit)=value16 (valueWord row.val) := by
  have j := col.isLt
  have k := row.isLt
  have exactIndex : ((head*64+row.val)*128+col.val)/128%64=row.val := by omega
  simp only [Generic.vValues,sample.v,read_written,exactIndex]

theorem strict_scale (rest : Algebra Carrier) :
    Generic.scale (profile rest) (dot16 rest) (dot16_available rest)=value32 scaleWord := by
  change Generic.scale (model rest) (dot16 rest) (dot16_available rest)=_
  unfold Generic.scale
  have left : (model rest).literal (some .fp32) .real 128=value32 (FP.Value.ofBits .fp32 0x43000000) := by simp [model]
  have right : (model rest).literal (some .fp32) .real (-1/2)=value32 (FP.Value.ofBits .fp32 0xbf000000) := by
    norm_num [model]
  rw [left,right]
  rfl

def logitWord (row key : Nat) := if row<key then inf32 else zero32

theorem original_score (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) (row key : Fin 64) :
    Generic.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (row,key,PUnit.unit)=value32 (logitWord row.val key.val) := by
  let a := Generic.qValues mem 64 128 head
  let b := Generic.kValues mem 64 128 head
  have aZero (j : Fin 128) : a (row,j,PUnit.unit)=value16 zero16 := by simp only [a,Generic.qValues,sample.q,read_written]
  have bZero (j : Fin 128) : b (j,key,PUnit.unit)=value16 zero16 := by simp only [b,Generic.kValues,sample.k,read_written]
  have dotEq : dot16 rest a b (row,key,PUnit.unit)=value32 zero32 :=
    (ordered_words rest a b row key (fun _=>zero16) (fun _=>zero16) aZero bZero).trans
      (congrArg value32 (dot_zero 128))
  have zeroLiteral : (profile rest).literal (some .fp32) .real 0=value32 zero32 :=
    literal_zero rest (some .fp32)
  unfold Generic.scores
  dsimp only [Generic.dotValues]
  rw [dotEq,strict_scale,zeroLiteral]
  by_cases h : row.val<key.val
  · simp only [logitWord,h,if_pos,if_false]
    change value32 (FP.add .ieeeValue
      (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (FP.cast .bf16 .ieeeValue zero32)) scaleWord) inf32)=_
    decide +kernel
  · simp only [logitWord,h,if_true,if_false]
    change value32 (FP.add .ieeeValue
      (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (FP.cast .bf16 .ieeeValue zero32)) scaleWord) zero32)=_
    decide +kernel

def selectedRow : Fin 64 := 2

def score64 (key : Fin 64) := logitWord 2 key.val
def e64 (key : Fin 64) := if key.val<3 then one32 else zero32
def p64 (key : Fin 64) := if key.val<3 then third16 else zero16

theorem maximum_words :
    (List.finRange 64).foldl (fun a j=>FP.MaximumExact.maximumValue a (score64 j)) inf32=zero32 := by decide +kernel
theorem sum_words :
    (List.finRange 64).foldl (fun a j=>FP.add .ieeeValue a (e64 j)) zero32=three := by decide +kernel
theorem original_final_words :
    FP.cast .bf16 .ieeeValue (wordDot 64 p64 (fun j=>valueWord j.val))=FP.Value.ofBits .bf16 0x3e2e := by
  decide +kernel

theorem selected_max (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) :
    (profile rest).reduceMax (some .fp32) (shape:=[64,64]) 1 Bool.true
      (Generic.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head)
      (selectedRow,(0:Fin 1),PUnit.unit)=value32 zero32 := by
  let s := Generic.scores (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
  have rows : (fun k : Fin 64=>(s (selectedRow,k,PUnit.unit)).2) = score64 := by
    funext k
    exact congrArg Prod.snd (original_score rest mem sample head selectedRow k)
  have foldEq := congrArg (fun f : Fin 64 → FP.Value .fp32=>value32
    ((List.finRange 64).foldl (fun a j=>FP.MaximumExact.maximumValue a (f j)) inf32)) rows
  exact (maximum_row rest (some .fp32) s selectedRow).trans
    (foldEq.trans (congrArg value32 maximum_words))

def originalExp (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier) (head : Nat) :
    Values Carrier .real [64,64] :=
  let M := profile rest
  let scores := Generic.scores M (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
  fun i=>M.unary (some .fp32) .exp (M.binary (some .fp32) .real .sub
    (scores i) (M.reduceMax (some .fp32) (shape:=[64,64]) 1 Bool.true scores (i.1,(0:Fin 1),PUnit.unit)))

theorem selected_exp (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) (k : Fin 64) :
    originalExp rest mem head (selectedRow,k,PUnit.unit)=value32 (e64 k) := by
  unfold originalExp
  dsimp only
  rw [original_score rest mem sample head selectedRow k,selected_max rest mem sample head]
  have relation : (selectedRow.val<k.val) ↔ ¬k.val<3 := by change 2<k.val ↔ ¬k.val<3; omega
  change value32 (FP.ExponentialExact.tlExp (expResidual rest)
    (FP.sub .ieeeValue (logitWord selectedRow.val k.val) zero32))=_
  by_cases hk : k.val<3
  · have enabled : ¬selectedRow.val<k.val := fun h=>relation.mp h hk
    simp only [logitWord,enabled,if_false,e64,hk,if_true,zero_sub_zero,exp_zero]
  · have blocked := relation.mpr hk
    simp only [logitWord,blocked,if_true,e64,hk,if_false,inf_sub_zero,exp_inf]

theorem selected_sum (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) :
    (profile rest).reduceSum (some .fp32) (shape:=[64,64]) 1 Bool.true (originalExp rest mem head)
      (selectedRow,(0:Fin 1),PUnit.unit)=value32 three := by
  let e := originalExp rest mem head
  have rows : (fun k : Fin 64=>(e (selectedRow,k,PUnit.unit)).2) = e64 := by
    funext k
    exact congrArg Prod.snd (selected_exp rest mem sample head k)
  have foldEq := congrArg (fun f : Fin 64 → FP.Value .fp32=>value32
    ((List.finRange 64).foldl (fun a j=>FP.add .ieeeValue a (f j)) zero32)) rows
  exact (sum_row rest (some .fp32) e selectedRow).trans (foldEq.trans (congrArg value32 sum_words))

theorem selected_probability (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) (k : Fin 64) :
    Generic.probabilities (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (selectedRow,k,PUnit.unit)=value16 (p64 k) := by
  change (profile rest).cast none .real .bf16 ((profile rest).binary (some .fp32) .real .div
    (originalExp rest mem head (selectedRow,k,PUnit.unit))
    ((profile rest).reduceSum (some .fp32) (shape:=[64,64]) 1 Bool.true
      (originalExp rest mem head) (selectedRow,(0:Fin 1),PUnit.unit)))=_
  rw [selected_exp rest mem sample head k,selected_sum rest mem sample head]
  change value16 (FP.cast .bf16 .ieeeValue (FP.div .ieeeValue (e64 k) three))=_
  by_cases hk : k.val<3
  · simp only [e64,p64,hk,if_true,third_div,round_probability]
  · simp only [e64,p64,hk,if_false]
    have h : FP.cast .bf16 .ieeeValue (FP.div .ieeeValue zero32 three)=zero16 := by decide +kernel
    rw [h]

theorem original_value (rest : Algebra Carrier) (mem : RegionName → Nat → Cell Carrier)
    (sample : SampleMemory mem) (head : Nat) (col : Fin 128) :
    Generic.resultValues (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
      (selectedRow,col,PUnit.unit)=value16 (FP.Value.ofBits .bf16 0x3e2e) := by
  let a := Generic.probabilities (profile rest) (dot16 rest) (dot16_available rest) Bool.false mem 64 128 head
  let b := Generic.vValues mem 64 128 head
  have same : dot16 rest a b (selectedRow,col,PUnit.unit)=value32 (wordDot 64 p64 (fun j=>valueWord j.val)) :=
    ordered_words rest a b selectedRow col p64 (fun j=>valueWord j.val)
      (selected_probability rest mem sample head) (fun j=>value_input mem sample head j col)
  change (profile rest).cast none .fp32 .bf16 (dot16 rest a b (selectedRow,col,PUnit.unit))=_
  rw [same]
  exact congrArg value16 original_final_words

#axiomsClean original_value
end
end VeriTile.Triton.FP.OnlineSoftmax
