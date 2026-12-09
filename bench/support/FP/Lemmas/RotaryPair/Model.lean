import bench.support.FP.Lemmas.RotaryPair.Source
import bench.support.FP.Lemmas.RotaryPair.TrigWords
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Triton.DSL.PythonConstants

namespace VeriTile.Triton.FP.RotaryPair
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 6000000

inductive Carrier where
  | bf (word : FP.Value .bf16)
  | sf (word : FP.Value .fp32)
  | df (value : FP.Decoded)
  deriving DecidableEq

def toSingle : Carrier → FP.Value .fp32
  | .bf a => FP.cast .fp32 .ieeeValue a
  | .sf a => a
  | .df (.finite s a) => FP.round .fp32 .ieeeValue (if s then -a else a) s
  | .df (.infinity s) => .infinity .fp32 s
  | .df (.nan ..) => .qNaN .fp32

def toBF (a : Carrier) : FP.Value .bf16 :=
  match a with
  | .bf a => a
  | _ => FP.cast .bf16 .ieeeValue (toSingle a)

def toDouble : Carrier → FP.Decoded
  | .bf a => a.decode
  | .sf a => a.decode
  | .df a => a

def doubleRound (q : Rat) (negativeZero : Bool := Bool.false) : FP.Decoded :=
  let negative := if q = 0 then negativeZero else decide (q < 0)
  match DSL.PythonConstants.roundBinary 53 (-1074) 1023 q with
  | some r => .finite negative r.abs
  | none => .infinity negative

def signed (s : Bool) (a : Rat) : Rat := if s then -a else a

def doubleNeg : FP.Decoded → FP.Decoded
  | .finite s a => .finite (!s) a
  | .infinity s => .infinity (!s)
  | .nan s t a => .nan (!s) t a

def integerLiteral (x : ℝ) : Option Int :=
  if x=2 then some 2
  else if x=32 then some 32
  else if x=128 then some 128
  else if x=10000 then some 10000
  else if x=-2 then some (-2)
  else none

def lit (p : Option ComputeDType) (n : Int) : Carrier :=
  if p = some .fp64 then .df (doubleRound n) else .sf (FP.round .fp32 .ieeeValue n)

def operate32 (op : Binary) (a b : FP.Value .fp32) : Option (FP.Value .fp32) :=
  match op with
  | .add => some (FP.add .ieeeValue a b)
  | .mul => some (FP.mul .ieeeValue a b)
  | .div => some (FP.div .ieeeValue a b)
  | .pow =>
    if a.toRat?.any (0 < ·) && b.toRat? = some 0 then some (FP.round .fp32 .ieeeValue 1) else none
  | _ => none

def operate16 (op : Binary) (a b : FP.Value .bf16) : Option (FP.Value .bf16) :=
  match op with
  | .add => some (FP.add .ieeeValue a b)
  | .mul => some (FP.mul .ieeeValue a b)
  | _ => none

def operate64 (op : Binary) (a b : FP.Decoded) : Option FP.Decoded :=
  match a,b with
  | .finite sa ra,.finite sb rb => match op with
    | .add => some (doubleRound (signed sa ra + signed sb rb) (sa && sb))
    | .mul => some (doubleRound (signed sa ra * signed sb rb) (sa != sb))
    | .div => if rb=0 then none else some (doubleRound (signed sa ra / signed sb rb) (sa != sb))
    | .pow => if !sa && ra>0 && rb=0 then some (doubleRound 1) else none
    | _ => none
  | _,_ => none

def compute (rest : Algebra Carrier) (p : Option ComputeDType) (d : FloatDType)
    (op : Binary) (a b : Carrier) : Carrier :=
  let fallback := rest.binary p d op a b
  if d=.bf16 then ((operate16 op (toBF a) (toBF b)).map Carrier.bf).getD fallback
  else if p=some .fp64 then ((operate64 op (toDouble a) (toDouble b)).map Carrier.df).getD fallback
  else ((operate32 op (toSingle a) (toSingle b)).map Carrier.sf).getD fallback

def trig (cosine : Bool) (word : FP.Value .fp32) : Option (FP.Value .fp32) :=
  if word.abs = FP.Value.zero .fp32 then
    some (if cosine then FP.round .fp32 .ieeeValue 1 else word)
  else if word = FP.round .fp32 .ieeeValue 1 then
    some (if cosine then RotaryWords.cosineOne else RotaryWords.sineOne)
  else none

def op1 (rest : Algebra Carrier) (p : Option ComputeDType) (op : Unary) (a : Carrier) : Carrier :=
  match op with
  | .neg .bf16 => .bf (toBF a).neg
  | .neg _ =>
    if p=some .fp64 then .df (doubleNeg (toDouble a)) else .sf (toSingle a).neg
  | .cos => ((trig Bool.true (toSingle a)).map Carrier.sf).getD (rest.unary p op a)
  | .sin => ((trig Bool.false (toSingle a)).map Carrier.sf).getD (rest.unary p op a)
  | _ => rest.unary p op a

def convert (rest : Algebra Carrier) (p : Option ComputeDType) (src dst : FloatDType) (a : Carrier) : Carrier :=
  match dst with
  | .bf16 => .bf (toBF a)
  | .real | .fp32 =>
    match p with
    | some .fp64 => .df (toDouble a)
    | some .fp32 => .sf (toSingle a)
    | _ => a
  | _ => rest.cast p src dst a

/-- IEEE arithmetic and casts used by the rotating pair. Transcendentals
outside the certified scalar inputs delegate to the same residual model. -/
def model (rest : Algebra Carrier) : Algebra Carrier :=
  {rest with
    literal := fun p d a => ((integerLiteral a).map (lit p)).getD (rest.literal p d a)
    binary := compute rest
    unary := op1 rest
    cast := convert rest
    fromNat := fun p n => lit p n
    fromInt := lit
    fp32Load := fun a => .sf (toSingle a)}

def zero : Carrier := .bf (FP.Value.zero .bf16)
instance : Inhabited Carrier := ⟨zero⟩

end
end VeriTile.Triton.FP.RotaryPair
