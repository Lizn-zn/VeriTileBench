import VeriTile.Triton.Core.Ast
import Lean

/-! These templates bind common Muon stage proofs to fixed source slices.
Register literals are parameterized at elaboration. Each source slice still
has a checked equality to the corresponding unmodified kernel statements. -/

namespace VeriTile.Bench.Lemmas.Muon

open Lean Meta Elab Term VeriTile Triton

declare_syntax_cat muonRegisterReplacement
syntax str " => " term : muonRegisterReplacement
syntax "muon_register_template " "[" muonRegisterReplacement,* "]" "(" term ")" : term

elab_rules : term
  | `(muon_register_template [$[$subs],*] ($source)) => do
    let sourceAST ← withRef source <| elabTermEnsuringType source (mkConst ``ComputeKernel)
    synthesizeSyntheticMVarsNoPostponing
    let sourceAST ← instantiateMVars sourceAST
    let entries ← subs.mapM fun stx => do
      let `(muonRegisterReplacement| $key:str => $value:term) := stx | throwUnsupportedSyntax
      let value ← withRef value <| elabTermEnsuringType value (mkConst ``String)
      pure (key.getString, value)
    return sourceAST.replace fun e =>
      match e with
      | .lit (.strVal key) => (entries.find? fun entry => entry.1 == key).map Prod.snd
      | _ => none

end VeriTile.Bench.Lemmas.Muon
