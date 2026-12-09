import Lean
open Lean

/-! Timed kernel replay of ONE module's constants on top of its imports (read-only). -/

structure St where
  env : Environment
  remaining : NameSet := {}
  pending : NameSet := {}
  times : Array (Name × Nat) := #[]

abbrev M := ReaderT (Std.HashMap Name ConstantInfo) <| StateRefT St IO

def isTodo (name : Name) : M Bool := do
  if (← get).remaining.contains name then
    modify fun s => { s with remaining := s.remaining.erase name, pending := s.pending.insert name }
    return true
  else return false

def addD (n : Name) (d : Declaration) : M Unit := do
  let t0 ← IO.monoMsNow
  match (← get).env.addDeclCore 0 d (cancelTk? := none) with
  | .ok env =>
    let t1 ← IO.monoMsNow
    modify fun s => { s with env := env, times := s.times.push (n, t1 - t0) }
  | .error _ => throw <| .userError s!"kernel rejected {n}"

mutual
partial def replayConstant (name : Name) : M Unit := do
  if ← isTodo name then
    let some ci := (← read)[name]? | unreachable!
    replayConstants ci.getUsedConstantsAsSet
    if (← get).pending.contains name then
      match ci with
      | .defnInfo info => addD name (.defnDecl info)
      | .thmInfo info => addD name (.thmDecl info)
      | .axiomInfo info => addD name (.axiomDecl info)
      | .opaqueInfo info => addD name (.opaqueDecl info)
      | .inductInfo info =>
        let all ← info.all.mapM fun n => do pure ((← read)[n]!)
        for o in all do
          modify fun s => { s with remaining := s.remaining.erase o.name, pending := s.pending.erase o.name }
        let ctorInfo ← all.mapM fun ci => do
          pure (ci, ← ci.inductiveVal!.ctors.mapM fun n => do pure ((← read)[n]!))
        for (_, ctors) in ctorInfo do
          for ctor in ctors do replayConstants ctor.getUsedConstantsAsSet
        let types : List InductiveType := ctorInfo.map fun ⟨ci, ctors⟩ =>
          { name := ci.name, type := ci.type, ctors := ctors.map fun ci => { name := ci.name, type := ci.type } }
        addD name (.inductDecl info.levelParams info.numParams types false)
      | .quotInfo _ => addD name .quotDecl
      | _ => pure ()
      modify fun s => { s with pending := s.pending.erase name }
partial def replayConstants (names : NameSet) : M Unit := do
  for n in names do replayConstant n
end

def main (args : List String) : IO UInt32 := do
  initSearchPath (← findSysroot)
  match args with
  | ["--closure", m] =>
    let env ← importModules #[{ module := m.toName }] {} 0
    for n in env.header.moduleNames do IO.println n
    return 0
  | [m, thr] =>
    let mod := m.toName
    let (md, _) ← readModuleData (← findOLean mod)
    let env ← importModules md.imports {} 0
    let mut cm : Std.HashMap Name ConstantInfo := {}
    let mut remaining : NameSet := {}
    for n in md.constNames, c in md.constants do
      cm := cm.insert n c
      if !c.isUnsafe && !c.isPartial then remaining := remaining.insert n
    let t0 ← IO.monoMsNow
    let (_, s) ← StateRefT'.run (s := ({ env, remaining } : St)) do
      ReaderT.run (r := cm) do
        for n in remaining do replayConstant n
    let t1 ← IO.monoMsNow
    IO.println s!"MODULE\t{t1 - t0}\t{md.constNames.size}\t{mod}"
    for (n, ms) in s.times do
      if ms ≥ thr.toNat! then IO.println s!"DECL\t{ms}\t{mod}\t{n}"
    return 0
  | _ => IO.eprintln "usage"; return 1
