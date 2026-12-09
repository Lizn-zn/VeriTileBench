#!/usr/bin/env python3
"""Emit an audited temp copy of a standalone bench Lean file.

Given a path to a bench Lean file (a `bench/tritonbench_g/*/*.lean` port, a
`bench/examples/**/*.lean` showcase, or a `tests/lean/*.lean` smoke), print to
stdout a copy that:

  1. adds `import VeriTile.Meta.StatementAudit` to the import block, and
  2. appends Lean's `#auditModuleAxioms` and `#auditModuleSpecs` gates, plus
     explicit `#axiomsClean` commands for manifest entries.

Compiling the emitted copy with `lake env lean` therefore both re-checks the
port AND runs the trust audit — an external gate that never touches the port
files themselves. `scripts/bench/audit_trust.sh` drives this per file, in parallel.

Headline theorems are registered by the `specification` elaboration. Lean also
recognizes the legacy theorem-name suffixes. Python only reads exact manifest
names; it never parses Lean declarations to decide which proofs to audit.
"""
# Support both module invocation and direct script execution.
if __package__ in (None, ""):
    import sys as _sys
    from pathlib import Path as _Path
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))

import json
import sys
from pathlib import Path
import re
from scripts.bench.audit_source import lean_code_mask

ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = ROOT / "scripts/kernel-manifest.tsv"

# These fixtures deliberately contain rejected specs inside #guard_msgs.
# Their own commands assert those failures; re-auditing the final fixture
# environment would reject the intentionally retained negative examples.
NEGATIVE_SPEC_FIXTURES = {
    "tests/lean/StatementAudit.lean",
    "tests/lean/ModuleSpecAudit.lean",
}

# Lean's new `module` files cannot import the older VeriTile module format.
# Core-only mathematical helpers use the same standard-axiom boundary and
# reject kernel/specification declarations; comparator still replays every
# theorem, including private recursive equations, from the original source.
CORE_MODULE_AUDIT = r'''
open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for entry in env.header.modules do
    unless #[`Init, `Std, `Lean, `Lake, `Mathlib, `Batteries, `Aesop, `Qq,
             `ProofWidgets, `ImportGraph, `LeanSearchClient, `Plausible, `Cli].any
        (·.isPrefixOf entry.module) do
      throwError "Core-only audit cannot import project module {entry.module}"
  if env.contains `VeriTile.Triton.ComputeKernel then
    throwError "Core-only audit cannot contain kernel declarations"
  let allowed : Array Name := #[`propext, `Classical.choice, `Quot.sound]
  -- Exported module interfaces intentionally hide imported proof bodies as
  -- opaque axioms. Load the complete trusted imports before traversing them.
  let imported ← liftIO <| importModules env.header.imports {} (level := .private)
  let kernel := env.toKernelEnv
  let importedKernel := imported.toKernelEnv
  let mut pending : Array Name := #[]
  let mut checked := 0
  for (name, info) in kernel.constants.toList do
    if (env.getModuleIdxFor? name).isSome then continue
    let userName := ((privateToUserName? name).getD name).eraseMacroScopes
    if info.isDefinition && userName.getString!.endsWith "Spec" then
      throwError "Core-only audit cannot contain specification declarations: {name}"
    if let .axiomInfo _ := info then
      throwError "Core-only audit cannot declare axioms: {name}"
    if let .thmInfo _ := info then
      pending := pending.push name
      checked := checked + 1
  let mut seen : NameSet := {}
  while !pending.isEmpty do
    let name := pending.back!
    pending := pending.pop
    if seen.contains name then continue
    seen := seen.insert name
    let info := if (env.getModuleIdxFor? name).isSome then importedKernel.find? name
      else kernel.find? name <|> importedKernel.find? name
    let some info := info | throwError "Missing proof dependency: {name}"
    if let .axiomInfo _ := info then
      unless allowed.contains name do throwError "DISALLOWED axiom: {name}"
    pending := pending ++ info.type.getUsedConstants
    if let some value := info.value? then pending := pending ++ value.getUsedConstants
    if let .inductInfo value := info then pending := pending ++ value.ctors.toArray
  logInfo m!"Axiom audit: core module theorems={checked}, standard base only"
  logInfo "Spec audit: kernels=0, independentSpecs=0; core-only module checked"
'''

def imported_modules(source):
    """Read real imports, including multiline imports of repaired sources."""
    lines = lean_code_mask(source).splitlines()
    module = r'(?:[A-Z]\w*|[A-Za-z_]\w*\.[\w.]+)'
    for i, line in enumerate(lines):
        match = re.match(r'^\s*(?:public\s+)?(?:meta\s+)?import(?:\s+all)?\s+(.*)', line)
        if not match:
            continue
        body = match[1]
        j = i + 1
        while j < len(lines) and re.fullmatch(r'\s+' + module + r'(?:\s+' + module + r')*\s*', lines[j]):
            body += ' ' + lines[j].strip()
            j += 1
        for name in body.split():
            if not re.fullmatch(r'[A-Za-z_][\w.]*', name):
                raise ValueError('unsupported source import: ' + name)
            yield name

def manifest_names_for(rel_path, manifest=MANIFEST):
    names = []
    if not manifest.exists():
        return names
    for raw in manifest.read_text().splitlines():
        if raw.startswith("#") or not raw.strip():
            continue
        cols = raw.split("\t")
        if cols[0] == "id" or len(cols) < 5:
            continue
        if cols[1] == rel_path and cols[4] == "proven":
            names.append(cols[2])
    return names


def add_import(text, module):
    """Keep Lean's module/prelude header and multiline imports in place."""
    lines = text.splitlines()
    code = lean_code_mask(text).splitlines()
    first_import = next((i for i, line in enumerate(code)
                         if re.match(r'^\s*(?:public\s+)?(?:meta\s+)?import\b', line)), None)
    if first_import is None:
        first_import = 0
        for i, line in enumerate(code):
            if not line.strip():
                continue
            if line.strip() in ('module', 'prelude'):
                first_import = i + 1
            else:
                break
    if not any(re.fullmatch(r'\s*(?:public\s+)?import\s+' + re.escape(module) + r'\s*', line)
               for line in code):
        lines.insert(first_import, 'import ' + module)
    return '\n'.join(lines) + '\n'


def spec_sources(text, manifest=MANIFEST):
    """Bench and regression modules in a source's real import closure.

    Audit against the real imported source closure, including repaired tasks
    and thin reader/IO forwarding modules. The frozen judge tree supplies these
    files during replay; no historical catalog selects a different kernel on
    the proof's behalf.
    """
    root = manifest.parent.parent
    seen = set()
    def visit(source):
        for module in imported_modules(source):
            if not module.startswith(('bench.', 'tests.lean.')) or module in seen:
                continue
            seen.add(module)
            path = root.joinpath(*module.split('.')).with_suffix('.lean')
            if path.is_file():
                visit(path.read_text())
    visit(text)
    return sorted(seen)


def prepare_source(text, rel, manifest=MANIFEST):
    if re.search(r'^\s*module\s*$', lean_code_mask(text), re.M):
        return add_import(text, 'Lean') + CORE_MODULE_AUDIT

    # Explicit manifest entries supplement the Lean-registered headline set.
    axioms_targets = list(dict.fromkeys(manifest_names_for(rel, manifest)))

    new_lines = add_import(text, 'VeriTile.Meta.StatementAudit').splitlines()

    footer = ["", "-- ==== external trust audit (appended by scripts/bench/audit_trust.sh) ===="]
    footer.append("#auditModuleAxioms")
    for t in axioms_targets:
        footer.append(f"#axiomsClean {t}")
    # Lean discovers definitions by elaborated result type, rather than a
    # first-line regex that mistakes `(kernel : ComputeKernel)` parameters
    # for return types. The command prints its actual coverage inventory.
    if rel in NEGATIVE_SPEC_FIXTURES:
        footer.append('#eval IO.println "Spec audit: negative-test fixture; guarded checks executed in source"')
    else:
        seen = spec_sources(text, manifest)
        if seen:
            footer.append(f"#auditModuleSpecs from [{', '.join(seen)}]")
        else:
            footer.append("#auditModuleSpecs")

    return "\n".join(new_lines + footer) + "\n"


# The same gates as `#auditModuleAxioms` and `#auditModuleSpecs`, applied to an
# already compiled module instead of a re-elaborated copy of its source. Those
# commands select "this file" as the declarations of no imported module; here
# the audited file is imported, so they select the declarations of exactly that
# module. Kernels may still come from the source's own import closure.
IMPORTED_MODULE_AUDIT = r"""
open Lean Elab Command VeriTile.Meta in
run_cmd do
  let env ← getEnv
  let target : Name := __TARGET__
  let sources : Array Name := __SOURCES__
  let some targetIdx := env.getModuleIdx? target
    | throwError "Audit target is not imported: {target}"
  let mut sourceIdxs : Array ModuleIdx := #[]
  for source in sources do
    let some idx := env.getModuleIdx? source
      | throwError "Spec audit kernel module is not imported: {source}"
    sourceIdxs := sourceIdxs.push idx
  -- Each module's own constant table is exactly what `getModuleIdxFor?`
  -- attributes to it; reading those tables avoids scanning all of Mathlib.
  let moduleConstants := fun (idx : ModuleIdx) => env.header.moduleData[idx.toNat]!.constNames
  let inTarget := fun (name : Name) => env.getModuleIdxFor? name == some targetIdx
  let suffixes := #["_compute_correct", "_correct", "_output_summary_general", "_output_summary"]
  let mut headlines : Array Name := #[]
  for name in moduleConstants targetIdx do
    let some info := env.find? name | throwError "Missing module constant: {name}"
    let userName := ((privateToUserName? name).getD name).eraseMacroScopes
    let .thmInfo _ := info | continue
    if headlineAttr.hasTag env name || suffixes.any (fun suffix => userName.getString!.endsWith suffix) then
      headlines := headlines.push name
  headlines := headlines.qsort (·.toString < ·.toString)
  for name in headlines do auditAxioms name
  let shown := headlines.map fun name => (privateToUserName? name).getD name
  logInfo m!"Axiom audit: headlines={headlines.size}\nheadlines: {shown}"
__SPEC_AUDIT__"""

IMPORTED_SPEC_AUDIT = r"""  let mut kernels : Array Name := #[]
  let mut specs : Array Name := #[]
  let mut denotations : Array Name := #[]
  for idx in sourceIdxs.push targetIdx do
   for name in moduleConstants idx do
    let some info := env.find? name | throwError "Missing module constant: {name}"
    let userName := ((privateToUserName? name).getD name).eraseMacroScopes
    let owned := idx == targetIdx
    unless info.isDefinition do continue
    let isKernel ← liftTermElabM do
      Meta.forallTelescopeReducing info.type fun _ result => do
        return result.isConstOf `VeriTile.Triton.ComputeKernel
    if isKernel then kernels := kernels.push name
    -- Imported source modules contribute kernels only. The specifications
    -- being audited must still belong to the audited module.
    unless owned do continue
    let isDenotation := kernelDenotationAttr.hasTag env name
    if isDenotation then denotations := denotations.push name
    if standaloneSpecAttr.hasTag env name &&
        (independentSpecAttr.hasTag env name || isDenotation) then
      throwError "Standalone reference cannot also be a kernel specification or denotation: {name}"
    if independentSpecAttr.hasTag env name || standaloneSpecAttr.hasTag env name ||
        (!isDenotation && userName.getString!.endsWith "Spec") then
      specs := specs.push name
  kernels := kernels.qsort (·.toString < ·.toString)
  specs := specs.qsort (·.toString < ·.toString)
  denotations := denotations.qsort (·.toString < ·.toString)
  if specs.any (fun spec => !standaloneSpecAttr.hasTag env spec) && kernels.isEmpty then
    throwError "Spec audit found {specs.size} specifications but no ComputeKernel declarations"
  for spec in specs do
    let closure := projValueClosure env #[spec] {}
    let mut hit := kernels.filter (closure.contains ·)
    if standaloneSpecAttr.hasTag env spec then
      for name in closure.toList do
        if let some info := env.find? name then
          let isKernel ← liftTermElabM do
            Meta.forallTelescopeReducing info.type fun _ result => do
              return result.isConstOf `VeriTile.Triton.ComputeKernel
          if isKernel && !hit.contains name then hit := hit.push name
    unless hit.isEmpty do
      throwError "{spec}: SELF-REFERENTIAL — definition transitively uses kernel(s) {hit}"
  let display := fun (names : Array Name) =>
    (names.map fun name => (privateToUserName? name).getD name).qsort (·.toString < ·.toString)
  logInfo m!"Spec audit: kernels={kernels.size}, independentSpecs={specs.size}, denotations={denotations.size}\nkernels: {display kernels}\nindependent specs: {display specs}\ndenotations: {display denotations}"
"""


def lean_names(names):
    return '#[' + ', '.join(f'{json.dumps(name)}.toName' for name in names) + ']'


def prepare_import_audit(text, rel, module, manifest=MANIFEST):
    """Audit the compiled `module` (the source at `rel`) by importing it.

    `text` is that module's source, read only for its import closure. Lean's
    `module` files expose no proof bodies to importers; callers keep those on
    the re-elaborated source path of `prepare_source`.
    """
    lines = ['import Lean', 'import VeriTile.Meta.StatementAudit', 'import ' + module, '',
             '-- ==== external trust audit of the compiled module ====']
    if rel in NEGATIVE_SPEC_FIXTURES:
        spec = '  logInfo "Spec audit: negative-test fixture; guarded checks executed in source"\n'
        sources = []
    else:
        spec = IMPORTED_SPEC_AUDIT
        sources = spec_sources(text, manifest)
    lines.append(IMPORTED_MODULE_AUDIT.replace('__TARGET__', json.dumps(module) + '.toName')
                 .replace('__SOURCES__', lean_names(sources)).replace('__SPEC_AUDIT__', spec))
    lines += [f'#axiomsClean {name}' for name in dict.fromkeys(manifest_names_for(rel, manifest))]
    return '\n'.join(lines) + '\n'


def main():
    path = Path(sys.argv[1]).resolve()
    rel = path.relative_to(ROOT).as_posix()
    sys.stdout.write(prepare_source(path.read_text(), rel))
    sys.stderr.write(f"{rel}\taxiomsClean=Lean-environment\tspecNonCircular=Lean-environment\n")


if __name__ == "__main__":
    main()
