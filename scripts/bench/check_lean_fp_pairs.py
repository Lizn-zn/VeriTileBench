"""Check the saved comparator inventory or select one pair for a fresh replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from functools import cache
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.bench.adapter_common import imports as lean_imports
from scripts.bench.lean_import_scan import lean_code_mask
from scripts.bench.library_source import library_root
from scripts.spec_sheet import split_statement

COLLECTIONS = ('bug_detection', 'pretrain_kernels')
DATA = ROOT / 'validation' / 'lean-fp-pairs'
ENTRY = re.compile(r'^(specification|refutation) (fp_(?:in)?equivalence)\b', re.M)
NAMESPACE = re.compile(r'^namespace (VeriTile\.Bench\.\S+)', re.M)


def problem_signature(text):
    """Fingerprint the two guarded program definitions and their common judgment."""
    lines = text.splitlines()
    code = lean_code_mask(text, strings=False).splitlines()
    declarations = []
    for name in ('original', 'candidate', 'equivalenceProblem'):
        starts = [i for i, line in enumerate(code) if re.match(rf'^def {name}\b', line)]
        require(len(starts) == 1, f'Missing or ambiguous problem definition {name}')
        start = end = starts[0]
        for i in range(start + 1, len(code)):
            if code[i].strip():
                if not code[i][0].isspace():
                    break
                end = i
        declarations.append('\n'.join(lines[start:end + 1]))
    return hashlib.sha256('\n'.join(declarations).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project_imports(text):
    return tuple(module.replace('.', '/') + '.lean' for module in lean_imports(text, allow_duplicates=True)
                 if module.startswith(('VeriTile.', 'bench.')))


def read_results(data):
    # Live review can publish another verified pair between the two opens.
    for _ in range(3):
        with gzip.open(data / 'evidence.json.gz', 'rt') as stream, (data / 'results.tsv').open('rb') as table:
            evidence = json.load(stream)
            contents = table.read()
        if hashlib.sha256(contents).hexdigest() == evidence['results_sha256']:
            rows = list(csv.DictReader(io.StringIO(contents.decode('utf-8'), newline=''), delimiter='\t'))
            return evidence, rows
    raise ValueError('The result table differs from its comparator inventory')


def summarize_targets(modules, files):
    entries = [(name, modules[name]['targets']) for name in sorted(files)]
    encoded = json.dumps(entries, ensure_ascii=False, separators=(',', ':')).encode()
    return {'module_count': len(entries), 'theorem_occurrences': sum(len(targets) for _, targets in entries),
            'sha256': hashlib.sha256(encoded).hexdigest()}


def composed_receipt_key(case, row, signature, comparator, groups, sources):
    """Bind the current goal to its full import closure and module replay receipts."""
    payload = [case, row['public_theorem'], row['lean_result'], signature, comparator,
               sorted((key, sorted(files)) for key, files in groups.items()), sorted(sources.items())]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def check_refutation_evidence(text):
    """A negative verdict must use a signature mismatch or an actual model and execution."""
    code = lean_code_mask(text, strings=False)
    require(re.search(r'^theorem refutationEvidence \(R : Rules\) :\s+'
                      r'AdmittedKernelPair\.Program\.RefutationEvidence R original candidate\s*:=', code, re.M)
            and re.search(r'^refutation fp_inequivalence \(R : Rules\) :\s*original ≡\[R\] candidate'
                          r'\s*:=\s*\(refutationEvidence R\)\.refutes\s*$', code, re.M),
            'Refutation lacks typed evidence for the same two programs and rule table')


def check_target_receipts(evidence):
    modules = evidence['replayed_modules']
    for name, module in modules.items():
        targets = module['targets']
        require(isinstance(targets, list) and all(isinstance(t, str) and t for t in targets)
                and targets == sorted(set(targets)), f'Invalid comparator targets for {name}')
    covered = defaultdict(set)
    for batch in evidence['batch_receipts'].values():
        for receipt, files in batch.items():
            covered[receipt].update(files)
    for name in evidence['additional_core_modules']:
        covered[modules[name]['receipt']].add(name)
    retired = evidence.get('superseded_targets', {})
    active = {name for receipt, files in covered.items() for name in files
              if name not in retired.get(receipt, {})}
    require(active == modules.keys(), 'The saved modules differ from the underlying receipts')
    for name, module in modules.items():
        require(name in covered.get(module['receipt'], ()), f'Wrong underlying receipt for {name}')
    expected = evidence['receipt_inventories']
    require(covered.keys() == expected.keys(), 'The underlying comparator receipt list changed')
    require(retired.keys() <= covered.keys(), 'Unknown superseded receipt')
    for receipt, files in covered.items():
        previous = retired.get(receipt, {})
        require(previous.keys() <= files and all(name not in modules or modules[name]['receipt'] != receipt for name in previous),
                'Superseded targets must belong to a replaced module in the original receipt')
        inventory = {name: {'targets': previous[name]} if name in previous else modules[name] for name in files}
        require(re.fullmatch(r'[0-9a-f]{64}', receipt) and summarize_targets(inventory, files) == expected[receipt],
                f'The theorem inventory differs from comparator receipt {receipt}')



class PairInventory:
    def __init__(self, root=ROOT):
        self.root = root
        self.library = library_root(root)
        data = root / 'validation' / 'lean-fp-pairs'
        self.evidence, rows = read_results(data)
        require(self.evidence['schema'] == 1 and self.evidence['scope'] == 'checked_in_lean_fp_pairs',
                'Unexpected Lean pair inventory')
        expected_sources = self.evidence['bench_sources'].keys() | self.evidence['core_sources'].keys()
        require(self.evidence['project_imports'].keys() == expected_sources,
                'Lean header inventory differs from the frozen sources')
        for name, expected in self.evidence['configuration'].items():
            require(hashlib.sha256((root / name).read_bytes()).hexdigest() == expected,
                    f'Build configuration differs from the audited sources: {name}')
        self.rows = {row['task']: row for row in rows}
        require(len(rows) == len(self.rows), 'Duplicate pair in the result table')
        catalog = {
            f"bench/{collection}/tasks/{entry['id']}"
            for collection in COLLECTIONS
            for entry in json.loads((root / 'bench' / collection / 'manifest.json').read_text())['tasks']
        }
        indexed = {self.directory(row) for row in rows}
        excluded = set(self.evidence['excluded_unfixed'])
        require(indexed.isdisjoint(excluded) and indexed | excluded == catalog,
                'The pair inventory does not match the two collection catalogs')
        require(all(row['scope'] in ('baseline', 'requested') for row in rows),
                'Unknown pair scope in the result table')
        require(set(self.evidence['baseline']) == {self.directory(row) for row in rows if row['scope'] == 'baseline'},
                'The baseline classification changed')
        accepted = {self.directory(row) for row in rows if row['comparator'] == 'ACCEPTED'}
        require(accepted == self.evidence['cases'].keys(), 'Case list differs from the accepted receipts')
        check_target_receipts(self.evidence)

    @staticmethod
    def directory(row):
        return f"bench/{row['collection']}/tasks/{row['task']}"

    @cache
    def source(self, name):
        library = name.startswith('VeriTile/')
        path = (self.library if library else self.root) / name
        hashes = self.evidence['core_sources' if library else 'bench_sources']
        data = path.read_bytes()
        require(name in hashes and hashlib.sha256(data).hexdigest() == hashes[name], f'Stale proof input: {name}')
        return data.decode()

    @cache
    def imports(self, name):
        imports = project_imports(self.source(name))
        require(sorted(imports) == self.evidence['project_imports'][name],
                f'Source dependencies differ from the Lean header parser: {name}')
        return imports

    def closure(self, roots):
        pending, seen = list(roots), set()
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(self.imports(name))
        return seen

    def problem_files(self, case):
        return [case + '/' + name for name in ('Kernels.lean', 'IO.lean', 'Contract.lean', 'FPEquiv.lean')]

    @cache
    def audited_batch(self, batch):
        grouped = self.evidence['batch_receipts'][batch]
        retired = self.evidence.get('superseded_targets', {})
        names = [name for receipt, group in grouped.items() for name in group
                 if name not in retired.get(receipt, {})]
        require(len(names) == len(set(names)), f'Duplicate file in comparator receipt {batch}')
        return frozenset(names)

    def check_revised_receipt(self, case, row, signature, closure):
        if self.evidence['cases'][case].get('composition') == 'import-closure':
            key = row['receipt_sha256']
            sources = {n: self.evidence['core_sources' if n.startswith('VeriTile/') else 'bench_sources'][n]
                       for n in closure}
            require(key == composed_receipt_key(case, row, signature, self.evidence['comparator_sha256'],
                                               self.evidence['batch_receipts'][key], sources),
                    f'Goal, dependency or replay inputs differ for {case}')
            return
        path = self.root / 'validation/lean-fp-pairs' / (row['task'] + '.receipt.json')
        data = path.read_bytes()
        key = row['receipt_sha256']
        require(hashlib.sha256(data).hexdigest() == key, f'Revised receipt differs for {case}')
        receipt = json.loads(data)
        require((receipt['case'], receipt['entry'], receipt['lean_result'], receipt['public_problem_sha256']) ==
                (case, row['public_theorem'], row['lean_result'], signature),
                f'Revised receipt identifies a different goal: {case}')
        require(receipt['receipts'] == self.evidence['batch_receipts'][key] and
                receipt['comparator_sha256'] == self.evidence['comparator_sha256'],
                f'Revised receipt identifies different comparator inputs: {case}')
        for name, digest in receipt['source_sha256'].items():
            require(self.evidence['bench_sources'][name] == digest, f'Revised source differs: {name}')

    def check(self, row):
        case = self.directory(row)
        public = case + '/FPEquiv.lean'
        text = self.source(public)
        expected = self.evidence['original_problems'][case]
        if case in self.evidence.get('revised_problems', {}):
            expected = self.evidence['revised_problems'][case]
            require(re.search(r'^abbrev Rules := FP\.ScalarArithmetic\.Rules$', text, re.M) and
                    re.search(r'^def equivalenceProblem \(R : Rules\) : Prop := original ≡\[R\] candidate$', text, re.M),
                    f'Expected the shared two-gates pair judgment in {public}')
        require(problem_signature(text) == expected,
                f'The public program pair or input domain changed: {case}')
        declarations = list(ENTRY.finditer(text))
        ns = NAMESPACE.search(text)
        if row['lean_result'] == 'OPEN':
            require(row['comparator'] == 'PENDING' and not row['receipt_sha256'] and not row['public_theorem'],
                    f'Open pair has a completed result: {case}')
            if re.search(r'^theorem no_realization \(R : Rules\) : ¬ ∃ M :', text, re.M):
                fixed_module = case + '/Proofs/FP/ExactWitness.lean'
                require('bench/bug_detection/FullDomainInterpretation.lean' in self.imports(public)
                        and fixed_module in self.imports(public), f'Missing model or execution audit for {case}')
                review = 'unrealizable_exact_interpretation'
            else:
                fixed_module = case + '/Proofs/FP/FixedModel.lean'
                fixed = self.source(fixed_module)
                if re.search(r'^theorem witness_excludes_admission \(R : Rules\) :\n    ¬ ScalarRuleDomain.Models R.assumptions ', text, re.M):
                    review = 'full_domain_exclusion'
                elif 'theorem exact_model_excludes_admission ' in fixed:
                    review = 'add_assoc_domain_exclusion'
                elif 'different backends on the two sides' in text:
                    review = 'different_backends'
                else:
                    review = 'shared_backend_only'
            require(row.get('fixed_model_review') == review, f'Fixed-model review differs for {case}')
            require(not declarations and ns is not None and row['source'] == public and
                    0 < int(row['line']) <= len(text.splitlines()) and
                    text.splitlines()[int(row['line']) - 1] == row['public_statement'] and row['public_statement'] ==
                    'def equivalenceProblem (R : Rules) : Prop := original ≡[R] candidate',
                    f'Open row must identify the unproved public goal: {case}')
        else:
            require(len(declarations) == 1 and ns is not None, f'Missing or ambiguous public theorem in {public}')
            declaration, = declarations
            kind, entry = declaration.groups()
            line = text.count('\n', 0, declaration.start()) + 1
            require((row['source'], row['line']) == (public, str(line)),
                    f'Public theorem location differs for {case}')
            statement, _ = split_statement(text[declaration.start():])
            if case in self.evidence.get('revised_problems', {}):
                require(' '.join(statement.split()) == f'{kind} {entry} (R : Rules) : original ≡[R] candidate',
                        f'Unexpected admitted-rule theorem in {public}')
            require(' '.join(statement.split()) == row['public_statement'],
                    f'Public theorem hypotheses or conclusion differ for {case}')
            name = ns[1] + '.' + entry
            status = {'specification': 'PROVED', 'refutation': 'REFUTED'}[kind]
            if kind == 'refutation':
                check_refutation_evidence(text)
            require((name, status) == (row['public_theorem'], row['lean_result']), f'Statement differs for {case}')
        # Include the declared problem interface in the source check. Unchanged
        # input programs are covered by their fingerprints and the public replay.
        roots = self.problem_files(case)
        if row['lean_result'] == 'OPEN':
            roots.append(fixed_module)
        closure = self.closure(roots)
        selected = {file for file in closure if file.startswith('bench/') and
                    (file.endswith('/FPEquiv.lean') or '/Proofs/' in file or
                     file in self.evidence.get('shared_pair_modules', ()))}
        added_core = closure.intersection(self.evidence['additional_core_modules'])
        if row['comparator'] == 'PENDING':
            require(not row['receipt_sha256'], f'Pending pair has an acceptance receipt: {case}')
        else:
            require(row['comparator'] == 'ACCEPTED', f'Unknown comparator status: {case}')
            if case in self.evidence.get('revised_problems', {}):
                self.check_revised_receipt(case, row, expected, closure)
            receipt = self.evidence['cases'][case]
            require((receipt['entry'], receipt['status'], receipt['batch_receipt']) ==
                    (name, status, row['receipt_sha256']), f'Case metadata differs from its receipt: {case}')
            checked = self.audited_batch(receipt['batch_receipt'])
            require(selected <= checked, f'Missing comparator modules for {case}: {sorted(selected - checked)}')
            modules = self.evidence['replayed_modules']
            require((selected | added_core) <= modules.keys(), f'Incomplete theorem inventory for {case}')
            require(name in modules[public]['targets'], f'Public theorem missing from comparator targets: {name}')
        return sorted(selected), sorted(added_core)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--task', help='one task ID from either fixed-pair collection')
    selection.add_argument('--scope', choices=('requested', 'baseline', 'all'), help='select a set of pairs')
    parser.add_argument('--bench-files', type=Path, help='write the selected Bench modules once each')
    parser.add_argument('--core-files', type=Path, help='write the selected additional VeriTile helpers once each')
    args = parser.parse_args()
    if (args.bench_files or args.core_files) and not (args.task or args.scope):
        parser.error('File selection requires --task or --scope')
    if args.bench_files and args.core_files and args.bench_files.resolve() == args.core_files.resolve():
        parser.error('The Bench and VeriTile file lists need distinct paths')
    inventory = PairInventory()
    if args.task and args.task not in inventory.rows:
        parser.error(f'No fixed Lean pair for {args.task}')
    rows = ([inventory.rows[args.task]] if args.task else
            [row for row in inventory.rows.values() if args.scope in (None, 'all', row['scope'])])
    totals = Counter()
    bench_files, core_files = set(), set()
    for row in rows:
        bench, core = inventory.check(row)
        bench_files.update(bench)
        core_files.update(core)
        totals[row['scope'], row['lean_result'], row['comparator']] += 1
        if args.task:
            print(row['public_theorem'], row['lean_result'], row['comparator'])
            if not row['public_theorem']:
                print(row['public_statement'])
                print('Fixed-model review:', row['fixed_model_review'])
                print('Full-domain exact model excluded by ScalarRuleDomain.no_full_exact_model.')
            else:
                source = inventory.source(row['source'])
                start = int(row['line']) - 1
                statement, _ = split_statement('\n'.join(source.splitlines()[start:]))
                print(statement)
    if args.task or args.scope:
        print(f'{len(bench_files)} Bench modules and {len(core_files)} additional VeriTile modules')
    for path, files in ((args.bench_files, bench_files), (args.core_files, core_files)):
        if path:
            path.write_text(''.join(name + '\n' for name in sorted(files)))
    for key, count in sorted(totals.items()):
        print(*key, count, sep='\t')


if __name__ == '__main__':
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
