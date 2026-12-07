"""Import official selected-file comparator results into the Lean FP pair table."""
import argparse
from collections import defaultdict
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tomllib
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.bench.check_lean_fp_pairs import (
    DATA, PairInventory, check_target_receipts, composed_receipt_key, require, summarize_targets,
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module_targets(report):
    targets = {}
    for batch in report['batches']:
        require(batch['accepted'] and batch['coverage_matches'] and batch['all_theorems_axioms_checked']
                and batch['comparator_exit'] == 0, 'Incomplete replay batch')
        owned = {item['module'].replace('.', '/') + '.lean': item['theorems']
                 for item in batch['owned_modules']}
        require(len(owned) == len(batch['owned_modules']) and owned.keys() == batch['modules'].keys(),
                'Owned modules differ from the per-file audit')
        batch_targets = set()
        for name, discovered in owned.items():
            require(name not in targets, f'Duplicate audited module: {name}')
            targets[name] = sorted(set(discovered) | set(batch['modules'][name]))
            batch_targets.update(targets[name])
        require(batch_targets == set(batch['batch_targets']), 'Incomplete batch theorem inventory')
    for item in report['individual']:
        name = item['source']
        require(item['accepted'] and item['comparator_exit'] == 0 and item['all_theorems_axioms_checked']
                and name not in targets, f'Incomplete or duplicate individual replay: {name}')
        targets[name] = sorted(set(item['theorems']))
    require(targets.keys() == set(report['files']) and len(targets) == len(report['files']) == report['module_count'],
            'Selected files differ from the independent theorem inventories')
    return targets


def include_receipts(inventory, workspace, results):
    evidence = inventory.evidence
    judge = workspace / 'project'
    state = json.loads((workspace / 'ready.json').read_bytes())
    require(digest(Path(state['comparator'])) == state['comparator_sha256'] == evidence['comparator_sha256'],
            'Comparator binary differs from the audited binary')
    manifest = Path(state['judge_inputs'])
    require(digest(manifest) == state['judge_inputs_sha256'], 'Independent source manifest changed')
    frozen = json.loads(manifest.read_bytes())
    inputs = json.loads((Path(state['logs']) / 'inputs.json').read_bytes())
    for name, expected in evidence['configuration'].items():
        # snapshot_project adds the audit-only Lean library to the judge lakefile.
        require(inputs[name] == expected == digest(Path(state['root']) / name)
                and frozen[name] == digest(judge / name)
                and (name == 'lakefile.toml' or frozen[name] == expected),
                f'Frozen build configuration differs: {name}')
    reference_config = tomllib.loads((inventory.root / 'lakefile.toml').read_text())
    reference_config['lean_lib'].append({'name': 'VeriTileComparator', 'weakLeanArgs': ['--tstack=65536'],
                                         'globs': ['VeriTileComparator.+']})
    require(reference_config == tomllib.loads((judge / 'lakefile.toml').read_text()),
            'Independent Lake configuration differs beyond its comparator library')
    verified = set()
    modules = evidence['replayed_modules']
    for result in results:
        data = result.read_bytes()
        key = hashlib.sha256(data).hexdigest()
        if key in evidence['receipt_inventories']:
            continue
        report = json.loads(data)
        require(report['accepted'] and report['all_theorems_axioms_checked']
                and report['mode'] == 'selected-files-batch-replay' and
                all(report.get(k) == v for k, v in state.items()), f'Unexpected comparator result: {result}')
        require((Path(report['evidence_dir']) / 'result.json').read_bytes() == data,
                f'Result differs from the official run: {result}')
        targets = module_targets(report)
        for name in inventory.closure(targets) - verified:
            library = name.startswith('VeriTile/')
            expected = evidence['core_sources' if library else 'bench_sources'][name]
            base = judge / '.lake/packages/veritile' if library else judge
            require(digest(base / name) == expected and (library or frozen[name] == expected),
                    f'Independent proof input differs: {name}')
            verified.add(name)
        overlap = targets.keys() & modules.keys()
        require(all(modules[name]['targets'] == targets[name] for name in overlap),
                f'Existing theorem inventory disagrees with replay: {result}')
        if len(overlap) == len(targets):
            continue
        if overlap:
            evidence.setdefault('superseded_targets', {})[key] = {n: targets[n] for n in overlap}
        for name in targets.keys() - overlap:
            modules[name] = {'receipt': key, 'targets': targets[name]}
        evidence['receipt_inventories'][key] = summarize_targets(modules, targets)
        evidence['batch_receipts'][key] = {key: sorted(targets)}


def accept_completed(inventory):
    evidence = inventory.evidence
    modules = evidence['replayed_modules']
    count = 0
    for row in inventory.rows.values():
        if row['lean_result'] == 'OPEN' or row['comparator'] == 'ACCEPTED':
            continue
        case = inventory.directory(row)
        files, core = inventory.check(row)
        if not (set(files) | set(core)) <= modules.keys():
            continue
        require(row['public_theorem'] in modules[row['source']]['targets'], f'Missing public target: {case}')
        groups = defaultdict(list)
        for name in files:
            groups[modules[name]['receipt']].append(name)
        sources = {n: evidence['core_sources' if n.startswith('VeriTile/') else 'bench_sources'][n]
                   for n in inventory.closure(inventory.problem_files(case))}
        key = composed_receipt_key(case, row, evidence['revised_problems'][case],
                                   evidence['comparator_sha256'], groups, sources)
        evidence['batch_receipts'][key] = dict(groups)
        evidence['cases'][case] = {'batch_receipt': key, 'entry': row['public_theorem'],
                                   'status': row['lean_result'], 'composition': 'import-closure'}
        row.update(comparator='ACCEPTED', receipt_sha256=key)
        inventory.check(row)
        count += 1
    return count


def finish_save(directory):
    # A publisher that stopped between the two replacements leaves both the
    # intended filenames and the remaining new data available for a retry.
    pending = directory / '.pair-publication'
    if pending.is_dir():
        for name in ('results.tsv', 'evidence.json.gz'):
            staged = pending / name
            if staged.is_file():
                os.replace(staged, directory / name)
        pending.rmdir()


def save(inventory):
    table = io.StringIO(newline='')
    rows = list(inventory.rows.values())
    writer = csv.DictWriter(table, fieldnames=rows[0], delimiter='\t', lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    data = table.getvalue().encode()
    evidence = inventory.evidence
    check_target_receipts(evidence)
    evidence['results_sha256'] = hashlib.sha256(data).hexdigest()
    payload = (json.dumps(evidence, sort_keys=True, ensure_ascii=False, separators=(',', ':')) + '\n').encode()
    with TemporaryDirectory(dir=DATA) as staging:
        files = Path(staging) / 'files'
        files.mkdir()
        for name, content in [('results.tsv', data),
                              ('evidence.json.gz', gzip.compress(payload, compresslevel=6, mtime=0))]:
            (files / name).write_bytes(content)
            (files / name).chmod((DATA / name).stat().st_mode & 0o777)
        files.rename(DATA / '.pair-publication')
        finish_save(DATA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True, type=Path, help='independent workspace used for these results')
    parser.add_argument('results', nargs='+', type=Path, help='official selected-file JSON results')
    args = parser.parse_args()
    lock = os.open(DATA, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        finish_save(DATA)
        inventory = PairInventory()
        include_receipts(inventory, args.workspace, args.results)
        count = accept_completed(inventory)
        save(inventory)
    finally:
        os.close(lock)
    print(f'Newly accepted pairs: {count}')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        sys.exit(str(error))
