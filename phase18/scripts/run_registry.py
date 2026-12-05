"""Load and validate the Phase 18 registry, optionally against a read-only output root."""

import argparse
from datetime import date
import hashlib
import json
import math
from pathlib import Path
import re


REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY = REPO_ROOT / 'phase18/run_registry.json'
SAMPLING = (
    'temperature', 'top_p', 'top_k', 'repetition_penalty', 'max_tokens', 'seed',
    'min_p', 'presence_penalty', 'frequency_penalty',
)
STATUSES = {'valid', 'superseded_hidden_penalty', 'failed', 'quarantined'}
FOLDER_STATES = {'observed', 'pending_source'}
REFERENCE = ('root', 'path')
COMPONENT = re.compile(r'[A-Za-z0-9_.-]+')
WINDOWS_DEVICE = re.compile(r'(?:CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9])(?:\..*)?', re.I)


class RegistryError(ValueError):
    """A malformed registry or a mismatch with its evidence."""


def require(condition, message):
    if not condition:
        raise RegistryError(message)


def fields(value, names, label):
    require(isinstance(value, dict) and value.keys() == set(names),
            f'{label}: expected fields {", ".join(names)}')


def array(value, label, nonempty=False):
    require(isinstance(value, list) and (value or not nonempty), f'{label}: expected array')
    return value


def description(value):
    return isinstance(value, str) and bool(value.strip())


def relative_path(value, label):
    require(isinstance(value, str) and all(
        COMPONENT.fullmatch(part) and not part.endswith('.') and not WINDOWS_DEVICE.fullmatch(part)
        for part in value.split('/')), f'{label}: expected a portable relative path')
    return value


def reference(record, label):
    require(record['root'] in ('repository', 'run_root'), f'{label}: invalid evidence root')
    relative_path(record['path'], label)


def enum(value, options, label):
    require(isinstance(value, str) and value in options, f'{label}: invalid value')


def number(value, low, high=None):
    return type(value) in (float, int) and (
        type(value) is int or math.isfinite(value)
    ) and value >= low and (high is None or value <= high)


def validate_sampling(sampling, label):
    fields(sampling, (*SAMPLING, 'basis'), label)
    require(description(sampling['basis']), f'{label}: sampling needs an evidence basis')
    numeric_ranges = {
        'temperature': (0, None), 'top_p': (0, 1), 'repetition_penalty': (0, None),
        'min_p': (0, 1), 'presence_penalty': (-2, 2), 'frequency_penalty': (-2, 2),
    }
    for key, bounds in numeric_ranges.items():
        value = sampling[key]
        require(value is None or number(value, *bounds), f'{label}: invalid {key}')
    for key, minimum in [('top_k', -1), ('max_tokens', 1)]:
        value = sampling[key]
        require(value is None or (type(value) is int and value >= minimum), f'{label}: invalid {key}')
    seed = sampling['seed']
    require(seed is None or type(seed) is int or description(seed), f'{label}: invalid seed')


def validate_run(run, label):
    fields(run, ('id', 'folder', 'folder_state', 'date', 'purpose', 'model', 'serving',
                 'configs', 'config_note', 'call_count', 'call_count_basis', 'sampling',
                 'qwen_phase', 'status', 'execution_outcome', 'status_details', 'evidence'), label)
    run_date = run['date']
    if run_date is not None:
        require(isinstance(run_date, str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', run_date),
                f'{label}: expected ISO date')
        try:
            date.fromisoformat(run_date)
        except ValueError as exc:
            raise RegistryError(f'{label}: invalid date') from exc
    for group, keys in [('model', ('id', 'revision')), ('serving', ('engine', 'version', 'alias', 'image'))]:
        metadata = run[group]
        fields(metadata, keys, f'{label}.{group}')
        require(all(value is None or description(value) for value in metadata.values()),
                f'{label}: invalid {group} metadata')
    for key in ('config_note', 'call_count_basis', 'status_details'):
        require(description(run[key]), f'{label}: {key} needs a description')
    count = run['call_count']
    require(count is None or (type(count) is int and count >= 0), f'{label}: invalid call count')
    configs = array(run['configs'], f'{label}.configs')
    for config in configs:
        fields(config, (*REFERENCE, 'basis', 'omit_field', 'sha256'), f'{label}.configs')
        reference(config, f'{label}.configs')
        enum(config['basis'], {'file_bytes', 'canonical_json'}, f'{label}.configs.basis')
        omit_field = config['omit_field']
        require(omit_field is None or (config['basis'] == 'canonical_json' and description(omit_field)),
                f'{label}: invalid omitted hash field')
        digest = config['sha256']
        require((digest is None and config['root'] == 'run_root') or
                (isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest)),
                f'{label}: invalid SHA-256')
    validate_sampling(run['sampling'], f'{label}.sampling')
    phase, status, outcome = run['qwen_phase'], run['status'], run['execution_outcome']
    enum(phase, {'pre_control', 'control', 'post_control', 'not_applicable', 'unknown'}, label)
    enum(status, STATUSES, label)
    enum(outcome, {'complete', 'failed', 'quarantined', 'unknown'}, label)
    is_qwen = 'qwen' in (run['model']['id'] or '').lower()
    require(is_qwen == (phase != 'not_applicable'), f'{label}: invalid Qwen phase for model')
    if phase == 'pre_control':
        require(status == 'superseded_hidden_penalty', f'{label}: pre-control Qwen must be superseded')
    else:
        require(status != 'superseded_hidden_penalty', f'{label}: pre-control phase required for supersession')
        if outcome in ('failed', 'quarantined'):
            require(status == outcome, f'{label}: status must preserve {outcome} outcome')
    is_vllm = (run['serving']['engine'] or '').casefold() == 'vllm'
    if is_qwen and is_vllm:
        sampling = run['sampling']
        if phase == 'pre_control' and count != 0:
            require(sampling['repetition_penalty'] == 1.1 and sampling['top_k'] == 20,
                    f'{label}: pre-control Qwen must record inherited repetition_penalty 1.1 and top_k 20')
        elif status == 'valid':
            require(phase != 'unknown' and all(run['sampling'][key] is not None
                    for key in ('top_k', 'repetition_penalty')),
                    f'{label}: valid Qwen serving run needs control-era sampling evidence')


def validate_registry(data, run_root=None):
    """Check schema and tracked evidence, plus directory coverage and hashes if a root is supplied."""
    fields(data, ('schema_version', 'source_inventory', 'runs', 'administrative', 'scan_children'), 'registry')
    require(type(data['schema_version']) is int and data['schema_version'] == 1,
            'registry: unsupported schema version')
    inventory = data['source_inventory']
    enum(inventory, {'verified', 'pending_source'}, 'source_inventory')
    runs = array(data['runs'], 'runs', nonempty=True)
    administration = array(data['administrative'], 'administrative')
    scan_children = array(data['scan_children'], 'scan_children')
    folders, ids, admin_folders = {}, set(), set()
    references = []
    for index, record in enumerate(runs + administration):
        is_run = index < len(runs)
        label = f'runs[{index}]' if is_run else f'administrative[{index - len(runs)}]'
        if is_run:
            validate_run(record, label)
            run_id = record['id']
            require(isinstance(run_id, str) and re.fullmatch(r'[a-z0-9][a-z0-9_-]*', run_id),
                    f'{label}: invalid run id')
            require(run_id not in ids, f'{label}: duplicate run id {run_id}')
            ids.add(run_id)
            references.extend(record['configs'])
        else:
            fields(record, ('folder', 'folder_state', 'purpose', 'evidence'), label)
        folder = relative_path(record['folder'], f'{label}.folder')
        require(folders.get(folder.casefold(), folder) == folder, f'{label}: folder casing collision')
        require(folder not in admin_folders and (is_run or folder.casefold() not in folders),
                f'{label}: conflicting classification for {folder}')
        folders[folder.casefold()] = folder
        if not is_run:
            admin_folders.add(folder)
        enum(record['folder_state'], FOLDER_STATES, f'{label}.folder_state')
        require(inventory != 'verified' or record['folder_state'] == 'observed',
                f'{label}: verified inventory requires observed folders')
        require(description(record['purpose']), f'{label}: missing purpose')
        for ref in array(record['evidence'], f'{label}.evidence', nonempty=True):
            fields(ref, REFERENCE, f'{label}.evidence')
            reference(ref, f'{label}.evidence')
            references.append(ref)
    parents = {''}
    for parent in scan_children:
        relative_path(parent, 'scan_children')
        require(parent in folders.values() and parent not in parents,
                f'scan_children: expected a unique classified folder: {parent}')
        parents.add(parent)
    for folder in folders.values():
        require(folder.rpartition('/')[0] in parents, f'parent of {folder} is missing from scan_children')

    roots = {'repository': REPO_ROOT}
    if run_root is not None:
        root = Path(run_root).resolve()
        require(root.is_dir(), f'run root missing or not a directory: {root}')
        roots['run_root'] = root
        check_coverage(root, folders.values(), parents)
    for ref in references:
        if 'sha256' in ref and inventory == 'verified':
            require(ref['sha256'] is not None, f'pending SHA-256 in verified inventory: {ref["path"]}')
        if ref['root'] in roots:
            check_reference(roots[ref['root']], ref)
    if run_root is not None:
        require(inventory == 'verified', 'inventory pending source verification')


def contained_path(root, relative):
    candidate = root / relative
    resolved = candidate.resolve()
    require(resolved.is_relative_to(root), f'path escapes its root: {relative}')
    require(resolved == candidate, f'path uses a directory or file alias: {relative}')
    return candidate


def check_coverage(root, folders, parents):
    expected = set(folders)
    present = set()
    for parent in sorted(parents):
        directory = contained_path(root, parent)
        if directory.is_dir():
            for child in directory.iterdir():
                if child.is_dir():
                    relative = child.relative_to(root).as_posix()
                    contained_path(root, relative)
                    present.add(relative)
    missing, unclassified = expected - present, present - expected
    require(not missing and not unclassified,
            f'folder coverage mismatch. Missing: {sorted(missing)}. Unclassified: {sorted(unclassified)}')


def check_reference(root, ref):
    path = contained_path(root, ref['path'])
    require(path.is_file(), f'evidence file missing: {ref["root"]}/{ref["path"]}')
    if ref.get('sha256') is None:
        return
    content = path.read_bytes()
    if ref['basis'] == 'canonical_json':
        obj = parse_json(content)
        omitted = ref['omit_field']
        if omitted is not None:
            require(isinstance(obj, dict) and obj.get(omitted) == ref['sha256'],
                    f'published digest mismatch: {ref["path"]}')
            del obj[omitted]
        content = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    require(hashlib.sha256(content).hexdigest() == ref['sha256'], f'SHA-256 mismatch: {ref["path"]}')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def reject_constant(value):
    raise RegistryError(f'invalid JSON constant: {value}')


def parse_json(content):
    return json.loads(content, object_pairs_hook=unique_object, parse_constant=reject_constant)


def load_registry(path=REGISTRY, run_root=None):
    data = parse_json(Path(path).read_text(encoding='utf-8'))
    validate_registry(data, run_root)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, default=REGISTRY)
    parser.add_argument('--run-root', type=Path, help='external Phase 18 output directory')
    args = parser.parse_args()
    try:
        data = load_registry(args.registry, args.run_root)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f'Run registry validation failed: {exc}\n')
    checks = 'schema, coverage and evidence' if args.run_root is not None else 'schema and tracked evidence'
    print(f'Validated {len(data["runs"])} runs ({checks}; source inventory {data["source_inventory"]}).')


if __name__ == '__main__':
    main()
