"""Config-driven, sequential public-benchmark tuning with a frozen workload."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

import pandas as pd

from .config import canonical_id, load_config, load_json
from .data import load_manifest, load_schema
from .evaluation import (answer_workload, generate_workload, load_reference,
                         load_synthetic, query_errors)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def positive_int(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def sample_grid(space, count, seed):
    """Sample distinct Cartesian-grid positions without materializing the grid."""
    keys = sorted(space)
    for key in keys:
        values = space[key]
        if not isinstance(values, list) or not values:
            raise ValueError(f'{key}: provide a nonempty list of candidate values')
        if len({json.dumps(v, sort_keys=True, allow_nan=False) for v in values}) != len(values):
            raise ValueError(f'{key}: duplicate candidate values')
    total = math.prod(len(space[key]) for key in keys)
    if count > total:
        raise ValueError(f'trials={count} exceeds the {total} distinct grid combinations')
    rng = random.Random(seed)
    # Floyd sampling supports grids larger than sys.maxsize, with O(count) memory.
    selected, indices = set(), []
    for upper in range(total - count, total):
        index = rng.randrange(upper + 1)
        index = upper if index in selected else index
        selected.add(index)
        indices.append(index)
    rng.shuffle(indices)
    result = []
    for index in indices:
        row = {}
        for key in reversed(keys):
            index, digit = divmod(index, len(space[key]))
            row[key] = copy.deepcopy(space[key][digit])
        result.append(row)
    return result


def apply_parameters(values, parameters):
    for name, value in parameters.items():
        parts = name.split('.')
        allowed = (parts[0] in {'selection', 'projection', 'mrf', 'execution', 'resources', 'mechanism'}
                   or name == 'privacy.family_budget_weights'
                   or name.startswith('privacy.family_budget_weights.')
                   or name in {'upstream.theta', 'upstream.r_score_budget', 'upstream.group_size_budget',
                               'upstream.initialization_budget', 'upstream.refinement_budget'})
        if not allowed or name in {'mechanism.max_group_size', 'projection.public_seed'} or len(parts) < 2:
            raise ValueError(f'{name}: cannot tune method, reference/clipping, privacy target, paths, or seeds')
        node = values
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                raise ValueError(f'{name}: unknown configuration path')
            node = node[part]
        if parts[-1] not in node and name not in {
                'mechanism.hard_domain_support', 'mrf.stopping_rule', 'resources.bypass_native_memory_preflight'}:
            raise ValueError(f'{name}: unknown configuration field')
        node[parts[-1]] = copy.deepcopy(value)


def read_settings(path):
    path = Path(path).resolve()
    settings = load_json(path)
    required = {'base_config', 'output_directory', 'trials', 'search_seed', 'search_space', 'workload'}
    if set(settings) - required - {'repetitions'} or required - set(settings):
        raise ValueError('Invalid tuning keys; required: ' + ', '.join(sorted(required)))
    positive_int(settings['trials'], 'trials')
    positive_int(settings.get('repetitions', 1), 'repetitions')
    positive_int(settings['search_seed'], 'search_seed', 0)
    if not isinstance(settings['search_space'], dict):
        raise ValueError('search_space must map dotted config paths to lists')
    workload = settings['workload']
    if set(workload) != {'count', 'seed'}:
        raise ValueError('workload requires count and seed')
    positive_int(workload['count'], 'workload.count', 4)
    positive_int(workload['seed'], 'workload.seed', 0)
    if workload['count'] % 4:
        raise ValueError('workload.count must be a multiple of four')
    base = load_config(path.parent / settings['base_config'])
    if not base.values['input']['public_benchmark']:
        raise ValueError('Tuning uses exact reference answers and requires public_benchmark=true')
    output = (path.parent / settings['output_directory']).resolve()
    return settings, base, output


def prepare_trials(settings, base, output):
    parameters = sample_grid(settings['search_space'], settings['trials'], settings['search_seed'])
    trials = []
    for index, hypers in enumerate(parameters):
        for repetition in range(settings.get('repetitions', 1)):
            trial_id = f'trial-{index:04d}-rep-{repetition:02d}'
            values = base.resolved()
            apply_parameters(values, hypers)
            values['experiment_name'] = trial_id
            values['output'] = {'directory': str(output / trial_id / 'synthetic'), 'overwrite': False}
            values['randomness']['experiment_seed'] = base.values['randomness']['experiment_seed'] + repetition
            trials.append({'trial_id': trial_id, 'combination': index, 'repetition': repetition,
                           'parameters': hypers, 'config': values})
    return trials


def reference_fingerprint(base):
    paths = [base.schema_path, base.manifest_path]
    for client in load_manifest(base.manifest_path):
        paths.extend([client.parent, client.child])
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path).encode())
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def frozen_workload(settings, base, output):
    schema = load_schema(base.schema_path)
    cap = base.values['mechanism']['max_group_size']
    signature = {'reference_sha256': reference_fingerprint(base), 'schema_hash': schema.schema_hash,
                 'max_group_size': cap, **settings['workload']}
    path = output / 'workload.json'
    if path.exists():
        bundle = load_json(path)
        if bundle['signature'] != signature:
            raise ValueError('Reference data or workload settings changed; use a new output directory')
        if bundle['bundle_hash'] != canonical_id('tuning-workload-v1', {k: v for k, v in bundle.items() if k != 'bundle_hash'}):
            raise ValueError('Saved workload or reference answers were modified')
        return schema, bundle
    real, report = load_reference(base, schema)
    if len(real.parent) == 0:
        raise ValueError('Reference population must not be empty')
    workload = generate_workload(schema, cap, **settings['workload'])
    answers = answer_workload(real, schema, workload)
    bundle = {'signature': signature, 'queries': workload, 'reference_answers': answers.tolist(),
              'real_parent_count': len(real.parent), 'reference_report': report,
              'workload_hash': canonical_id('evaluation-workload-v1', workload)}
    bundle['bundle_hash'] = canonical_id('tuning-workload-v1', bundle)
    write_json(path, bundle)
    return schema, bundle


def run_synthesis(config_path, log_path):
    # A fresh process releases CPU/GPU memory between trials. The existing runner
    # performs preflight before synthesis and refuses to overwrite outputs.
    with log_path.open('w') as log:
        result = subprocess.run([sys.executable, '-m', 'main.implementation',
                                 'run-experiment', '--config', str(config_path)],
                                cwd=Path(__file__).resolve().parents[2],
                                stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'Synthesis exited with code {result.returncode}; see {log_path}')


def export_results(output, trials):
    rows = []
    for trial in trials:
        directory = output / trial['trial_id']
        path = directory / 'result.json'
        result = load_json(path) if path.exists() else {'status': 'pending'}
        rows.append({'trial_id': trial['trial_id'], 'combination': trial['combination'],
                     'repetition': trial['repetition'], 'method': trial['config']['method'],
                     'epsilon': trial['config']['privacy']['epsilon_target'],
                     'delta': trial['config']['privacy']['delta_target'],
                     'experiment_seed': trial['config']['randomness']['experiment_seed'],
                     'hard_domain_support': trial['config']['mechanism'].get('hard_domain_support', True),
                     'config_hash': canonical_id('resolved-config-v2', trial['config']),
                     'config_path': str(directory / 'config.json'),
                     'output_directory': trial['config']['output']['directory'],
                     **{f'hyper.{k}': json.dumps(v) for k, v in trial['parameters'].items()}, **result})
    frame = pd.DataFrame(rows)
    temporary = output / 'trials.csv.tmp'
    frame.to_csv(temporary, index=False)
    temporary.replace(output / 'trials.csv')
    completed = frame.loc[frame.status == 'completed']
    if not completed.empty:
        leaderboard = completed.groupby('combination').agg(
            completed_repetitions=('trial_id', 'size'), mean_query_error=('mean_query_error', 'mean'),
            median_query_error=('median_query_error', 'mean'), p95_query_error=('p95_query_error', 'mean'))
        leaderboard['expected_repetitions'] = max(t['repetition'] for t in trials) + 1
        leaderboard['all_repetitions_completed'] = leaderboard.completed_repetitions == leaderboard.expected_repetitions
        leaderboard = leaderboard.sort_values(['all_repetitions_completed', 'mean_query_error'], ascending=[False, True])
        leaderboard.to_csv(output / 'leaderboard.csv')
    return rows


def run_study(config_path, *, resume=False, plan_only=False):
    settings, base, output = read_settings(config_path)
    trials = prepare_trials(settings, base, output)
    study = {'version': 1, 'settings': settings, 'base_config': base.resolved(), 'trials': trials}
    if output.exists() and not resume:
        raise FileExistsError('Study directory exists; use --resume or choose another output_directory')
    if resume and not (output / 'study.json').exists():
        raise ValueError('No saved study to resume')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.tuning.lock'
    # Do not reclaim stale locks automatically: another runner may still be active.
    descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(descriptor, str(os.getpid()).encode())
        if resume:
            if load_json(output / 'study.json') != study:
                raise ValueError('Study/base config changed; use a new output_directory')
        else:
            write_json(output / 'study.json', study)
        # Validate all generated configs before any synthesis starts.
        for trial in trials:
            directory = output / trial['trial_id']
            directory.mkdir(exist_ok=True)
            path = directory / 'config.json'
            if path.exists() and load_json(path) != trial['config']:
                raise ValueError(f'{path}: saved trial config changed')
            write_json(path, trial['config'])
            load_config(path)
        if plan_only:
            return export_results(output, trials)
        schema, bundle = frozen_workload(settings, base, output)
        for trial in trials:
            directory = output / trial['trial_id']
            result_path = directory / 'result.json'
            if result_path.exists():
                # Completed, failed, and interrupted trials are never rerun.
                continue
            if Path(trial['config']['output']['directory']).exists():
                raise FileExistsError(f'{directory}: untracked synthesis output; refusing to rerun')
            result = {'status': 'running', 'stage': 'synthesis', 'workload_hash': bundle['workload_hash']}
            write_json(result_path, result)
            started = time.monotonic()
            try:
                run_synthesis(directory / 'config.json', directory / 'run.log')
                result['synthesis_seconds'] = time.monotonic() - started
                result['stage'] = 'evaluation'
                write_json(result_path, result)
                config = load_config(directory / 'config.json')
                report = load_json(config.output_dir / 'run_report.json')
                if report['status'] != 'completed' or report['method'] != config.values['method']:
                    raise ValueError('Synthesis report does not confirm the expected completed method')
                synthetic = load_synthetic(config.output_dir, schema, base.values['mechanism']['max_group_size'])
                answers = answer_workload(synthetic, schema, bundle['queries'])
                details = query_errors(bundle['reference_answers'], answers, bundle['real_parent_count'], bundle['queries'])
                details.to_csv(directory / 'query_errors.csv', index=False)
                errors = details['relative_query_error']
                result.update(status='completed', stage='completed', mean_query_error=float(errors.mean()),
                              median_query_error=float(errors.median()), p95_query_error=float(errors.quantile(.95)))
            except Exception as error:
                result.update(status='failed', error=f'{type(error).__name__}: {error}')
            except BaseException:
                result.update(status='interrupted', elapsed_seconds=time.monotonic() - started)
                write_json(result_path, result)
                export_results(output, trials)
                raise
            result['elapsed_seconds'] = time.monotonic() - started
            write_json(result_path, result)
            export_results(output, trials)
            print(f"{trial['trial_id']}: {result['status']}", flush=True)
        return export_results(output, trials)
    finally:
        os.close(descriptor)
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--resume', action='store_true', help='Skip all previously attempted trials')
    parser.add_argument('--plan-only', action='store_true', help='Save and validate trial configs without reading data or running experiments')
    args = parser.parse_args()
    rows = run_study(args.config, resume=args.resume, plan_only=args.plan_only)
    counts = {}
    for row in rows:
        counts[row['status']] = counts.get(row['status'], 0) + 1
    print(json.dumps({'trial_counts': counts,
                      'results': str(Path(rows[0]['config_path']).parent.parent / 'trials.csv')}))
    return int(any(row['status'] in {'failed', 'interrupted', 'running'} for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
