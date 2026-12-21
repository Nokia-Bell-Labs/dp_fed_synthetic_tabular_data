"""Shared discovery and scoring for notebook evaluation sweeps."""
from dataclasses import replace
import re

import numpy as np
import pandas as pd

from main.common_utils.privacy import epsilon_from_mu_delta
from main.implementation.config import canonical_id, load_config, load_json
from main.implementation.data import load_schema
from main.implementation.evaluation import (
    answer_workload, generate_workload, load_reference, load_synthetic, marginal_errors, query_errors, size_errors,
)


def run_directories(root):
    directories = sorted(p for p in root.glob('Run-*') if p.is_dir())
    if not directories:
        raise ValueError(f'No Run-X folders in {root}')
    return directories


def privacy_folders(directory, pattern):
    for folder in sorted(directory.glob(pattern)):
        match = re.fullmatch(r'epsilon_([^_]+)_delta_([^_]+)', folder.name)
        if folder.is_dir() and match:
            yield folder, match.groups()


def completed_run(folder, label, method, repeat, epsilon, delta):
    directory = folder / label
    for filename in ('resolved_config.json', 'run_report.json', 'synthetic_parent.csv', 'synthetic_child.csv'):
        if not (directory / filename).is_file():
            raise FileNotFoundError(f'Missing completed run file: {directory / filename}')
    config = load_config(directory / 'resolved_config.json')
    report = load_json(directory / 'run_report.json')
    if config.values['method'] != method or report['method'] != method:
        raise ValueError(f'Method mismatch in {directory}')
    privacy = config.values['privacy']
    if not (np.isclose(privacy['epsilon_target'], epsilon, rtol=1e-10, atol=0)
            and np.isclose(privacy['delta_target'], delta, rtol=1e-10, atol=0)):
        raise ValueError(f'Folder/config privacy mismatch: {directory}')
    return {'epsilon': epsilon, 'method': label, 'directory': directory,
            'config': config, 'report': report, 'repeat_id': repeat}


def completed_runs(folders, methods, field, delta, *, epsilon=None, baseline=None):
    """Load each physical release once. A baseline is (setting, repeat/folder pairs)."""
    def load(setting, repeat, folder, label):
        target = setting if field == 'epsilon' else epsilon
        run = completed_run(folder, label, methods[label], repeat, target, delta)
        run[field] = setting
        return run

    runs = []
    if baseline is not None:
        setting, entries = baseline
        runs.extend(load(setting, repeat, folder, 'original') for repeat, folder in entries)
    for setting in sorted(folders):
        for repeat, folder in folders[setting]:
            for label in methods:
                if label != 'original' or baseline is None:
                    runs.append(load(setting, repeat, folder, label))
    return runs


def sweep_workload(schema, cap, *, count, seed, selectivity, size_ratio):
    if int(cap * size_ratio) < 1:
        raise ValueError('Increase SIZE_RATIO: the group-size interval width is zero.')
    workload = generate_workload(schema, cap, count=count, seed=seed,
                                 selectivity=selectivity, size_ratio=size_ratio)
    return workload, canonical_id('evaluation-workload-v2', workload)


def release_queries(real, synthetic, schema, workload, real_answers):
    return query_errors(real_answers, answer_workload(synthetic, schema, workload),
                        len(real.parent), workload, synthetic_parent_count=len(synthetic.parent))


def query_metrics(details):
    errors = details['relative_query_error']
    return dict(mean_rqe=errors.mean(), median_rqe=errors.median(), p95_rqe=errors.quantile(.95))


def marginal_metrics(marginals):
    metrics = {}
    for relation in ('parent', 'child'):
        for arity, suffix in ((1, 'one_way_tv'), (2, 'pairwise_wasserstein')):
            errors = marginals.loc[(marginals.relation == relation) & (marginals.arity == arity), 'error']
            metrics[f'{relation}_{suffix}'] = errors.mean(skipna=False)
    return metrics


def _identity(run, field, delta):
    return {'repeat_id': run['repeat_id'], field: run[field], 'epsilon': run['epsilon'],
            'delta': delta, 'method': run['method']}


def _expand_original(frame, field, settings):
    if settings is None:
        return frame
    original = frame.loc[frame.method == 'original']
    return pd.concat([frame.loc[frame.method != 'original'],
                      *[original.assign(**{field: value}) for value in settings]], ignore_index=True)


def score_queries(runs, real, schema, cap, workload, field, delta, *, shared_settings=None, real_answers=None):
    if real_answers is None:
        real_answers = answer_workload(real, schema, workload)
    rows, frames, originals = [], [], {}
    for run in runs:
        synthetic = load_synthetic(run['directory'], schema, cap)
        if shared_settings is not None and run['method'] == 'original':
            originals[run['repeat_id']] = synthetic
        identity = _identity(run, field, delta)
        details = release_queries(real, synthetic, schema, workload, real_answers)
        rows.append({**identity, **query_metrics(details)})
        frames.append(details.assign(**identity))
    results = _expand_original(pd.DataFrame(rows), field, shared_settings)
    details = _expand_original(pd.concat(frames, ignore_index=True), field, shared_settings)
    return results.sort_values([field, 'method'], ignore_index=True), details, originals


def score_fidelity(runs, real, schema, cap, ordinal_attributes, field, delta, originals,
                   *, shared_settings=None):
    rows, frames = [], []
    for run in runs:
        if shared_settings is not None and run['method'] == 'original':
            synthetic = originals[run['repeat_id']]
        else:
            synthetic = load_synthetic(run['directory'], schema, cap)
        identity = _identity(run, field, delta)
        marginals = marginal_errors(real, synthetic, schema, ordinal_attributes)
        rows.append({**identity, **size_errors(real, synthetic, schema, cap), **marginal_metrics(marginals)})
        frames.append(marginals.assign(**identity))
    return (_expand_original(pd.DataFrame(rows), field, shared_settings),
            _expand_original(pd.concat(frames, ignore_index=True), field, shared_settings))


def budget_utilization(runs, field, delta, methods):
    budget_rows = []
    for run in runs:
        if run['method'] not in methods:
            continue
        target = run['config'].values['privacy']['epsilon_target']
        report_privacy = run['report'].get('privacy', {})
        ledger_path = run['directory'] / 'privacy_ledger.json'
        accounted = np.nan
        source = 'N/A: no accounted epsilon'
        if ledger_path.is_file():
            ledgers = load_json(ledger_path)
            if not ledgers:
                raise ValueError(f'Empty ledger: {ledger_path}')
            epsilons = []
            for ledger_id, ledger in ledgers.items():
                if not np.isclose(ledger['delta'], delta, rtol=1e-10, atol=0):
                    raise ValueError(f'Delta mismatch: {ledger_path}, {ledger_id}')
                value = epsilon_from_mu_delta(ledger['mu'], delta)
                if not np.isclose(value, ledger['epsilon'], rtol=1e-7, atol=1e-9):
                    raise ValueError(f'GDP conversion mismatch: {ledger_path}, {ledger_id}')
                if not np.isclose(epsilon_from_mu_delta(ledger['mu_cap'], delta), target,
                                  rtol=1e-7, atol=1e-9):
                    raise ValueError(f'Ledger cap/target mismatch: {ledger_path}, {ledger_id}')
                epsilons.append(value)
            accounted = max(epsilons)
            source = 'maximum ledger epsilon (not summed)'
        if 'epsilon' in report_privacy:
            reported = float(report_privacy['epsilon'])
            if not np.isclose(report_privacy['delta'], delta, rtol=1e-10, atol=0):
                raise ValueError(f"Report delta mismatch: {run['directory']}")
            if not np.isfinite(reported) or reported < 0:
                raise ValueError(f"Invalid report epsilon: {run['directory']}")
            if np.isfinite(accounted) and not np.isclose(accounted, reported, rtol=1e-7, atol=1e-9):
                raise ValueError(f"Report/ledger epsilon mismatch: {run['directory']}")
            if not np.isfinite(accounted):
                accounted, source = reported, 'run report only; ledger unavailable'
        budget_rows.append({'repeat_id': run['repeat_id'], field: run[field], 'method': run['method'], 'delta': delta,
                            'epsilon_target': target, 'epsilon_accounted': accounted,
                            'epsilon_used_pct': 100 * accounted / target, 'source': source})
    return pd.DataFrame(budget_rows)


def discover_ks(root, ks, epsilon_target, delta_target):
    if not np.isfinite(epsilon_target) or epsilon_target <= 0:
        raise ValueError('epsilon_target must be a positive finite DP value.')
    if not np.isfinite(delta_target) or not 0 < delta_target < 1:
        raise ValueError('delta_target must be finite and between zero and one.')
    repeats = run_directories(root)
    folders = {}
    original_folders = {}
    if ks is not None and (not ks or any(type(k) is not int or k < 1 for k in ks) or len(set(ks)) != len(ks)):
        raise ValueError('ks must be None or unique positive integers.')
    for run_directory in repeats:
        found = {}
        for folder, privacy in privacy_folders(run_directory, 'K=*/epsilon_*_delta_*'):
            match_k = re.fullmatch(r'K=([1-9][0-9]*)', folder.parent.name)
            if match_k is None:
                continue
            setting = int(match_k[1])
            epsilon, delta = map(float, privacy)
            # This notebook compares a selected positive-DP setting across K.
            # Non-DP (-1), other epsilons and other deltas are unrelated outputs.
            if epsilon == -1:
                continue
            if not np.isclose(delta, delta_target, rtol=1e-10, atol=0):
                continue
            if not np.isclose(epsilon, epsilon_target, rtol=1e-10, atol=0):
                continue
            if setting == 5:
                if run_directory.name in original_folders:
                    raise ValueError(f'Duplicate K=5 baseline in {run_directory}')
                original_folders[run_directory.name] = folder
            if ks is not None and setting not in ks:
                continue
            if setting in found:
                raise ValueError(f'Duplicate setting {setting} in {run_directory}')
            found[setting] = folder
        expected = set(ks) if ks is not None else (set(folders) if folders else set(found))
        if not found or set(found) != expected:
            missing = expected - set(found)
            inventory = []
            for k in sorted(missing):
                k_directory = run_directory / f'K={k}'
                available = sorted(p.name for p in k_directory.iterdir() if p.is_dir()) if k_directory.is_dir() else []
                inventory.append(f'K={k}: {available if available else "no folders at " + str(k_directory)}')
            raise ValueError(
                f'Missing or inconsistent settings in {run_directory}: expected {expected}, found {set(found)}. '
                f'Filtering for epsilon_target={epsilon_target:g}, delta_target={delta_target:g}. '
                + ' | '.join(inventory)
                + '. Check exact epsilon/delta labels and the directory layout; other privacy settings are not pooled.')
        for setting, folder in found.items():
            folders.setdefault(setting, []).append((run_directory.name, folder))

    if set(original_folders) != {p.name for p in repeats}:
        raise ValueError('Every Run-X requires a K=5 original baseline at the selected epsilon/delta.')
    return folders, sorted(original_folders.items())


def discover_epsilons(root, k, epsilons, delta_target, *, allow_partial=False):
    repeats = run_directories(root)
    folders = {}
    for run_directory in repeats:
        found = {}
        for folder, privacy in privacy_folders(run_directory / f'K={k}', '*epsilon_*_delta_*'):
            epsilon, delta = map(float, privacy)
            if not (np.isfinite(epsilon) and epsilon > 0 and np.isfinite(delta) and 0 < delta < 1):
                raise ValueError(f'Invalid privacy folder: {folder}')
            if not np.isclose(delta, delta_target, rtol=1e-10, atol=0):
                continue
            setting = epsilon
            if epsilons is not None and setting not in epsilons:
                continue
            if setting in found:
                raise ValueError(f'Duplicate setting {setting} in {run_directory}')
            found[setting] = folder
        expected = set(epsilons) if epsilons is not None else (set(folders) if folders else set(found))
        if not allow_partial and (not found or set(found) != expected):
            raise ValueError(f'Missing or inconsistent settings in {run_directory}: expected {expected}, found {set(found)}')
        for setting, folder in found.items():
            folders.setdefault(setting, []).append((run_directory.name, folder))
    return folders


def discover_distributions(root, k, distributions, uniform_setting, epsilon_target, delta_target):
    repeats = run_directories(root)
    folders = {}
    if uniform_setting not in distributions:
        raise ValueError('UNIFORM_SETTING must identify the Uniform setting.')
    for run_directory in repeats:
        found = {}
        for setting in distributions:
            distribution_directory = (run_directory / f'K={k}' if setting == uniform_setting
                                      else run_directory / setting)
            for folder, privacy in privacy_folders(distribution_directory, 'epsilon_*_delta_*'):
                epsilon, delta = map(float, privacy)
                if not (np.isfinite(epsilon) and epsilon > 0 and np.isfinite(delta) and 0 < delta < 1):
                    raise ValueError(f'Invalid privacy folder: {folder}')
                if not np.isclose(delta, delta_target, rtol=1e-10, atol=0):
                    continue
                if not np.isclose(epsilon, epsilon_target, rtol=1e-10, atol=0):
                    continue
                if setting in found:
                    raise ValueError(f'Duplicate setting {setting} in {run_directory}')
                found[setting] = folder
        expected = set(distributions)
        if not found or set(found) != expected:
            raise ValueError(f'Missing or inconsistent settings in {run_directory}: expected {expected}, found {set(found)}')
        for setting, folder in found.items():
            folders.setdefault(setting, []).append((run_directory.name, folder))
    return folders


def sweep_reference(runs, directory, *, common_input):
    """Check all releases against the selected reference population and mechanism."""
    config = runs[0]['config']
    recorded = config.values['input']
    mechanism = config.values['mechanism']
    comparable = {key: value for key, value in mechanism.items() if key != 'hard_domain_support'}
    if directory is None and not common_input:
        raise ValueError('Set REFERENCE_DIRECTORY to the common pooled training reference.')
    if directory is not None:
        config = replace(config, data_dir=directory, schema_path=directory / 'schema.json',
                         manifest_path=directory / 'clients.json')
    schema = load_schema(config.schema_path)
    for run in runs:
        values = run['config'].values
        if common_input and values['input'] != recorded:
            raise ValueError(f"Recorded reference inputs differ for {run['directory']}")
        if {key: value for key, value in values['mechanism'].items() if key != 'hard_domain_support'} != comparable:
            raise ValueError(f"Mechanism settings differ for {run['directory']}")
        if run['report'].get('schema_hash') != schema.schema_hash:
            raise ValueError(f"Reference schema hash mismatch: {run['directory']}")
    real, report = load_reference(config, schema)
    return config, schema, mechanism['max_group_size'], real, report