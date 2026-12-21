"""Sequential pairwise synthesis, matching the pinned native Instacart driver."""
from dataclasses import replace
from pathlib import Path
import copy
import json
import math
import tempfile
import numpy as np
import pandas as pd
from main.common_utils.privacy import mu_from_epsilon_delta, epsilon_from_mu_delta
from main.implementation.config import load_config, load_json, fields, number
from main.implementation.data import load_schema, load_manifest
from main.implementation.execution import ClientPool, MRFPool
from main.implementation.planning import build_plan
from main.implementation.runtime import Coordinator, write_json
from main.implementation.selection import SIZE
from .sibling_sizes import adjust_sizes
from .contract import TABLES, validate, validate_prepared

METHODS = {'original': 'original_privpetal', 'federated-local': 'federated',
           'federated-trusted-coordinator': 'federated_central_dp'}


def load(path):
    path = Path(path).resolve()
    settings = load_json(path)
    fields(settings, ('base_config', 'method', 'data_dir', 'output_dir', 'orders_budget_fraction'),
           'multi_fk_synthesis', optional=('group_bins', 'sibling_budget_fraction'))
    if settings['method'] not in METHODS:
        raise ValueError('unsupported multi-FK method')
    fraction = number(settings['orders_budget_fraction'], 'orders_budget_fraction')
    if fraction >= 1:
        raise ValueError('orders_budget_fraction must be strictly between zero and one')
    sibling = number(settings.get('sibling_budget_fraction', 0), 'sibling_budget_fraction', strict=False)
    if sibling >= 1 or (sibling and settings['method'] == 'original'):
        raise ValueError('sibling_budget_fraction must be below one and requires a federated method')
    base = load_config(path.parent / settings['base_config'])
    method = METHODS[settings['method']]
    if base.values['method'] != method:
        raise ValueError('base config method must match the requested multi-FK method')
    directory = (path.parent / settings['data_dir']).resolve()
    output = (path.parent / settings['output_dir']).resolve()
    # Validation is trusted preparation for this public-benchmark implementation.
    if not base.values['input']['public_benchmark']:
        raise ValueError('multi_fk_synthesis currently supports trusted public benchmarks only')
    schema = validate_prepared(directory)
    privacy = base.values['privacy']
    mu = mu_from_epsilon_delta(privacy['epsilon_target'], privacy['delta_target'])
    configs = []
    for i, weight in enumerate((fraction, 1-fraction)):
        values = copy.deepcopy(base.resolved())
        values['input'].update(data_dir=str(directory / f'edge-{i}'), schema='schema.json', clients='clients.json')
        values['output'].update(directory=str(output / f'edge-{i}'), overwrite=False)
        values['experiment_name'] += f'-edge-{i}'
        values['privacy']['epsilon_target'] = epsilon_from_mu_delta(mu * math.sqrt(weight), privacy['delta_target'])
        cap = schema['caps'][i]
        # Native Instacart merges the tail starting at seven.
        bins = [[j] for j in range(min(7, cap+1))]
        if cap >= 7:
            bins.append(list(range(7, cap+1)))
        values['mechanism'].update(max_group_size=cap,
            group_bins=settings.get('group_bins', [None, None])[i] or bins)
        # Bounds from a different two-table dataset must never be reused.
        values['resources'].pop('client_row_bounds', None)
        if method == 'original_privpetal':
            values['upstream'].pop('instacart', None)
            values['upstream']['pipeline'] = 'one_fk'
        with tempfile.TemporaryDirectory() as temporary:
            file = Path(temporary) / 'stage.json'
            write_json(file, values)
            config = load_config(file)
        configs.append(replace(config, path=path))
    if sibling:
        schema = dict(schema, sibling_budget_fraction=sibling)
    return settings, schema, configs, output, mu


def preflight(configs, schema, *, inspect_devices=True):
    plans = []
    for i, config in enumerate(configs):
        if config.values['method'] == 'original_privpetal':
            from main.implementation.original_adapter import preflight_original
            plan = preflight_original(config, inspect_devices=inspect_devices)
        else:
            plan = build_plan(config, inspect_devices=inspect_devices)
        plan['root_sensitivity'] = 1 if i == 0 else schema['caps'][0]
        plan['privacy_root'] = 'users'
        fraction = schema.get('sibling_budget_fraction', 0) if i == 1 else 0
        if fraction:
            for stage in plan['stages'].values():
                stage['mu'] *= math.sqrt(1 - fraction)
            weights = plan['effective_family_budget_weights']
            plan['effective_family_budget_weights'] = {k: v * (1 - fraction) for k, v in weights.items()}
            plan['effective_family_budget_weights']['sibling_size'] = fraction
            for key in ('family_caps', 'stage_family_caps', 'calibration_caps'):
                plan[key]['sibling_size'] = 1
            plan['stages']['sibling_size'] = dict(family='sibling_size', cap=1,
                                                  mu=plan['mu_cap'] * math.sqrt(fraction))
        plans.append(plan)
    return plans


def compose(ledgers, total_mu, delta):
    owners = set(ledgers[0])
    if any(set(stage) != owners for stage in ledgers):
        raise ValueError('privacy ledger owners differ across stages')
    costs = {owner: math.fsum(stage[owner]['mu']**2 for stage in ledgers) for owner in owners}
    spent = max(costs.values(), default=0.)
    if spent > total_mu**2 + 1e-10:
        raise PermissionError('composed user-level budget exceeded')
    return {'privacy_unit': 'user_and_retained_order_item_closure', 'adjacency': 'add_remove',
            'mu_squared_by_owner': costs, 'mu': math.sqrt(spent),
            'epsilon': epsilon_from_mu_delta(math.sqrt(spent), delta), 'delta': delta,
            'composition': 'sum squared mu across edges per owner; maximum across disjoint clients'}


def run(path):
    settings, schema, configs, output, total_mu = load(path)
    if output.exists():
        raise FileExistsError('multi-FK runs never overwrite outputs or retry spent releases')
    plans = preflight(configs, schema)
    if any(p['status'] != 'passed' for p in plans):
        raise ValueError('multi-FK preflight failed: '+str([p['failures'] for p in plans]))
    output.mkdir(parents=True)
    write_json(output / 'resolved_config.json', {'multi_fk': settings, 'stages': [c.resolved() for c in configs]})
    write_json(output / 'preflight_report.json', plans)
    if settings['method'] == 'original':
        from .original import run_native
        return run_native(configs, schema, plans, output, total_mu)
    frames, ledgers, reports = {}, [], []
    try:
        for i, (config, plan) in enumerate(zip(configs, plans)):
            config.output_dir.mkdir()
            clients = models = coordinator = None
            try:
                pair = load_schema(config.schema_path)
                stages = {k: (v['family'], v['cap'], v['mu']) for k, v in plan['stages'].items()}
                clients = ClientPool(load_manifest(config.manifest_path), pair, config, plan['mu_cap'],
                                     stages, plan['family_caps'], root_sensitivity=plan['root_sensitivity'])
                models = MRFPool(config.values['execution'])
                coordinator = Coordinator(config, plan, clients, models)
                coordinator.dependencies()
                existing = None if i == 0 else frames['orders']
                parents = coordinator.initialize(existing)
                adjustment = {}
                if 'sibling_size' in plan['stages']:
                    descriptor = coordinator.descriptor((), 'sibling_size', bins=((0,),))
                    descriptor = replace(descriptor, release_type='sibling_size', sensitivity=1.,
                                         normalization='one-bounded-pair-mean-per-user')
                    target = coordinator.broker.acquire(descriptor).raw[0].item()
                    parents[SIZE], adjustment = adjust_sizes(
                        existing, parents[SIZE], pair.parent.domains, schema['caps'][1], target,
                        config.values['randomness']['experiment_seed'])
                children = coordinator.synthesize_children(parents)
                relations, integrity = coordinator.reconstruct(parents, children, existing)
                if existing is None:
                    frames['users'] = relations.parent
                else:
                    pd.testing.assert_frame_equal(relations.parent.reset_index(drop=True),
                        existing[list(pair.parent.file_column_order)].reset_index(drop=True))
                frames[TABLES[i+1]] = relations.child
                delta = config.values['privacy']['delta_target']
                ledger = ({'trusted_coordinator': coordinator.broker.central_ledger.report(delta)}
                          if coordinator.broker.central_ledger else clients.ledgers(delta))
                ledgers.append(ledger)
                reports.append({'edge': [TABLES[i], TABLES[i+1]], 'root_sensitivity': plan['root_sensitivity'],
                                'integrity': integrity, 'measurement': coordinator.broker.report(),
                                'fits': coordinator.fits})
                if adjustment:
                    reports[-1]['sibling_size_adjustment'] = adjustment
                write_json(config.output_dir / 'privacy_ledger.json', ledger)
                write_json(config.output_dir / 'run_report.json', reports[-1])
            except BaseException:
                if coordinator is not None and coordinator.broker.central_ledger is not None:
                    write_json(config.output_dir / 'privacy_ledger.json',
                               {'trusted_coordinator': coordinator.broker.central_ledger.report(config.values['privacy']['delta_target'])})
                elif clients is not None:
                    try:
                        write_json(config.output_dir / 'privacy_ledger.json', clients.ledgers(config.values['privacy']['delta_target']))
                    except Exception:
                        pass  # A dead worker cannot attest expenditure; failure report remains conservative.
                raise
            finally:
                if models is not None:
                    models.close()
                if clients is not None:
                    clients.close()
        # Match one-FK output checks: preserve sampled attributes, validate structure.
        validate(frames, schema['domains'], schema['caps'], check_attribute_domains=False)
        privacy = compose(ledgers, total_mu, configs[0].values['privacy']['delta_target'])
        privacy.update(transport=configs[0].values['privacy']['transport'], secure_aggregation=False,
            protected_observer=('recipients_of_DP_outputs_not_coordinator' if settings['method'] ==
                                'federated-trusted-coordinator' else 'coordinator_observing_noisy_client_messages'))
        for name in TABLES:
            frames[name].to_csv(output / f'synthetic_{name}.csv', index=False)
        report = {'status': 'completed', 'method': settings['method'], 'privacy': privacy,
                  'rows': {name: len(frame) for name, frame in frames.items()},
                  'validation_status': 'not_acceptance_validated',
                  'initialization': 'native-style fresh edge initialization, all fresh measurements charged',
                  'scope': 'three private tables; no public product FK reconciliation',
                  'diagnostics': 'trusted benchmark artifacts; not additional DP releases'}
        write_json(output / 'privacy_ledger.json', {'stages': ledgers, 'composed': privacy})
        write_json(output / 'integrity_report.json', {'status': 'passed', 'orders_preserved': True})
        write_json(output / 'run_report.json', report)
        return report
    except BaseException:
        write_json(output / 'failure_report.json', {'status': 'aborted',
            'privacy_note': 'Both stage allocations may have been spent. No automatic retry. Inspect stage ledgers.'})
        raise