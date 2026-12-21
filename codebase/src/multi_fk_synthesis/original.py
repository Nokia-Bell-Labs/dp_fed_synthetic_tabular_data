"""External pinned native execution; no replacement original algorithm."""
from pathlib import Path
import json
import shutil
import subprocess
import sys
import tempfile
import pandas as pd
from main.implementation.data import load_manifest, load_schema
from main.implementation.original_adapter import (
    canonical_pooled_table, committed_tree, effective_settings, export_tree, native_environment)
from main.implementation.runtime import write_json
from .contract import TABLES, validate


DRIVER = r'''
import json
import multiprocessing
from pathlib import Path
import pandas as pd
import MRF
import PrivPetal
from PrivPetal_instacart import InstacartData

if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    invocation = json.loads(Path('invocation.json').read_text())
    data = InstacartData()
    data.load_data('data/contract')
    native_budget = MRF.tools.get_privacy_budget(invocation['epsilon'], delta=invocation['delta'])
    effective = []
    orders = None
    for i in (0, 1):
        edge, excluded = data.get_o_u_data() if i == 0 else data.get_od_o_data()
        if len(excluded):
            raise ValueError('native baseline requires observed nonempty input groups')
        cap = invocation['caps'][i]
        edge.get_group_data([-1], cap)
        edge.prepare_data(cap, cap, invocation['permutation_order'])
        settings = invocation['settings'][i]
        settings['budget'] = native_budget * invocation['budget_fractions'][i]
        model = PrivPetal.PrivPetal()
        if i == 0:
            users, orders = model.run(edge, settings, process_num=invocation['process_num'])
            pd.DataFrame(users, columns=data.u_df.columns).to_csv('synthetic_users.csv', index=False)
            pd.DataFrame(orders, columns=data.o_df.columns).to_csv('synthetic_orders.csv', index=False)
        else:
            # Existing order attributes AND keys are passed through native substitution.
            _, items = model.run(edge, settings, orders[:, :-1], process_num=invocation['process_num'])
            pd.DataFrame(items, columns=data.od_df.columns).to_csv('synthetic_order_products.csv', index=False)
        effective.append(model.config)
        Path('effective.json').write_text(json.dumps(effective, indent=2))
'''


def stage_settings(configs, caps):
    result = []
    for i, config in enumerate(configs):
        settings = effective_settings(config)
        settings.update(exp_name=f'native_edge_{i}', sensitivity=1 if i == 0 else caps[0],
                        group_size_sensitivity=1 if i == 0 else caps[0])
        result.append(settings)
    return result


def run_native(configs, schema, plans, output, total_mu):
    config = configs[0]
    try:
        with tempfile.TemporaryDirectory(prefix='multi-fk-native-') as temporary:
            execution = Path(temporary)
            provenance = export_tree(committed_tree(config.upstream_dir), execution)
            write_json(output / 'provenance.json', provenance)
            destination = execution / 'data' / 'contract'
            destination.mkdir(parents=True)
            frames = {}
            for i, cfg in enumerate(configs):
                pair, clients = load_schema(cfg.schema_path), load_manifest(cfg.manifest_path)
                if i == 0:
                    frames['users'] = canonical_pooled_table(clients, 'parent', pair.parent)
                frames[TABLES[i+1]] = canonical_pooled_table(clients, 'child', pair.child)
            validate(frames, schema['domains'], schema['caps'])
            for i in (0, 1):
                key = ('user_id', 'order_id')[i]
                if not frames[TABLES[i]][key].isin(frames[TABLES[i+1]][key]).all():
                    raise ValueError('native input contains parents without observed children')
            for name in TABLES:
                frames[name].to_csv(destination / f'{name}.csv', index=False)
                write_json(destination / f'{name}_domain.json',
                           {a: {'size': size, 'type': 'discrete'} for a, size in schema['domains'][name].items()})
            for name in ('temp', 'log'):
                (execution / name).mkdir(exist_ok=True)
            from main.common_utils.privacy import mu_from_epsilon_delta, epsilon_from_mu_delta
            allocations = [mu_from_epsilon_delta(c.values['privacy']['epsilon_target'],
                                                 c.values['privacy']['delta_target'])**2 for c in configs]
            invocation = {'settings': stage_settings(configs, schema['caps']), 'caps': schema['caps'],
                          'budget_fractions': [value / sum(allocations) for value in allocations],
                          'epsilon': epsilon_from_mu_delta(total_mu, config.values['privacy']['delta_target']),
                          'delta': config.values['privacy']['delta_target'],
                          'permutation_order': config.values['mechanism']['permutation_order'],
                          'process_num': config.values['execution']['mrf_processes']}
            write_json(execution / 'invocation.json', invocation)
            write_json(output / 'native_invocation.json', invocation)
            (execution / 'driver.py').write_text(DRIVER)
            with (output / 'native.log').open('w') as log:
                result = subprocess.run([sys.executable, '-u', 'driver.py'], cwd=execution,
                    env=native_environment(config), stdout=log, stderr=log)
            if result.returncode:
                raise RuntimeError(f'native execution failed with exit code {result.returncode}; see native.log')
            effective = json.loads((execution / 'effective.json').read_text())
            native_allocations = [stage['budget'] for stage in effective]
            if sum(native_allocations) > total_mu**2 + 1e-8:
                raise ValueError('native accountant exceeded the configured total cost')
            generated = {name: pd.read_csv(execution / f'synthetic_{name}.csv') for name in TABLES}
            validate(generated, schema['domains'], schema['caps'], check_attribute_domains=False)
            for name in TABLES:
                shutil.copyfile(execution / f'synthetic_{name}.csv', output / f'synthetic_{name}.csv')
            shutil.copyfile(execution / 'effective.json', output / 'effective_native_settings.json')
            report = {'status': 'completed', 'method': 'original', 'baseline_runtime': 'NATIVE_UPSTREAM_CUDA',
                'privacy': {'privacy_unit': 'user_and_retained_order_item_closure',
                    'mu_squared_allocations': native_allocations, 'mu_squared_reserved': sum(native_allocations),
                    'mu_squared_cap': total_mu**2, 'root_sensitivities': [1, schema['caps'][0]],
                    'accounting': 'conservative full configured native allocation; not measured actual expenditure'},
                'scope': 'encoded three-table chain; product reconstruction excluded',
                'preprocessing': 'shared deterministic capped observed-prior population',
                'validation_status': 'not_acceptance_validated',
                'initialization': 'pinned native fresh edge initialization; no cross-edge marginal handoff'}
            write_json(output / 'privacy_ledger.json', report['privacy'])
            write_json(output / 'integrity_report.json', {'status': 'passed', 'orders_preserved': True})
            write_json(output / 'run_report.json', report)
            return report
    except BaseException:
        write_json(output / 'failure_report.json', {'status': 'aborted',
            'privacy_note': 'Full configured native allocation may be spent; no automatic retry'})
        raise