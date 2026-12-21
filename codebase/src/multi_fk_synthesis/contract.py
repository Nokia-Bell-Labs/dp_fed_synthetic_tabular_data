"""Trusted preparation of the observed-prior Instacart three-table chain."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from main.implementation.config import integer
from main.implementation.runtime import write_json

TABLES = ("users", "orders", "order_products")
KEYS = ("user_id", "order_id", "od_id")
FKS = (None, "user_id", "order_id")


def validate(frames, domains, caps, *, check_attribute_domains=True):
    """Validate input domains, or only generated-table structure as in one-FK runs.

    Generated attributes are preserved unchanged. Their support is controlled by
    the synthesis engine's hard_domain_support setting, not an output filter.
    Source and prepared-data callers always use the strict default.
    """
    for i, name in enumerate(TABLES):
        frame = frames[name]
        expected = [KEYS[i], *domains[name], *([] if i == 0 else [FKS[i]])]
        if set(frame.columns) != set(expected):
            raise ValueError(f"invalid columns: {name}")
        if frame[KEYS[i]].isna().any() or frame[KEYS[i]].duplicated().any():
            raise ValueError(f"invalid primary keys: {name}")
        if check_attribute_domains:
            for attr, size in domains[name].items():
                values = frame[attr].to_numpy()
                if len(values) and (values.dtype.kind not in 'iu' or (values < 0).any() or (values >= size).any()):
                    raise ValueError(f"invalid encoded domain: {name}.{attr}")
        if i:
            if not frame[FKS[i]].isin(frames[TABLES[i-1]][KEYS[i-1]]).all():
                raise ValueError(f"orphan foreign keys: {name}")
            if caps is not None and frame.groupby(FKS[i]).size().gt(caps[i-1]).any():
                raise ValueError(f"root contribution cap exceeded: {name}")


def prepare(source, output, *, users=None, clients=2, orders_cap=30, items_cap=20, seed=7,
            order_history=None):
    """Public benchmark preparation; no DP guarantee is made for its diagnostics."""
    source, output = Path(source), Path(output)
    for value in (clients, orders_cap, items_cap):
        integer(value, 'clients/cap')
    integer(seed, 'seed', 0)
    if output.exists():
        raise FileExistsError(output)
    domains = {name: {a: integer(v['size'], a) for a, v in
                     json.loads((source / f'{name}_domain.json').read_text()).items()} for name in TABLES}
    if domains['users']:
        raise ValueError('this Instacart contract requires ID-only users')
    frames = {name: pd.read_csv(source / f'{name}.csv') for name in TABLES}
    validate(frames, domains, None)
    # Baskets exist only for observed prior orders. Missing baskets are not zero activity.
    orders = frames['orders'][frames['orders'].order_id.isin(frames['order_products'].order_id)]
    roots = frames['users'][frames['users'].user_id.isin(orders.user_id)].sort_values('user_id')
    if users is not None:
        integer(users, 'users')
        if users > len(roots):
            raise ValueError('requested more users than observed population')
        roots = roots.iloc[np.random.default_rng(seed).permutation(len(roots))[:users]]
    roots = roots.sort_values('user_id')
    orders = orders[orders.user_id.isin(roots.user_id)]
    # Encoded orders omit chronology; recover it from raw order metadata.
    history_path = (Path(order_history) if order_history is not None else
                    source.parent / 'input_data' / 'instacart' / 'orders.csv')
    if not history_path.is_file():
        raise FileNotFoundError(f'Raw orders with order_number required: {history_path}; '
                                'provide --order-history explicitly.')
    history = pd.read_csv(history_path, usecols=['order_id', 'user_id', 'order_number'])
    history = history.loc[history.order_id.isin(orders.order_id)]
    sequence = history.order_number
    if (sequence.isna().any() or not pd.api.types.is_numeric_dtype(sequence)
            or not np.isfinite(sequence.to_numpy()).all()
            or (sequence < 1).any() or (sequence % 1 != 0).any()):
        raise ValueError('order_number must contain positive finite integers')
    if history.duplicated(['user_id', 'order_number']).any():
        raise ValueError('Duplicate order_number within a user history')
    history = history.rename(columns={'order_number': '_order_number'})
    ordered = orders.merge(history, on=['order_id', 'user_id'], how='left',
                           validate='one_to_one')
    if ordered['_order_number'].isna().any():
        raise ValueError('Missing chronology or mismatched user in order history')
    orders = (ordered.sort_values(['user_id', '_order_number'], ascending=[True, False],
                                  kind='stable')
              .groupby('user_id', sort=False).head(orders_cap)
              .drop(columns='_order_number'))
    items = frames['order_products']
    items = items[items.order_id.isin(orders.order_id)].sort_values('od_id', kind='stable')
    items = items.groupby('order_id', sort=False).head(items_cap)
    frames = dict(zip(TABLES, (roots, orders, items)))
    validate(frames, domains, (orders_cap, items_cap))
    output.mkdir(parents=True)
    entries = []
    root_groups = np.array_split(np.random.default_rng(seed).permutation(roots.user_id.to_numpy()), clients)
    for index, keys in enumerate(root_groups):
        cid = f'client-{index:03d}'
        folder = output / cid
        folder.mkdir()
        u = roots[roots.user_id.isin(keys)]
        o = orders[orders.user_id.isin(keys)]
        p = items[items.order_id.isin(o.order_id)]
        for name, frame in zip(TABLES, (u, o, p)):
            frame.to_csv(folder / f'{name}.csv', index=False)
        entries.append({'client_id': cid, 'tables': {name: f'{cid}/{name}.csv' for name in TABLES}})
    contract = {'schema_version': 'multi-fk-instacart-chain-v1', 'privacy_root': 'users',
                'observation_scope': 'observed_prior_orders', 'domains': domains,
                'caps': [orders_cap, items_cap], 'public_benchmark': True}
    write_json(output / 'schema.json', contract)
    write_json(output / 'clients.json', {'clients': entries})
    write_json(output / 'preparation_report.json', {'trusted_public_diagnostics': True,
        'rows': {name: len(frame) for name, frame in frames.items()}, 'seed': seed,
        'clipping': 'latest observed orders by descending order_number per user; '
                    'then items by ascending od_id',
        'order_history': str(history_path.resolve())})
    for i in (0, 1):
        edge = output / f'edge-{i}'
        edge.mkdir()
        parent, child = TABLES[i:i+2]
        schema = {'schema_version': 'fedprivpetal-one-fk-v1'}
        for role, idx in (('parent', i), ('child', i+1)):
            name = TABLES[idx]
            columns = [KEYS[idx], *domains[name]]
            schema[role] = {'table': name, 'primary_key': KEYS[idx],
                            'attributes': {a: {'domain_size': d} for a, d in domains[name].items()}}
            if role == 'child':
                schema[role]['foreign_key'] = FKS[idx]
                columns.append(FKS[idx])
            schema[role]['file_column_order'] = columns
        write_json(edge / 'schema.json', schema)
        write_json(edge / 'clients.json', {'manifest_version': 1, 'clients': [
            {'client_id': c['client_id'], 'parent': '../'+c['tables'][parent],
             'child': '../'+c['tables'][child]} for c in entries]})
    return output


def validate_prepared(directory):
    """Trusted benchmark validation before noisy acquisition, never worker telemetry."""
    directory = Path(directory)
    schema = json.loads((directory / 'schema.json').read_text())
    if schema['schema_version'] != 'multi-fk-instacart-chain-v1' or schema['public_benchmark'] is not True:
        raise ValueError('expected trusted public Instacart chain preparation')
    if schema['privacy_root'] != 'users' or schema['domains']['users']:
        raise ValueError('expected ID-only user privacy root')
    entries = json.loads((directory / 'clients.json').read_text())['clients']
    if not entries or len({c['client_id'] for c in entries}) != len(entries):
        raise ValueError('client identifiers must be nonempty and unique')
    seen = {name: set() for name in TABLES}
    for c in entries:
        frames = {name: pd.read_csv(directory / c['tables'][name]) for name in TABLES}
        validate(frames, schema['domains'], schema['caps'])
        for name, key in zip(TABLES, KEYS):
            ids = set(frames[name][key])
            if seen[name].intersection(ids):
                raise ValueError('overlapping ownership across clients')
            seen[name].update(ids)
        # The pair views must describe exactly the validated chain and files.
        for i in (0, 1):
            edge = directory / f'edge-{i}'
            from main.implementation.data import load_manifest, load_schema
            pair = load_schema(edge / 'schema.json')
            files = {f.client_id: f for f in load_manifest(edge / 'clients.json')}
            if set(files) != {entry['client_id'] for entry in entries}:
                raise ValueError('edge participants differ from root ownership')
            for role, idx in (('parent', i), ('child', i+1)):
                table = getattr(pair, role)
                if (table.table != TABLES[idx] or table.primary_key != KEYS[idx]
                        or table.domains != schema['domains'][TABLES[idx]]
                        or table.foreign_key != (FKS[idx] if role == 'child' else None)
                        or getattr(files[c['client_id']], role) != (directory / c['tables'][TABLES[idx]]).resolve()):
                    raise ValueError('edge view differs from validated chain')
    return schema