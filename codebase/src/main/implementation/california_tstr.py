"""California employment TSTR input validation and fitting; no artifact writes."""
from pathlib import Path
from dataclasses import replace
import hashlib
import json
import re
from time import perf_counter
from threadpoolctl import threadpool_limits

import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, average_precision_score
from sklearn.dummy import DummyClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.exceptions import ConvergenceWarning
import warnings

from .config import load_config, load_json
from .data import load_manifest, load_schema
from .evaluation import Relations, require_integrity, load_reference, load_synthetic

METHODS = {'original': 'original_privpetal', 'federated': 'federated', 'trusted': 'federated_central_dp'}
METHOD_LABELS = {'original': 'PrivPetal (Cai et al.)', 'trusted': 'Federated (central-DP)',
                 'federated': 'Federated (local-DP)', 'non_dp': 'Federated (non-DP)'}
METHOD_COLORS = {'original': '#4477AA', 'federated': '#EE7733', 'trusted': '#228833', 'non_dp': 'red'}
EMPLOYMENT_CLASSES = [1, 2, 3]
EMPLOYMENT_LABELS = {1: 'Employed', 2: 'Unemployed', 3: 'Not in Labor Force'}
TASKS = {
    'employment': dict(role='child', target='EMPSTAT', excluded=['EMPSTAT', 'CLASSWKR', 'INCTOT'],
                       numeric=['AGE'], metric='balanced_accuracy', models=['boosting']),
}

class CaliforniaEmploymentEvaluator:
    """Evaluate saved releases against one checked pre-synthesis holdout."""

    def __init__(self, run_folders, k=5, model_threads=4, boosting_parameters=None):
        self.run_folders = list(run_folders)
        self.k = k
        self.model_threads = model_threads
        self.boosting_parameters = dict(max_iter=100, max_leaf_nodes=15, learning_rate=0.1, min_samples_leaf=20, max_bins=255, early_stopping=False, random_state=42)
        self.boosting_parameters.update(boosting_parameters or {})


    def pooled_inputs(self, config):
        entries = load_manifest(config.manifest_path)
        relations = Relations(*(pd.concat([pd.read_csv(getattr(c, role)) for c in entries], ignore_index=True) for role in ('parent', 'child')))
        return (entries, relations)

    def relation_fingerprint(self, relations, schema):
        digest = hashlib.sha256()
        for role in ('parent', 'child'):
            table = getattr(schema, role)
            frame = getattr(relations, role).sort_values(table.primary_key)[list(table.file_column_order)]
            digest.update(frame.to_csv(index=False).encode())
        return digest.hexdigest()

    def task_table(self, relations, schema, task, excluded_codes=(), *, synthetic=False, population='population', domain_diagnostics=None):
        require_integrity(relations, schema)
        spec = TASKS[task]
        table_schema = getattr(schema, spec["role"])
        frame = getattr(relations, spec["role"]).copy()
        for attr, size in table_schema.domains.items():
            numeric = pd.to_numeric(frame[attr], errors='coerce')
            values = numeric.to_numpy(dtype=float)
            malformed = ~np.isfinite(values) | (values != np.floor(values))
            outside = (values < 0) | (values >= size)
            if malformed.any() or (outside.any() and (not synthetic or attr == spec['target'])):
                invalid = malformed | outside
                examples = frame.loc[invalid, attr].drop_duplicates().head(8).tolist()
                raise ValueError(f'Invalid {population} {spec["role"]}.{attr}; expected integer codes 0–{size - 1}; invalid_rows={int(invalid.sum())}; examples={examples}.')
            if outside.any() and domain_diagnostics is not None:
                domain_diagnostics.append(dict(population=population, attribute=f'{spec["role"]}.{attr}', invalid_rows=int(outside.sum()), total_rows=len(frame), examples=frame.loc[outside, attr].drop_duplicates().head(8).tolist(), handling='retained numeric AGE codes; literal AGE >= 16 eligibility, no clipping/remapping' if task == 'employment' and attr == 'AGE' else 'retained synthetic predictor codes'))
            frame[attr] = numeric
        frame = frame.sort_values(table_schema.primary_key, kind='stable').reset_index(drop=True)
        eligible = (frame.AGE >= 16) & frame.EMPSTAT.isin(EMPLOYMENT_CLASSES)
        removed = int((~eligible).sum())
        frame = frame.loc[eligible].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f'No eligible rows in {population} for {task}.')
        return (frame, removed)

    def employment_prediction_table(self, relations, schema, excluded_codes=(), **kwargs):
        return self.task_table(relations, schema, 'employment', (), **kwargs)

    def fit_task_scores(self, train, test, features, task):
        spec = TASKS[task]
        numeric = spec['numeric']
        if set(numeric) - set(features):
            raise ValueError('Required numeric features are missing.')
        if set(features) & set(spec['excluded']):
            raise ValueError('Target or excluded predictors entered the feature list.')
        categorical = [f for f in features if f not in numeric]
        excessive = {f: int(train[f].nunique()) for f in categorical if train[f].nunique() > self.boosting_parameters['max_bins']}
        if excessive:
            raise ValueError(f'HGB categorical cardinality exceeds max_bins: {excessive}')
        y_train, y_test = (train[spec['target']], test[spec['target']])
        scores = {}
        for name in spec['models']:
            preprocessor = ColumnTransformer([('numeric', 'passthrough', numeric), ('categorical', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), categorical)], sparse_threshold=0)
            indices = list(range(len(numeric), len(features)))
            estimator = HistGradientBoostingClassifier(categorical_features=indices, **self.boosting_parameters)
            one_class = task == 'employment' and y_train.nunique() == 1
            if one_class:
                estimator = DummyClassifier(strategy='constant', constant=int(y_train.iloc[0]))
            model = make_pipeline(preprocessor, estimator)
            fit_args = {}
            if task == 'employment':
                weights = compute_sample_weight(class_weight='balanced', y=y_train)
                fit_args[f'{model.steps[-1][0]}__sample_weight'] = weights
            with threadpool_limits(limits=self.model_threads), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always', ConvergenceWarning)
                start = perf_counter()
                model.fit(train[features], y_train, **fit_args)
                fit_seconds = perf_counter() - start
                start = perf_counter()
                predicted = model.predict(test[features])
                probabilities = model.predict_proba(test[features])
                predict_seconds = perf_counter() - start
            convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
            for warning in caught:
                if not issubclass(warning.category, ConvergenceWarning):
                    warnings.warn(str(warning.message), warning.category)
            result = dict(fit_seconds=fit_seconds, predict_seconds=predict_seconds, fit_status='constant_single_class' if one_class else 'convergence_warning' if convergence else 'fitted', convergence_messages=convergence)
            if task == 'employment':
                result.update(balanced_accuracy=float(balanced_accuracy_score(y_test, predicted)), accuracy=float(accuracy_score(y_test, predicted)), macro_f1=float(f1_score(y_test, predicted, labels=EMPLOYMENT_CLASSES, average='macro', zero_division=0)), confusion_matrix=confusion_matrix(y_test, predicted, labels=EMPLOYMENT_CLASSES).tolist())
                for metric, function in [('recall', recall_score), ('precision', precision_score), ('f1', f1_score)]:
                    values = function(y_test, predicted, labels=EMPLOYMENT_CLASSES, average=None, zero_division=0)
                    result.update({f'{metric}_class_{c}': float(v) for c, v in zip(EMPLOYMENT_CLASSES, values)})
                # Align probability columns explicitly: synthetic training may omit classes.
                class_columns = {int(c): i for i, c in enumerate(model.classes_)}
                for c in EMPLOYMENT_CLASSES:
                    class_scores = probabilities[:, class_columns[c]] if c in class_columns else np.zeros(len(test))
                    result[f'auprc_class_{c}'] = float(average_precision_score(y_test == c, class_scores))
                    result[f'train_class_{c}'] = int((y_train == c).sum())
                    result[f'test_class_{c}'] = int((y_test == c).sum())
            scores[name] = result
            print(f'{task} / {name}: train={len(train):,}, test={len(test):,}; fit={fit_seconds:.1f}s; {result["fit_status"]}', flush=True)
        return scores

    def fit_employment_scores(self, train, test, features):
        return self.fit_task_scores(train, test, features, 'employment')

    def evaluate_setting(self, directory, reference_directory=None, excluded_codes=(), comparison_state=None, task='employment'):
        if task != 'employment':
            raise ValueError(f'Unknown evaluation task: {task}')
        make_table = self.employment_prediction_table
        task_scores = self.fit_employment_scores
        task_metrics = ('balanced_accuracy', 'accuracy', 'macro_f1',
                        *(f'auprc_class_{c}' for c in EMPLOYMENT_CLASSES))
        directory = Path(directory).resolve()
        kmatch = re.fullmatch('K=([1-9][0-9]*)', directory.parent.name)
        match = re.fullmatch('epsilon_([^_]+)_delta_([^_]+)', directory.name)
        if kmatch is None or match is None:
            raise ValueError('Expected California/K=<clients>/epsilon_<epsilon>_delta_<delta> layout.')
        k, epsilon, delta = (int(kmatch[1]), float(match[1]), float(match[2]))
        if not (np.isfinite(epsilon) and (epsilon > 0 or epsilon == -1) and np.isfinite(delta) and (0 < delta < 1)):
            raise ValueError('Invalid privacy setting in directory name.')
        rows, provenance, populations = ([], [], [])
        state = {} if comparison_state is None else comparison_state
        if state.setdefault('task', task) != task:
            raise ValueError('Comparison state cannot be shared between different prediction tasks.')
        cache = state.setdefault('reference_cache', {})
        shared_identity = state.get('identity')
        if shared_identity is not None:
            test, baselines, features = (state['test'], state['baselines'], state['features'])
            trivial = state['trivial']
        selected_methods = {'non_dp': 'federated_non_dp'} if epsilon == -1 else METHODS
        for label, method in selected_methods.items():
            run = directory / ('federated' if label == 'non_dp' else label)
            for name in ('resolved_config.json', 'run_report.json', 'synthetic_parent.csv', 'synthetic_child.csv'):
                if not (run / name).is_file():
                    raise FileNotFoundError(f'Missing {run / name}; all three completed methods are required.')
            config = load_config(run / 'resolved_config.json')
            report = load_json(run / 'run_report.json')
            privacy = config.values['privacy']
            if config.values['method'] != method or report.get('method') != method:
                raise ValueError(f'Method mismatch: {run}')
            if report.get('status') != 'completed':
                raise ValueError(f'Run is not completed: {run}')
            if report.get('config_hash') != config.config_hash:
                raise ValueError(f'Config hash mismatch: {run}; use the unchanged recorded config.')
            if epsilon == -1:
                if privacy['epsilon_target'] is not None or privacy['delta_target'] is not None:
                    raise ValueError(f'Non-DP config must have null privacy targets: {run}')
            elif not (np.isclose(privacy['epsilon_target'], epsilon, rtol=1e-10, atol=0) and np.isclose(privacy['delta_target'], delta, rtol=1e-10, atol=0)):
                raise ValueError(f'Folder/config privacy mismatch: {run}')
            local = config
            if reference_directory is not None:
                ref = Path(reference_directory).resolve()
                local = replace(config, data_dir=ref, schema_path=ref / 'schema.json', manifest_path=ref / 'clients.json')
            cap = config.values['mechanism']['max_group_size']
            cache_key = (local.data_dir, local.schema_path, local.manifest_path, cap)
            if cache_key not in cache:
                schema = load_schema(local.schema_path)
                if schema.parent.table != 'household' or schema.child.table != 'individual' or schema.child.domains.get('EMPSTAT') != 4:
                    raise ValueError('Expected California schema with EMPSTAT domain 4.')
                entries, raw = self.pooled_inputs(local)
                require_integrity(raw, schema)
                if len(entries) != k:
                    raise ValueError(f'Folder K={k} differs from manifest client count {len(entries)}.')
                prep = load_json(local.data_dir / 'preparation_report.json')
                split = prep.get('split', {})
                info = split.get('holdout')
                if not info:
                    raise ValueError(f'No preparation holdout in {local.data_dir}. TSTR requires synthesis runs trained after reserving whole households; do not split inputs after synthesis.')
                held = Relations(*(pd.read_csv(local.data_dir / info[role]) for role in ('parent', 'child')))
                require_integrity(held, schema)
                for role in ('parent', 'child'):
                    pk = getattr(schema, role).primary_key
                    if set(getattr(raw, role)[pk]) & set(getattr(held, role)[pk]):
                        raise ValueError(f'Real training and holdout {role} IDs overlap.')
                    if len(getattr(held, role)) != info[f'{role}_rows']:
                        raise ValueError('Holdout counts differ from preparation report.')
                if len(raw.parent) != split['training_parent_rows']:
                    raise ValueError('Training counts differ from preparation report.')
                identity = (schema.schema_hash, cap, self.relation_fingerprint(raw, schema), self.relation_fingerprint(held, schema))
                clipped, clipping = load_reference(local, schema)
                cache[cache_key] = (schema, identity, clipped, held, clipping)
            schema, identity, clipped, held, clipping = cache[cache_key]
            if report.get('schema_hash') != schema.schema_hash:
                raise ValueError(f'Schema hash mismatch: {run}')
            if shared_identity is None:
                shared_identity = identity
                test, removed_test = make_table(held, schema, excluded_codes, population=f'real holdout: {local.data_dir}')
                real_train, removed_real = make_table(clipped, schema, excluded_codes, population=f'real training: {local.data_dir}')
                spec = TASKS[task]
                features = [a for a in getattr(schema, spec["role"]).domains if a not in spec['excluded']]
                if task == 'employment':
                    for population_name, frame in [('real training', real_train), ('real holdout', test)]:
                        if set(frame.EMPSTAT) != set(EMPLOYMENT_CLASSES):
                            raise ValueError(f'{population_name} must contain all three employment classes.')
                    trivial = dict(balanced_accuracy=1 / len(EMPLOYMENT_CLASSES), rule='constant class / chance expectation')
                else:
                    trivial = {}
                print(f'Fitting shared non-DP TRTR baselines ({task})', flush=True)
                baselines = task_scores(real_train, test, features)
                state.update(identity=identity, test=test, baselines=baselines, features=features, trivial=trivial)
                populations += [dict(population='real training (clipped)', epsilon=None, households=len(clipped.parent), eligible_rows=len(real_train), excluded_target_rows=removed_real), dict(population='real holdout (unclipped)', epsilon=None, households=len(held.parent), eligible_rows=len(test), excluded_target_rows=removed_test)]
            elif identity != shared_identity:
                raise ValueError('Methods must share identical pooled training data, holdout, schema, and cap.')
            generated = load_synthetic(run, schema, cap)
            domain_diagnostics = []
            train, removed = make_table(generated, schema, excluded_codes, synthetic=True, population=str(run), domain_diagnostics=domain_diagnostics)
            for violation in domain_diagnostics:
                print(f'Synthetic predictor codes retained: {violation["attribute"]}; rows={violation["invalid_rows"]}; examples={violation["examples"]}', flush=True)
            print(f'Epsilon {epsilon:g} · {METHOD_LABELS[label]}', flush=True)
            scores = task_scores(train, test, features)
            populations.append(dict(population=label, epsilon=epsilon, households=len(generated.parent), eligible_rows=len(train), excluded_target_rows=removed))
            for model, metrics in scores.items():
                rows.append(dict(k=k, epsilon=epsilon, delta=None if epsilon == -1 else delta, method=label, model=model, transport=privacy['transport'], **metrics, **{f'trtr_{metric}': baselines[model][metric] for metric in task_metrics}, **{f'{metric}_gap': metrics[metric] - baselines[model][metric] for metric in task_metrics}, trtr_fit_seconds=baselines[model]['fit_seconds'], synthetic_parent_rows=len(generated.parent), synthetic_child_rows=len(generated.child), training_rows=len(train), test_rows=len(test), directory=str(run), **{'trivial_score': trivial['balanced_accuracy']} if task == 'employment' else {}))
            provenance.append(dict(directory=str(run), config_hash=config.config_hash, reference_directory=str(local.data_dir), recorded_input=config.values['input'], population_identity=identity, clipping=clipping, synthetic_predictor_domain_violations=domain_diagnostics, task=task, baseline_scores=baselines, **{'trivial_baseline': trivial} if task == 'employment' else {}, class_counts={str(c): int((train['EMPSTAT'] == c).sum()) for c in EMPLOYMENT_CLASSES} if task == 'employment' else None))
        return (pd.DataFrame(rows), pd.DataFrame(populations), provenance, features)

    def evaluate_epsilon_comparison(self, directory_root, selected_delta, selected_epsilons=None, reference_directory=None, excluded_codes=(), task='employment'):
        root = Path(directory_root).resolve()
        if not np.isfinite(selected_delta) or not 0 < selected_delta < 1:
            raise ValueError('Selected delta must be finite and in (0, 1).')
        selected = None if selected_epsilons is None else set((float(e) for e in selected_epsilons))
        if selected is not None and (not selected or len(selected) != len(selected_epsilons) or any((not np.isfinite(e) or (e <= 0 and e != -1) for e in selected))):
            raise ValueError('Select distinct positive epsilons or -1 for non-DP.')
        if re.fullmatch('K=[1-9][0-9]*', root.name):
            directories = [(root.parent.name, root)]
        else:
            if not self.run_folders or len(set(self.run_folders)) != len(self.run_folders):
                raise ValueError('Select distinct run folders.')
            directories = [(Path(r).name, (Path(r) if Path(r).is_absolute() else root / r) / f'K={self.k}') for r in self.run_folders]
        state, result_frames, population_frames, provenance = ({}, [], [], [])
        expected = selected
        for repeat_id, directory in directories:
            if not directory.is_dir():
                raise FileNotFoundError(directory)
            folders = {}
            for folder in sorted(directory.iterdir()):
                match = re.fullmatch('epsilon_([^_]+)_delta_([^_]+)', folder.name)
                if not folder.is_dir() or match is None:
                    continue
                epsilon, delta = (float(match[1]), float(match[2]))
                if not np.isclose(delta, selected_delta, rtol=1e-10, atol=0):
                    continue
                if selected is not None and epsilon not in selected:
                    continue
                if not np.isfinite(epsilon) or (epsilon <= 0 and epsilon != -1):
                    raise ValueError(f'Invalid epsilon folder: {folder}')
                if epsilon in folders:
                    raise ValueError(f'Duplicate numerical epsilon: {folder}')
                folders[epsilon] = folder
            if expected is None:
                expected = set(folders)
            if not folders or set(folders) != expected:
                raise ValueError(f'Missing requested epsilon or inconsistent settings for {repeat_id}: expected {expected}, found {set(folders)}')
            ordered = sorted((e for e in folders if e > 0)) + ([-1] if -1 in folders else [])
            for epsilon in ordered:
                results, populations, records, features = self.evaluate_setting(folders[epsilon], reference_directory, excluded_codes, comparison_state=state, task=task)
                result_frames.append(results.assign(repeat_id=repeat_id))
                population_frames.append(populations.assign(repeat_id=repeat_id))
                provenance.extend([{**record, 'repeat_id': repeat_id} for record in records])
        results = pd.concat(result_frames, ignore_index=True)
        if results.duplicated(['repeat_id', 'epsilon', 'method', 'model']).any():
            raise ValueError('Repeated synthesis result would inflate repetition count.')
        if results.k.nunique() != 1:
            raise ValueError('Epsilon comparison requires one fixed client count.')
        if (results.groupby('method').transport.nunique() > 1).any():
            raise ValueError('A method changes transport across settings.')
        return (results, pd.concat(population_frames, ignore_index=True), provenance, features)


def metric_summary(panel, metric):
    panel = panel.copy()
    if 'repeat_id' not in panel:
        panel['repeat_id'] = 'single-run'
    if panel.duplicated(['repeat_id', 'method', 'epsilon']).any():
        raise ValueError('Duplicate per-run metric rows.')
    rows = []
    for (method, epsilon), points in panel.groupby(['method', 'epsilon']):
        values = points[metric].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'Nonfinite {metric} for {method}, epsilon={epsilon}')
        rows.append(dict(method=method, epsilon=epsilon, mean=float(values.mean()),
                         se=float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else np.nan,
                         repetitions=len(values)))
    return pd.DataFrame(rows)
