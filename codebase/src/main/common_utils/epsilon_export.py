"""Incremental exports for the one-FK epsilon sweep."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from .notebook_style import ExportReader
from .utils import completed_run, completed_runs, discover_epsilons

KEY = ['repeat_id', 'epsilon', 'method']
TABLES = ('run_metadata', 'epsilon_metrics', 'query_details', 'all_metrics', 'marginal_details')


class EpsilonExport:
    def __init__(self, directory):
        self.directory = directory
        self.tables = {}
        self.reports = []
        self.protocol = {}
        self.version = None
        if directory is None or not directory.exists() or not any(directory.iterdir()):
            return
        reader = ExportReader(directory)
        self.version = (directory / 'protocol.json').stat().st_mtime_ns
        self.protocol = reader.json('protocol.json')
        self.marginal_protocol = reader.json('marginal_protocol.json')
        self.reports = self.protocol['run_reports']
        for name in TABLES:
            frame = pd.read_csv(reader.path(name + '.csv'), float_precision='round_trip')
            if not frame.delta.eq(self.protocol['delta']).all():
                raise ValueError(f'Inconsistent delta in {name}')
            self.tables[name] = frame
        metadata = self.tables['run_metadata']
        keys = metadata.set_index(KEY, verify_integrity=True).index
        if len(keys) != len(self.reports) or not len(keys):
            raise ValueError('Missing run provenance in epsilon export')
        for name, frame in self.tables.items():
            counts = frame.groupby(KEY).size()
            if not counts.index.symmetric_difference(keys).empty:
                raise ValueError(f'Inconsistent release keys in {name}')
            if name == 'marginal_details':
                continue
            expected = self.protocol['query_count'] if name == 'query_details' else 1
            if not counts.eq(expected).all():
                raise ValueError(f'Incomplete or duplicate rows in {name}')

    def reference_answers(self, workload):
        if not self.tables:
            return None
        details = self.tables['query_details']
        answers = details.groupby('query_id').real_answer
        if details.duplicated(KEY + ['query_id']).any() or not answers.nunique().eq(1).all():
            raise ValueError('Inconsistent saved query answers')
        return answers.first().loc[[q['query_id'] for q in workload]].to_numpy()

    def pending(self, root, k, epsilons, delta, methods):
        if not self.tables:
            folders = discover_epsilons(root, k, epsilons, delta)
            return completed_runs(folders, methods, 'epsilon', delta)
        if self.protocol.get('k', k) != k or self.protocol['delta'] != delta:
            raise ValueError('Incompatible K or delta. Choose a new export directory.')
        cached = self.tables['run_metadata'].set_index(KEY)
        if 'k' not in self.protocol:
            for path in cached.directory:
                if Path(path).parents[1].name != f'K={k}':
                    raise ValueError('Incompatible K in saved run metadata')
        folders = discover_epsilons(root, k, epsilons, delta, allow_partial=True)
        available = set(folders) | set(self.protocol['epsilons'])
        missing = set(epsilons or []) - available
        if missing:
            raise ValueError(f'No releases found for epsilon values {missing}')
        pending = []
        for epsilon, entries in sorted(folders.items()):
            for repeat, folder in entries:
                for label, method in methods.items():
                    key = (repeat, epsilon, label)
                    if key in cached.index:
                        report = folder / label / 'run_report.json'
                        if report.is_file():
                            current = json.loads(report.read_text()).get('config_hash')
                            previous = cached.loc[key, 'recorded_config_hash']
                            if pd.notna(previous) and previous != current:
                                raise ValueError(f'Changed release {key}. Choose a new export directory.')
                        continue
                    pending.append(completed_run(folder, label, method, repeat, epsilon, delta))
        return pending

    def validate(self, protocol, marginal_protocol):
        if not self.tables:
            return
        for key, value in protocol.items():
            if key in ('epsilons', 'run_reports', 'k'):
                continue
            if self.protocol.get(key) != value:
                raise ValueError(f'Incompatible {key}. Choose a new export directory.')
        if self.marginal_protocol != marginal_protocol:
            raise ValueError('Incompatible marginal protocol. Choose a new export directory.')

    def combine(self, name, new):
        if not self.tables:
            return new
        old = self.tables[name]
        if new is None:
            return old
        if set(old.columns) != set(new.columns):
            raise ValueError(f'Incompatible columns in {name}')
        return pd.concat([old, new], ignore_index=True)

    def save(self, tables, protocol, marginal_protocol, workload, figures):
        """Stage a complete update before replacing any existing files."""
        directory = self.directory
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as temp:
            stage = Path(temp)
            for name, frame in tables.items():
                frame.to_csv(stage / (name + '.csv'), index=False)
            for name, payload in [('workload', workload), ('marginal_protocol', marginal_protocol),
                                  ('protocol', protocol)]:
                (stage / (name + '.json')).write_text(json.dumps(payload, indent=2) + '\n')
            for name, figure in figures.items():
                figure.savefig(stage / name, dpi=180, bbox_inches='tight')
            lock = directory / '.epsilon-update'
            lock.mkdir()
            replaced = []
            try:
                marker = directory / 'protocol.json'
                if (marker.stat().st_mtime_ns if marker.exists() else None) != self.version:
                    raise RuntimeError('Export changed during evaluation. Rerun the notebook.')
                for file in sorted(stage.iterdir(), key=lambda p: p.name == 'protocol.json'):
                    target = directory / file.name
                    backup = stage / (file.name + '.old')
                    if target.exists():
                        os.link(target, backup)
                    file.replace(target)
                    replaced.append((target, backup))
                self.version = marker.stat().st_mtime_ns
            except BaseException:
                for target, backup in reversed(replaced):
                    if backup.exists():
                        backup.replace(target)
                    else:
                        target.unlink()
                raise
            finally:
                lock.rmdir()