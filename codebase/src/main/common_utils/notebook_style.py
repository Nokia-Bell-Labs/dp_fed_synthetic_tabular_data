"""Shared notebook method identities, export loading, and figure layout."""
from pathlib import Path
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_ORDER = ('original', 'trusted', 'federated')
METHOD_LABELS = {
    'original': 'Original PrivPetal',
    'trusted': 'Federated (central DP)',
    'federated': 'Federated (local DP)',
}
METHOD_COLORS = {
    'original': '#4C78A8',
    'trusted': '#54A24B',
    'federated': '#F58518',
}
METHOD_ALIASES = {
    'original_privpetal': 'original',
    'federated_central_dp': 'trusted',
    **{key: key for key in METHOD_ORDER},
}


def method_key(method):
    return METHOD_ALIASES[method]


def method_label(method):
    return METHOD_LABELS[method_key(method)]


def method_color(method):
    return METHOD_COLORS[method_key(method)]


class ExportReader:
    def __init__(self, directory):
        if directory is None:
            raise ValueError('USE_EXISTING_EXPORT_DIR=True requires EXPORT_DIRECTORY.')
        self.directory = Path(directory).expanduser()
        if not self.directory.is_dir():
            raise FileNotFoundError(f'Existing export directory not found: {self.directory}')

    def path(self, name):
        path = self.directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f'Missing cached export: {path}. Run the corresponding evaluation '
                'with USE_EXISTING_EXPORT_DIR=False and a new export directory first.')
        return path

    def frame(self, name, required=()):
        frame = pd.read_csv(self.path(name))
        missing = set(required) - set(frame.columns)
        if missing:
            raise ValueError(f'Invalid cached export {name}: missing columns {sorted(missing)}')
        return frame

    def json(self, name):
        with self.path(name).open() as stream:
            return json.load(stream)


def draw_run_values(ax, frame, setting, metric, order, methods, width, colors):
    """Show individual runs at the same positions as the grouped metric bars."""
    for index, method in enumerate(methods):
        for group, value in enumerate(order):
            samples = frame.loc[
                (frame[setting] == value) & (frame['method'] == method), metric
            ].to_numpy(dtype=float)
            samples = samples[np.isfinite(samples)]
            if not len(samples):
                continue
            position = group + (index - (len(methods) - 1) / 2) * width
            offsets = np.linspace(-.15 * width, .15 * width, len(samples)) if len(samples) > 1 else np.zeros(1)
            draw_run_points(ax, position + offsets, samples, colors[method])


def finish_evaluation_figure(fig, *, use_style_fonts=False):
    """Use a shared outside legend and independent, unclipped data-driven axes."""
    handles, labels = [], []
    for ax in fig.axes:
        local_handles, local_labels = ax.get_legend_handles_labels()
        for handle, label in zip(local_handles, local_labels):
            if label not in labels:
                handles.append(handle)
                labels.append(label)
        legend = ax.get_legend()
        if legend is not None:
            legend.remove()
        # autoscale uses errorbar collections and raw-run points as well as bars.
        ax.autoscale(enable=True, axis='y')
        ax.margins(y=.15)
        low, high = ax.get_ylim()
        ax.set_ylim(min(0.0, low), max(0.0, high))
        if not use_style_fonts:
            ax.tick_params(axis='both', labelsize=10)
            ax.set_xlabel(ax.get_xlabel(), fontsize=11, labelpad=8)
            ax.set_ylabel(ax.get_ylabel(), fontsize=11)
            ax.set_title(ax.get_title(), fontsize=12, pad=12)
        ax.spines[['top', 'right']].set_visible(False)
    for legend in list(fig.legends):
        legend.remove()
    if handles:
        fig.legend(handles, labels, loc='outside lower center', ncol=min(2, len(labels)),
                   frameon=True, fontsize=None if use_style_fonts else 10)


def run_summary(frame, setting, metric, order, methods):
    """Mean and sample standard error across runs; preserve undefined metrics."""
    groups = frame.groupby([setting, 'method'])[metric]
    means = groups.agg(lambda v: v.mean(skipna=False)).unstack('method')
    ses = groups.agg(lambda v: v.std(ddof=1, skipna=False) / np.sqrt(len(v))
                    if len(v) > 1 else np.nan).unstack('method')
    return (means.reindex(index=order, columns=methods),
            ses.reindex(index=order, columns=methods))


def draw_se(ax, positions, means, ses):
    positions, means, ses = map(np.asarray, (positions, means, ses))
    valid = np.isfinite(means) & np.isfinite(ses)
    if valid.any():
        ax.errorbar(positions[valid], means[valid], yerr=ses[valid],
                    fmt='none', ecolor='black', capsize=3, linewidth=1)


def draw_metric_panel(ax, frame, field, metric, order, methods, width, colors, labels, *, missing):
    means, ses = run_summary(frame, field, metric, order, methods)
    if missing not in ('raise', 'omit', 'label'):
        raise ValueError(f'Unknown missing-value display: {missing}')
    if np.isinf(means.to_numpy()).any() or (missing == 'raise' and means.isna().any().any()):
        raise ValueError(f'Missing or nonfinite values for {metric}; inspect results.')
    x = np.arange(len(order))
    for index, method in enumerate(methods):
        positions = x + (index - (len(methods) - 1) / 2) * width
        defined = means[method].notna()
        ax.bar(positions[defined], means.loc[defined, method], width, label=labels[method], color=colors[method])
        if missing == 'label':
            for position in positions[~defined]:
                ax.text(position, .02, 'N/A', transform=ax.get_xaxis_transform(),
                        ha='center', va='bottom', color=colors[method])
        draw_se(ax, positions, means[method], ses[method])
    # draw_run_values(ax, frame, field, metric, order, methods, width, colors)


def draw_run_points(ax, positions, samples, color):
    ax.scatter(positions, samples, s=15, facecolors='white', edgecolors=color,
               linewidths=.8, alpha=.7, zorder=3)


def combined_metric_panels(combined_per_run, field, combined_metrics, methods, xlabel, colors, labels):
    combined_rows = []
    for (setting, method), frame in combined_per_run.groupby([field, 'method']):
        for metric in combined_metrics:
            values = frame[metric].to_numpy(dtype=float)
            if np.isinf(values).any():
                raise ValueError(f'Infinite {metric}: {setting}, {method}')
            defined = np.isfinite(values).all()
            mean = float(values.mean()) if defined else np.nan
            half = (float(values.std(ddof=1) / np.sqrt(len(values)))
                    if defined and len(values) > 1 else np.nan)
            combined_rows.append({field: setting, 'method': method, 'metric': metric,
                                  'runs': len(values), 'mean': mean, 'standard_error': half})
    combined_summary = pd.DataFrame(combined_rows)
    combined_settings = sorted(combined_per_run[field].unique())
    combined_x = np.arange(len(combined_settings))
    combined_width = .8 / len(methods)
    fig_combined, axes_combined = plt.subplots(1, len(combined_metrics), constrained_layout=True, sharey=False, subplot_kw={'box_aspect': 1})
    for ax, (metric, title) in zip(np.atleast_1d(axes_combined), combined_metrics.items()):
        for index, method in enumerate(methods):
            series = combined_summary.loc[
                (combined_summary.metric == metric) & (combined_summary.method == method)
            ].set_index(field).reindex(combined_settings)
            positions = combined_x + (index - (len(methods) - 1) / 2) * combined_width
            values = series['mean'].to_numpy()
            half = series['standard_error'].to_numpy()
            defined = np.isfinite(values)
            ax.bar(positions[defined], values[defined], combined_width,
                   color=colors[method], label=labels[method])
            draw_se(ax, positions, values, half)
            for position in positions[~defined]:
                ax.text(position, .02, 'N/A', transform=ax.get_xaxis_transform(),
                        ha='center', color=colors[method])
        # draw_run_values(ax, combined_per_run, field, metric, combined_settings, list(methods), combined_width, colors)
        ax.set_xticks(combined_x, [f'{value:g}' for value in combined_settings])
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    np.atleast_1d(axes_combined)[0].set_ylabel('Error (lower is better)')
    finish_evaluation_figure(fig_combined, use_style_fonts=True)
    return fig_combined, axes_combined, combined_summary


def draw_budget_bars(ax, x, width, values, standard_errors, methods, labels, colors):
    for index, method in enumerate(methods):
        positions = x + (index - (len(methods) - 1) / 2) * width
        percentages = values[method].to_numpy()
        defined = np.isfinite(percentages)
        ax.bar(positions[defined], percentages[defined], width,
                             label=labels[method], color=colors[method])
        draw_se(ax, positions, percentages, standard_errors[method])
        for position, value, se in zip(positions, percentages, standard_errors[method]):
            if np.isfinite(value):
                top = value + se if np.isfinite(se) else value
                ax.annotate(f'{value:.2f}%', (position, top), xytext=(0, 5),
                                   textcoords='offset points', ha='center', va='bottom',
                                   bbox=dict(facecolor='white', edgecolor='none', pad=1), zorder=5)
        for position in positions[~defined]:
            ax.text(position, 0.02, 'N/A', transform=ax.get_xaxis_transform(),
                           ha='center', va='bottom', color=colors[method])
    ax.axhline(100, color='gray', linestyle='--', linewidth=1)