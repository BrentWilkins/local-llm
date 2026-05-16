"""Compare benchmark results across models with speed and Pareto frontier plot."""

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.text import Text

RESULTS_DIR = Path('results')

TASKS = ['gsm8k', 'humaneval_instruct', 'ifeval', 'drop', 'minerva_math500']

# Hardware platform markers for plots
HW_MARKERS = {
    'mac': 'o',  # circle for Mac
    'linux': 's',  # square for Linux
}
HW_COLORS = {
    'mac': '#2196F3',
    'linux': '#4CAF50',
}

# Preferred metric per task (in priority order)
TASK_METRICS = {
    'gsm8k': ['exact_match,flexible-extract', 'exact_match,strict-match'],
    'humaneval_instruct': [
        'pass@1,create_test',
        'pass_at_k,create_test',
        'pass@1,none',
        'pass_at_k,none',
    ],
    'ifeval': ['prompt_level_strict_acc,none'],
    'drop': ['f1,none'],
    'minerva_math500': ['math_verify,none', 'exact_match,none'],
}

TASK_LABELS = {
    'gsm8k': 'GSM8K',
    'humaneval_instruct': 'HumanEval',
    'ifeval': 'IFEval',
    'drop': 'DROP (F1)',
    'minerva_math500': 'Math500',
}

console = Console()


def parse_label(dirname: str) -> tuple[str, str]:
    """Split 'hw--model' into (hw_tag, model_name). Returns ('', dirname) if no tag."""
    if '--' in dirname:
        hw, _, model = dirname.partition('--')
        return hw, model
    return '', dirname


def hw_platform(hw_tag: str) -> str:
    """Extract platform prefix (e.g. 'mac', 'linux') from a hardware tag."""
    return hw_tag.split('-')[0] if hw_tag else 'mac'


def short_model_name(model: str) -> str:
    """Shorten a model name for plot annotations."""
    return (
        model.replace('qwen3-coder-30b-', 'qwen3-')
        .replace('devstral-small-2-', 'devstral-')
        .replace('claude-opus-4-6', 'claude')
        .replace('llama-3.3-70b-', 'llama70b-')
    )


def discover_models() -> list[str]:
    """Find all model directories that contain a results JSON."""
    models = []
    if not RESULTS_DIR.exists():
        return models
    for d in sorted(RESULTS_DIR.iterdir()):
        if d.is_dir() and list(d.rglob('results*.json')):
            models.append(d.name)
    return models


def load_results(model_dir: Path) -> dict:
    json_files = sorted(model_dir.rglob('results*.json'))
    if not json_files:
        return {}
    with open(json_files[-1]) as f:
        return json.load(f)


def load_speed(model_dir: Path) -> dict | None:
    speed_file = model_dir / 'speed.json'
    if speed_file.exists():
        with open(speed_file) as f:
            return json.load(f)
    return None


def extract_scores(results: dict) -> dict[str, float | None]:
    scores = {}
    if not results or 'results' not in results:
        return scores
    for task in TASKS:
        task_results = results['results'].get(task, {})
        metrics = TASK_METRICS.get(task, [])
        for key in metrics:
            if key in task_results:
                scores[task] = task_results[key]
                break
        else:
            scores[task] = None
    return scores


def score_style(value: float | None, all_values: list[float]) -> str:
    """Return a rich style based on how this score compares to others."""
    if value is None:
        return 'dim'
    if not all_values:
        return ''
    best = max(all_values)
    worst = min(all_values)
    if value == best and len(all_values) > 1:
        return 'bold green'
    if value == worst and len(all_values) > 1:
        return 'red'
    return ''


def format_score(value: float | None, style: str) -> Text:
    if value is None:
        return Text('—', style='dim')
    text = Text(f'{value * 100:.1f}%', style=style)
    return text


def print_table(all_scores: dict, all_speeds: dict):
    models = list(all_scores.keys())
    parsed = {m: parse_label(m) for m in models}
    hw_tags = {parsed[m][0] for m in models}
    mixed_hw = len(hw_tags - {''}) > 1

    table = Table(
        title='Benchmark Comparison', title_style='bold', show_lines=False, min_width=40
    )
    table.add_column('Task', style='bold cyan', no_wrap=True, min_width=12)
    for model in models:
        _, model_name = parsed[model]
        table.add_column(model_name, justify='right', min_width=8)

    # Hardware row (only when multiple platforms detected)
    if mixed_hw:
        hw_row = ['Hardware']
        for model in models:
            hw_tag, _ = parsed[model]
            hw_row.append(Text(hw_tag or '—', style='dim'))
        table.add_row(*hw_row)
        table.add_section()

    # Score rows
    for task in TASKS:
        label = TASK_LABELS.get(task, task)
        values = [all_scores[m].get(task) for m in models]
        valid = [v for v in values if v is not None]
        row = [label]
        for v in values:
            row.append(format_score(v, score_style(v, valid)))
        table.add_row(*row)

    # Separator
    table.add_section()

    # Average row
    avgs = []
    for model in models:
        valid = [v for v in all_scores[model].values() if v is not None]
        avgs.append(sum(valid) / len(valid) if valid else None)
    valid_avgs = [a for a in avgs if a is not None]
    avg_row = ['AVERAGE']
    for a in avgs:
        avg_row.append(format_score(a, score_style(a, valid_avgs)))
    table.add_row(*avg_row, style='bold')

    # Speed row
    tps_values = []
    for model in models:
        speed = all_speeds.get(model)
        tps_values.append(
            speed['generation_tps'] if speed and speed.get('generation_tps') else None
        )
    valid_tps = [t for t in tps_values if t is not None]
    speed_row = ['Gen tok/s']
    for t in tps_values:
        if t is None:
            speed_row.append(Text('—', style='dim'))
        else:
            best_tps = max(valid_tps) if valid_tps else 0
            style = 'bold green' if t == best_tps and len(valid_tps) > 1 else ''
            speed_row.append(Text(f'{t:.1f}', style=style))
    table.add_row(*speed_row)

    # Memory row
    has_mem = any(s and s.get('peak_memory_gb') for s in all_speeds.values())
    if has_mem:
        mem_row = ['Memory (GB)']
        for model in models:
            speed = all_speeds.get(model)
            if speed and speed.get('peak_memory_gb'):
                mem_row.append(Text(f'{speed["peak_memory_gb"]:.1f}'))
            else:
                mem_row.append(Text('—', style='dim'))
        table.add_row(*mem_row)

    console.print()
    console.print(table)
    console.print()


def plot_pareto(all_scores: dict, all_speeds: dict):
    try:
        import matplotlib

        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        console.print('[yellow]matplotlib not installed, skipping Pareto plot[/]')
        return

    points = []
    for model in all_scores:
        speed = all_speeds.get(model)
        if not speed or not speed.get('generation_tps'):
            continue
        valid = [v for v in all_scores[model].values() if v is not None]
        if not valid:
            continue
        avg_score = sum(valid) / len(valid)
        hw_tag, model_name = parse_label(model)
        points.append((model, hw_tag, model_name, speed['generation_tps'], avg_score))

    if len(points) < 2:
        console.print(
            '[yellow]Need at least 2 models with speed data for Pareto plot[/]'
        )
        return

    points.sort(key=lambda p: p[3])

    speeds = [p[3] for p in points]
    scores = [p[4] for p in points]

    # Find Pareto frontier (non-dominated points)
    frontier_idx = []
    for i, (_, _, _, spd, scr) in enumerate(points):
        dominated = False
        for j, (_, _, _, spd2, scr2) in enumerate(points):
            if i != j and spd2 >= spd and scr2 >= scr and (spd2 > spd or scr2 > scr):
                dominated = True
                break
        if not dominated:
            frontier_idx.append(i)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Track which hw platforms we've added to legend
    hw_legend_added = set()
    for i, (_, hw_tag, model_name, spd, scr) in enumerate(points):
        plat = hw_platform(hw_tag)
        marker = HW_MARKERS.get(plat, 'o')
        color = HW_COLORS.get(plat, '#2196F3')
        legend_label = hw_tag if hw_tag not in hw_legend_added else None
        hw_legend_added.add(hw_tag)
        ax.scatter(
            [spd],
            [scr * 100],
            s=120,
            zorder=5,
            color=color,
            marker=marker,
            edgecolors='white',
            linewidth=1.5,
            label=legend_label,
        )

    # Place labels, nudging overlapping ones apart
    label_positions = []
    for _, hw_tag, model_name, spd, scr in points:
        short = short_model_name(model_name)
        y_offset = 12
        # Check if any previous label is too close
        for prev_spd, prev_scr in label_positions:
            x_range = max(speeds) - min(speeds) if max(speeds) != min(speeds) else 1
            y_range = (
                (max(scores) - min(scores)) * 100 if max(scores) != min(scores) else 1
            )
            dx = abs(spd - prev_spd) / x_range
            dy = abs(scr * 100 - prev_scr) / y_range
            if dx < 0.15 and dy < 0.15:
                y_offset = -18
                break
        label_positions.append((spd, scr * 100))
        ax.annotate(
            short,
            (spd, scr * 100),
            textcoords='offset points',
            xytext=(0, y_offset),
            ha='center',
            fontsize=9,
            fontweight='bold',
        )

    if len(frontier_idx) >= 2:
        f_speeds = [speeds[i] for i in sorted(frontier_idx, key=lambda i: speeds[i])]
        f_scores = [
            scores[i] * 100 for i in sorted(frontier_idx, key=lambda i: speeds[i])
        ]
        ax.plot(
            f_speeds,
            f_scores,
            '--',
            color='#FF5722',
            alpha=0.7,
            linewidth=2,
            label='Pareto frontier',
        )

    for i in frontier_idx:
        ax.scatter(
            [speeds[i]],
            [scores[i] * 100],
            s=200,
            facecolors='none',
            edgecolors='#FF5722',
            linewidth=2.5,
            zorder=6,
        )

    ax.set_xlabel('Generation Speed (tok/s)', fontsize=12)
    ax.set_ylabel('Average Accuracy (%)', fontsize=12)
    ax.set_title('Quality vs Speed — Pareto Frontier', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)

    ax.annotate(
        '',
        xy=(max(speeds) * 0.95, max(scores) * 100 * 0.98),
        xytext=(max(speeds) * 0.75, max(scores) * 100 * 0.85),
        arrowprops=dict(arrowstyle='->', color='gray', lw=1.5),
    )
    ax.text(
        max(speeds) * 0.75,
        max(scores) * 100 * 0.84,
        'better',
        color='gray',
        fontsize=9,
        ha='center',
    )

    plt.tight_layout()
    outpath = RESULTS_DIR / 'pareto.png'
    fig.savefig(outpath, dpi=150)
    plt.close()
    console.print(f'Pareto plot saved to [bold]{outpath}[/]')

    plot_per_task(all_scores, all_speeds)


def plot_per_task(all_scores: dict, all_speeds: dict):
    import matplotlib.pyplot as plt

    tasks_with_data = [
        t for t in TASKS if any(all_scores[m].get(t) is not None for m in all_scores)
    ]

    if len(tasks_with_data) < 2:
        return

    n = len(tasks_with_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5), squeeze=False)

    for idx, task in enumerate(tasks_with_data):
        ax = axes[0][idx]
        label = TASK_LABELS.get(task, task)

        for model in all_scores:
            score = all_scores[model].get(task)
            speed = all_speeds.get(model)
            if score is None or not speed or not speed.get('generation_tps'):
                continue
            hw_tag, model_name = parse_label(model)
            short = short_model_name(model_name)
            plat = hw_platform(hw_tag)
            marker = HW_MARKERS.get(plat, 'o')
            color = HW_COLORS.get(plat, '#2196F3')
            ax.scatter(
                [speed['generation_tps']],
                [score * 100],
                s=100,
                zorder=5,
                marker=marker,
                color=color,
            )
            ax.annotate(
                short,
                (speed['generation_tps'], score * 100),
                textcoords='offset points',
                xytext=(0, 10),
                ha='center',
                fontsize=8,
                fontweight='bold',
            )

        ax.set_xlabel('tok/s', fontsize=10)
        ax.set_ylabel('Score (%)', fontsize=10)
        ax.set_title(label, fontsize=11)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    outpath = RESULTS_DIR / 'pareto_per_task.png'
    fig.savefig(outpath, dpi=150)
    plt.close()
    console.print(f'Per-task plots saved to [bold]{outpath}[/]')


def main():
    models = discover_models()
    if not models:
        console.print('[red]No results found. Run benchmarks first.[/]')
        return

    all_scores: dict[str, dict] = {}
    all_speeds: dict[str, dict | None] = {}

    min_tasks = (len(TASKS) // 2) + 1  # require results for majority of tasks
    for model in models:
        model_dir = RESULTS_DIR / model
        results = load_results(model_dir)
        scores = extract_scores(results)
        valid_count = sum(1 for v in scores.values() if v is not None)
        if scores and valid_count >= min_tasks:
            all_scores[model] = scores
            all_speeds[model] = load_speed(model_dir)

    if not all_scores:
        console.print('[red]No results found. Run benchmarks first.[/]')
        return

    print_table(all_scores, all_speeds)

    if '--plot' in sys.argv or '-p' in sys.argv:
        plot_pareto(all_scores, all_speeds)
    else:
        has_speed = any(v for v in all_speeds.values())
        if has_speed:
            console.print(
                'Tip: run with [bold]--plot[/] to generate Pareto frontier charts'
            )


if __name__ == '__main__':
    main()
