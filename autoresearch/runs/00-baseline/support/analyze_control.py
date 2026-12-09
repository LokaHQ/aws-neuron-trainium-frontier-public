"""Summarize this attempt's original logs and plot the sampled training progress."""

import argparse
import hashlib
import json
import re
import statistics
from pathlib import Path


def analyze(root: Path, attempt: str, stage: str = 'probe',
            evaluation_attempt: str | None = None) -> dict:
    """Parse original attempt logs without changing training or evaluator outputs."""
    out = root / 'out' / stage / attempt
    text = (out / 'train.log').read_text()
    pattern = re.compile(
        r'^step (\d+) \| loss ([\d.]+) \| lrm ([\d.]+) \| '
        r'dt ([\d.]+)s \| tok/s ([\d,]+).*?epoch (\d+)', re.M)
    samples = [dict(step=int(s), completed_updates=int(s) + 1,
                    logged_ema_loss=float(loss), lr_multiplier=float(lr),
                    step_seconds=float(dt), tokens_per_second=int(rate.replace(',', '')),
                    rank0_epoch=int(epoch)) for s, loss, lr, dt, rate, epoch in pattern.findall(text)]
    summaries = dict(re.findall(r'^([a-z][a-z_0-9]*):\s+([^\n]+)$', text, re.M))
    batch = re.search(r'^micro_tokens=([\d,]+) grad_accum_steps=(\d+)$', text, re.M)
    assert batch is not None, 'Executed global token batch must be recorded in train.log'
    tokens_per_update = int(batch[1].replace(',', '')) * int(batch[2])
    post_startup = [s for s in samples if s['step'] >= 5]
    constant_lr = [s for s in post_startup if s['step'] >= 20 and s['lr_multiplier'] == 1]
    evaluator = None
    if evaluation_attempt is not None:
        assert Path(evaluation_attempt).name == evaluation_attempt
        assert evaluation_attempt not in {'.', '..', attempt}
    eval_out = root / 'out' / stage / evaluation_attempt if evaluation_attempt else out
    eval_path = eval_out / 'eval-public.log'
    if eval_path.exists():
        raw = eval_path.read_text()
        for match in re.finditer(r'^\{', raw, re.M):
            try:
                candidate, _ = json.JSONDecoder().raw_decode(raw[match.start():])
            except json.JSONDecodeError:
                continue
            if 'val_bpb' in candidate:
                evaluator = candidate
    steps = int(summaries['num_steps']) if 'num_steps' in summaries else None
    seconds = float(summaries['training_seconds']) if 'training_seconds' in summaries else None
    result = {
        'attempt_id': attempt, 'sampled_steps': samples, 'trainer_summary': summaries,
        'global_batch_tokens': tokens_per_update,
        'public_bpb': evaluator,
        'step_boundaries': len((out / 'steps.log').read_text().splitlines()) if (out / 'steps.log').exists() else 0,
        'post_startup_sample_median_step_ms': 1000 * statistics.median(s['step_seconds'] for s in post_startup) if post_startup else None,
        'constant_lr_sample_median_step_ms': 1000 * statistics.median(s['step_seconds'] for s in constant_lr) if constant_lr else None,
        'charged_tokens_per_second_est': (steps - 5) * tokens_per_update / seconds if steps and seconds and steps >= 5 else None,
        'definitions': {
            'loss': 'Rank-0 logged bias-corrected exponential moving average; not raw per-step loss.',
            'step_time': 'Trainer dt rounded to 0.01 seconds; sampled every 10 steps after the first five; excludes post-step health/progress readback.',
            'throughput': '(completed updates - 5) * global token batch / trainer training_seconds; charged-clock estimate before checkpoint save, not official runner timing.',
            'epoch': 'Rank-0 document reader epoch; not a global synchronized epoch.',
        },
        'raw_inputs': [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size,
                        'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
                       for p in dict.fromkeys([out / 'train.log', out / 'steps.log',
                                               out / 'eval-public.log', eval_path]) if p.exists()],
    }
    if evaluation_attempt:
        result['evaluation_attempt_id'] = evaluation_attempt
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, default=Path('autoresearch/runs/00-baseline'))
    parser.add_argument('--attempt', required=True)
    parser.add_argument('--evaluation-attempt', help='Separate evaluation retry; training logs stay under --attempt')
    parser.add_argument('--stage', choices=['probe', 'full'], required=True)
    parser.add_argument('--budget', type=int, choices=[600, 1800, 14400], required=True)
    args = parser.parse_args()
    result = analyze(args.run_root, args.attempt, args.stage, args.evaluation_attempt)
    artifacts = args.run_root / 'artifacts'
    (artifacts / f'{args.attempt}-analysis.json').write_text(json.dumps(result, indent=2) + '\n')
    if len(result['sampled_steps']) >= 2:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        samples = result['sampled_steps']
        post = [s for s in samples if s['step'] >= 5]
        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True, layout='constrained')
        axes[0].plot([s['completed_updates'] for s in samples], [s['logged_ema_loss'] for s in samples], color='#1877F2')
        axes[0].set_ylabel('Logged EMA loss (nats/token)')
        axes[0].set_title(f'{args.run_root.name} · {args.budget}-second standalone run · seed 42')
        axes[1].plot([s['completed_updates'] for s in post], [1000 * s['step_seconds'] for s in post], color='#050517')
        axes[1].set_ylabel('Logged step dt (ms)')
        axes[1].set_xlabel('Completed optimizer updates')
        for ax in axes:
            ax.grid(alpha=.2)
        fig.text(.01, -.035, 'Source: original train.log. Loss is sampled EMA; step dt omits startup steps 1–5 and excludes post-step control readback.', fontsize=8)
        fig.savefig(artifacts / f'{args.attempt}-training.png', dpi=160, bbox_inches='tight')
        plt.close(fig)
    print(json.dumps({key: value for key, value in result.items() if key not in ['sampled_steps', 'trainer_summary', 'definitions', 'raw_inputs']}, indent=2))
