"""Render run 61's immutable full-run analysis as an SVG training figure."""
from pathlib import Path
import json

RUN = Path(__file__).resolve().parents[1]


def render() -> Path:
    """Write loss and sampled step-time panels with the growth transition marked."""
    data = json.loads((RUN / 'artifacts/full-14400-01-analysis.json').read_text())
    rows = [r for r in data['sampled_steps'] if r['step'] >= 5]
    width, height, left, right = 900, 620, 80, 870
    sx = lambda value: left + value / 14722 * (right - left)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="450" y="26" text-anchor="middle" font-size="18">61-depth-grow-fast · full 14400s · seed 42</text>']
    for top, key, lo, hi, label in [(60, 'logged_ema_loss', 2, 8, 'Logged EMA loss (nats/token)'),
                                  (330, 'step_seconds', .7, 1.5, 'Sampled step time (seconds)')]:
        sy = lambda value: top + 205 - (min(hi, max(lo, value)) - lo) / (hi - lo) * 205
        for i in range(5):
            value = lo + (hi - lo) * i / 4
            y = sy(value)
            parts.append(f'<line x1="{left}" x2="{right}" y1="{y}" y2="{y}" stroke="#ddd"/>')
            parts.append(f'<text x="70" y="{y+4}" font-size="12" text-anchor="end">{value:.2f}</text>')
        points = ' '.join(f'{sx(r["completed_updates"]):.1f},{sy(r[key]):.1f}' for r in rows)
        parts.append(f'<polyline points="{points}" fill="none" stroke="#1877f2" stroke-width="1.5"/>')
        gx = sx(10073)
        parts.append(f'<line x1="{gx}" x2="{gx}" y1="{top}" y2="{top+205}" stroke="#555" stroke-dasharray="4,4"/>')
        parts.append(f'<text x="{left}" y="{top-12}" font-size="13">{label}</text>')
        for value in [0, 4000, 8000, 12000, 14722]:
            parts.append(f'<text x="{sx(value)}" y="{top+225}" text-anchor="middle" font-size="11">{value}</text>')
    parts.extend(['<text x="450" y="580" text-anchor="middle" font-size="13">Completed optimizer updates; dashed line: growth at update 10073</text>',
                  '<text x="80" y="607" font-size="10">Original sampled train.log; startup steps 0–4 omitted. Axes clipped at loss 8 and dt 1.5s; transition outliers retained in JSON.</text>',
                  '</svg>'])
    target = RUN / 'artifacts/full-14400-01-training.svg'
    target.write_text('\n'.join(parts) + '\n')
    return target


if __name__ == '__main__':
    print(render())
