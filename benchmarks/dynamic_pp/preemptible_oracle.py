# SPDX-License-Identifier: Apache-2.0
"""Summarize a paired PP capacity screen without mixing missing cells."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(rows, states):
    values = {}
    excluded = []
    for state, row in rows:
        cfg = row.get("config", {})
        key = (cfg.get("input_len"), cfg.get("concurrency"), cfg.get("output_len"))
        if row.get("status") != "ok":
            excluded.append({"state": state, "config": cfg, "reason": row.get("reason", row.get("status"))})
            continue
        boundary = cfg["boundary"]
        pair = (key, state, boundary)
        values.setdefault(pair, []).append(row["metrics"]["output_tokens_per_s"])
    summaries = []
    for key in sorted({k for k, _, _ in values}):
        by_state = [
            {b: statistics.mean(xs) for (k, s, b), xs in values.items() if (k, s) == (key, state)}
            for state in states
        ]
        common = sorted(set.intersection(*(set(mapping) for mapping in by_state)))
        if not common:
            continue
        # Equal wall-time weights, fixed before examining the rates.
        fixed, fixed_rate = max(
            ((b, statistics.mean(d[b] for d in by_state)) for b in common),
            key=lambda item: item[1],
        )
        selected = [max(common, key=d.__getitem__) for d in by_state]
        oracle = statistics.mean(d[b] for d, b in zip(by_state, selected))
        summaries.append(dict(workload=key, boundaries=common, states=states,
                              matrix=[{b: d[b] for b in common} for d in by_state],
                              fixed_boundary=fixed, fixed_tok_s=fixed_rate,
                              oracle_boundaries=selected, oracle_tok_s=oracle,
                              oracle_gain_pct=100 * (oracle / fixed_rate - 1)))
    return {"results": summaries, "excluded": excluded}


def svg(summary):
    state_colors = ("#2361bf", "#c44f18")
    points = summary["boundaries"]
    w, h = 680, 340
    vmax = max(v for d in summary["matrix"] for v in d.values()) * 1.10
    x = lambda b: 75 + (b - min(points)) * 545 / max(1, max(points) - min(points))
    y = lambda v: 265 - v * 205 / vmax
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="sans-serif" font-size="13">',
             '<text x="75" y="26" font-size="17">PP capacity screen: Llama-3.1-8B</text>',
             '<text x="75" y="48">Output tok/s; steady resource states, no migration</text>',
             '<path d="M75 60V265H620" fill="none" stroke="#555"/>']
    for n in range(5):
        value = vmax * n / 4
        lines.append(f'<text x="64" y="{y(value)+5:.1f}" text-anchor="end">{value:.0f}</text>')
    for b in points:
        lines.append(f'<text x="{x(b):.1f}" y="288" text-anchor="middle">{b}/{32-b}</text>')
    for i, (state, rates) in enumerate(zip(summary["states"], summary["matrix"])):
        color = state_colors[i % len(state_colors)]
        coords = " ".join(f"{x(b):.1f},{y(rates[b]):.1f}" for b in points)
        lines.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        for b in points:
            lines.append(f'<circle cx="{x(b):.1f}" cy="{y(rates[b]):.1f}" r="4" fill="{color}"/>')
        lines.append(f'<text x="{75+130*i}" y="318" fill="{color}">{state}</text>')
    return "\n".join([*lines, "</g></svg>"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--states", nargs="+", default=["H0", "P30"])
    args = parser.parse_args()
    rows = []
    for state in args.states:
        for cell in sorted((args.run / state).glob("molink-static-*")):
            attempts = sorted(cell.glob("attempt-*/result.json"))
            if attempts:
                rows.append((state, json.loads(attempts[-1].read_text())))
    summary = summarize(rows, args.states)
    print(json.dumps(summary, indent=2))
    for i, result in enumerate(summary["results"]):
        (args.run / f"capacity-throughput-{i}.svg").write_text(svg(result))


if __name__ == "__main__":
    main()
