"""Insert the latest benchmark results into README.md (between the RESULTS markers).

    python -m metroforecast.update_readme --run results/mta
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .evaluate import to_markdown

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def findings(m: pd.DataFrame) -> list[str]:
    best = m.index[0]
    out = [f"**{best}** is the most accurate model with a WAPE of **{m.loc[best, 'WAPE %']:.1f}%**."]
    naive = "Seasonal naive (1 week)"
    if naive in m.index and best != naive:
        gain = (1 - m.loc[best, "MAE"] / m.loc[naive, "MAE"]) * 100
        out.append(f"It reduces MAE by **{gain:.0f}%** compared with the weekly seasonal naive baseline.")
    a, b = "LightGBM (global)", "LightGBM w/o weather"
    if a in m.index and b in m.index:
        delta = (1 - m.loc[a, "MAE"] / m.loc[b, "MAE"]) * 100
        verb = "lowers" if delta > 0 else "raises"
        out.append(f"Weather ablation: adding weather covariates {verb} LightGBM MAE by **{abs(delta):.1f}%**.")
    c = "Chronos-Bolt (zero-shot)"
    if c in m.index:
        trained = [x for x in m.index if x not in (c,) and "naive" not in x.lower() and "mean" not in x.lower()]
        if trained:
            t = trained[0]
            out.append(f"The zero-shot foundation model reaches a WAPE of {m.loc[c, 'WAPE %']:.1f}% without any "
                       f"training on this data, vs {m.loc[t, 'WAPE %']:.1f}% for the best trained model ({t}).")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/mta")
    ap.add_argument("--readme", default="README.md")
    args = ap.parse_args()
    run = Path(args.run)
    m = pd.read_csv(run / "metrics.csv", index_col=0)
    info = json.loads((run / "run_info.json").read_text(encoding="utf-8"))
    fig = run / "figures"

    block = [START, "",
             f"*{info['stations']} stations · test period {info['test_start'][:10]} → {info['end'][:10]} · "
             f"{len(m)} models · generated automatically by `metroforecast.update_readme`*", "",
             to_markdown(m), "", "**Key findings**", ""]
    block += [f"- {f}" for f in findings(m)]
    block += ["", "<p align='center'>",
              f"  <img src='{(fig / 'wape_by_model.png').as_posix()}' width='48%'/>",
              f"  <img src='{(fig / 'mae_by_hour.png').as_posix()}' width='48%'/>",
              "</p>", "<p align='center'>",
              f"  <img src='{(fig / 'example_week.png').as_posix()}' width='70%'/>", "</p>"]
    if (fig / "feature_importance.png").exists():
        block += ["<p align='center'>", f"  <img src='{(fig / 'feature_importance.png').as_posix()}' width='55%'/>", "</p>"]
    block += ["", END]

    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    pre, rest = text.split(START, 1)
    post = rest.split(END, 1)[1]
    readme.write_text(pre + "\n".join(block) + post, encoding="utf-8")
    print(f"README updated with results from {run}")


if __name__ == "__main__":
    main()
