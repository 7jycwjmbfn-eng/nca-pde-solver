"""Build a static local HTML report for NCA-as-PDE-Solver results."""

import argparse
import html
import json
import os
from pathlib import Path


DEFAULT_PHASE0 = Path("outputs/phase0_full")
DEFAULT_PHASE1 = Path("outputs/phase1_param_scan")
DEFAULT_PHASE3 = Path("outputs/phase3_long")
DEFAULT_PHASE4 = Path("outputs/phase4_convergence")
DEFAULT_PHASE4_FIXED = Path("outputs/phase4_convergence_fixed")
DEFAULT_PHASE5 = Path("outputs/phase5_extrapolate")
DEFAULT_OUT = Path("outputs/report/index.html")


def read_json(path):
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def rel(path, base):
    return Path(os.path.relpath(Path(path).resolve(), Path(base).resolve())).as_posix()


def spectral_headline(result):
    """Weighted-mean spectral error (v2); fall back to the old v1 mean."""
    spec = result.get("spectral_error_v2")
    if isinstance(spec, dict):
        return spec.get("weighted_mean")
    return result.get("spectral_error_mean")


def result_row(label, result_path):
    result = read_json(result_path)
    if not result:
        return f"<tr><td>{html.escape(label)}</td><td colspan='4'>missing</td></tr>"
    rho = result.get("von_neumann")
    rho_max = rho.get("rho_max") if isinstance(rho, dict) else rho
    return (
        "<tr>"
        f"<td>{html.escape(label)}</td>"
        f"<td>{result.get('n_steps')}</td>"
        f"<td>{float(result.get('relative_l2_final')):.6g}</td>"
        f"<td>{float(spectral_headline(result)):.6g}</td>"
        f"<td>{float(rho_max):.6g}</td>"
        "</tr>"
    )


def image_card(title, path, report_dir):
    path = Path(path)
    if not path.exists():
        return ""
    src = rel(path, report_dir)
    return (
        "<figure>"
        f"<img src='{html.escape(src)}' alt='{html.escape(title)}'>"
        f"<figcaption>{html.escape(title)}</figcaption>"
        "</figure>"
    )


def build(args):
    phase0 = Path(args.phase0_root)
    phase1 = Path(args.phase1_root)
    phase3 = Path(args.phase3_root)
    phase4 = Path(args.phase4_root)
    phase4_fixed = Path(args.phase4_fixed_root)
    phase5 = Path(args.phase5_root)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir = out_path.parent

    evals = {
        "fixed stochastic one-step": phase0 / "eval_fixed_onestep" / "results.json",
        "fixed deterministic one-step": phase0 / "eval_fixed_det_onestep" / "results.json",
        "fixed rollout": phase0 / "eval_fixed_det_rollout_long" / "results.json",
        "learned stochastic one-step": phase0 / "eval_learned_onestep" / "results.json",
        "learned deterministic one-step": phase0 / "eval_learned_det_onestep" / "results.json",
        "learned rollout": phase0 / "eval_learned_det_rollout_long" / "results.json",
        "learned rollout full": phase0
        / "eval_learned_det_rollout_long_128"
        / "results.json",
        "learned rollout long": phase3
        / "eval_learned_det_rollout_long_256"
        / "results.json",
    }
    rows = "\n".join(result_row(label, path) for label, path in evals.items())
    phase1 = read_json(phase1 / "summary.json")
    phase1_rows = ""
    if phase1:
        for row in phase1["rows"]:
            spec = row.get("spectral_weighted_mean", row.get("spectral_error_mean"))
            phase1_rows += (
                "<tr>"
                f"<td>{html.escape(row['label'])}</td>"
                f"<td>{float(row['relative_l2_final']):.6g}</td>"
                f"<td>{float(spec):.6g}</td>"
                f"<td>{float(row['rho_max']):.6g}</td>"
                "</tr>"
            )
    conv = read_json(phase4 / "eval" / "convergence.json")
    conv_fixed = read_json(phase4_fixed / "eval" / "convergence.json")
    conv_rows = ""
    conv_summary = "Not run yet."
    if conv:
        conv_summary = (
            f"Naive slope {conv['naive_slope']:.3g}; "
            f"dx-aware slope {conv['dxaware_slope']:.3g}."
        )
        for row in conv["rows"]:
            conv_rows += (
                "<tr>"
                f"<td>{row['store_N']}</td>"
                f"<td>{row['dx']:.6g}</td>"
                f"<td>{row['naive_final_l2']:.6g}</td>"
                f"<td>{row['dxaware_final_l2']:.6g}</td>"
                "</tr>"
            )
    conv_fixed_rows = ""
    conv_fixed_summary = "Not run yet."
    if conv_fixed:
        conv_fixed_summary = (
            f"Naive slope {conv_fixed['naive_slope']:.3g}; "
            f"dx-aware slope {conv_fixed['dxaware_slope']:.3g}."
        )
        for row in conv_fixed["rows"]:
            conv_fixed_rows += (
                "<tr>"
                f"<td>{row['store_N']}</td>"
                f"<td>{row['dx']:.6g}</td>"
                f"<td>{row['naive_final_l2']:.6g}</td>"
                f"<td>{row['dxaware_final_l2']:.6g}</td>"
                "</tr>"
            )
    phase5_data = read_json(phase5 / "summary.json")
    phase5_rows = ""
    if phase5_data:
        for row in phase5_data["rows"]:
            spec = row.get("spectral_weighted_mean", row.get("spectral_error_mean"))
            phase5_rows += (
                "<tr>"
                f"<td>{html.escape(row['label'])}</td>"
                f"<td>{float(row['relative_l2_final']):.6g}</td>"
                f"<td>{float(spec):.6g}</td>"
                f"<td>{float(row['rho_max']):.6g}</td>"
                "</tr>"
            )

    best_eval = phase0 / "eval_learned_det_rollout_long_128"
    learned_eval = phase0 / "eval_learned_det_rollout_long"
    fixed_eval = phase0 / "eval_fixed_det_rollout_long"
    cards = "\n".join(
        [
            image_card("Best rollout error growth", best_eval / "rollout_relative_l2.png", report_dir),
            image_card("Best spectral error", best_eval / "spectral_error.png", report_dir),
            image_card(
                "Phase 3 long rollout error",
                phase3 / "eval_learned_det_rollout_long_256" / "rollout_relative_l2.png",
                report_dir,
            ),
            image_card("Learned perception kernels", learned_eval / "operator_kernels.png", report_dir),
            image_card("Learned von Neumann rho", learned_eval / "von_neumann_rho.png", report_dir),
            image_card("Fixed rollout von Neumann rho", fixed_eval / "von_neumann_rho.png", report_dir),
            image_card("Learned grid convergence", phase4 / "eval" / "convergence.png", report_dir),
            image_card(
                "Fixed grid convergence",
                phase4_fixed / "eval" / "convergence.png",
                report_dir,
            ),
        ]
    )

    html_text = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>NCA-as-PDE-Solver Report</title>
<style>
body {{
  font-family: Arial, sans-serif;
  margin: 0;
  background: #f7f7f4;
  color: #222;
}}
main {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 28px;
}}
h1, h2 {{ margin: 0 0 14px; }}
section {{ margin: 28px 0; }}
table {{
  border-collapse: collapse;
  width: 100%;
  background: white;
}}
th, td {{
  border: 1px solid #d9d9d2;
  padding: 8px 10px;
  text-align: right;
}}
th:first-child, td:first-child {{ text-align: left; }}
.note {{
  background: #fff;
  border-left: 4px solid #397367;
  padding: 12px 14px;
  margin: 12px 0;
}}
.grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 18px;
}}
figure {{
  margin: 0;
  background: white;
  padding: 10px;
  border: 1px solid #d9d9d2;
}}
img {{
  display: block;
  width: 100%;
  height: auto;
}}
figcaption {{
  margin-top: 8px;
  font-size: 0.92rem;
  color: #555;
}}
code {{ background: #eee; padding: 1px 4px; }}
</style>
</head>
<body>
<main>
<h1>NCA-as-PDE-Solver Report</h1>
<div class="note">
Best current checkpoint: <code>outputs/phase0_full/checkpoints/nca_learned_det_rollout_long.safetensors</code>.
The learned rollout model is the best current solver-style candidate: stable von Neumann spectrum and far lower spectral error than fixed rollout.
</div>

<section>
<h2>Phase 0 Baseline Comparison</h2>
<table>
<thead><tr><th>model</th><th>steps</th><th>final relative L2</th><th>spectral error mean</th><th>rho max</th></tr></thead>
<tbody>
{rows}
</tbody>
</table>
</section>

<section>
<h2>Phase 1 Parameter Scan</h2>
<table>
<thead><tr><th>model</th><th>final relative L2</th><th>spectral error mean</th><th>rho max</th></tr></thead>
<tbody>
{phase1_rows}
</tbody>
</table>
</section>

<section>
<h2>Phase 4 Convergence: Learned Model</h2>
<p>{html.escape(conv_summary)}</p>
<table>
<thead><tr><th>store N</th><th>dx</th><th>naive final L2</th><th>dx-aware final L2</th></tr></thead>
<tbody>{conv_rows}</tbody>
</table>
</section>

<section>
<h2>Phase 4 Convergence: Fixed Model</h2>
<p>{html.escape(conv_fixed_summary)}</p>
<table>
<thead><tr><th>store N</th><th>dx</th><th>naive final L2</th><th>dx-aware final L2</th></tr></thead>
<tbody>{conv_fixed_rows}</tbody>
</table>
</section>

<section>
<h2>Phase 5 Extrapolation</h2>
<table>
<thead><tr><th>model</th><th>final relative L2</th><th>spectral error mean</th><th>rho max</th></tr></thead>
<tbody>{phase5_rows}</tbody>
</table>
</section>

<section>
<h2>Diagnostic Figures</h2>
<div class="grid">
{cards}
</div>
</section>
</main>
</body>
</html>
"""
    out_path.write_text(html_text, encoding="utf-8")
    print(f"[report] wrote {out_path}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase0-root", default=str(DEFAULT_PHASE0))
    parser.add_argument("--phase1-root", default=str(DEFAULT_PHASE1))
    parser.add_argument("--phase3-root", default=str(DEFAULT_PHASE3))
    parser.add_argument("--phase4-root", default=str(DEFAULT_PHASE4))
    parser.add_argument("--phase4-fixed-root", default=str(DEFAULT_PHASE4_FIXED))
    parser.add_argument("--phase5-root", default=str(DEFAULT_PHASE5))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    return parser.parse_args(argv)


def main(argv=None):
    build(parse_args(argv))


if __name__ == "__main__":
    main()
