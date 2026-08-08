"""
Web dashboard for the hyperbolic + EVT intrusion detection experiment.

Renders the *live* results JSON (hyperbolic vs Euclidean, EVT vs percentile),
reads real test labels, and projects the saved embeddings with PCA. Paths are
relative to this file so it runs from a fresh clone.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from flask import Flask, Response, jsonify, redirect, render_template_string
from sklearn.decomposition import PCA

app = Flask(__name__)
REPO = Path(__file__).resolve().parent
RESULTS_DIR = REPO / "results"


def _latest(pattern: str):
    files = sorted(RESULTS_DIR.glob(pattern))  # timestamped names sort chronologically
    return files[-1] if files else None


def load_state():
    """Load the most recent results + embeddings + labels (lazily, per request)."""
    results_file = _latest("hyperbolic_ids_results_*.json")
    if results_file is None:
        return None
    with open(results_file) as f:
        results = json.load(f)

    emb_file = _latest("test_embeddings_*.npy")
    embeddings = np.load(emb_file) if emb_file else None

    lab_file = _latest("test_labels_*.npy")
    labels = np.load(lab_file) if lab_file else None

    proj = None
    if embeddings is not None and len(embeddings):
        n_comp = min(2, embeddings.shape[1])
        proj = PCA(n_components=n_comp).fit_transform(embeddings)
        if proj.shape[1] == 1:
            proj = np.column_stack([proj, np.zeros(len(proj))])
        if labels is None or len(labels) != len(proj):
            labels = np.zeros(len(proj), dtype=int)
    return {"results": results, "results_file": results_file.name,
            "proj": proj, "labels": labels}


def build_embedding_svg(xy, point_labels):
    width, height, pad = 1200, 480, 34
    xs, ys = xy[:, 0], xy[:, 1]
    x0, x1 = float(xs.min()), float(xs.max())
    y0, y1 = float(ys.min()), float(ys.max())
    xspan, yspan = (x1 - x0) or 1.0, (y1 - y0) or 1.0
    sx = lambda v: pad + (v - x0) / xspan * (width - 2 * pad)
    sy = lambda v: height - pad - (v - y0) / yspan * (height - 2 * pad)
    pts = "".join(
        f'<circle cx="{sx(float(x)):.1f}" cy="{sy(float(y)):.1f}" r="2.6" '
        f'fill="{"#764ba2" if int(l) else "#667eea"}" fill-opacity="0.6"/>'
        for x, y, l in zip(xs, ys, point_labels)
    )
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" height="100%">'
            f'<rect width="{width}" height="{height}" rx="14" fill="#f8f9fa"/>'
            f'{pts}'
            f'<text x="{pad}" y="{pad-8}" fill="#666" font-size="13">PCA (2D) of '
            f'hyperbolic embeddings — blue=benign, purple=attack</text></svg>')


TEMPLATE = """
<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Hyperbolic + EVT Intrusion Detection</title>
<style>
 *{box-sizing:border-box} body{margin:0;font-family:Arial,Helvetica,sans-serif;
  background:linear-gradient(135deg,#667eea,#764ba2);color:#243142;padding:24px}
 .shell{max-width:1400px;margin:0 auto}
 .panel{background:#fff;border-radius:16px;box-shadow:0 10px 30px rgba(0,0,0,.12);padding:24px;margin-bottom:22px}
 .hero{background:linear-gradient(135deg,#1e293b,#334155);color:#fff;border-radius:18px;padding:28px;margin-bottom:22px}
 .hero h1{margin:0 0 8px;font-size:2rem} .hero p{margin:0;opacity:.9;line-height:1.5}
 .banner{border-radius:12px;padding:14px 18px;margin-bottom:22px;font-weight:600}
 .banner.real{background:#dcfce7;color:#166534} .banner.synthetic{background:#fee2e2;color:#991b1b}
 .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:16px}
 .stat{background:#f8fafc;border:1px solid #e2e8f0;border-radius:14px;padding:18px}
 .stat .label{color:#64748b;font-size:.85rem;text-transform:uppercase;letter-spacing:.04em}
 .stat .value{margin-top:8px;font-size:1.8rem;font-weight:700;color:#1d4ed8}
 .stat .sub{margin-top:4px;color:#64748b;font-size:.9rem}
 h2{font-size:1.2rem;margin:0 0 16px} table{width:100%;border-collapse:collapse}
 th,td{padding:10px;border-bottom:1px solid #e2e8f0;text-align:left} th{background:#f8fafc;color:#334155}
 .win{color:#15803d;font-weight:700} .lose{color:#b45309}
 .muted{color:#64748b} .svg-wrap{width:100%;height:480px}
</style></head><body><div class="shell">
 <div class="hero"><h1>Hyperbolic + EVT Intrusion Detection</h1>
  <p>{{ rq }}</p></div>
 <div class="banner {{ data_source }}">Data source: {{ data_source|upper }}{{ synth_note }}</div>

 <div class="panel"><h2>Dataset</h2><div class="grid">{{ cards|safe }}</div>
  <p class="muted" style="margin-top:12px">Input space Gromov δ_rel = {{ delta_rel }} — {{ delta_interp }}</p></div>

 <div class="panel"><h2>Detector comparison (test set)</h2>{{ comparison|safe }}
  <p class="muted" style="margin-top:10px">PR-AUC is the headline metric for this imbalanced task.
   Hyperbolic vs Euclidean isolates the geometry; EVT-GPD vs percentile isolates the tail model.</p></div>

 <div class="panel"><h2>Threshold calibration (hyperbolic neural detector)</h2>{{ calib|safe }}
  <p class="muted" style="margin-top:10px">The original project reported zero precision/recall because it
   used a fixed 0.5 cut-off. Calibrating on validation fixes the binary decision without changing the ranking.</p></div>

 <div class="panel"><h2>Embeddings</h2><div class="svg-wrap">{{ svg|safe }}</div></div>
 <p class="muted">Rendered live from {{ results_file }}.</p>
</div></body></html>
"""


def _f(x):
    try:
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return "n/a"


def render_dashboard(state) -> str:
    r = state["results"]
    di = r["data_info"]
    source = r.get("data_source", "real")
    synth_note = ("  —  metrics are NOT scientifically meaningful; place CIC-IDS2017 "
                  "CSVs in data/ and re-run." if source == "synthetic" else "")

    test_counts = di["test_class_counts"]
    cards = "".join([
        f'<div class="stat"><div class="label">Total samples</div><div class="value">'
        f'{di["train_samples"]+di["val_samples"]+di["test_samples"]:,}</div>'
        f'<div class="sub">train/val/test</div></div>',
        f'<div class="stat"><div class="label">Features</div><div class="value">{di["n_features"]}</div>'
        f'<div class="sub">flow-level numeric</div></div>',
        f'<div class="stat"><div class="label">Test benign / attack</div>'
        f'<div class="value">{test_counts["benign"]}/{test_counts["attack"]}</div>'
        f'<div class="sub">held-out split</div></div>',
        f'<div class="stat"><div class="label">Hyperbolic NN PR-AUC</div>'
        f'<div class="value">{_f(r["hyperbolic"]["neural_classifier"]["pr_auc"])}</div>'
        f'<div class="sub">primary detector</div></div>',
    ])

    def f1_of(block, det):
        b = block[det]
        return b["at_calibrated_threshold"]["f1_score"] if det == "neural_classifier" else b["metrics"]["f1_score"]

    rows = ""
    names = {"neural_classifier": "Neural classifier",
             "evt_gpd_detector": "EVT (GPD / POT)",
             "percentile_detector": "Percentile (baseline)"}
    for det, label in names.items():
        h, e = r["hyperbolic"][det], r["euclidean"][det]
        hp, ep = h["pr_auc"], e["pr_auc"]
        cls = "win" if hp >= ep else "lose"
        rows += (f"<tr><td>{label}</td>"
                 f"<td class='{cls}'>{_f(hp)}</td><td>{_f(ep)}</td>"
                 f"<td>{_f(h['roc_auc'])}</td><td>{_f(e['roc_auc'])}</td>"
                 f"<td>{_f(f1_of(r['hyperbolic'],det))}</td><td>{_f(f1_of(r['euclidean'],det))}</td></tr>")
    comparison = (
        "<table><tr><th>Detector</th><th>PR-AUC (hyp)</th><th>PR-AUC (eucl)</th>"
        "<th>ROC-AUC (hyp)</th><th>ROC-AUC (eucl)</th><th>F1 (hyp)</th><th>F1 (eucl)</th></tr>"
        f"{rows}</table>")

    nb = r["hyperbolic"]["neural_classifier"]
    d05, dc = nb["at_default_0.5"], nb["at_calibrated_threshold"]
    calib = (
        "<table><tr><th>Threshold</th><th>Precision</th><th>Recall</th><th>F1</th></tr>"
        f"<tr><td>default 0.5</td><td>{_f(d05['precision'])}</td><td>{_f(d05['recall'])}</td>"
        f"<td>{_f(d05['f1_score'])}</td></tr>"
        f"<tr><td>calibrated ({nb['calibrated_threshold']:.3f})</td><td class='win'>{_f(dc['precision'])}</td>"
        f"<td class='win'>{_f(dc['recall'])}</td><td class='win'>{_f(dc['f1_score'])}</td></tr></table>")

    svg = (build_embedding_svg(state["proj"], state["labels"])
           if state["proj"] is not None else "<p class='muted'>No embeddings saved.</p>")
    hyp = r.get("hyperbolicity_of_input", {})

    return render_template_string(
        TEMPLATE, rq=r.get("research_question", ""), data_source=source, synth_note=synth_note,
        cards=cards, comparison=comparison, calib=calib, svg=svg,
        results_file=state["results_file"],
        delta_rel=_f(hyp.get("delta_rel")), delta_interp=hyp.get("interpretation", "n/a"),
    )


@app.route("/")
def index():
    return redirect("/report")


@app.route("/report")
def report():
    state = load_state()
    if state is None:
        return Response("<h1>No results yet</h1><p>Run <code>python run_training.py</code> "
                        "first.</p>", mimetype="text/html", status=404)
    return Response(render_dashboard(state), mimetype="text/html")


@app.route("/api/metrics")
def api_metrics():
    state = load_state()
    if state is None:
        return jsonify({"error": "no results"}), 404
    return jsonify(state["results"])


@app.route("/api/summary")
def api_summary():
    state = load_state()
    if state is None:
        return jsonify({"error": "no results"}), 404
    r = state["results"]
    return jsonify({
        "data_source": r.get("data_source"),
        "data_info": r["data_info"],
        "hyperbolic_neural_pr_auc": r["hyperbolic"]["neural_classifier"]["pr_auc"],
        "euclidean_neural_pr_auc": r["euclidean"]["neural_classifier"]["pr_auc"],
        "comparison": r["comparison"],
    })


@app.route("/api/embeddings")
def api_embeddings():
    state = load_state()
    if state is None or state["proj"] is None:
        return jsonify({"error": "no embeddings"}), 404
    return jsonify({
        "x": state["proj"][:, 0].tolist(),
        "y": state["proj"][:, 1].tolist(),
        "labels": [int(v) for v in state["labels"]],
        "description": "PCA (2D) projection of saved hyperbolic embeddings; labels are real test labels",
    })


if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", "5000"))
    print(f"Dashboard on http://localhost:{port}  (set PORT to change)")
    app.run(debug=False, use_reloader=False, host="0.0.0.0", port=port)
