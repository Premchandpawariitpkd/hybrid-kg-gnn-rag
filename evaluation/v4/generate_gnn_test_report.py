import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "evaluation" / "v4"

FILES = {
    "ADC": {
        "SBERT": ROOT / "trained_models_v2" / "adc-ReaRev_test.info",
        "SimCSE": ROOT / "trained_models_v2" / "adc-ReaRev-simcse_test.info",
        "Ensemble": ROOT / "trained_models_v2" / "adc-ReaRev-ensemble_test.info",
    },
    "WebQSP": {
        "SBERT": ROOT / "trained_models_v3" / "webqsp_sbert" / "webqsp-ReaRev_test.info",
        "SimCSE": ROOT / "trained_models_v3" / "webqsp_simcse" / "webqsp-ReaRev-simcse_test.info",
    },
    "CWQ": {
        "SBERT": ROOT / "trained_models_v3" / "cwq_sbert and simcse" / "cwq-ReaRev_test.info",
        "SimCSE": ROOT / "trained_models_v3" / "cwq_sbert and simcse" / "cwq-ReaRev-simcse_test.info",
        "Ensemble": ROOT / "trained_models_v3" / "cwq_sbert and simcse" / "cwq-ReaRev-ensemble_test.info",
    },
}


def pct_or_na(values):
    if not values:
        return "N/A"
    return f"{(sum(values) / len(values) * 100):.2f}"


def summarize_info(path: Path):
    rows = []
    with path.open(encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    precision = [float(r["precison"]) for r in rows if "precison" in r]
    recall = [float(r["recall"]) for r in rows if "recall" in r]
    f1 = [float(r["f1"]) for r in rows if "f1" in r]
    h1 = [float(r["hit"]) for r in rows if "hit" in r]
    em = [float(r["em"]) for r in rows if "em" in r]

    return {
        "n_test": len(rows),
        "precision": pct_or_na(precision),
        "recall": pct_or_na(recall),
        "f1": pct_or_na(f1),
        "h1": pct_or_na(h1),
        "em": pct_or_na(em),
    }


def build_rows():
    out = []
    for dataset, models in FILES.items():
        for model, path in models.items():
            metrics = summarize_info(path)
            out.append({
                "dataset": dataset,
                "model": model,
                "test_questions": metrics["n_test"],
                "precision_pct": metrics["precision"],
                "recall_pct": metrics["recall"],
                "f1_pct": metrics["f1"],
                "hit_at_1_pct": metrics["h1"],
                "em_pct": metrics["em"],
                "source_file": str(path.relative_to(ROOT)).replace("\\", "/"),
            })
    return out


def write_csv(rows):
    out_csv = OUT_DIR / "gnn_test_evaluation_summary.csv"
    cols = [
        "dataset",
        "model",
        "test_questions",
        "precision_pct",
        "recall_pct",
        "f1_pct",
        "hit_at_1_pct",
        "em_pct",
        "source_file",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    return out_csv


def write_html(rows):
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    tables = []
    for ds in ("ADC", "WebQSP", "CWQ"):
        rs = by_ds.get(ds, [])
        body = "\n".join(
            [
                "<tr>"
                f"<td>{r['model']}</td>"
                f"<td>{r['test_questions']}</td>"
                f"<td>{r['precision_pct']}</td>"
                f"<td>{r['recall_pct']}</td>"
                f"<td>{r['f1_pct']}</td>"
                f"<td>{r['hit_at_1_pct']}</td>"
                f"<td>{r['em_pct']}</td>"
                f"<td><code>{r['source_file']}</code></td>"
                "</tr>"
                for r in rs
            ]
        )
        tables.append(
            f"""
<section>
  <h2>{ds}</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Test Qs</th><th>Precision %</th><th>Recall %</th><th>F1 %</th><th>Hit@1 %</th><th>EM %</th><th>Source</th>
      </tr>
    </thead>
    <tbody>
      {body}
    </tbody>
  </table>
</section>
"""
        )

    html = f"""<!doctype html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\">
  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">
  <title>GNN Test Evaluation Report</title>
  <style>
    body {{ font-family: "Times New Roman", serif; margin: 24px; color: #1d2433; }}
    h1 {{ margin: 0 0 8px 0; }}
    .sub {{ color: #5b667d; margin: 0 0 18px 0; }}
    section {{ margin-bottom: 22px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 14px; }}
    th, td {{ border: 1px solid #d7dceb; padding: 8px 10px; text-align: left; }}
    th {{ background: #f3f6ff; }}
    code {{ font-size: 12px; }}
  </style>
</head>
<body>
  <h1>GNN-Only Test Evaluation Report</h1>
  <p class=\"sub\">Metrics are aggregated from per-question <code>.info</code> files. Values are percentages. Missing fields are shown as N/A.</p>
  {''.join(tables)}
</body>
</html>
"""
    out_html = OUT_DIR / "gnn_test_evaluation_report.html"
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main():
    rows = build_rows()
    csv_path = write_csv(rows)
    html_path = write_html(rows)
    print(f"saved {csv_path}")
    print(f"saved {html_path}")


if __name__ == "__main__":
    main()
