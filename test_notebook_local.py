"""Local end-to-end smoke test runner for `investigacao_sepse_physionet2019.ipynb`."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path


def main() -> None:
    os.environ["SEPSE_SMOKE_TEST"] = "1"
    os.environ["SEPSE_SKIP_PIP"] = "1"

    nb_path = Path(__file__).resolve().parent / "investigacao_sepse_physionet2019.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))

    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) > 5

    ns: dict = {"__name__": "__main__"}
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    print(f"Executando {len(code_cells)} células de código em modo SMOKE_TEST=1...")

    t_total = time.time()
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        print(f"\n--- [Célula {idx}/{len(code_cells)}] ---")
        t0 = time.time()
        exec(compile(src, f"<cell_{idx}>", "exec"), ns)
        print(f"--- [Célula {idx} OK em {time.time() - t0:.2f}s] ---")

    out_dir = Path("outputs_sepse")
    required_files = [
        out_dir / "environment_info.json",
        out_dir / "eda_summary.json",
        out_dir / "missingness_audit.csv",
        out_dir / "cluster_profiles_kmeans.csv",
        out_dir / "cluster_profiles_gmm.csv",
        out_dir / "association_rules_sepsis.csv",
        out_dir / "patient_level_metrics.csv",
        out_dir / "hourly_metrics.csv",
        out_dir / "interhospital_metrics.csv",
        out_dir / "feature_importance_shap.csv",
        out_dir / "decision_tree_rules.txt",
        out_dir / "metrics_summary.json",
        Path("resultados_sepse_colab.zip"),
    ]
    required_figs = [
        "01_eda_prevalence_los.png",
        "02_missingness_informative.png",
        "03_vitals_trajectory_before_sepsis.png",
        "04_pca_umap_sepsis_and_hospitals.png",
        "05_sepsis_phenotypes_heatmap.png",
        "07_roc_pr_calibration_curves.png",
        "08_interhospital_generalization.png",
        "10_patient_risk_trajectories.png",
    ]

    missing = [str(p) for p in required_files if not p.exists()]
    missing += [str(out_dir / "figures" / f) for f in required_figs if not (out_dir / "figures" / f).exists()]
    if missing:
        raise AssertionError(f"Arquivos esperados não encontrados: {missing}")

    summary = json.loads((out_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    assert len(summary["hourly_metrics"]) >= 6
    assert len(summary["patient_level_metrics"]) >= 5
    assert len(summary["interhospital_metrics"]) >= 2
    print(f"\nTODOS OS TESTES LOCAIS PASSARAM em {time.time() - t_total:.1f}s!")


if __name__ == "__main__":
    main()
