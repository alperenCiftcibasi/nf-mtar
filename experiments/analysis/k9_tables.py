"""K9 ε / güven kapısı taraması özeti (CLAUDE.md §5.18, §5.20 K9; §5.19 istatistik).

results/tables/k9_eps.csv: B3, yük 0,5, seed 1–5; ε ∈ {0,05, 0,1, 0,2} ve ε = 0,05 + confidence_gate (conf_min 0,3).
ε = 0,05 satırları geliştirme E1 koşularından (runs.csv'de experiment = E1_dev; B3, yük 0,5, seed 1–5), diğerleri
k9_eps (runs.csv) ve k9_gate (runs_k9_gate.csv) koşularından. Sütunlar: ε, gate, root değişimi E/L/R/toplam, sınıf
PDR'leri, Φ (seed ortalaması).
NF-MTAR karşılaştırma tablosu (e1_nfmtar_comparison.csv) resmi E1 (seed 11–40) için e1_tables.py'ye taşındı.

Kullanım: python experiments/analysis/k9_tables.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

TABLES = Path(__file__).resolve().parents[2] / "results" / "tables"
CLASSES = ("critical", "regular", "noncritical")


def k9() -> None:
    runs = pd.read_csv(TABLES / "runs.csv", low_memory=False)
    base = runs[(runs.experiment == "E1_dev") & (runs.method == "B3") & (runs.load_multiplier == 0.5) & (runs.seed <= 5)]
    eps = runs[runs.experiment == "k9_eps"]
    gate = pd.read_csv(TABLES / "runs_k9_gate.csv", low_memory=False) if (TABLES / "runs_k9_gate.csv").exists() else None
    parts = [(0.05, False, base)]
    for e, g in eps.groupby("grid_controller.switching.epsilon"):
        parts.append((float(e), False, g))
    if gate is not None:
        parts.append((0.05, True, gate))
    rows = []
    for e, gated, g in parts:
        row = {"epsilon": e, "confidence_gate": gated, "conf_min": 0.3 if gated else None, "n_seeds": len(g)}
        for t in ("E", "L", "R"):
            row[f"root_changes_{t}"] = g[f"root_changes_{t}"].mean()
        row["root_changes_total"] = g["root_changes_total"].mean()
        for c in CLASSES:
            row[f"pdr_{c}"] = g[f"pdr_{c}"].mean()
        row["phi"] = g["phi"].mean()
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "k9_eps.csv", index=False, float_format="%.4f")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    k9()
