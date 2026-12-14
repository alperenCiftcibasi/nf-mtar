"""E1 özet tabloları (CLAUDE.md §5.19 E1; resmi seed'ler 11–40, §5.21–§5.23).

1. results/tables/e1_summary.csv: yük × yöntem × sınıf için seed ortalaması ve %95 GA (t): PDR, ortalama uçtan uca
   gecikme (ms), sınıf Φ_t, süre sınırı oranı; sınıf = "all" satırlarında ağ geneli PDR (pdr_total) ve Φ.
2. results/tables/e1_nfmtar_comparison.csv: E1_stats.csv'den (stats.py; seed = blok, Holm ailesi = hücre, yani bir
   yük/sınıf/ölçütteki 10 yöntem çifti) NF-MTAR − X, X ∈ {B3, B2, B1, B1-plain}: ağ geneli Φ ve PDR, sınıf PDR'si ve
   gecikmesi, root değişim sayısı. Sütunlar: ortalama fark [%95 GA], Holm düzeltilmiş t ve Wilcoxon p, d_z, n.
   İşaret: fark = NF-MTAR − X (stats.py çifti ters sırada tutuyorsa işaret ve GA çevrilir).
Seed 1–10 geliştirme koşuları runs.csv'de experiment = E1_dev etiketlidir ve buraya girmez.

Kullanım: python experiments/analysis/e1_tables.py   (önce make_all.py ya da stats.py ile E1_stats.csv)
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLES = PROJECT_ROOT / "results" / "tables"
CLASSES = ("critical", "regular", "noncritical")
OTHERS = ("B3", "B2", "B1", "B1-plain")


def _stats():
    key = "analysis_stats"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, Path(__file__).resolve().parent / "stats.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def summary(runs: pd.DataFrame) -> pd.DataFrame:
    st = _stats()
    e1 = runs[runs["experiment"] == "E1"]
    rows = []
    for (load, method), g in e1.groupby(["load_multiplier", "method"], sort=True):
        cols = {c: {"pdr": f"pdr_{c}", "lat_mean_ms": f"lat_mean_ms_{c}", "phi": f"phi_{c}",
                    "deadline_ratio": f"deadline_ratio_{c}"} for c in CLASSES}
        cols["all"] = {"pdr": "pdr_total", "phi": "phi"}
        for cls, mapping in cols.items():
            r = {"load": load, "method": method, "class": cls, "n_seeds": len(g)}
            for name, col in mapping.items():
                ci = st.mean_ci(g[col].to_numpy(float))
                r.update({name: ci["mean"], f"{name}_ci_lo": ci["ci_lo"], f"{name}_ci_hi": ci["ci_hi"]})
            rows.append(r)
    df = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(st.METHOD_ORDER)}
    corder = {c: i for i, c in enumerate((*CLASSES, "all"))}
    return df.sort_values(["load", "class", "method"], key=lambda s: s.map(order) if s.name == "method"
                          else s.map(corder) if s.name == "class" else s).reset_index(drop=True)


def nfmtar_comparison(stats: pd.DataFrame) -> pd.DataFrame:
    p = stats[stats["kind"] == "pairwise"]
    items = [("all", "phi"), ("all", "pdr_total"), *[(c, "pdr") for c in CLASSES],
             *[(c, "lat_mean_ms") for c in CLASSES], ("all", "root_changes_total")]
    rows = []
    for load in sorted(p["load_multiplier"].unique()):
        for other in OTHERS:
            for cls, met in items:
                r = p[(p["load_multiplier"] == load) & (p["class"] == cls) & (p["metric"] == met)
                      & (((p["method"] == other) & (p["method_b"] == "NF-MTAR"))
                         | ((p["method"] == "NF-MTAR") & (p["method_b"] == other)))]
                if len(r) != 1:
                    continue
                r = r.iloc[0]
                s = 1 if r["method"] == "NF-MTAR" else -1
                lo, hi = sorted([s * r["ci_lo"], s * r["ci_hi"]])
                rows.append({"load": load, "comparison": f"NF-MTAR - {other}", "class": cls, "metric": met,
                             "mean_nfmtar": r["mean_a"] if s == 1 else r["mean_b"],
                             "mean_other": r["mean_b"] if s == 1 else r["mean_a"],
                             "mean_diff": s * r["mean_diff"], "ci_lo": lo, "ci_hi": hi, "p_t_holm": r["p_t_holm"],
                             "p_w_holm": r["p_w_holm"], "d_z": s * r["d_z"], "n": int(r["n"])})
    return pd.DataFrame(rows)


def main() -> int:
    runs = pd.read_csv(TABLES / "runs.csv", low_memory=False)
    s = summary(runs)
    s.to_csv(TABLES / "e1_summary.csv", index=False, float_format="%.5f")
    c = nfmtar_comparison(pd.read_csv(TABLES / "E1_stats.csv"))
    c.to_csv(TABLES / "e1_nfmtar_comparison.csv", index=False, float_format="%.5g")
    print(f"-> {TABLES / 'e1_summary.csv'} ({len(s)} rows), {TABLES / 'e1_nfmtar_comparison.csv'} ({len(c)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
