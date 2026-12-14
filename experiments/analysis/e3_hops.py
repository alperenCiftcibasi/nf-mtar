"""E3 — atlama sayısına göre gecikme (CLAUDE.md §5.19 E3, makale Şekil 6d). Ek koşu yok: E1 paket logları.

Kaynak: results/packet_logs/<run_id>.csv.gz (E1, seed 11–15; experiments/run_batch.py --packet-log-seeds). Yalnızca
teslim edilen ve ısınma sonrası oluşturulan paketler (§5.19). Atlama sayısı = paketin edge router'a kadar yaptığı
atlama (iki aşamalı yol: sensör -> root -> edge router; §5.4).

Çıktılar:
- results/tables/e3_latency_by_hops.csv: yük × yöntem × sınıf × atlama başına paket sayısı, seed sayısı, ortalama /
  medyan / p95 gecikme (ms).
- results/tables/e3_hop_slopes.csv: yük × yöntem × sınıf (ayrıca bütün sınıflar = "all") başına doğrusal eğim
  gecikme = a + b·atlama (ms/atlama):
    slope_pooled_ms_per_hop / intercept_pooled_ms / r2_pooled: bütün paketler birleştirilmiş en küçük kareler;
    slope_seed_mean / slope_seed_ci_lo / slope_seed_ci_hi: seed başına eğimlerin ortalaması ve %95 GA (t, n = seed
    sayısı; seed = bağımsız birim). Atlama sayısı tek değerli olan seed'lerin eğimi tanımsızdır ve atlanır.
  Not: eğim, sınıflar arası farklı paket boyutu (parça sayısı) ve kuyruk etkisini karıştırır; makalenin eğrisi
  tek bir sınıf/boyut belirtmez. Kritik sınıf (64 B, tek parça) teorik atlama başı süreye en yakın olanıdır.
- results/figures/e3_latency_vs_hops.png: sınıf başına sütun, yük başına satır; çizgi = yöntem (en az MIN_PLOT
  paketli atlama sayıları), makale eğrileri kesik çizgi (yalnızca bütün sınıflar için verilmiş; üst satırda).

Kullanım: python experiments/analysis/e3_hops.py [--runs results/tables/runs.csv] [--packet-logs results/packet_logs]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
COLUMNS = ["traffic_class", "hops", "latency_ms", "delivered", "after_warm_up"]
MIN_PLOT = 20


def _load(name: str):
    key = f"analysis_{name}"
    if key in sys.modules:
        return sys.modules[key]
    spec = importlib.util.spec_from_file_location(key, _HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[key] = mod
    spec.loader.exec_module(mod)
    return mod


st = _load("stats")


def delivered_after_warm_up(packets: pd.DataFrame) -> pd.DataFrame:
    pk = packets
    if "delivered" in pk:
        pk = pk[pk["delivered"].astype(bool)]
    if "after_warm_up" in pk:
        pk = pk[pk["after_warm_up"].astype(bool)]
    return pk


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """(eğim, kesişim, R²); x tek değerliyse NaN."""
    if len(x) < 2 or np.unique(x).size < 2:
        return math.nan, math.nan, math.nan
    b, a = np.polyfit(x, y, 1)
    resid = y - (a + b * x)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else math.nan
    return float(b), float(a), r2


def hop_tables(packets: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(atlama başına gecikme tablosu, eğim tablosu); packets: method, seed, load_multiplier + COLUMNS."""
    pk = delivered_after_warm_up(packets)
    keys = ["load_multiplier", "method", "traffic_class", "hops"]
    g = pk.groupby(keys, sort=True)["latency_ms"]
    by_hops = pd.DataFrame({
        "n_packets": g.size(), "n_seeds": pk.groupby(keys)["seed"].nunique(),
        "lat_mean_ms": g.mean(), "lat_p50_ms": g.median(), "lat_p95_ms": g.quantile(0.95),
    }).reset_index()

    rows = []
    groups = [(cls, pk[pk["traffic_class"] == cls]) for cls in st.CLASSES] + [("all", pk)]
    for cls, sub in groups:
        for (load, method), d in sub.groupby(["load_multiplier", "method"], sort=True):
            x, y = d["hops"].to_numpy(float), d["latency_ms"].to_numpy(float)
            b, a, r2 = _ols(x, y)
            per_seed = [_ols(s["hops"].to_numpy(float), s["latency_ms"].to_numpy(float))[0]
                        for _, s in d.groupby("seed")]
            ci = st.mean_ci([v for v in per_seed if np.isfinite(v)])
            rows.append({"load_multiplier": load, "method": method, "traffic_class": cls,
                         "slope_pooled_ms_per_hop": b, "intercept_pooled_ms": a, "r2_pooled": r2,
                         "slope_seed_mean": ci["mean"], "slope_seed_ci_lo": ci["ci_lo"],
                         "slope_seed_ci_hi": ci["ci_hi"], "n_seeds": ci["n"], "n_packets": len(d),
                         "hops_mean": float(x.mean()), "hops_max": int(x.max()), "lat_mean_ms": float(y.mean())})
    slopes = pd.DataFrame(rows)
    order = {m: i for i, m in enumerate(st.METHOD_ORDER)}
    cls_order = {c: i for i, c in enumerate((*st.CLASSES, "all"))}
    slopes = slopes.sort_values(["load_multiplier", "traffic_class", "method"],
                                key=lambda s: s.map(cls_order) if s.name == "traffic_class"
                                else s.map(order) if s.name == "method" else s).reset_index(drop=True)
    return by_hops, slopes


def plot(by_hops: pd.DataFrame, out: Path, paper: Mapping[str, Mapping[int, float]] | None = None) -> Path:
    pl = _load("plots")
    import matplotlib.pyplot as plt

    pl.apply_style()
    loads = sorted(by_hops["load_multiplier"].unique())
    classes = list(st.CLASSES)
    fig, axes = plt.subplots(len(loads), len(classes), figsize=(3.7 * len(classes), 2.9 * len(loads)),
                             squeeze=False, sharex=True)
    for i, load in enumerate(loads):
        for j, cls in enumerate(classes):
            ax = axes[i][j]
            d = by_hops[(by_hops["load_multiplier"] == load) & (by_hops["traffic_class"] == cls)
                        & (by_hops["n_packets"] >= MIN_PLOT)]
            for m in pl._methods(d, None):
                g = d[d["method"] == m].sort_values("hops")
                ax.plot(g["hops"], g["lat_mean_ms"], color=pl.method_color(m), marker=pl.METHOD_MARKERS.get(m, "o"),
                        markersize=4, linewidth=1.4, label=m)
            if i == 0 and j == 0:
                for k, (pm, vals) in enumerate((paper or {}).items()):
                    xs = sorted(vals)
                    ax.plot(xs, [vals[v] for v in xs], color=pl.INK if k == 0 else pl.MUTED, linestyle="--",
                            linewidth=1.0, marker="x", label=f"Makale: {pm} (bütün sınıflar)")
            ax.set_title(f"{pl.CLASS_LABELS[cls]}, yük {load:g}", fontsize=9)
            if i == len(loads) - 1:
                ax.set_xlabel("Atlama sayısı")
            if j == 0:
                ax.set_ylabel("Ort. gecikme (ms)")
    pl._legend_below(fig, axes)
    return pl._finish(fig, out)


def run(runs_path: Path, packet_dir: Path, tables: Path, figures: Path, reference: Path) -> list[Path]:
    pc = _load("paper_comparison")
    runs = pd.read_csv(runs_path, low_memory=False)
    packets = pc.load_packet_logs(packet_dir, runs, "E1", columns=COLUMNS)
    if packets is None:
        raise FileNotFoundError(f"E1 paket logu yok: {packet_dir}")
    by_hops, slopes = hop_tables(packets)
    tables.mkdir(parents=True, exist_ok=True)
    out = [tables / "e3_latency_by_hops.csv", tables / "e3_hop_slopes.csv"]
    by_hops.to_csv(out[0], index=False, float_format="%.4f")
    slopes.to_csv(out[1], index=False, float_format="%.4f")
    ref = pc.load_reference(reference)
    paper = {k: {int(x): float(y) for x, y in v.items()} for k, v in ref.get("latency_vs_hops_ms", {}).items()}
    out.append(plot(by_hops, figures / "e3_latency_vs_hops.png", paper))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(PROJECT_ROOT / "results" / "tables" / "runs.csv"))
    parser.add_argument("--packet-logs", default=str(PROJECT_ROOT / "results" / "packet_logs"))
    parser.add_argument("--tables", default=str(PROJECT_ROOT / "results" / "tables"))
    parser.add_argument("--figures", default=str(PROJECT_ROOT / "results" / "figures"))
    parser.add_argument("--reference", default=str(PROJECT_ROOT / "configs" / "paper_reference.yaml"))
    args = parser.parse_args(argv)
    for p in run(Path(args.runs), Path(args.packet_logs), Path(args.tables), Path(args.figures), Path(args.reference)):
        print(f"-> {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
