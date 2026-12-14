"""E2 — ölçeklenebilirlik (CLAUDE.md §5.19 E2, makale Şekil 6b): N ∈ {20, 50, 100, 150, 200}, YOĞUNLUK SABİT.

Alan kenarı = 300·sqrt(N/150) m (config experiments.E2.area_side_rule). Elips ve koridor konumu alan oranıyla, R
bölgesi n_R'den kendiliğinden ölçeklenir (§5.2); metre cinsinden verilen edge router konumları ve koridor genişliği
aynı k = kenar/300 ile ölçeklenir (edge router'lar alan kenarına yakın aynı göreli yerde kalır, L yoğunluğu sabit;
ölçeklenmezse N = 20'de edge router'lar alanın dışında kalır). Yük 0,5 (bu tur kararı; config'teki E2
load_multiplier 1,0 eski plan), strict, 600 s, seed 11–30, yöntemler B1-plain, B1, B3, NF-MTAR.

N = 150 koşulmaz: aynı seed ve ayardaki E1 satırları (yük 0,5, 150 düğüm, 300 × 300 m, 600 s) E2 satırı olarak
kopyalanır (run_id E2-...-n_nodes=150, reused_from = E1 run_id). Koşular belirlenimci olduğu için (K3'te E1 ile birebir
aynı sonuç) yeniden koşmakla aynı değerler.

Her koşu runs.csv'ye bir satır (experiment E2, variant n_nodes=N, grid_n_nodes); tek yazıcı ana süreç, yarıda kalırsa
aynı komutla devam (runs.csv'deki run_id'ler atlanır). Şekil make_all'da (e2_scalability.png: kritik sınıf ort.
gecikme, x = n_nodes). Özet: results/tables/e2_summary.csv (N × yöntem × sınıf: PDR, ort. gecikme, Φ, ± %95 GA).

Kullanım: python -u experiments/e2_scalability.py [--workers 5] [--seeds 11 ... 30] [--from-csv]
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import pandas as pd  # noqa: E402

from nfmtar.config import load_config  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"
EXPERIMENT = "E2"
METHODS = ("B1-plain", "B1", "B3", "NF-MTAR")
SIZES = (20, 50, 100, 150, 200)
REUSE_N = 150
LOAD = 0.5
DURATION_S = 600.0
CLASSES = ("critical", "regular", "noncritical")


def area_side_m(n: int) -> float:
    """§5.19 E2: yoğunluk sabit -> kenar = 300·sqrt(N/150)."""
    return 300.0 * math.sqrt(n / 150.0)


def scaled_overrides(n: int) -> dict:
    """Alan kenarı 300·sqrt(N/150); mutlak metre cinsinden verilen yerleşim parametreleri de aynı k = kenar/300 ile:
    edge router konumları (alan kenarına yakın, aynı göreli yerde; §5.4) ve koridor genişliği (L yoğunluğu sabit).
    Elips ve koridor konumu alan oranıyla, R bölgesi n_R'den kendiliğinden ölçeklenir (§5.2)."""
    base = load_config()
    side = area_side_m(n)
    k = side / float(base.network.area_m[0])
    ov = {"network.n_nodes": n, "network.area_m": [side, side],
          "placement.linear.width_m": float(base.placement.linear.width_m) * k}
    ov.update({f"edge_routers.positions_m.{t}": [x * k, y * k] for t, (x, y) in base.edge_routers.positions_m.items()})
    return ov


def task_for(method: str, seed: int, n: int) -> dict:
    import run_batch

    variant = {"n_nodes": n}
    return {"config": str(PROJECT_ROOT / "configs" / "default.yaml"), "experiment": EXPERIMENT, "method": method,
            "seed": seed, "variant": variant, "packet_log": None,
            "run_id": run_batch.task_run_id(EXPERIMENT, method, seed, LOAD, "strict", variant),
            "overrides": {"traffic.load_multiplier": LOAD, "router.relay_mode": "strict",
                          "simulation.duration_s": DURATION_S, **scaled_overrides(n)}}


def reuse_e1_rows(runs: pd.DataFrame, seeds: list[int], done: set[str]) -> list[dict]:
    """N = 150: E1'in aynı seed / yöntem / yük satırlarını E2 satırı olarak döndürür (yalnızca henüz yoksa)."""
    e1 = runs[(runs["experiment"] == "E1") & (runs["load_multiplier"] == LOAD) & (runs["relay_mode"] == "strict")]
    rows = []
    for m in METHODS:
        for s in seeds:
            t = task_for(m, s, REUSE_N)
            if t["run_id"] in done:
                continue
            src = e1[(e1["method"] == m) & (e1["seed"] == s)]
            if len(src) != 1 or int(src["n_nodes"].iloc[0]) != REUSE_N or float(src["duration_s"].iloc[0]) != DURATION_S:
                raise RuntimeError(f"E1 satırı yeniden kullanılamıyor: {m} seed {s} ({len(src)} satır)")
            row = src.iloc[0].dropna().to_dict()
            row.update({"run_id": t["run_id"], "experiment": EXPERIMENT, "variant": f"n_nodes={REUSE_N}",
                        "grid_n_nodes": REUSE_N, "reused_from": src["run_id"].iloc[0]})
            rows.append(row)
    return rows


def summary(runs: pd.DataFrame) -> pd.DataFrame:
    spec = importlib.util.spec_from_file_location("analysis_stats", PROJECT_ROOT / "experiments" / "analysis" / "stats.py")
    st = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(st)
    rows = []
    for (n, m), g in runs.groupby(["n_nodes", "method"]):
        for cls in (*CLASSES, "all"):
            cols = {"pdr": "pdr_total" if cls == "all" else f"pdr_{cls}", "phi": "phi" if cls == "all" else f"phi_{cls}",
                    "lat_mean_ms": None if cls == "all" else f"lat_mean_ms_{cls}"}
            r = {"n_nodes": int(n), "method": m, "class": cls, "n_seeds": len(g)}
            for k, c in cols.items():
                ci = st.mean_ci(g[c].to_numpy(float)) if c else {"mean": math.nan, "ci_lo": math.nan, "ci_hi": math.nan}
                r.update({k: ci["mean"], f"{k}_ci_lo": ci["ci_lo"], f"{k}_ci_hi": ci["ci_hi"]})
            rows.append(r)
    order = {m: i for i, m in enumerate(METHODS)}
    return pd.DataFrame(rows).sort_values(["n_nodes", "method"], key=lambda s: s.map(order) if s.name == "method"
                                          else s, kind="stable").reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    import run_batch
    from nfmtar.metrics import append_runs_row

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(11, 31)))
    parser.add_argument("--from-csv", action="store_true", help="koşmadan, runs.csv E2 satırlarından özet")
    args = parser.parse_args(argv)
    out = PROJECT_ROOT / load_config().run.runs_table
    wanted = {task_for(m, s, n)["run_id"] for m in METHODS for s in args.seeds for n in SIZES}
    if not args.from_csv:
        runs = pd.read_csv(out, low_memory=False)
        done = set(runs["run_id"].astype(str)) & wanted
        reused = reuse_e1_rows(runs, args.seeds, done)
        for row in reused:
            append_runs_row(row, out)
        done |= {r["run_id"] for r in reused}
        # büyük N önce: uzun koşular erken başlasın (iş sonu dengesi)
        tasks = [task_for(m, s, n) for n in sorted(SIZES, reverse=True) if n != REUSE_N for s in args.seeds
                 for m in METHODS]
        tasks = [t for t in tasks if t["run_id"] not in done]
        print(f"E2: {len(reused)} rows reused from E1 (N = {REUSE_N}), {len(done)} done, {len(tasks)} to run on "
              f"{args.workers} workers", flush=True)
        t0 = time.perf_counter()
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_batch.run_task, t): t for t in tasks}
                for i, fut in enumerate(as_completed(futs), 1):
                    row = fut.result()
                    append_runs_row(row, out)
                    print(f"[{i}/{len(tasks)}] {row['run_id']}: crit lat {row['lat_mean_ms_critical']:.1f} ms, "
                          f"PDR {row['pdr_total']:.3f}, elapsed {time.perf_counter() - t0:.0f} s", flush=True)
    runs = pd.read_csv(out, low_memory=False)
    runs = runs[(runs["experiment"] == EXPERIMENT) & runs["run_id"].isin(wanted)]
    summ = summary(runs)
    summ.to_csv(TABLES / "e2_summary.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    print(summ[summ["class"].isin(["critical", "all"])][["n_nodes", "method", "class", "n_seeds", "pdr", "lat_mean_ms",
                                                          "phi"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"-> {TABLES / 'e2_summary.csv'}; runs.csv experiment E2")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
