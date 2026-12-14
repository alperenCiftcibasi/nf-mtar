"""E5 — root arıza enjeksiyonu, tam (CLAUDE.md §5.19 E5; makalenin motivasyon senaryosu, makalede TEST EDİLMEMİŞ).

t = 300 s'de her topolojinin o anki root'u zorla öldürülür (enerji = 0; Simulation.kill_roots_at_s). Yük 0,5,
seed 11–40, 600 s (config varsayılanı; ısınma 60 s). Yöntemler:
- B1: sabit root kuralı (§5.12); ölümde aynı kuralla hemen yeni root, yollar hemen yeniden.
- NF-MTAR: root sağlığı tetikleyicisi AÇIK (§5.18-3): ölüm anında r* hemen seçilir.
- NF-MTAR-paper: aynı model, root sağlığı tetikleyicisi KAPALI (controller.triggers.root_health.enabled = false).
  §5.19 ölü root kuralı: ölü root yalnızca sonraki periyodik/trafik turunda fark edilir (π11: E 1 s, L 5 s, R 30 s)
  ve o turda min_dwell'den bağımsız değiştirilir; o ana kadar yollar YENİDEN HESAPLANMAZ, ölü düğüme yönelen paketler
  node_dead olarak düşer.

Topoloji başına ölçütler (paketler oluşturma zamanına göre; E5-lite ile aynı tanımlar):
- recovery_s: arızadan sonra (created ≥ 300 s) oluşturulan paketlerden ilk başarılı uçtan uca teslimin
  (teslim zamanı) 300 s'ye uzaklığı. "Arızadan sonra ilk başarılı teslim" (§5.19); arıza öncesi oluşturulup root'u
  çoktan geçmiş paketler kurtarmayı göstermediği için sayılmaz.
- switch_s: ölü root'un yerine yeni root seçilene kadar geçen süre (root değişim kaydı; B1 ve NF-MTAR'da 0).
- window_generated / window_lost / window_pdr: 300–330 s penceresinde oluşturulan paketler, kayıp sayısı ve PDR;
  window_lost_node_dead: penceredeki kayıplardan node_dead nedenli olanlar.
- pre_pdr: arıza öncesi 270–300 s PDR (başvuru).
İstatistik: topoloji × ölçüt hücresinde üç yöntem eşleştirilmiş (seed = blok): ikili fark [%95 GA], t ve Wilcoxon
p, Holm (hücre başına 3 karşılaştırma), d_z; Friedman. experiments/analysis/stats.py ile aynı tablo biçimi ve
tutarlılık kontrolü.

Çıktılar:
- results/tables/e5_runs.csv      yöntem × seed × topoloji satırları
- results/tables/e5_summary.csv   yöntem × topoloji ortalama ± %95 GA
- results/tables/e5_stats.csv     eşleştirilmiş istatistik
- results/tables/e5_timeline.csv  yöntem × seed × topoloji × 2 s'lik dilim (260–400 s): üretilen, teslim, PDR
- results/figures/e5_root_failure.png  dilim PDR'si (seed ortalaması), topoloji başına panel
Ara kayıt: her koşu bitince satırları e5_runs.partial.csv / e5_timeline.partial.csv'ye eklenir; yarıda kesilen koşu
aynı komutla kaldığı yerden devam eder (bitmiş (yöntem, seed) çiftleri atlanır). Bitince son dosyalar yazılır ve ara
dosyalar silinir. Koşu sonucu yalnızca (yöntem, seed)'e bağlıdır; işçi sayısı ve sıra sonucu değiştirmez.

Kullanım: python experiments/e5_full.py [--workers 7] [--seeds 11 ... 40] [--from-csv]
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"
FIGS = PROJECT_ROOT / "results" / "figures"
LOAD = 0.5
METHODS = {"B1": ("B1", {}), "NF-MTAR": ("NF-MTAR", {}),
           "NF-MTAR-paper": ("NF-MTAR", {"controller.triggers.root_health.enabled": False})}
TOPOLOGIES = ("E", "L", "R")
BIN_S, TL_START, TL_END = 2.0, 260.0, 400.0
METRICS = ("recovery_s", "switch_s", "window_pdr", "window_lost", "window_lost_node_dead")
PARTIAL_RUNS = TABLES / "e5_runs.partial.csv"
PARTIAL_TL = TABLES / "e5_timeline.partial.csv"


def _load(name: str):
    key = f"analysis_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PROJECT_ROOT / "experiments" / "analysis" / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def run_one(task: tuple[str, int]) -> tuple[list[dict], list[dict]]:
    from nfmtar.config import load_config
    from nfmtar.simulation import run_simulation

    label, seed = task
    method, extra = METHODS[label]
    cfg = load_config(overrides={"traffic.load_multiplier": LOAD, "router.relay_mode": "strict", **extra})
    t_fail = float(cfg.experiments["E5"]["failure_time_s"])
    w0, w1 = (float(v) for v in cfg.experiments["E5"]["window_s"])
    res = run_simulation(cfg, method, seed, kill_roots_at_s=t_fail)
    killed = {u for t, u in res.deaths if t == t_fail}
    rows, timeline = [], []
    edges = np.arange(TL_START, TL_END + BIN_S / 2, BIN_S)
    for topo in TOPOLOGIES:
        pk = [ps for ps in res.packets if ps.topology.value == topo]
        after = sorted(ps.end_s for ps in pk if ps.delivered and ps.packet.created_s >= t_fail)
        win = [ps for ps in pk if w0 <= ps.packet.created_s < w1]
        pre = [ps for ps in pk if t_fail - (w1 - w0) <= ps.packet.created_s < t_fail]
        change = next((rc for rc in res.root_changes if rc["topology"] == topo and rc["time_s"] >= t_fail
                       and rc["old"] in killed), None)
        rows.append({
            "method": label, "seed": seed, "topology": topo,
            "old_root": change["old"] if change else None, "new_root": change["new"] if change else None,
            "switch_s": (change["time_s"] - t_fail) if change else math.nan,
            "switch_trigger": change["trigger"] if change else "", "switch_rule": change["rule"] if change else "",
            "recovery_s": (after[0] - t_fail) if after else math.nan,
            "window_generated": len(win), "window_lost": sum(not ps.delivered for ps in win),
            "window_lost_node_dead": sum(ps.status == "node_dead" for ps in win),
            "window_pdr": sum(ps.delivered for ps in win) / len(win) if win else math.nan,
            "pre_pdr": sum(ps.delivered for ps in pre) / len(pre) if pre else math.nan,
            "root_changes_topology": sum(rc["topology"] == topo for rc in res.root_changes),
        })
        created = np.array([ps.packet.created_s for ps in pk])
        deliv = np.array([ps.delivered for ps in pk], dtype=bool)
        gen, _ = np.histogram(created, edges)
        dlv, _ = np.histogram(created[deliv], edges)
        for t0, g, d in zip(edges[:-1], gen, dlv):
            timeline.append({"method": label, "seed": seed, "topology": topo, "t_s": float(t0), "generated": int(g),
                             "delivered": int(d), "pdr": d / g if g else math.nan})
    return rows, timeline


def stats_table(df: pd.DataFrame) -> pd.DataFrame:
    st = _load("stats")
    rows = []
    for topo in TOPOLOGIES:
        for metric in METRICS:
            cell = df[df["topology"] == topo][["method", "seed", metric]].rename(columns={metric: "value"})
            base = {"experiment": "E5", "load_multiplier": LOAD, "relay_mode": "strict", "variant": "",
                    "class": topo, "metric": metric}
            rows += [{**base, **r} for r in st.analyze_cell(cell.dropna(subset=["value"]), list(METHODS))]
    table = st.apply_holm(pd.DataFrame(rows), "cell")
    st.check_consistency(table)
    return table


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    st = _load("stats")
    rows = []
    for (m, topo), g in df.groupby(["method", "topology"], sort=False):
        r = {"method": m, "topology": topo, "n_seeds": len(g)}
        for metric in (*METRICS, "window_generated", "pre_pdr"):
            ci = st.mean_ci(g[metric].to_numpy(float))
            r.update({metric: ci["mean"], f"{metric}_ci_lo": ci["ci_lo"], f"{metric}_ci_hi": ci["ci_hi"]})
        r["recovery_s_median"] = float(g["recovery_s"].median())
        r["recovery_s_max"] = float(g["recovery_s"].max())
        r["n_no_recovery"] = int(g["recovery_s"].isna().sum())
        rows.append(r)
    order = {m: i for i, m in enumerate(METHODS)}
    return pd.DataFrame(rows).sort_values(["topology", "method"], key=lambda s: s.map(order) if s.name == "method"
                                          else s).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(11, 41)))
    parser.add_argument("--from-csv", action="store_true", help="koşmadan, kayıtlı e5_runs/e5_timeline'dan tablolar")
    args = parser.parse_args(argv)
    TABLES.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        df = pd.read_csv(TABLES / "e5_runs.csv")
        tl = pd.read_csv(TABLES / "e5_timeline.csv")
    else:
        done: set[tuple[str, int]] = set()
        if PARTIAL_RUNS.exists() and PARTIAL_TL.exists():
            pr, pt = pd.read_csv(PARTIAL_RUNS), pd.read_csv(PARTIAL_TL)
            # bir (yöntem, seed) ancak iki ara dosyada da bütün topolojileriyle varsa bitmiş sayılır
            full_r = {k for k, g in pr.groupby(["method", "seed"]) if len(g) == len(TOPOLOGIES)}
            full_t = {k for k, g in pt.groupby(["method", "seed"]) if g["topology"].nunique() == len(TOPOLOGIES)}
            done = {(m, int(sd)) for m, sd in full_r & full_t}
            pr[pr.apply(lambda r: (r["method"], int(r["seed"])) in done, axis=1)].to_csv(PARTIAL_RUNS, index=False)
            pt[pt.apply(lambda r: (r["method"], int(r["seed"])) in done, axis=1)].to_csv(PARTIAL_TL, index=False)
        else:                                       # yalnızca biri varsa (iki ekleme arasında kesilmiş) baştan
            PARTIAL_RUNS.unlink(missing_ok=True)
            PARTIAL_TL.unlink(missing_ok=True)
        tasks = [(m, sd) for m in METHODS for sd in args.seeds if (m, sd) not in done]
        print(f"E5: {len(done)} runs already in {PARTIAL_RUNS.name}, {len(tasks)} to run on {args.workers} workers",
              flush=True)
        t0 = time.perf_counter()
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_one, t): t for t in tasks}
                for i, fut in enumerate(as_completed(futs), 1):
                    r, tl_rows = fut.result()
                    for path, data in ((PARTIAL_RUNS, r), (PARTIAL_TL, tl_rows)):
                        pd.DataFrame(data).to_csv(path, mode="a", header=not path.exists(), index=False,
                                                  float_format="%.6f")
                    print(f"[{i}/{len(tasks)}] {futs[fut]}: elapsed {time.perf_counter() - t0:.0f} s", flush=True)
        order = {m: i for i, m in enumerate(METHODS)}
        df, tl = pd.read_csv(PARTIAL_RUNS), pd.read_csv(PARTIAL_TL)
        keep = set(METHODS), set(args.seeds)
        df = df[df["method"].isin(keep[0]) & df["seed"].isin(keep[1])]
        tl = tl[tl["method"].isin(keep[0]) & tl["seed"].isin(keep[1])]
        df = df.sort_values(["method", "seed", "topology"], key=lambda s: s.map(order) if s.name == "method" else s)
        tl = tl.sort_values(["method", "seed", "topology", "t_s"],
                            key=lambda s: s.map(order) if s.name == "method" else s)
        df.to_csv(TABLES / "e5_runs.csv", index=False, float_format="%.6f")
        tl.to_csv(TABLES / "e5_timeline.csv", index=False, float_format="%.4f")
        PARTIAL_RUNS.unlink()
        PARTIAL_TL.unlink()
    summ = summary_table(df)
    summ.to_csv(TABLES / "e5_summary.csv", index=False, float_format="%.5f")
    stats = stats_table(df)
    stats.to_csv(TABLES / "e5_stats.csv", index=False)
    pl = _load("plots")
    pl.root_failure_timeline(tl, FIGS / "e5_root_failure.png", failure_s=300.0, window=(300.0, 330.0),
                             methods=list(METHODS))
    pd.set_option("display.width", 250)
    print(summ[["method", "topology", "n_seeds", "recovery_s", "recovery_s_median", "recovery_s_max", "switch_s",
                "window_pdr", "window_lost", "window_lost_node_dead", "pre_pdr", "n_no_recovery"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    pw = stats[stats["kind"] == "pairwise"]
    print(pw[["class", "metric", "method", "method_b", "n", "mean_diff", "ci_lo", "ci_hi", "p_w_holm", "d_z"]].to_string(
        index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"-> {TABLES / 'e5_summary.csv'}, e5_stats.csv, e5_runs.csv, e5_timeline.csv; {FIGS / 'e5_root_failure.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
