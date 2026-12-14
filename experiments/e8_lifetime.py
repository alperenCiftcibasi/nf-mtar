"""E8 — ağ ömrü (CLAUDE.md §5.19 E8, makale Tablo 4; §5.25: root döndürmenin anlam kazandığı tek deney).

Başlangıç enerjisi 0,5 J (config experiments.E8.initial_energy_J), yük 0,5, strict, seed 11–25, yöntemler B1, B2, B3,
NF-MTAR (NF-MTAR = results/models/nfmtar_main.json, ε = 0,2; config varsayılanları). Koşu HND'ye kadar (⌈N/2⌉. ölüm;
run_simulation(stop_at_hnd=True)): o anda üretim durur, drain_s sonra biter; üst sınır 3600 s (iz süresi). HND üst
sınırdan önce gelmezse hnd_s NaN (sansürlü) ve koşu 3600 s'de biter. Metrikler (PDR vb.) yalnızca durmadan önce
oluşan paketler üzerinden (ısınma 60 s hariç); FND / HND bütün koşudan.

Her koşu runs.csv'ye bir satır (experiment E8; metrics.runs_row + ek sütunlar):
- stopped_at_s (HND'de durma anı; yoksa NaN), hnd_reached, cap_s;
- ek betimleyici bağlantı ölçütleri (connectivity_timeline; CLAUDE.md'de tanımsız, ayrı sütunlar): hnd_functional_s
  (ölü + kopuk sensör sayısı ilk kez ⌈N/2⌉), connected_end, disconnected_alive_end, cutoff_s_<E|L|R>,
  last_delivery_s_<E|L|R>. Gerekçe: strict modda edge router çevresindeki düğümler ölünce topolojinin geri kalanı
  kopuyor; kopuk sensör iletmediği için enerji harcamıyor ve ölmüyor (boşta dinleme modellenmiyor, §5.5), HND üst
  sınırdan önce gelmeyebiliyor;
- root değişimi nedene göre: rc_trigger_<periodic|traffic|root_health|node_death>, rc_rule_<hysteresis|
  dead_or_no_edge_path|depletion|dead_root|static_reselect|no_candidate>; root_nodes_total (root görevi yapmış farklı
  düğüm sayısı, üç topoloji toplamı).
Root görevi yapmış düğümlerin enerji eğrileri: results/tables/e8_root_energy.csv (method, seed, topology, node, t_s,
energy_J, is_root; 10 s'de bir örnek, son örnek koşu sonunda; is_root = o anda o topolojinin root'u).
Özet ve karşılaştırma (runs.csv E8 satırlarından):
- results/tables/e8_summary.csv     yöntem başına ortalama ± %95 GA (FND, HND, PDR, teslim, root değişimi, ...)
- results/tables/e8_comparison.csv  NF-MTAR ve B3'ün B1 ve B2'ye karşı farkları (a − b) [%95 GA], t ve Wilcoxon p,
  Holm (stats.py hücre ailesi: ölçüt başına dört yöntemin altı çifti), d_z. Tam tablo make_all'un E8_stats.csv'si.
Şekiller make_all'da: e8_lifetime.png (runs.csv E8), e8_root_energy.png (e8_root_energy.csv).

Tek yazıcı: runs.csv'ye yalnızca ana süreç yazar (koşu bittikçe). Ara kayıt: eğri satırları önce
e8_root_energy.partial.csv'ye, sonra runs.csv satırı yazılır; yarıda kesilen koşu aynı komutla devam eder (runs.csv'de
olan run_id'ler atlanır, onlara ait olmayan eğri satırları atılır). Bitince e8_root_energy.csv yazılır, ara dosya silinir.

Kullanım: python -u experiments/e8_lifetime.py [--workers 4] [--seeds 11 ... 25] [--from-csv]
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

from nfmtar.config import load_config  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"
EXPERIMENT = "E8"
METHODS = ("B1", "B2", "B3", "NF-MTAR")
LOAD = 0.5
CAP_S = 3600.0
SAMPLE_S = 10.0
TRIGGERS = ("periodic", "traffic", "root_health", "node_death")
RULES = ("hysteresis", "dead_or_no_edge_path", "depletion", "dead_root", "static_reselect", "no_candidate")
PARTIAL_CURVES = TABLES / "e8_root_energy.partial.csv"
COMPARISONS = (("NF-MTAR", "B1"), ("NF-MTAR", "B2"), ("B3", "B1"), ("B3", "B2"))
SUMMARY_METRICS = ("fnd_s", "hnd_s", "stopped_at_s", "dead_nodes", "hnd_functional_s", "connected_end",
                   "disconnected_alive_end", "cutoff_s_E", "cutoff_s_L", "cutoff_s_R", "last_delivery_s_E",
                   "last_delivery_s_L", "last_delivery_s_R", "pdr_total", "pdr_critical", "pdr_regular",
                   "pdr_noncritical", "delivered_total", "generated_total", "phi", "energy_total_J",
                   "root_changes_total", "root_nodes_total", *[f"rc_trigger_{t}" for t in TRIGGERS],
                   *[f"rc_rule_{r}" for r in RULES])
COMPARE_METRICS = ("fnd_s", "hnd_s", "hnd_functional_s", "dead_nodes", "pdr_total", "pdr_critical", "pdr_regular", "pdr_noncritical",
                   "delivered_total", "root_changes_total")


def _stats():
    key = "analysis_stats"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PROJECT_ROOT / "experiments" / "analysis" / "stats.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def run_id(method: str, seed: int) -> str:
    """metrics.run_id ile aynı biçim (deney-yöntem-seed-yük-mod)."""
    return f"{EXPERIMENT}-{method}-s{seed}-l{LOAD:g}-strict"


def overrides(cfg_e8: dict) -> dict:
    return {"traffic.load_multiplier": LOAD, "router.relay_mode": "strict",
            "energy.initial_J": float(cfg_e8["initial_energy_J"]), "simulation.duration_s": CAP_S}


def root_timeline(result, topo: str) -> list[tuple[float, int | None]]:
    """(başlangıç zamanı, root) dizisi: ilk root 0'da, sonra root değişim kayıtları."""
    tl = [(0.0, result.initial_roots.get(topo))]
    tl += [(rc["time_s"], rc["new"]) for rc in result.root_changes if rc["topology"] == topo]
    return tl


def root_at(tl: list[tuple[float, int | None]], t: float) -> int | None:
    cur = None
    for t0, r in tl:
        if t0 <= t:
            cur = r
        else:
            break
    return cur


def connectivity_timeline(res) -> dict:
    """Ölüm zamanlarından, sonradan: her ölümden sonra canlı VE kendi topoloji alt çizgesinde edge router'a yolu olan
    sensör sayısı (strict, §5.9; bağlantı yalnızca ölümlerle değişir, simülasyona dokunmaz).

    Ek, betimleyici ölçütler (CLAUDE.md'de tanımsız; FND / HND §5.13 tanımıyla ayrı sütunlarda kalır):
    - hnd_functional_s: ölü + kopuk sensör sayısının ilk kez ⌈N/2⌉'ye ulaştığı an (kopuk sensör enerji harcamadığı
      için ölmez; HND'nin "işlevsel" karşılığı); ulaşılmazsa NaN;
    - connected_end, disconnected_alive_end: koşu sonunda canlı-bağlı ve canlı-kopuk sensör sayısı;
    - cutoff_s_<E|L|R>: topolojide canlı-bağlı sensörün kalmadığı an (NaN: hiç olmadı);
    - last_delivery_s_<E|L|R>: topolojinin son teslim edilen paketi (ısınma dahil bütün koşu)."""
    import networkx as nx

    from nfmtar.network.partition import induced_subgraph

    pn = res.pn
    part = pn.part
    half = math.ceil(len(pn.net.sensor_ids) / 2)
    subs = {t: induced_subgraph(pn.net, part.members[t], part.edge_router_ids[t]) for t in part.members}

    def connected(dead: set[int]) -> dict:
        out = {}
        for t, sub in subs.items():
            g = sub.subgraph([v for v in sub.nodes if v not in dead])
            out[t] = len(nx.node_connected_component(g, part.edge_router_ids[t]) - {part.edge_router_ids[t]})
        return out

    dead: set[int] = set()
    out = {"hnd_functional_s": math.nan, **{f"cutoff_s_{t.value}": math.nan for t in subs}}
    conn = connected(dead)
    for t_s, v in res.deaths:
        dead.add(v)
        conn = connected(dead)
        if math.isnan(out["hnd_functional_s"]) and len(pn.net.sensor_ids) - sum(conn.values()) >= half:
            out["hnd_functional_s"] = t_s
        for t, c in conn.items():
            if c == 0 and math.isnan(out[f"cutoff_s_{t.value}"]):
                out[f"cutoff_s_{t.value}"] = t_s
    out["connected_end"] = sum(conn.values())
    out["disconnected_alive_end"] = len(pn.net.sensor_ids) - len(dead) - sum(conn.values())
    for t in subs:
        ends = [p.end_s for p in res.packets if p.topology == t and p.status == "delivered"]
        out[f"last_delivery_s_{t.value}"] = max(ends) if ends else math.nan
    return out


def run_one(task: tuple[str, int]) -> tuple[dict, list[dict]]:
    from nfmtar.metrics import runs_row
    from nfmtar.simulation import run_simulation

    method, seed = task
    base = load_config()
    ov = overrides(base.experiments[EXPERIMENT])
    cfg = load_config(overrides=ov)
    res = run_simulation(cfg, method, seed, stop_at_hnd=True, energy_sample_s=SAMPLE_S)
    row = runs_row(res, EXPERIMENT)
    row["run_id"] = run_id(method, seed)
    row["variant"] = ""
    row["overrides"] = ";".join(f"{k}={v}" for k, v in sorted(ov.items()))
    row["stopped_at_s"] = res.stopped_at_s if res.stopped_at_s is not None else math.nan
    row["hnd_reached"] = res.stopped_at_s is not None
    row["cap_s"] = CAP_S
    row.update(connectivity_timeline(res))
    for t in TRIGGERS:
        row[f"rc_trigger_{t}"] = sum(rc["trigger"] == t for rc in res.root_changes)
    for r in RULES:
        row[f"rc_rule_{r}"] = sum(rc["rule"] == r for rc in res.root_changes)
    curves = []
    n_roots = 0
    for topo in ("E", "L", "R"):
        tl = root_timeline(res, topo)
        nodes = list(dict.fromkeys(r for _, r in tl if r is not None))
        n_roots += len(nodes)
        for t, energies in res.energy_samples:
            cur = root_at(tl, t)
            for v in nodes:
                curves.append({"method": method, "seed": seed, "topology": topo, "node": v, "t_s": t,
                               "energy_J": max(energies[v], 0.0), "is_root": cur == v})
    row["root_nodes_total"] = n_roots
    return row, curves


def summary_table(runs: pd.DataFrame) -> pd.DataFrame:
    st = _stats()
    rows = []
    for m in METHODS:
        g = runs[runs["method"] == m]
        r = {"method": m, "n_seeds": len(g), "n_hnd_reached": int(g["hnd_s"].notna().sum())}
        for metric in SUMMARY_METRICS:
            ci = st.mean_ci(g[metric].to_numpy(float))
            r.update({metric: ci["mean"], f"{metric}_ci_lo": ci["ci_lo"], f"{metric}_ci_hi": ci["ci_hi"]})
        rows.append(r)
    return pd.DataFrame(rows)


def comparison_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Ölçüt başına dört yöntemin eşleştirilmiş analizi (stats.analyze_cell + Holm hücre ailesi), sonra yalnızca
    COMPARISONS çiftleri, a − b yönünde (gerekirse işaret ve GA çevrilir)."""
    st = _stats()
    rows = []
    for metric in COMPARE_METRICS:
        cell = runs[["method", "seed", metric]].rename(columns={metric: "value"}).dropna(subset=["value"])
        base = {"experiment": EXPERIMENT, "load_multiplier": LOAD, "relay_mode": "strict", "variant": "",
                "class": "all", "metric": metric}
        rows += [{**base, **r} for r in st.analyze_cell(cell, list(METHODS))]
    table = st.apply_holm(pd.DataFrame(rows), "cell")
    st.check_consistency(table)
    pw = table[table["kind"] == "pairwise"]
    out = []
    for metric in COMPARE_METRICS:
        for a, b in COMPARISONS:
            sub = pw[pw["metric"] == metric]
            hit = sub[(sub["method"] == a) & (sub["method_b"] == b)]
            sign = 1.0
            if hit.empty:
                hit, sign = sub[(sub["method"] == b) & (sub["method_b"] == a)], -1.0
            if hit.empty:
                continue
            r = hit.iloc[0]
            lo, hi = sign * r["ci_lo"], sign * r["ci_hi"]
            out.append({"metric": metric, "comparison": f"{a} - {b}", "n": int(r["n"]),
                        "mean_a": r["mean_a"] if sign > 0 else r["mean_b"],
                        "mean_b": r["mean_b"] if sign > 0 else r["mean_a"],
                        "mean_diff": sign * r["mean_diff"], "ci_lo": min(lo, hi), "ci_hi": max(lo, hi),
                        "p_t_holm": r["p_t_holm"], "p_w_holm": r["p_w_holm"], "d_z": sign * r["d_z"]})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(11, 26)))
    parser.add_argument("--from-csv", action="store_true", help="koşmadan, runs.csv E8 satırlarından tablolar")
    args = parser.parse_args(argv)
    from nfmtar.metrics import append_runs_row

    cfg = load_config()
    out = PROJECT_ROOT / cfg.run.runs_table
    TABLES.mkdir(parents=True, exist_ok=True)
    wanted = {run_id(m, s): (m, s) for m in METHODS for s in args.seeds}
    if not args.from_csv:
        done = set(pd.read_csv(out, usecols=["run_id"])["run_id"].astype(str)) & set(wanted) if out.exists() else set()
        if PARTIAL_CURVES.exists():                          # yalnızca runs.csv'ye yazılmış koşuların eğrileri kalır
            pc = pd.read_csv(PARTIAL_CURVES)
            keep = pc.apply(lambda r: run_id(r["method"], int(r["seed"])) in done, axis=1)
            pc[keep].to_csv(PARTIAL_CURVES, index=False)
        tasks = [wanted[r] for r in wanted if r not in done]
        print(f"E8: {len(done)} runs already in runs.csv, {len(tasks)} to run on {args.workers} workers", flush=True)
        t0 = time.perf_counter()
        if tasks:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_one, t): t for t in tasks}
                for i, fut in enumerate(as_completed(futs), 1):
                    row, curves = fut.result()
                    pd.DataFrame(curves).to_csv(PARTIAL_CURVES, mode="a", header=not PARTIAL_CURVES.exists(),
                                                index=False, float_format="%.6f")
                    append_runs_row(row, out)
                    print(f"[{i}/{len(tasks)}] {row['run_id']}: FND {row['fnd_s']:.0f} s, HND {row['hnd_s']:.0f} s, "
                          f"PDR {row['pdr_total']:.3f}, root changes {row['root_changes_total']}, "
                          f"wall {row['wall_clock_s']:.0f} s, elapsed {time.perf_counter() - t0:.0f} s", flush=True)
        if PARTIAL_CURVES.exists():                          # yoksa bütün koşular önceden bitmiş, tablo yazılmış
            curves = pd.read_csv(PARTIAL_CURVES)
            final = TABLES / "e8_root_energy.csv"
            if final.exists():                               # önceki tamamlanmış turun eğrileri korunur
                curves = pd.concat([pd.read_csv(final), curves], ignore_index=True)
                curves = curves.drop_duplicates(["method", "seed", "topology", "node", "t_s"], keep="last")
            order = {m: i for i, m in enumerate(METHODS)}
            curves = curves.sort_values(["method", "seed", "topology", "node", "t_s"],
                                        key=lambda s: s.map(order) if s.name == "method" else s)
            curves.to_csv(final, index=False, float_format="%.6f")
            PARTIAL_CURVES.unlink()
    runs = pd.read_csv(out, low_memory=False)
    runs = runs[(runs["experiment"] == EXPERIMENT) & runs["run_id"].isin(set(wanted))]
    summ = summary_table(runs)
    summ.to_csv(TABLES / "e8_summary.csv", index=False, float_format="%.5f")
    comp = comparison_table(runs)
    comp.to_csv(TABLES / "e8_comparison.csv", index=False, float_format="%.5g")
    pd.set_option("display.width", 250)
    print(summ[["method", "n_seeds", "n_hnd_reached", "fnd_s", "hnd_s", "hnd_functional_s", "dead_nodes",
                "disconnected_alive_end", "pdr_total", "delivered_total", "root_changes_total", "root_nodes_total"]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(comp.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print(f"-> {TABLES / 'e8_summary.csv'}, e8_comparison.csv, e8_root_energy.csv; runs.csv experiment E8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
