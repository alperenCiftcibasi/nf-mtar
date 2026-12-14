"""K3 — girdi ablasyonu (CLAUDE.md §5.20 destekleyici katkı): NF-MTAR ana modelinde her girdi sırayla "don't care".

Varyantlar: full (results/models/nfmtar_main.json) ve dc_x1 … dc_x5: o girdinin bütün üyelikleri 1
(engine.fuzzy.dont_care_input: kural tablosunun sütunu DONT_CARE; c, σ, y aynı). Ablasyon modelleri
results/models/k3/nfmtar_main_dc_<girdi>.json olarak yazılır ve ağ koşularında engine.trained_model ile verilir.

1. Çevrimdışı: data/e9_rich.npz test seed'leri (118–120; E9 ile aynı ayrım) üzerinde pişmanlık, Spearman, yakın-en-iyi
   oranı (§5.22; ANA ölçütler pişmanlık ve Spearman), top-1, MSE. Ayrıca B3 (uzman) başvuru satırı.
2. Ağ: yük 0,5 × seed 11–20 × 6 varyant, 600 s (E1 ile aynı ayarlar; full varyantı E1'in NF-MTAR koşusuyla aynı
   yapılandırma, belirlenimcilik gereği aynı sonucu verir). runs.csv'ye experiment = K3, variant = dont_care=<girdi>
   satırları (kaldığı yerden devam eder).
3. İstatistik: her ablasyon full'a karşı eşleştirilmiş (seed = blok; fark = ablasyon − full): fark ortalaması, %95 GA,
   t ve Wilcoxon p, Holm (hücre başına 5 karşılaştırma), d_z; 6 varyant üzerinde Friedman. stats.py'nin tutarlılık
   kontrolünden geçer.

Çıktılar:
- results/tables/k3_ablation.csv        varyant başına: çevrimdışı ölçütler ve full'a farkları; ağ ortalamaları
                                        (Φ, PDR, sınıf PDR'si ve gecikmesi, root değişimi) ve Φ farkı [%95 GA], Holm p, d_z
- results/tables/k3_ablation_stats.csv  bütün ağ ölçütleri için ayrıntılı eşleştirilmiş istatistik

Kullanım: python experiments/k3_ablation.py [--workers 7] [--seeds 11 ... 20] [--skip-network]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "experiments"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nfmtar.config import load_config  # noqa: E402
from nfmtar.engine.base import FEATURE_NAMES  # noqa: E402
from nfmtar.engine.fuzzy import FuzzyEngine, FuzzyParams, FuzzySpec, dont_care_input  # noqa: E402

TABLES = PROJECT_ROOT / "results" / "tables"
MAIN = "results/models/nfmtar_main.json"
DATA = PROJECT_ROOT / "data" / "e9_rich.npz"
LOAD = 0.5
EXPERIMENT = "K3"
EVAL_CHUNK = 5_000
CLASSES = ("critical", "regular", "noncritical")
NET_METRICS = ["phi", "pdr_total", "root_changes_total", "energy_total_J"] + \
    [f"{m}_{c}" for m in ("pdr", "lat_mean_ms", "phi") for c in CLASSES]


def _stats():
    key = "analysis_stats"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, PROJECT_ROOT / "experiments" / "analysis" / "stats.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[key] = mod
        spec.loader.exec_module(mod)
    return sys.modules[key]


def variant_models() -> dict[str, str]:
    """{varyant: model yolu (proje köküne göre)}; ablasyon modellerini yazar."""
    p = FuzzyParams.load_json(PROJECT_ROOT / MAIN)
    out = {"full": MAIN}
    for i, name in enumerate(FEATURE_NAMES):
        rel = f"results/models/k3/nfmtar_main_dc_{name}.json"
        dont_care_input(p, i).save_json(PROJECT_ROOT / rel)
        out[f"dc_{name}"] = rel
    return out


def offline(models: dict[str, str]) -> pd.DataFrame:
    from nfmtar.engine.trainer import evaluate

    cfg = load_config()
    spec = FuzzySpec.from_config(cfg)
    margin = float(cfg.training["near_best_margin"])
    d = np.load(DATA)
    te = d["split"] == 2
    X, y, grp = d["X"][te], d["y"][te], d["group"][te]
    rows = []
    for name, path in {"B3": None, **models}.items():
        p = FuzzyParams.expert(spec) if path is None else FuzzyParams.load_json(PROJECT_ROOT / path)
        f = FuzzyEngine(spec, p).predict_f(X, EVAL_CHUNK)
        rows.append({"variant": name, **{f"test_{k}": v for k, v in evaluate(f, y, grp, margin).items()}})
        print(f"offline {name}: regret {rows[-1]['test_regret']:.4f}, spearman {rows[-1]['test_spearman']:.4f}",
              flush=True)
    df = pd.DataFrame(rows)
    full = df.set_index("variant").loc["full"]
    for k in ("regret", "spearman", "near_best", "top1", "mse"):
        df[f"d_test_{k}"] = df[f"test_{k}"] - full[f"test_{k}"]
    df["n_test_groups"] = int(np.unique(grp).size)
    return df


def network(models: dict[str, str], seeds: list[int], workers: int) -> None:
    import run_batch
    from nfmtar.metrics import append_runs_row

    cfg = load_config()
    out = PROJECT_ROOT / cfg.run.runs_table
    done = set(pd.read_csv(out, usecols=["run_id"])["run_id"].astype(str)) if out.exists() else set()
    tasks = []
    for name, path in models.items():
        variant = {"dont_care": name.removeprefix("dc_") if name != "full" else "none"}
        for seed in seeds:
            rid = run_batch.task_run_id(EXPERIMENT, "NF-MTAR", seed, LOAD, "strict", variant)
            if rid in done:
                continue
            tasks.append({"config": str(PROJECT_ROOT / "configs" / "default.yaml"), "experiment": EXPERIMENT,
                          "method": "NF-MTAR", "seed": seed, "variant": variant, "run_id": rid, "packet_log": None,
                          "overrides": {"traffic.load_multiplier": LOAD, "router.relay_mode": "strict",
                                        "simulation.duration_s": 600.0, "engine.trained_model": path}})
    print(f"K3 network: {len(tasks)} runs to do on {workers} workers", flush=True)
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=max(1, min(workers, len(tasks) or 1))) as pool:
        futs = {pool.submit(run_batch.run_task, t): t for t in tasks}
        for i, fut in enumerate(as_completed(futs), 1):
            row = fut.result()
            append_runs_row(row, out)
            print(f"[{i}/{len(tasks)}] {row['run_id']}: phi {row['phi']:.3f}, elapsed {time.perf_counter() - t0:.0f} s",
                  flush=True)


def network_stats(runs: pd.DataFrame) -> pd.DataFrame:
    """Her ablasyon full'a karşı eşleştirilmiş; stats.py biçimi (method = ablasyon, method_b = full)."""
    st = _stats()
    runs = runs.assign(label=runs["variant"].str.removeprefix("dont_care=").map(
        lambda v: "full" if v == "none" else f"dc_{v}"))
    labels = ["full", *[f"dc_{n}" for n in FEATURE_NAMES]]
    rows = []
    for metric in NET_METRICS:
        cls, base = ("all", metric)
        for c in CLASSES:
            if metric.endswith(f"_{c}"):
                cls, base = c, metric.removesuffix(f"_{c}")
        wide = runs.pivot(index="seed", columns="label", values=metric).astype(float)
        cell = {"experiment": EXPERIMENT, "load_multiplier": LOAD, "relay_mode": "strict", "variant": "",
                "class": cls, "metric": base}
        for lab in labels:
            rows.append({**cell, "kind": "descriptive", "method": lab, **st.mean_ci(wide[lab].to_numpy())})
        for lab in labels[1:]:
            rows.append({**cell, "kind": "pairwise", "method": lab, "method_b": "full",
                         **st.paired_compare(wide[lab].to_numpy(), wide["full"].to_numpy())})
        fr = st.friedman(wide[labels].dropna().to_numpy())
        rows.append({**cell, "kind": "friedman", "method": ",".join(labels), "n": fr["n"], "k": fr["k"],
                     "chi2": fr["chi2"], "p": fr["p"]})
    table = st.apply_holm(pd.DataFrame(rows), "cell")
    st.check_consistency(table)
    return table


def summary(off: pd.DataFrame, runs: pd.DataFrame | None, stats: pd.DataFrame | None) -> pd.DataFrame:
    out = off.copy()
    if runs is None:
        return out
    label = runs["variant"].str.removeprefix("dont_care=").map(lambda v: "full" if v == "none" else f"dc_{v}")
    means = runs.assign(variant=label).groupby("variant")[NET_METRICS].mean().add_prefix("net_")
    means["net_n_seeds"] = runs.assign(variant=label).groupby("variant").size()
    out = out.merge(means, left_on="variant", right_index=True, how="left")
    pw = stats[(stats["kind"] == "pairwise")]
    for metric, cls in (("phi", "all"), ("pdr", "critical"), ("pdr", "regular"), ("pdr", "noncritical"),
                        ("root_changes_total", "all")):
        sub = pw[(pw["metric"] == metric) & (pw["class"] == cls)].set_index("method")
        tag = metric if cls == "all" else f"{metric}_{cls}"
        for col in ("mean_diff", "ci_lo", "ci_hi", "p_w_holm", "p_t_holm", "d_z"):
            out[f"net_d_{tag}_{col}" if col != "mean_diff" else f"net_d_{tag}"] = out["variant"].map(sub[col])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(11, 21)))
    parser.add_argument("--skip-network", action="store_true")
    args = parser.parse_args(argv)
    models = variant_models()
    off = offline(models)
    runs = stats = None
    if not args.skip_network:
        network(models, args.seeds, args.workers)
        cfg = load_config()
        all_runs = pd.read_csv(PROJECT_ROOT / cfg.run.runs_table, low_memory=False)
        runs = all_runs[(all_runs["experiment"] == EXPERIMENT) & all_runs["seed"].isin(args.seeds)]
        stats = network_stats(runs)
        stats.to_csv(TABLES / "k3_ablation_stats.csv", index=False)
    table = summary(off, runs, stats)
    table.to_csv(TABLES / "k3_ablation.csv", index=False, float_format="%.5f")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    cols = ["variant", "test_regret", "test_spearman", "test_near_best", "d_test_regret", "d_test_spearman"]
    if runs is not None:
        cols += ["net_phi", "net_d_phi", "net_d_phi_ci_lo", "net_d_phi_ci_hi", "net_d_phi_p_w_holm", "net_d_phi_d_z",
                 "net_root_changes_total"]
    print(table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"-> {TABLES / 'k3_ablation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
