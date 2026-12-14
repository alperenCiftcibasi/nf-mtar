"""Tam E9 — özgün katkı K1 (CLAUDE.md §5.20, §5.22): yorumlanabilirliği koruyan eğitim, tam ızgara.

Veri: data/e9_rich.npz (experiments/build_training_data.py; seed 101–120, 14 eğitim / 3 doğrulama / 3 test, seed bazlı;
x2 = radyo meşguliyeti). Eğitim 200k satırlık sabit, grup bazlı alt örnekle (bütün koşullarda aynı; §5.22); doğrulama
ve test tam küme, parça parça değerlendirilir (bellek sınırı).

Koşullar (§5.22): reg_mode ∈ {none, zero_l2, anchored, anchored+cov}; λ ∈ {1e-3, 3e-3, 1e-2, 3e-2, 1e-1} (none tek
koşul, λ = 0); her koşul 3 tekrar (mini yığın karıştırma seed'i 0, 1, 2); ayrıca B3 (eğitimsiz uzman).
Optimizasyon e9_lambda.py ile aynı: Adam lr 0,01, mini yığın 4096, en çok 150 epoch, doğrulama MSE'sinde sabır 20.

Ölçütler (§5.22): ANA pişmanlık ve Spearman; yardımcı top-1 ve yakın-en-iyi oranı (seçilen ≥ en iyi − 0,05), MSE;
§5.20 yorumlanabilirlik ölçütleri. Doğrulama ve test için ayrı ayrı.
Seçim kuralı (önceden sabit): her mod için λ = ortalama doğrulama pişmanlığı en küçük olan. NF-MTAR ana modeli =
anchored+cov'un seçilen λ'sındaki, doğrulama pişmanlığı en küçük tekrar -> results/models/nfmtar_main.json.
Seçime test sonuçları girmez; anchored (cov'suz) daha iyi çıksa da ana model anchored+cov'dan alınır.
K1 ana ölçümü: anchored+cov − anchored farkı (pişmanlık ve kapsama), seçilen λ'larda ve aynı λ'da eşleştirilmiş.

Çıktılar:
- results/tables/e9_full_grid.csv      bütün ızgara, tekrar ortalaması ± std (val_* ve test_*)
- results/tables/e9_full_reps.csv      her eğitim tekrarı ayrı
- results/tables/e9_full_selected.csv  seçilen λ'ların test sonuçları + B3
- results/tables/e9_full_k1_cov_vs_anchored.csv  anchored+cov ve anchored yan yana, fark (cov − anchored) ± eşleştirilmiş std
- results/figures/e9_pareto.png        x: yorumlanabilirlik ihlali (monotonluk ihlali + sıra bozulması), y: test pişmanlığı
- results/figures/e9_terms_<girdi>.png uzman vs seçilen modların terim şekilleri (girdi başına)
- results/models/e9_full/<mod>_<λ>_r<tekrar>.json, results/models/nfmtar_main.json

Kayıp terim sayısı (§5.23, 6. yorumlanabilirlik ölçütü) ve baskınlık uyumu (§5.25, 7. ölçüt: terim baskınlık
bölgesinin uzmanınkiyle IoU'su, ortalama) sonradan eklendi: --from-csv, reps tablosunda yoksa bunları kayıtlı model
dosyalarından (results/models/e9_full/*.json; B3 = uzman) çevrimdışı hesaplar, yeniden eğitim yapmaz.

anchored+cov+bounds (§5.24, K1 ablasyonu): anchored+cov + uç terim merkezleri 0 ve 1'e sabit, iç merkezler sıralı
(trainer). Ağ deneylerinden sonra yalnızca bu mod eğitilir (--modes anchored+cov+bounds --append): yeni satırlar
e9_full_reps.csv'ye eklenir, grid / selected / K1 tabloları ve şekiller bütün modlarla yeniden yazılır. Seçim kuralı
aynı (doğrulama pişmanlığı). NF-MTAR ana modeli DEĞİŞMEZ: yalnızca anchored+cov'dan alınır (o modun tekrarları
değişmediği için aynı dosya). Ek K1 tablosu: e9_full_k1_bounds_vs_cov.csv (anchored+cov+bounds − anchored+cov).

consequent-only (§5.25): c ve σ uzman değerlerinde sabit, yalnızca y_k öğrenilir (anchored L2); λ ∈ {1e-3, 1e-2,
1e-1}, 3 tekrar, aynı veri ve seçim kuralı (--modes consequent-only --append). MF ölçütleri tanım gereği uzman
değerinde; terim şekli çizimlerine girmez. Ek tablo: e9_full_k1_conseq_vs_anchored.csv (consequent-only − anchored):
öğrenme kazancının ne kadarının sonuçlardan, ne kadarının üyelik fonksiyonlarından geldiği.

Kullanım: python experiments/e9_full.py [--workers 6] [--reps 3] [--epochs 150] [--patience 20]
          python experiments/e9_full.py --modes anchored+cov+bounds --append --workers 5
          python experiments/e9_full.py --from-csv   (eğitmeden, kayıtlı e9_full_reps.csv'den tablolar ve şekiller)
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA = PROJECT_ROOT / "data" / "e9_rich.npz"
TABLES = PROJECT_ROOT / "results" / "tables"
FIGS = PROJECT_ROOT / "results" / "figures"
MODELS = PROJECT_ROOT / "results" / "models"
MODES = ("none", "zero_l2", "anchored", "anchored+cov", "anchored+cov+bounds", "consequent-only")
LAMBDA_MODES = ("anchored+cov", "anchored", "zero_l2", "anchored+cov+bounds", "consequent-only")  # λ ızgaralı modlar
LAMBDAS = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
MODE_LAMBDAS = {"consequent-only": (1e-3, 1e-2, 1e-1)}                  # §5.25; diğer modlar LAMBDAS
FIXED_MF_MODES = ("consequent-only",)                                   # MF'ler uzmanla aynı: terim şekli çizilmez
EVAL_CHUNK = 5_000


def model_path(mode: str, lam: float, rep: int) -> Path:
    return MODELS / "e9_full" / f"{mode.replace('+', '_')}_{lam:g}_r{rep}.json"


def train_subsample(grp: np.ndarray, tr: np.ndarray, max_rows: int) -> np.ndarray:
    """Eğitim kümesinden grup bazında sabit alt örnek (rng 0; e9_lambda.py ile aynı kural)."""
    if not max_rows or tr.sum() <= max_rows:
        return tr
    groups = np.unique(grp[tr])
    keep = np.random.default_rng(0).choice(groups, size=int(len(groups) * max_rows / tr.sum()), replace=False)
    return tr & np.isin(grp, keep)


def run_one(task: tuple) -> dict:
    import torch

    torch.set_num_threads(1)
    from nfmtar.config import load_config
    from nfmtar.engine.fuzzy import FuzzyEngine, FuzzyParams, FuzzySpec
    from nfmtar.engine.interpretability import interpretability_report
    from nfmtar.engine.trainer import evaluate, train

    mode, lam, rep, epochs, patience, batch, max_train, data = task
    cfg = load_config()
    spec = FuzzySpec.from_config(cfg)
    margin = float(cfg.training["near_best_margin"])                 # §5.22 yakın-en-iyi
    d = np.load(data)
    X, y, grp, split = d["X"], d["y"], d["group"], d["split"]
    tr, va, te = (split == k for k in (0, 1, 2))
    tr = train_subsample(grp, tr, max_train)
    if mode == "B3":
        p, ep, path = FuzzyParams.expert(spec), 0, ""
    else:
        cov = cfg.training["loss"]["coverage"]
        res = train(spec, X[tr], y[tr], X[va], y[va], reg_mode=mode, lam=lam, max_epochs=epochs, patience=patience,
                    seed=rep, batch_size=batch, eval_chunk=EVAL_CHUNK, gamma_cov=float(cov["gamma_cov"]),
                    cov_eps=float(cov["epsilon"]), cov_grid=int(cov["grid_points"]))
        p, ep = res.params, res.epochs
        path = model_path(mode, lam, rep)
        path.parent.mkdir(parents=True, exist_ok=True)
        p.save_json(path)
    eng = FuzzyEngine(spec, p)
    row = {"condition": mode, "lambda": lam, "rep": rep, "best_epoch": ep, "n_train": int(tr.sum()),
           "model": str(path.relative_to(PROJECT_ROOT)).replace("\\", "/") if path else ""}
    for name, m in (("val", va), ("test", te)):
        f = eng.predict_f(X[m], EVAL_CHUNK)
        row.update({f"{name}_{k}": v for k, v in evaluate(f, y[m], grp[m], margin).items()})
    row.update(interpretability_report(spec, p))
    print(f"{mode} lam={lam:g} rep={rep}: epoch {ep}, val regret {row['val_regret']:.4f}, "
          f"test regret {row['test_regret']:.4f}", flush=True)
    return row


PRIMARY = ["test_regret", "test_spearman"]
SECONDARY = ["test_near_best", "test_top1", "test_mse"]
LOST = ["lost_terms", "lost_terms_x1", "lost_terms_x2", "lost_terms_x3", "lost_terms_x4", "lost_terms_x5"]
DOM = ["dominance_agreement", "dominance_agreement_x1", "dominance_agreement_x2", "dominance_agreement_x3",
       "dominance_agreement_x4", "dominance_agreement_x5"]
OFFLINE = [*LOST, *DOM]                       # sonradan eklenen, kayıtlı modellerden hesaplanabilen ölçütler
INTERP = ["coverage_min", *OFFLINE, "order_violations", "monotonicity_violation", "distinguishability_max", "dev_c",
          "dev_sigma", "dev_y"]


def add_offline_metrics(raw: pd.DataFrame) -> pd.DataFrame:
    """§5.23 kayıp terim ve §5.25 baskınlık uyumu sütunlarını kayıtlı modellerden hesapla (B3 = uzman); yeniden eğitim
    yok. Sütunlar coverage_min'in hemen arkasına (OFFLINE sırasıyla) yazılır; varsa yeniden hesaplanır."""
    from nfmtar.config import load_config
    from nfmtar.engine.fuzzy import FuzzyParams, FuzzySpec
    from nfmtar.engine.interpretability import dominance_agreement, lost_terms

    spec = FuzzySpec.from_config(load_config())
    expert = FuzzyParams.expert(spec)
    rows = []
    for _, r in raw.iterrows():
        model = r["model"] if isinstance(r["model"], str) else ""
        p = FuzzyParams.load_json(PROJECT_ROOT / model) if model else expert
        rows.append({**lost_terms(p), **dominance_agreement(p, expert)})
    out = raw.drop(columns=[c for c in OFFLINE if c in raw.columns])
    extra = pd.DataFrame(rows, index=raw.index)[OFFLINE]
    at = list(out.columns).index("coverage_min") + 1
    return pd.concat([out.iloc[:, :at], extra, out.iloc[:, at:]], axis=1)


def aggregate(raw: pd.DataFrame) -> pd.DataFrame:
    num = [c for c in raw.columns if c not in ("condition", "lambda", "rep", "model")]
    g = raw.groupby(["condition", "lambda"], sort=False)
    out = g[num].mean().join(g[num].std().add_suffix("_std")).reset_index()
    out.insert(2, "n_reps", g.size().values)
    return out


def select(grid: pd.DataFrame) -> pd.DataFrame:
    """Önceden sabit kural: her mod için ortalama doğrulama pişmanlığı en küçük λ (§5.22); B3 olduğu gibi."""
    rows = [grid[grid["condition"] == "B3"]]
    for mode in MODES:
        sub = grid[grid["condition"] == mode]
        if sub.empty:                                    # henüz eğitilmemiş mod (ör. §5.24 bounds, ağdan önce)
            continue
        rows.append(sub.loc[[sub["val_regret"].idxmin()]])
    sel = pd.concat(rows, ignore_index=True)
    cols = ["condition", "lambda", "n_reps"]
    for c in [*PRIMARY, *SECONDARY, "val_regret", "val_spearman"]:
        cols += [c, f"{c}_std"]
    cols += [*INTERP, "best_epoch"]
    return sel[cols]


K1_METRICS = ["test_regret", "val_regret", "test_spearman", "test_near_best", "coverage_min", "lost_terms",
              "dominance_agreement", "monotonicity_violation"]


def k1_comparison(raw: pd.DataFrame, sel: pd.DataFrame, mode_a: str = "anchored+cov",
                  mode_b: str = "anchored") -> pd.DataFrame:
    """K1 ana ölçümü (§5.20, §5.22): anchored+cov ile anchored yan yana, fark = anchored+cov − anchored.

    İlk satır: her mod KENDİ seçilen λ'sında (doğrulama pişmanlığıyla seçilmiş; test sonuçları seçime girmez).
    Sonraki satırlar: aynı λ'da eşleştirilmiş karşılaştırma (iki modda da bulunan λ'lar). Tekrarlar tekrar indeksiyle
    eşleştirilir (aynı başlangıç seed'i, aynı veri); d_<ölçüt>_std eşleştirilmiş farkların std'si.
    """
    sa, sb = ("cov", "anchored") if (mode_a, mode_b) == ("anchored+cov", "anchored") else ("a", "b")

    def paired(lam_cov: float, lam_anc: float, label: str) -> dict:
        a = raw[(raw["condition"] == mode_a) & np.isclose(raw["lambda"], lam_cov)].set_index("rep")
        b = raw[(raw["condition"] == mode_b) & np.isclose(raw["lambda"], lam_anc)].set_index("rep")
        reps = a.index.intersection(b.index)
        row = {"comparison": label, "mode_a": mode_a, "mode_b": mode_b, f"lambda_{sa}": lam_cov,
               f"lambda_{sb}": lam_anc, "n_pairs": len(reps)}
        for m in K1_METRICS:
            d = a.loc[reps, m] - b.loc[reps, m]
            row.update({f"{m}_{sa}": a.loc[reps, m].mean(), f"{m}_{sb}": b.loc[reps, m].mean(),
                        f"d_{m}": d.mean(), f"d_{m}_std": d.std()})
        return row

    lam = {m: float(sel.loc[sel["condition"] == m, "lambda"].iloc[0]) for m in (mode_a, mode_b)}
    rows = [paired(lam[mode_a], lam[mode_b], "selected_lambda_each")]
    common = [l for l in LAMBDAS if all(np.isclose(raw.loc[raw["condition"] == m, "lambda"], l).any()
                                        for m in (mode_a, mode_b))]
    rows += [paired(l, l, "same_lambda") for l in common]
    return pd.DataFrame(rows)


def plots(grid: pd.DataFrame, sel: pd.DataFrame, best_models: dict[str, Path]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from nfmtar.config import load_config
    from nfmtar.engine.base import FEATURE_LABELS, FEATURE_NAMES
    from nfmtar.engine.fuzzy import TERM_LABELS, FuzzyParams, FuzzySpec, gaussian_mf

    colors = {"B3": "#9e9e9e", "none": "#55a868", "zero_l2": "#c44e52", "anchored": "#4c72b0",
              "anchored+cov": "#8172b2", "anchored+cov+bounds": "#dd8452", "consequent-only": "#937860"}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, r in grid.iterrows():
        x = r["monotonicity_violation"] + r["order_violations"]
        chosen = ((sel["condition"] == r["condition"]) & np.isclose(sel["lambda"], r["lambda"])).any()
        ax.scatter(x, r["test_regret"], color=colors[r["condition"]], s=70 if chosen else 22,
                   edgecolor="black" if chosen else "none", zorder=3 if chosen else 2)
        if chosen:
            label = r["condition"] if r["condition"] in ("B3", "none") else f"{r['condition']} λ={r['lambda']:g}"
            # the anchored+cov point lies just below the bounds point: put its label below so the two do not overlap
            offset = (5, -10) if r["condition"] == "anchored+cov" else (5, 4)
            ax.annotate(label, (x, r["test_regret"]), fontsize=7, xytext=offset, textcoords="offset points")
    for m, c in colors.items():
        ax.scatter([], [], color=c, label=m)
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlabel("interpretability violation (monotonicity violation + term-order violations)")
    ax.set_ylabel("test regret (oracle best − oracle chosen)")
    ax.set_title("E9: regret vs interpretability (mean of 3 reps; outlined = selected λ)", fontsize=10)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "e9_pareto.png", dpi=150)
    plt.close(fig)

    spec = FuzzySpec.from_config(load_config())
    params = {"B3 (expert)": FuzzyParams.expert(spec)}
    for mode, path in best_models.items():
        if mode not in FIXED_MF_MODES:
            params[f"{mode}"] = FuzzyParams.load_json(path)
    xs = np.linspace(0, 1, 400)
    for i, name in enumerate(FEATURE_NAMES):
        fig, axes = plt.subplots(1, len(params), figsize=(3.2 * len(params), 2.8), sharey=True)
        for ax, (title, p) in zip(axes, params.items()):
            for j, label in enumerate(TERM_LABELS[spec.n_terms[i]]):
                ax.plot(xs, gaussian_mf(xs, p.centers[i][j], p.sigmas[i][j]), label=label)
            ax.axhline(0.5, color="black", lw=0.6, ls=":")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel(f"{name} ({FEATURE_LABELS[name]})", fontsize=8)
            ax.grid(alpha=0.3)
        axes[0].set_ylabel("membership")
        axes[-1].legend(fontsize=6)
        fig.suptitle(f"{name}: expert vs selected trained models (dotted: coverage threshold 0.5)", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIGS / f"e9_terms_{name}.png", dpi=150)
        plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--max-train-rows", type=int, default=200_000)
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--from-csv", action="store_true",
                        help="eğitmeden, kayıtlı e9_full_reps.csv'den tabloları, seçimi ve şekilleri yeniden üret")
    parser.add_argument("--modes", nargs="+", default=None, choices=[*MODES, "B3"],
                        help="yalnızca bu modları eğit (varsayılan: hepsi + B3)")
    parser.add_argument("--append", action="store_true",
                        help="yeni tekrarları mevcut e9_full_reps.csv'ye ekle (aynı mod satırlarının yerine)")
    args = parser.parse_args(argv)
    TABLES.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        raw = pd.read_csv(TABLES / "e9_full_reps.csv")
        if any(c not in raw.columns for c in OFFLINE):               # §5.23, §5.25: sonradan eklenen ölçütler
            raw = add_offline_metrics(raw)
            raw.to_csv(TABLES / "e9_full_reps.csv", index=False, float_format="%.5f")
    else:
        common = (args.epochs, args.patience, args.batch, args.max_train_rows, args.data)
        modes = args.modes or [*MODES, "B3"]
        tasks = [(m, lam, r, *common) for m in LAMBDA_MODES if m in modes for lam in MODE_LAMBDAS.get(m, LAMBDAS)
                 for r in range(args.reps)]
        tasks += [("none", 0.0, r, *common) for r in range(args.reps) if "none" in modes]
        tasks += [("B3", 0.0, 0, *common)] if "B3" in modes else []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            raw = pd.DataFrame(list(pool.map(run_one, tasks)))
        if args.append:
            old = pd.read_csv(TABLES / "e9_full_reps.csv")
            if any(c not in old.columns for c in OFFLINE):
                old = add_offline_metrics(old)
            raw = pd.concat([old[~old["condition"].isin(modes)], raw[old.columns]], ignore_index=True)
        order = {m: i for i, m in enumerate(("B3", *MODES))}
        raw = raw.sort_values(["condition", "lambda", "rep"],
                              key=lambda s: s.map(order) if s.name == "condition" else s)
        raw.to_csv(TABLES / "e9_full_reps.csv", index=False, float_format="%.5f")
    grid = aggregate(raw)
    grid.to_csv(TABLES / "e9_full_grid.csv", index=False, float_format="%.5f")
    sel = select(grid)
    sel.to_csv(TABLES / "e9_full_selected.csv", index=False, float_format="%.5f")
    k1 = k1_comparison(raw, sel)
    k1.to_csv(TABLES / "e9_full_k1_cov_vs_anchored.csv", index=False, float_format="%.5f")
    if (raw["condition"] == "anchored+cov+bounds").any():                 # §5.24: uç merkez kısıtının bedeli
        k1b = k1_comparison(raw, sel, "anchored+cov+bounds", "anchored+cov")
        k1b.to_csv(TABLES / "e9_full_k1_bounds_vs_cov.csv", index=False, float_format="%.5f")
        print(k1b[["comparison", "lambda_a", "lambda_b", "test_regret_a", "test_regret_b", "d_test_regret",
                   "d_test_regret_std", "lost_terms_a", "lost_terms_b", "coverage_min_a", "coverage_min_b"]].to_string(
            index=False, float_format=lambda v: f"{v:.4f}"))
    if (raw["condition"] == "consequent-only").any():                     # §5.25: kazancın MF'lerden gelen payı
        k1c = k1_comparison(raw, sel, "consequent-only", "anchored")
        k1c.to_csv(TABLES / "e9_full_k1_conseq_vs_anchored.csv", index=False, float_format="%.5f")
        print(k1c[["comparison", "lambda_a", "lambda_b", "test_regret_a", "test_regret_b", "d_test_regret",
                   "d_test_regret_std", "test_spearman_a", "test_spearman_b", "monotonicity_violation_a",
                   "monotonicity_violation_b"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # NF-MTAR ana modeli (§5.22, önceden sabit kural): YALNIZCA anchored+cov içinden; λ ve tekrar doğrulama
    # pişmanlığıyla seçilir, test sütunları seçime girmez. anchored daha iyi çıksa da kural değişmez.
    best_models: dict[str, Path] = {}
    for _, r in sel[sel["condition"] != "B3"].iterrows():
        reps = raw[(raw["condition"] == r["condition"]) & np.isclose(raw["lambda"], r["lambda"])]
        best_models[r["condition"]] = PROJECT_ROOT / reps.loc[reps["val_regret"].idxmin(), "model"]
    main_model = MODELS / "nfmtar_main.json"
    shutil.copyfile(best_models["anchored+cov"], main_model)
    plots(grid, sel, best_models)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(grid[["condition", "lambda", "val_regret", "test_regret", "test_spearman", "test_near_best",
                "coverage_min", "lost_terms", "monotonicity_violation"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(sel.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(k1[["comparison", "lambda_cov", "lambda_anchored", "test_regret_cov", "test_regret_anchored", "d_test_regret",
              "coverage_min_cov", "coverage_min_anchored", "d_coverage_min"]].to_string(
        index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"NF-MTAR main model: {best_models['anchored+cov'].name} -> {main_model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
