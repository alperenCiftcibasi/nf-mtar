"""Kayıp terimlerin girdi ve terim bazında dökümü (CLAUDE.md §5.23, 6. yorumlanabilirlik ölçütü). Yeniden eğitim yok.

E9'da seçilen her koşul (e9_full_selected.csv: B3 ve her mod için doğrulama pişmanlığıyla seçilen λ) ve o koşulun
3 eğitim tekrarı için kayıtlı modellerden (e9_full_reps.csv -> results/models/e9_full/*.json; B3 = uzman) kayıp
terimler (engine.interpretability.lost_term_indices: [0,1] ızgarasında hiçbir noktada en yüksek üyeliği vermeyen
terim) bulunur. Her (koşul, girdi, terim) için en az bir tekrarda kayıpsa bir satır:

- n_reps_lost / reps_lost: 3 tekrardan kaçında ve hangilerinde kayıp.
- expert_lo, expert_hi: uzman parametrelerinde terimin baskın olduğu aralık (komşu merkezlerin orta noktaları,
  [0,1]'e kırpılmış; interpretability.expert_dominance_interval). Son terimde üst sınır dahil.
- share_train: eğitim verisinde (data/e9_rich.npz, split = eğitim, seed 101–114, bütün satırlar) x_i'nin bu aralığa
  düşen örnek oranı; share_train_subsample: aynı oran, E9 eğitiminde fiilen kullanılan 200k satırlık grup bazlı alt
  örnekte (e9_full.train_subsample, rng 0). Oran 0'a yakınsa terimin kaybı verinin o bölgeyi hiç göstermemesinin
  sonucudur (öğrenme o terimi "kullanmaz"); oran büyükse kayıp, verinin bulunduğu bölgede bir dilsel terimin silinmesi
  demektir (yorumlanabilirlik kaybı).
- trained_c_mean / trained_sigma_mean: terimin kayıp olduğu tekrarlarda öğrenilmiş merkez ve σ ortalaması.
- absorbed_by: uzman aralığında eğitilmiş modelde en çok noktada baskın olan terim (tekrar başına; "Low×3" = 3
  tekrarda da Low), absorbed_share: o terimin aralıktaki ızgara noktalarının ortalama payı.
Hiçbir tekrarda kayıp terimi olmayan koşul (B3, anchored+cov+bounds) tabloda yine görünsün diye tek satırla yazılır:
input = term = "-", n_reps_lost = 0, diğer sütunlar boş.

Ek tablo (§5.24, uç merkez kısıtı için): kayıp ölçütü ikilidir; uç merkezi 0/1'e sabitlenmiş bir terim x = 0 (ya da 1)
noktasında her zaman baskındır ve "kayıp" sayılmaz, ama σ'sı daralırsa baskın olduğu bölge çok küçülebilir. Bunu
görmek için results/tables/e9_term_dominance.csv: seçilen koşul × girdi × terim için
- grid_share: [0,1] ızgarasında terimin baskın olduğu noktaların payı (tekrar ortalaması; uzmanda terim aralığının
  uzunluğu, ör. 5 terimde uçlar 0,125, iç terimler 0,25);
- data_share: eğitim verisinde (tam eğitim kümesi) x_i'de terimin baskın olduğu örneklerin payı (tekrar ortalaması);
- expert_data_share: aynı pay uzman parametreleriyle (karşılaştırma);
- lost_reps: terimin kayıp olduğu tekrar sayısı.

Çıktılar: results/tables/e9_lost_terms.csv, results/tables/e9_term_dominance.csv
Kullanım: python experiments/analysis/e9_lost_terms.py
"""

from __future__ import annotations

import importlib.util
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from nfmtar.config import load_config  # noqa: E402
from nfmtar.engine.base import FEATURE_NAMES  # noqa: E402
from nfmtar.engine.fuzzy import TERM_LABELS, FuzzyParams, FuzzySpec  # noqa: E402
from nfmtar.engine.interpretability import (  # noqa: E402
    GRID,
    dominant_terms,
    expert_dominance_interval,
    lost_term_indices,
)

TABLES = PROJECT_ROOT / "results" / "tables"
DATA = PROJECT_ROOT / "data" / "e9_rich.npz"


def _e9_full():
    spec = importlib.util.spec_from_file_location("e9_full", PROJECT_ROOT / "experiments" / "e9_full.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def in_interval(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return (x >= lo) & ((x <= hi) if hi >= 1.0 else (x < hi))


def lost_term_table(selected: pd.DataFrame, reps: pd.DataFrame, X_train: np.ndarray, X_sub: np.ndarray,
                    spec: FuzzySpec) -> pd.DataFrame:
    rows = []
    for _, sel in selected.iterrows():
        cond, lam = sel["condition"], float(sel["lambda"])
        rr = reps[(reps["condition"] == cond) & np.isclose(reps["lambda"], lam)].sort_values("rep")
        models = {int(r["rep"]): (FuzzyParams.load_json(PROJECT_ROOT / r["model"]) if isinstance(r["model"], str)
                                  and r["model"] else FuzzyParams.expert(spec)) for _, r in rr.iterrows()}
        lost = {rep: lost_term_indices(p) for rep, p in models.items()}
        if not any(any(idx) for idx in lost.values()):
            rows.append({"condition": cond, "lambda": lam, "input": "-", "term": "-", "n_reps": len(models),
                         "n_reps_lost": 0})
            continue
        for i, (name, n) in enumerate(zip(FEATURE_NAMES, spec.n_terms)):
            for j in range(n):
                reps_lost = [rep for rep, idx in lost.items() if j in idx[i]]
                if not reps_lost:
                    continue
                lo, hi = expert_dominance_interval(n, j)
                grid_mask = in_interval(GRID, lo, hi)
                absorbed, shares = [], []
                for rep in reps_lost:
                    winners = dominant_terms(models[rep])[i][grid_mask]
                    k, cnt = Counter(winners.tolist()).most_common(1)[0]
                    absorbed.append(TERM_LABELS[n][k])
                    shares.append(cnt / grid_mask.sum())
                rows.append({
                    "condition": cond, "lambda": lam, "input": name, "term": TERM_LABELS[n][j], "term_index": j,
                    "n_terms": n, "n_reps": len(models), "n_reps_lost": len(reps_lost),
                    "reps_lost": ",".join(map(str, reps_lost)),
                    "expert_lo": lo, "expert_hi": hi,
                    "share_train": float(in_interval(X_train[:, i], lo, hi).mean()),
                    "share_train_subsample": float(in_interval(X_sub[:, i], lo, hi).mean()),
                    "trained_c_mean": float(np.mean([models[r].centers[i][j] for r in reps_lost])),
                    "trained_sigma_mean": float(np.mean([models[r].sigmas[i][j] for r in reps_lost])),
                    "absorbed_by": ", ".join(f"{lab}×{c}" for lab, c in Counter(absorbed).most_common()),
                    "absorbed_share": float(np.mean(shares)),
                })
    columns = ["condition", "lambda", "input", "term", "term_index", "n_terms", "n_reps", "n_reps_lost", "reps_lost",
               "expert_lo", "expert_hi", "share_train", "share_train_subsample", "trained_c_mean",
               "trained_sigma_mean", "absorbed_by", "absorbed_share"]
    table = pd.DataFrame(rows).reindex(columns=columns)
    return table.astype({"term_index": "Int64", "n_terms": "Int64"})


def dominance_table(selected: pd.DataFrame, reps: pd.DataFrame, X_train: np.ndarray, spec: FuzzySpec) -> pd.DataFrame:
    """Seçilen koşul × girdi × terim: ızgarada ve eğitim verisinde baskınlık payları (tekrar ortalaması)."""
    from nfmtar.engine.fuzzy import gaussian_mf

    def data_winners(p: FuzzyParams, i: int) -> np.ndarray:
        x = X_train[:, i]
        return gaussian_mf(x[:, None], p.centers[i][None, :], p.sigmas[i][None, :]).argmax(axis=1)

    expert = FuzzyParams.expert(spec)
    expert_share = [np.bincount(data_winners(expert, i), minlength=n) / len(X_train)
                    for i, n in enumerate(spec.n_terms)]
    rows = []
    for _, sel in selected.iterrows():
        cond, lam = sel["condition"], float(sel["lambda"])
        rr = reps[(reps["condition"] == cond) & np.isclose(reps["lambda"], lam)].sort_values("rep")
        models = [FuzzyParams.load_json(PROJECT_ROOT / r["model"]) if isinstance(r["model"], str) and r["model"]
                  else FuzzyParams.expert(spec) for _, r in rr.iterrows()]
        for i, (name, n) in enumerate(zip(FEATURE_NAMES, spec.n_terms)):
            grid = np.array([np.bincount(dominant_terms(p)[i], minlength=n) / len(GRID) for p in models])
            data = np.array([np.bincount(data_winners(p, i), minlength=n) / len(X_train) for p in models])
            lost = [sum(j in lost_term_indices(p)[i] for p in models) for j in range(n)]
            for j in range(n):
                rows.append({"condition": cond, "lambda": lam, "input": name, "term": TERM_LABELS[n][j],
                             "term_index": j, "n_reps": len(models), "lost_reps": lost[j],
                             "grid_share": float(grid[:, j].mean()), "grid_share_min": float(grid[:, j].min()),
                             "data_share": float(data[:, j].mean()), "data_share_min": float(data[:, j].min()),
                             "expert_data_share": float(expert_share[i][j])})
    return pd.DataFrame(rows)


def main() -> int:
    spec = FuzzySpec.from_config(load_config())
    selected = pd.read_csv(TABLES / "e9_full_selected.csv")
    reps = pd.read_csv(TABLES / "e9_full_reps.csv")
    d = np.load(DATA)
    tr = d["split"] == 0
    sub = _e9_full().train_subsample(d["group"], tr, 200_000)
    X = d["X"]
    table = lost_term_table(selected, reps, X[tr], X[sub], spec)
    out = TABLES / "e9_lost_terms.csv"
    table.to_csv(out, index=False, float_format="%.4f")
    dom = dominance_table(selected, reps, X[tr], spec)
    dom.to_csv(TABLES / "e9_term_dominance.csv", index=False, float_format="%.4f")
    none_lost = sorted(table.loc[table["n_reps_lost"] == 0, "condition"])
    pd.set_option("display.width", 250)
    print(table.drop(columns=["n_terms", "term_index"]).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"conditions without lost terms: {', '.join(none_lost) or '-'}")
    print(f"-> {out} (train rows {int(tr.sum())}, subsample rows {int(sub.sum())}); "
          f"{TABLES / 'e9_term_dominance.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
