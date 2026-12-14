"""Testler: engine/oracle.py, engine/trainer.py, engine/interpretability.py (CLAUDE.md §5.16, §5.20)."""

from __future__ import annotations

import numpy as np
import pytest

from nfmtar.config import load_config
from nfmtar.engine.fuzzy import FuzzyEngine, FuzzyParams, FuzzySpec
from nfmtar.engine.interpretability import (
    GRID,
    dominant_terms,
    expert_dominance_interval,
    interpretability_report,
    lost_term_indices,
)
from nfmtar.engine.oracle import oracle_components, oracle_scores
from nfmtar.engine.trainer import coverage_penalty, evaluate, train
from nfmtar.network.radio import RadioModel
from nfmtar.router import Router
from tests.test_router import make_net

LINE = [(10, 0, "critical"), (50, 0, "critical"), (90, 0, "critical"), (130, 0, "critical")]


@pytest.fixture(scope="module")
def cfg():
    return load_config()


@pytest.fixture(scope="module")
def spec(cfg):
    return FuzzySpec.from_config(cfg)


def _oracle(cfg, energy_frac=None):
    net, part = make_net(cfg, LINE, energy_frac=energy_frac)
    router = Router.for_method(cfg, RadioModel.from_config(cfg), "B3")
    reach = router.reach_from_edge(net, part, "E")
    return oracle_scores(cfg, router, net, part, "E", reach, {v: 1.0 for v in range(4)})


def test_oracle_range_and_energy_monotone(cfg):
    """§5.16: skor aday başına min-max ile [0,1; 1,0]; bir düğümün enerjisi düşünce kâhin skoru artmaz
    (doğrusal dizilim: yollar enerjiden bağımsız, yalnızca dayanıklılık değişir)."""
    full = _oracle(cfg)
    assert set(full) == {0, 1, 2, 3}
    vals = np.array(list(full.values()))
    assert vals.min() == pytest.approx(0.1) and vals.max() == pytest.approx(1.0)
    for v in range(4):
        tired = _oracle(cfg, energy_frac={v: 0.2})
        assert tired[v] <= full[v] + 1e-12, v


def test_oracle_components_consistent_with_scores(cfg):
    """§5.21 teşhisi: oracle_components'in son skoru oracle_scores ile aynı; ağırlıklı bileşenlerin toplamının
    min-max'ı skordur; bileşenler [0, ağırlık] aralığında."""
    net, part = make_net(cfg, LINE, energy_frac={1: 0.3})
    router = Router.for_method(cfg, RadioModel.from_config(cfg), "B3")
    reach = router.reach_from_edge(net, part, "E")
    rates = {v: 1.0 for v in range(4)}
    comp = oracle_components(cfg, router, net, part, "E", reach, rates)
    scores = oracle_scores(cfg, router, net, part, "E", reach, rates)
    assert [scores[v] for v in comp["candidates"]] == pytest.approx(comp["score"].tolist())
    raw = comp["w_delivery"] + comp["w_latency"] + comp["w_resilience"]
    assert comp["score"] == pytest.approx(0.1 + 0.9 * (raw - raw.min()) / (raw.max() - raw.min()))
    for key, w in (("w_delivery", "delivery"), ("w_latency", "latency"), ("w_resilience", "resilience")):
        assert comp[key].min() >= -1e-12 and comp[key].max() <= cfg.oracle["weights"][w] + 1e-12


def test_trainer_anchor_strength_and_metrics(spec):
    """§5.16: anchored'da λ büyüdükçe uzmandan sapma |Δθ| küçülür (küçük sentetik veri); evaluate ölçütleri tutarlı."""
    rng = np.random.default_rng(0)
    X = rng.random((300, 5))
    y = np.clip(0.9 - 0.8 * X[:, 0], 0.1, 1.0)          # uzmana ters bir hedef: eğitim parametreleri oynatmak zorunda
    dev = {}
    for lam in (1e-3, 1.0):
        res = train(spec, X[:200], y[:200], X[200:], y[200:], reg_mode="anchored", lam=lam, max_epochs=30,
                    patience=30)
        r = interpretability_report(spec, res.params)
        dev[lam] = r["dev_c"] + r["dev_sigma"] + r["dev_y"]
    assert dev[1.0] < dev[1e-3]
    f = FuzzyEngine(spec).evaluate_batch(X).f
    m = evaluate(f, f, np.repeat(np.arange(30), 10))     # kendisiyle: MSE 0, top-1 1, pişmanlık 0, Spearman 1
    assert m["mse"] == 0 and m["top1"] == 1 and m["regret"] == 0 and m["spearman"] == pytest.approx(1.0)


def test_interpretability_expert_and_corrupted(spec):
    """§5.20: uzmanda sıra bozulması 0, komşu kesişim 0,5, monotonluk ihlali 0, sapma 0; elle bozulunca ihlal > 0."""
    p0 = FuzzyParams.expert(spec)
    r0 = interpretability_report(spec, p0)
    assert r0["order_violations"] == 0 and r0["monotonicity_violation"] == 0
    assert r0["distinguishability_max"] == pytest.approx(0.5, abs=2e-3) and r0["coverage_min"] == pytest.approx(0.5, abs=2e-3)
    assert r0["dev_c"] == r0["dev_sigma"] == r0["dev_y"] == 0
    bad = p0.copy()
    bad.centers[0][[1, 2]] = bad.centers[0][[2, 1]]       # x1 Low <-> Medium merkezleri yer değiştirdi
    bad.y = bad.y[::-1].copy()                            # sonuçlar ters
    r1 = interpretability_report(spec, bad)
    assert r1["order_violations"] == 1 and r1["monotonicity_violation"] > 0.5 and r1["dev_y"] > 0


def test_lost_terms_expert_zero_and_pushed_out_center(spec):
    """§5.23 kayıp terim sayısı: uzmanda her terim kendi merkezi çevresinde baskın (0); x3'ün VeryLow merkezi [0,1]
    dışına itilince (−0,4) o terim hiçbir ızgara noktasında en yüksek üyeliği vermez (1). Komşu terim genişleyip boşluğu
    kapatınca kapsama ≥ 0,5 kalabilir ama terim yine kayıptır (kapsamanın yakalamadığı durum)."""
    p0 = FuzzyParams.expert(spec)
    r0 = interpretability_report(spec, p0)
    assert r0["lost_terms"] == 0 and all(r0[f"lost_terms_x{i}"] == 0 for i in range(1, 6))
    bad = p0.copy()
    bad.centers[2][0] = -0.4                              # x3 VeryLow [0,1] dışında
    bad.sigmas[2][1] = 0.35                               # Low genişleyip 0'a kadar kapsıyor
    r1 = interpretability_report(spec, bad)
    assert r1["lost_terms_x3"] == 1 and r1["lost_terms"] == 1
    assert r1["coverage_min"] >= 0.5
    worse = bad.copy()
    worse.centers[0][4] = 1.6                             # x1 VeryHigh da dışarı
    assert interpretability_report(spec, worse)["lost_terms"] == 2
    assert lost_term_indices(worse) == [[4], [], [0], [], []]


def test_dominance_agreement_expert_one_and_lost_term_below_one(spec):
    """§5.25 baskınlık uyumu (terim IoU ortalaması): uzmanda bütün girdilerde ve toplamda 1. x3 VeryLow kaybolunca
    (merkez −0,4, Low genişliyor) o terimin IoU'su 0 olur, Low'unki de bölgesi genişlediği için < 1; x3 ve toplam < 1,
    diğer girdiler 1'de kalır. Sivrilen (σ çok küçük, merkez yerinde) terim kayıp sayılmaz ama uyum yine < 1."""
    from nfmtar.engine.interpretability import dominance_agreement, dominance_iou

    p0 = FuzzyParams.expert(spec)
    r0 = interpretability_report(spec, p0)
    assert r0["dominance_agreement"] == 1.0
    assert all(r0[f"dominance_agreement_x{i}"] == 1.0 for i in range(1, 6))
    bad = p0.copy()
    bad.centers[2][0] = -0.4
    bad.sigmas[2][1] = 0.35
    r1 = interpretability_report(spec, bad)
    assert r1["lost_terms_x3"] == 1
    iou = dominance_iou(bad, p0)[2]
    assert iou[0] == 0.0 and 0.0 < iou[1] < 1.0
    assert r1["dominance_agreement_x3"] < 1.0 and r1["dominance_agreement"] < 1.0
    assert all(r1[f"dominance_agreement_x{i}"] == 1.0 for i in (1, 2, 4, 5))
    assert r1["dominance_agreement"] == pytest.approx(np.concatenate(dominance_iou(bad, p0)).mean())
    spike = p0.copy()
    spike.sigmas[2][0] = 0.01                            # x3 VeryLow sivri: yalnızca x ≈ 0'da baskın
    r2 = dominance_agreement(spike, p0)
    assert interpretability_report(spec, spike)["lost_terms"] == 0
    assert r2["dominance_agreement_x3"] < 1.0


def test_expert_dominance_intervals_match_expert_argmax(spec):
    """§5.23 döküm: uzman terimi j'nin baskın aralığı komşu merkezlerin orta noktaları arası ([0,1]'e kırpılmış);
    uzman parametrelerinde ızgaradaki her noktanın baskın terimi, o noktayı içeren aralığın terimidir."""
    assert expert_dominance_interval(5, 0) == pytest.approx((0.0, 0.125))
    assert expert_dominance_interval(5, 2) == pytest.approx((0.375, 0.625))
    assert expert_dominance_interval(5, 4) == pytest.approx((0.875, 1.0))
    assert expert_dominance_interval(2, 1) == pytest.approx((0.5, 1.0))
    assert expert_dominance_interval(3, 1) == pytest.approx((0.25, 0.75))
    p0 = FuzzyParams.expert(spec)
    for n, winners in zip(spec.n_terms, dominant_terms(p0)):
        for j in range(n):
            lo, hi = expert_dominance_interval(n, j)
            assert ((GRID[winners == j] >= lo - 1e-12) & (GRID[winners == j] <= hi + 1e-12)).all()
    assert lost_term_indices(p0) == [[], [], [], [], []]


def test_coverage_penalty_zero_when_covered_positive_when_narrowed(spec):
    """§5.22 menteşe kapsama cezası: uzman parametrelerinde (komşu terimler 0,5'te kesişir) ceza 0; σ'lar yarıya
    indirilince ara noktalarda max μ < 0,5 olur ve ceza > 0; σ küçüldükçe ceza artar."""
    import torch

    p = FuzzyParams.expert(spec)
    c = [torch.as_tensor(x) for x in p.centers]
    full = coverage_penalty(c, [torch.as_tensor(s) for s in p.sigmas])
    assert float(full) < 1e-12
    half = coverage_penalty(c, [torch.as_tensor(s) * 0.5 for s in p.sigmas])
    quarter = coverage_penalty(c, [torch.as_tensor(s) * 0.25 for s in p.sigmas])
    assert 0 < float(half) < float(quarter)
    assert interpretability_report(spec, p)["coverage_min"] >= 0.5 - 1e-9


def test_anchored_cov_keeps_coverage_better_than_anchored(spec):
    """§5.22 anchored+cov: aynı sentetik veride (σ daraltmayı ödüllendiren keskin hedef) kapsama cezası, anchored'a göre
    eğitim sonrası kapsamayı daha yüksek tutar; mod adı geçerli."""
    rng = np.random.default_rng(0)
    X = rng.random((3000, 5))
    y = 0.1 + 0.9 * (np.sin(12 * X[:, 2]) > 0)                         # x3'te keskin basamaklar
    kw = dict(lam=1e-3, max_epochs=40, patience=40, batch_size=512, seed=0)
    a = train(spec, X[:2400], y[:2400], X[2400:], y[2400:], reg_mode="anchored", **kw)
    b = train(spec, X[:2400], y[:2400], X[2400:], y[2400:], reg_mode="anchored+cov", **kw)
    ca = interpretability_report(spec, a.params)["coverage_min"]
    cb = interpretability_report(spec, b.params)["coverage_min"]
    assert cb > ca


def test_anchored_cov_bounds_keeps_end_centers_fixed_and_order(spec):
    """§5.24 anchored+cov+bounds: veri tanım aralığının ucuna yığılsa da (uç terimi dışarı itmeye zorlayan keskin
    hedef) eğitim sonrası her girdide c_0 = 0 ve c_{n−1} = 1 tam, iç merkezler (0,1) içinde kesin artan; merkezler
    yine öğreniliyor (iç merkez sapması > 0); başlangıçta serbest ve sınırlı model aynı çıktıyı verir."""
    import torch

    from nfmtar.engine.fuzzy_torch import TorchFuzzyEngine

    X0 = torch.as_tensor(np.random.default_rng(1).random((64, 5)))
    assert torch.allclose(TorchFuzzyEngine(spec)(X0)["f"], TorchFuzzyEngine(spec, bounded_centers=True)(X0)["f"],
                          rtol=0, atol=1e-12)
    rng = np.random.default_rng(0)
    X = rng.random((3000, 5))
    X[:, 1] = rng.beta(0.3, 8.0, 3000)                                 # x2 ucuna yığılmış (gerçek veri gibi)
    y = 0.1 + 0.9 * (np.sin(60 * X[:, 1]) > 0)                         # x2'nin 0 yakınında ince ayrım istenir
    res = train(spec, X[:2400], y[:2400], X[2400:], y[2400:], reg_mode="anchored+cov+bounds", lam=1e-3,
                max_epochs=40, patience=40, batch_size=512, seed=0)
    p0 = FuzzyParams.expert(spec)
    for c, c0 in zip(res.params.centers, p0.centers):
        assert c[0] == 0.0 and c[-1] == 1.0
        assert (np.diff(c) > 0).all()
    assert interpretability_report(spec, res.params)["order_violations"] == 0
    assert max(np.abs(c - c0).max() for c, c0 in zip(res.params.centers, p0.centers)) > 1e-3


def test_consequent_only_keeps_premises_exactly_expert(spec):
    """§5.25 consequent-only: eğitim sonrası c ve σ uzmanla BİREBİR aynı (np.array_equal), yalnızca y_k değişir;
    optimizer'ın gördüğü tek parametre u; başlangıçta serbest modelle aynı çıktı; MF ölçütleri uzman değerinde."""
    import torch

    from nfmtar.engine.fuzzy_torch import TorchFuzzyEngine

    frozen = TorchFuzzyEngine(spec, freeze_premises=True)
    assert [n for n, _ in frozen.named_parameters()] == ["u"]
    X0 = torch.as_tensor(np.random.default_rng(1).random((64, 5)))
    assert torch.allclose(TorchFuzzyEngine(spec)(X0)["f"], frozen(X0)["f"], rtol=0, atol=1e-12)
    rng = np.random.default_rng(0)
    X = rng.random((3000, 5))
    X[:, 1] = rng.beta(0.3, 8.0, 3000)
    y = 0.1 + 0.9 * (np.sin(60 * X[:, 1]) > 0)                         # MF'leri oynatmaya zorlayan keskin hedef
    res = train(spec, X[:2400], y[:2400], X[2400:], y[2400:], reg_mode="consequent-only", lam=1e-3,
                max_epochs=30, patience=30, batch_size=512, seed=0)
    p0 = FuzzyParams.expert(spec)
    for c, c0, s, s0 in zip(res.params.centers, p0.centers, res.params.sigmas, p0.sigmas):
        assert np.array_equal(c, c0) and np.array_equal(s, s0)
    assert np.abs(res.params.y - p0.y).max() > 1e-3
    r = interpretability_report(spec, res.params)
    assert r["dev_c"] == 0.0 and r["dev_sigma"] == 0.0
    assert r["lost_terms"] == 0 and r["dominance_agreement"] == 1.0


def test_evaluate_near_best_ratio_hand_example():
    """§5.22 yakın-en-iyi oranı: seçilenin kâhin skoru ≥ en iyi − 0,05. Grup 1: en iyi 1,0, seçilen 0,97 -> top-1 0,
    yakın-en-iyi 1, pişmanlık 0,03; grup 2: seçilen 0,5 (en iyi 0,9) -> 0, 0, 0,4; grup 3: tam isabet -> 1, 1, 0."""
    y = np.array([1.0, 0.97, 0.2, 0.9, 0.5, 0.1, 0.3, 0.8])
    f = np.array([0.1, 0.9, 0.0, 0.2, 0.7, 0.1, 0.1, 0.6])
    g = np.array([1, 1, 1, 2, 2, 2, 3, 3])
    m = evaluate(f, y, g)
    assert m["top1"] == pytest.approx(1 / 3) and m["near_best"] == pytest.approx(2 / 3)
    assert m["regret"] == pytest.approx((0.03 + 0.4 + 0.0) / 3)
    assert evaluate(f, y, g, near_best_margin=0.0)["near_best"] == pytest.approx(1 / 3)
    assert load_config().training["near_best_margin"] == 0.05
