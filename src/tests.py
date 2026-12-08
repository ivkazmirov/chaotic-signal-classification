"""Independent correctness checks of the code (read-only; nothing is modified).

Each check compares the code with an independent implementation (SciPy, statsmodels), a closed-form
result or a statement of the article: generator, noise and interference, data independence, statistics,
classical methods and networks.

Usage:  python tests.py   (a few minutes on a CPU; no GPU needed)
Prints a pass/fail table and exits with code 1 if any check fails.
"""
import sys
import time
import traceback

import numpy as np

import common as cm

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(f"  [{'OK' if ok else 'ПОМИЛКА'}] {name}" + (f" — {detail}" if detail else ""), flush=True)


def section(title):
    print(f"\n══ {title} ══", flush=True)


def test_generator():
    section("1. Генератор (формули (1)–(4) статті)")
    rng = np.random.default_rng(1)

    S = rng.normal(size=(4, 50)) * 2
    a = 9.7
    x, y, z, w = S
    g = cm.M1 * x + 0.5 * (cm.M0 - cm.M1) * (np.abs(x + 1) - np.abs(x - 1))
    ref = np.stack([a * (y - x - g), x - y + z, -cm.BETA * y, -cm.GAMMA * z])
    check("права частина = формули (1)–(2)", np.allclose(cm._rhs(S, a), ref, atol=1e-12))
    check("параметри m₀, m₁, β, γ, крок як у статті",
          (cm.M0, cm.M1, cm.BETA, cm.GAMMA, cm.DT) == (-1.27, -0.68, 16, 0.05, 0.01),
          f"m0={cm.M0}, m1={cm.M1}, β={cm.BETA}, γ={cm.GAMMA}, dt={cm.DT}")
    check("4000 кроків, 1000 відкидається → 3000 відліків", (cm.STEPS, cm.WARMUP, cm.N_SIG) == (4000, 1000, 3000))

    from scipy.integrate import solve_ivp
    ic = np.array(cm.IC0, float)
    Sk = ic.copy()[:, None]
    steps = 500
    traj = np.empty((steps, 4))
    for i in range(steps):
        Sk = cm.rk4_step(Sk, a)
        traj[i] = Sk[:, 0]
    sol = solve_ivp(lambda t, s: cm._rhs(s[:, None], a)[:, 0], (0, steps * cm.DT), ic, method="DOP853",
                    rtol=1e-13, atol=1e-13, t_eval=cm.DT * np.arange(1, steps + 1))
    err = np.max(np.abs(traj - sol.y.T))
    check("РК4 (крок 0,01) збігається з SciPy DOP853 на 5 одиницях часу", err < 1e-4, f"макс. відхилення {err:.1e}")

    def run(dt):
        old, cm.DT = cm.DT, dt
        Sx = ic.copy()[:, None]
        for _ in range(int(round(5.0 / dt))):
            Sx = cm.rk4_step(Sx, a)
        cm.DT = old
        return np.max(np.abs(Sx[:, 0] - sol.y[:, -1]))
    e1, e2 = run(0.01), run(0.0025)
    check("РК4 збігається при зменшенні кроку (0,01 → 0,0025)", e2 < e1 / 10, f"{e1:.1e} → {e2:.1e}")

    X = cm.chua(np.array([8.6, 9.9, 11.1]), np.tile(cm.IC0, (3, 1)))
    check("сигнал має 3000 відліків і нормований до [0; 1]",
          X.shape == (3, 3000) and np.allclose(X.min(1), 0) and np.allclose(X.max(1), 1, atol=1e-9))

    h0 = rng.uniform(0.01, 0.99, 2000)
    th = np.arcsin(np.sqrt(h0))
    err = max(np.max(np.abs(cm.logistic(h0, k) - np.sin(2 ** k * th) ** 2)) for k in range(0, 11))
    check("логістичне відображення = замкнена формула (4), k = 0…10", err < 1e-8, f"макс. відхилення {err:.1e}")

    A = cm.ALPHAS
    check("100 значень α у діапазоні [8,5; 11,2], різні", len(A) == 100 and A.min() >= 8.5 - 1e-9
          and A.max() <= 11.2 + 1e-9 and len(np.unique(A)) == 100)

    ic2 = np.array(cm.IC0, float)
    ic2[3] += 5.0
    X1 = cm.chua(9.7, cm.IC0[None, :])
    X2 = cm.chua(9.7, ic2[None, :])
    check("ПУ змінної w не впливає на сигнал x", np.allclose(X1, X2, atol=1e-12))

    d = np.array([1e-8, 0, 0, 0])
    B = cm.chua(9.7, np.stack([cm.IC0, cm.IC0 + d]))
    r0 = np.corrcoef(cm.logistic(B, 0))[0, 1]
    r20 = np.corrcoef(cm.logistic(B, 20))[0, 1]
    check("чутливість до ПУ (зміна 10⁻⁸): k = 0 зберігає кореляцію, k = 20 — ні",
          r0 > 0.9 and abs(r20) < 0.5, f"ρ(k=0) = {r0:.3f}, ρ(k=20) = {r20:.3f}")

    cm.setup(False)
    R5 = cm.fixed_refs(5)
    ref5 = cm.logistic(cm.chua(cm.alphas(), np.tile(cm.IC0, (100, 1))), 5)
    check("еталони u₀ (fixed_refs) = генератор із ПУ u₀", np.allclose(R5, ref5))


def test_noise():
    section("2. Шум і складна завадова обстановка (розд. 3.2)")
    rng = np.random.default_rng(2)
    H = cm.chua(rng.choice(cm.ALPHAS, 200), cm.IC0 + 0.1 * rng.standard_normal((200, 4)))

    worst = 0.0
    for s in (-20, -10, 0, 10):
        R = cm.awgn(H, s, rng)
        meas = 10 * np.log10(np.mean(H.var(1) / (R - H).var(1)))
        worst = max(worst, abs(meas - s))
    check("білий шум: виміряне ВСШ на відлік = задане", worst < 0.1, f"макс. відхилення {worst:.3f} дБ")

    m = 3000
    Hc = cm.chua(rng.choice(cm.ALPHAS, m), cm.IC0 + 0.1 * rng.standard_normal((m, 4)))
    W = cm.complex_env(Hc, 30.0, rng) - Hc
    ps = Hc.var(1)
    P = np.abs(np.fft.rfft(W, axis=1)) ** 2
    from scipy.ndimage import median_filter
    loc = median_filter(P, size=(1, 41), mode="nearest")
    tone = (P / loc)[:, 10:-5].max(1) > 300
    check("вузькосмугові завади присутні приблизно в 70 % прикладів", abs(tone.mean() - 0.70) < 0.04,
          f"{tone.mean():.1%}")
    jsr = 10 * np.log10(W[tone].var(1) / ps[tone])
    check("сумарна потужність завад на 0–40 дБ вища за сигнал", jsr.min() > -0.5 and jsr.max() < 40.5,
          f"від {jsr.min():.1f} до {jsr.max():.1f} дБ")
    Wn, psn = W[~tone], ps[~tone]
    sig = np.sqrt(psn / 10 ** 3)[:, None]
    big = (np.abs(Wn) > 8 * sig).sum(1)
    imp = big >= 3
    check("імпульсний шум приблизно в 50 % прикладів", abs(imp.mean() - 0.5) < 0.06, f"{imp.mean():.1%}")
    q = Wn[~imp]
    meas = 10 * np.log10(np.mean(psn[~imp] / q.var(1)))
    check("тепловий шум має задане ВСШ (30 дБ)", abs(meas - 30) < 0.3, f"виміряно {meas:.2f} дБ")
    rho = np.array([np.corrcoef(v[:-1], v[1:])[0, 1] for v in q])
    frac = np.mean(rho > 0.05)
    check("корельований (AR) шум приблизно в половині прикладів", abs(frac - 0.5 * 0.9 / 0.95) < 0.08,
          f"{frac:.1%} (очікувано ≈ 47 %)")
    amp2 = (Wn[imp] ** 2)[np.abs(Wn[imp]) > 8 * sig[imp]]
    check("імпульси в сотні разів потужніші за тепловий шум", np.median(amp2 / np.repeat(
        sig[imp][:, 0] ** 2, (np.abs(Wn[imp]) > 8 * sig[imp]).sum(1))) > 100)

    n = np.arange(3000)
    x = rng.standard_normal((1, 3000)) + 30 * np.cos(2 * np.pi * 0.123 * n)
    Y = np.abs(np.fft.rfft(cm.excise(x))) ** 2
    b = int(round(0.123 * 3000))
    check("вирізання (excise) прибирає вузькосмугову заваду",
          Y[0, b - 2:b + 3].max() < 10 * np.median(Y), f"залишок {Y[0, b - 2:b + 3].max() / np.median(Y):.1f} медіан")


def test_data():
    section("3. Незалежність даних")
    import datasets as ds
    import train as tr
    names = ["train", "test", "extra", "extra_k510", "spread", "split", "mixup", "newreal",
             "sensitivity", "adjacent", "new", "fixed", "awgn", "complex",
             "review_kstar", "review_dtheta", "review_boost", "shuffle"] + [r["tag"] for r in tr.RUNS] \
        + [r["tag"].rsplit("_s", 1)[0] for r in tr.RUNS]
    names = sorted(set(names))
    keys = {cm.skey(s) for s in names}
    check("різні назви потоків дають різні ключі (немає колізій)", len(keys) == len(names),
          f"{len(names)} назв, {len(keys)} ключів")
    a = cm.rng_for("extra", 3).random(5)
    b = cm.rng_for("extra_k510", 3).random(5)
    check("потоки extra і extra_k510 різні", not np.allclose(a, b))

    cm.setup(True)
    cls, Rtr, _ = ds._train_worker((True, 0, "awgn", 20, 2))
    Rte = np.concatenate([ds._test_worker((True, 0, "awgn", si))[1] for si in range(len(cm.SNR_TEST))])
    Z1, Z2 = cm.zscore(Rtr), cm.zscore(Rte)
    cmax = np.max(np.abs(Z1 @ Z2.T) / Z1.shape[1])
    check("жоден тестовий сигнал не повторює навчальний", cmax < 0.99, f"макс. кореляція {cmax:.3f}")
    Zt = cm.zscore(np.asarray(Rtr, float))
    check("навчальні приклади Z-нормовані (середнє 0, розкид 1)",
          np.allclose(Zt.mean(1), 0, atol=1e-2) and np.allclose(Zt.std(1), 1, atol=1e-2))
    cm.setup(False)


def test_stats():
    section("4. Статистика (розд. 3.5)")
    from scipy.stats import binomtest
    from statsmodels.stats.multitest import multipletests
    from statsmodels.stats.proportion import proportion_confint, proportions_ztest
    cm.setup(False)
    ok_w = ok_u = ok_p = True
    for k, n in [(0, 500), (5, 500), (98, 500), (499, 500), (500, 500), (952, 4500)]:
        e = cm.acc(np.r_[np.ones(k), np.zeros(n - k)])
        lo, hi = proportion_confint(k, n, alpha=0.05, method="wilson")
        ok_w &= np.isclose(e["ci_lo"], lo, atol=1e-5) and np.isclose(e["ci_hi"], hi, atol=1e-5)
        up = 1.0 if k == n else proportion_confint(k, n, alpha=0.10, method="beta")[1]
        ok_u &= np.isclose(e["upper95"], up, atol=1e-9)
        ok_p &= np.isclose(e["p"], binomtest(k, n, 0.01, alternative="greater").pvalue, rtol=1e-9)
    check("довірчий інтервал Вілсона = statsmodels (до 10⁻⁵)", ok_w)
    check("верхня 95 % межа Клоппера–Пірсона = statsmodels (і 1 при k = n)", ok_u)
    check("біноміальний тест проти 1 % = SciPy", ok_p)
    e10 = cm.acc(np.r_[np.ones(12), np.zeros(88)], chance=0.1)
    check("для 10 класів p обчислюється проти 10 %",
          np.isclose(e10["p"], binomtest(12, 100, 0.1, alternative="greater").pvalue))
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 0.2, 40)
    check("поправка Холма = statsmodels", np.allclose(cm.holm(p), multipletests(p, method="holm")[1]))
    z_ok = all(np.isclose(cm.two_prop_p(k1, 4500, k2, 4500),
                          proportions_ztest([k1, k2], [4500, 4500], alternative="larger")[1], rtol=1e-6)
               for k1, k2 in [(952, 129), (300, 280), (60, 55)])
    check("z-тест «мережа проти класики» = statsmodels", z_ok)
    from statsmodels.stats.contingency_tables import mcnemar
    mc_ok = True
    for b_, c_ in [(30, 10), (12, 11), (5, 0), (200, 150)]:
        ok1 = np.r_[np.ones(b_, bool), np.zeros(c_, bool), np.ones(40, bool), np.zeros(60, bool)]
        ok2 = np.r_[np.zeros(b_, bool), np.ones(c_, bool), np.ones(40, bool), np.zeros(60, bool)]
        p_, bb, cc = cm.mcnemar_p(ok1, ok2)
        p_ref = binomtest(b_, b_ + c_, 0.5, alternative="greater").pvalue
        p_two = mcnemar([[40, b_], [c_, 60]], exact=True).pvalue
        mc_ok &= (bb, cc) == (b_, c_) and np.isclose(p_, p_ref) and (b_ <= c_ or np.isclose(min(1, 2 * p_), p_two))
    check("точний тест Мак-Немара: розбіжні пари і p = біноміальний тест (двобічний = statsmodels)", mc_ok)
    import evaluate as ev
    R = rng.standard_normal((6, 3000))
    blk_ok = inn_ok = True
    for L in ev.SHUF_L:
        Rb = ev.shuffle_signals(R, L, "blocks", np.random.default_rng(L))
        Ri = ev.shuffle_signals(R, L, "inner", np.random.default_rng(L))
        B, Bb = R.reshape(6, -1, L), Rb.reshape(6, -1, L)
        blk_ok &= all(sorted(map(tuple, B[i])) == sorted(map(tuple, Bb[i])) for i in range(6)) and not np.allclose(R, Rb)
        inn_ok &= np.allclose(np.sort(B, 2), np.sort(Ri.reshape(6, -1, L), 2)) and not np.allclose(R, Ri)
    check("перемішування блоків зберігає самі блоки, змінюючи їхній порядок", blk_ok)
    check("перемішування всередині блоків зберігає вміст кожного блоку", inn_ok)


def test_classical():
    section("5. Класичні методи (розд. 3.4)")
    cm.setup(False)
    refs = cm.fixed_refs(20)
    corr = cm.Correlator(refs)
    y = np.arange(100)
    check("кор. приймач (7): відомий сигнал без шуму → 100 %", np.all(corr.coherent(refs) == y))
    check("кор. приймач з вирізанням: без шуму → 100 %", np.all(corr.coherent_excised(refs) == y))
    rng = np.random.default_rng(5)
    for s in (-24, -20):
        acc = np.mean([np.mean(corr.coherent(cm.awgn(refs, s, rng)) == y) for _ in range(5)])
        bound = cm.union_bound_acc(refs, [s])[0]
        check(f"межа (8) — нижня оцінка точності приймача при {s} дБ", bound <= acc + 0.02,
              f"межа {bound:.3f}, точність {acc:.3f}")
    F, npsd = cm.features(rng.standard_normal((4, 3000)))
    check("ознаки: 33 + 20 + 64 = 117", F.shape == (4, 117) and npsd == 33)
    Xa = rng.standard_normal((600, 117)) + np.repeat(np.eye(3, 117) * 4, 200, 0)
    ya = np.repeat(np.arange(3), 200)
    acc = np.mean(cm.lda_fit_predict(Xa[::2], ya[::2], Xa[1::2]) == ya[1::2])
    check("LDA розділяє добре розділювані класи", acc > 0.95, f"{acc:.1%}")


def test_nets():
    section("6. Мережі (розд. 3.3)")
    if cm.torch is None:
        check("PyTorch встановлено", False)
        return
    import torch
    torch.manual_seed(0)
    want = {"cnn1d": 0.45, "gru": 0.50, "resnet": 9.12}
    for a, mp in want.items():
        m = cm.ARCHS[a](100)
        n = sum(p.numel() for p in m.parameters()) / 1e6
        check(f"{a}: кількість параметрів як у статті ({mp} млн)", abs(n - mp) / mp < 0.03, f"{n:.2f} млн")
    for a in ("cnn1d", "gru"):
        m = cm.ARCHS[a](100).eval()
        x = torch.randn(1, 1, 3000, requires_grad=True)
        m(x)[0, 0].backward()
        g = x.grad[0, 0].abs()
        check(f"{a}: вихід залежить і від перших, і від останніх відліків",
              g[:10].sum() > 0 and g[-10:].sum() > 0)
    m = cm.ARCHS["gru"](100).eval()
    with torch.no_grad():
        x = torch.randn(2, 1, 3000)
        x[1, 0, :10] += 3.0
        h, _ = m.gru(m.inp(x.reshape(2, -1, m.FRAME)))
        H = h.shape[-1] // 2
        last = torch.cat([h[:, -1, :H], h[:, 0, H:]], 1)
    check("GRU: зворотний напрямок бере стан після всього сигналу", (last[0] - last[1]).abs().max() > 1e-4)
    S = cm.to_spec(np.random.default_rng(6).standard_normal((2, 3000)))
    out = cm.ARCHS["resnet"](100).eval()(torch.from_numpy(np.asarray(S, np.float32)).unsqueeze(1))
    check("ChaosResNet-L: спектрограма 33 × 92 → 100 класів", tuple(S.shape[1:]) == (33, 92)
          and tuple(out.shape) == (2, 100), f"спектрограма {tuple(S.shape[1:])}")
    rng = np.random.default_rng(7)
    n = np.arange(3000)
    f = np.linspace(0.02, 0.2, 10)
    yv = rng.integers(0, 10, 400)
    X = np.sin(2 * np.pi * f[yv][:, None] * n) + rng.standard_normal((400, 3000))
    Xt = torch.from_numpy(cm.zscore(X).astype(np.float32)).unsqueeze(1)
    Yt = torch.from_numpy(yv)
    m = cm.ARCHS["cnn1d"](10)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    for _ in range(15):
        m.train()
        for i in range(0, 300, 50):
            loss = torch.nn.functional.cross_entropy(m(Xt[i:i + 50]), Yt[i:i + 50])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        acc = (m(Xt[300:]).argmax(1) == Yt[300:]).float().mean().item()
    check("1D-CNN навчається на простій задачі (контроль навчального циклу)", acc > 0.8, f"{acc:.0%}")


def main():
    t0 = time.time()
    for t in (test_generator, test_noise, test_data, test_stats, test_classical, test_nets):
        try:
            t()
        except Exception as e:
            check(f"{t.__name__} виконався без винятку", False, f"{type(e).__name__}: {e}")
            traceback.print_exc()
    bad = [r for r in RESULTS if not r[1]]
    print(f"\n══ Підсумок: {len(RESULTS) - len(bad)} з {len(RESULTS)} перевірок пройдено "
          f"за {(time.time() - t0) / 60:.1f} хв ══")
    for name, _, d in bad:
        print(f"   ПОМИЛКА: {name} {d}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
