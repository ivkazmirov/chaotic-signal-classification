"""Shared code for all scripts: parameters, signal generator, noise and interference models,
classical classifiers, neural networks, statistics and file helpers.

Generator: modified Chua system (RK4, step 0.01, 4000 steps, the first 1000 discarded, N = 3000 samples)
followed by k iterations of the logistic map. The class is the parameter alpha (100 values in [8.5, 11.2]).
"""
import json
import os
import platform
import sys

import numpy as np
from scipy.signal import spectrogram, welch
from scipy.stats import beta as beta_dist, binomtest

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    torch = nn = F = None

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(x, **kw):
        return x

M0, M1, BETA, GAMMA = -1.27, -0.68, 16.0, 0.05
DT, STEPS, WARMUP = 0.01, 4000, 1000
N_SIG = STEPS - WARMUP
IC0 = np.array([0.1, 0.2, 0.1, 0.0])
IC_SCALE = 0.1
MASTER_SEED = 20261101

ALPHAS = np.array([
    8.500, 8.530, 8.550, 8.580, 8.600, 8.630, 8.650, 8.680, 8.700, 8.750,
    8.780, 8.800, 8.830, 8.860, 8.890, 8.910, 8.940, 8.960, 8.990, 9.020,
    9.040, 9.070, 9.090, 9.120, 9.140, 9.170, 9.190, 9.240, 9.270, 9.290,
    9.320, 9.340, 9.370, 9.400, 9.430, 9.450, 9.480, 9.510, 9.530, 9.580,
    9.600, 9.630, 9.650, 9.680, 9.700, 9.730, 9.760, 9.780, 9.810, 9.860,
    9.890, 9.910, 9.940, 9.960, 9.990, 10.020, 10.040, 10.070, 10.090, 10.120,
    10.140, 10.170, 10.190, 10.220, 10.250, 10.270, 10.360, 10.380, 10.410, 10.430,
    10.460, 10.480, 10.510, 10.540, 10.560, 10.590, 10.610, 10.640, 10.660, 10.690,
    10.710, 10.740, 10.770, 10.790, 10.820, 10.840, 10.870, 10.890, 10.920, 10.940,
    10.970, 11.000, 11.020, 11.050, 11.070, 11.100, 11.120, 11.150, 11.170, 11.200])

SNR_TEST = [-20, -15, -10, -7, -5, -3, 0, 5, 10]
NPERSEG, NOVERLAP = 64, 32

CFG = dict(n_classes=100, test_per_snr=500, epochs=60, patience=8, batch=128,
           out_dir=os.environ.get("LPI_OUT", "lpi_results"))
FAST = dict(n_classes=10, test_per_snr=30, epochs=2, patience=2, batch=64,
            out_dir=os.environ.get("LPI_OUT", "lpi_results") + "_fast")
C = dict(CFG)
IS_FAST = False


def setup(fast=False):
    global IS_FAST
    IS_FAST = fast
    C.clear()
    C.update(FAST if fast else CFG)
    os.makedirs(C["out_dir"], exist_ok=True)
    import scipy
    import sklearn
    info = dict(python=sys.version, platform=platform.platform(), numpy=np.__version__,
                scipy=scipy.__version__, sklearn=sklearn.__version__, torch=getattr(torch, "__version__", None),
                master_seed=MASTER_SEED, config=C)
    with open(P("versions.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, default=str)


def init_worker(fast):
    """Configure a worker process exactly as the main process (needed on Windows)."""
    global IS_FAST
    IS_FAST = fast
    C.clear()
    C.update(FAST if fast else CFG)


def P(name):
    """Path in the results folder (models, JSON files, figures)."""
    return os.path.join(C["out_dir"], name)


def D(name):
    """Path in the dataset folder (LPI_DATA, or the results folder by default)."""
    d = os.environ.get("LPI_DATA", C["out_dir"]) + ("_fast" if IS_FAST and "LPI_DATA" in os.environ else "")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def rng_for(*keys):
    """Independent random stream for each dataset, class and SNR."""
    keys = [skey(k) if isinstance(k, str) else int(k) % (2 ** 32) for k in keys]
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, *keys]))


def skey(s):
    """Stable 63-bit key of a string (SHA-256; independent of PYTHONHASHSEED)."""
    import hashlib
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little") % (2 ** 63)


def alphas():
    return ALPHAS[:C["n_classes"]]


def _rhs(S, a):
    x, y, z, w = S
    g = M1 * x + 0.5 * (M0 - M1) * (np.abs(x + 1) - np.abs(x - 1))
    return np.stack([a * (y - x - g), x - y + z, -BETA * y, -GAMMA * z])


def rk4_step(S, a):
    k1 = _rhs(S, a)
    k2 = _rhs(S + DT / 2 * k1, a)
    k3 = _rhs(S + DT / 2 * k2, a)
    k4 = _rhs(S + DT * k3, a)
    return S + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def chua(alpha, ics):
    """Integrate the modified Chua system; ics: (n, 4). Returns x normalized to [0, 1], shape (n, 3000)."""
    S = np.asarray(ics, np.float64).T.copy()
    out = np.empty((N_SIG, S.shape[1]))
    for i in range(STEPS):
        S = rk4_step(S, alpha)
        if i >= WARMUP:
            out[i - WARMUP] = S[0]
    x = out.T
    if not np.all(np.isfinite(x)):
        raise RuntimeError("траєкторія розбіглась")
    lo, hi = x.min(1, keepdims=True), x.max(1, keepdims=True)
    return (x - lo) / (hi - lo + 1e-12)


def logistic(h, k):
    h = np.array(h, np.float64, copy=True)
    for _ in range(k):
        h = 4.0 * h * (1.0 - h)
    return h


def signals(k, cls, n, rng, new_ic):
    """n signals of class(es) cls: new realizations (random initial conditions) or the fixed realization u0."""
    cls = np.broadcast_to(np.asarray(cls), (n,))
    if new_ic:
        ics = IC0 + IC_SCALE * rng.standard_normal((n, 4))
        return logistic(chua(alphas()[cls], ics), k)
    return fixed_refs(k)[cls]


_REFS = {}


def fixed_refs(k):
    """References of the fixed realization u0 for all classes (cached on disk)."""
    if k not in _REFS:
        path = P(f"refs_k{k}.npy")
        if os.path.exists(path):
            _REFS[k] = np.load(path)
        else:
            base = chua(alphas(), np.tile(IC0, (len(alphas()), 1)))
            _REFS[k] = logistic(base, k)
            save_npz_atomic(path, None, arr=_REFS[k])
    return _REFS[k]


def awgn(H, snr_db, rng):
    """Additive white Gaussian noise; SNR = var(s) / sigma^2 per sample."""
    snr = np.broadcast_to(np.asarray(snr_db, float), (H.shape[0],))
    sig2 = H.var(1) / 10 ** (snr / 10)
    return H + rng.standard_normal(H.shape) * np.sqrt(sig2)[:, None]


def complex_env(H, snr_db, rng):
    """Composite interference: white or AR(1) thermal noise, narrowband tones and impulsive noise, drawn per example."""
    m, N = H.shape
    n = np.arange(N)
    ps = H.var(1)
    sig2 = ps / 10 ** (np.broadcast_to(np.asarray(snr_db, float), (m,)) / 10)
    e = rng.standard_normal((m, N))
    rho = np.where(rng.random(m) < 0.5, rng.uniform(0, 0.95, m), 0.0)
    w = e.copy()
    c = np.sqrt(1 - rho ** 2)
    for i in range(1, N):
        w[:, i] = rho * w[:, i - 1] + c * e[:, i]
    w *= np.sqrt(sig2)[:, None]
    imp = rng.random(m) < 0.5
    K = rng.uniform(100, 1000, m)
    mask = (rng.random((m, N)) < 0.01) & imp[:, None]
    w += mask * rng.standard_normal((m, N)) * np.sqrt(K * sig2)[:, None]
    jam = rng.random(m) < 0.7
    jsr = rng.uniform(0, 40, m)
    nt = rng.integers(1, 4, m)
    for t in range(3):
        on = jam & (nt > t)
        f = rng.uniform(0.005, 0.495, m)
        ph = rng.uniform(0, 2 * np.pi, m)
        amp = np.sqrt(2 * ps * 10 ** (jsr / 10) / nt) * on
        w += amp[:, None] * np.cos(2 * np.pi * f[:, None] * n + ph[:, None])
    return H + w


NOISE = {"awgn": awgn, "complex": complex_env}


def excise(R, thr=6.0):
    """Narrowband interference excision: zero spectral lines above thr times the median level."""
    R = np.asarray(R, np.float64)
    X = np.fft.rfft(R - R.mean(1, keepdims=True), axis=1)
    Pw = np.abs(X) ** 2
    X[Pw > thr * np.median(Pw, 1, keepdims=True)] = 0
    return np.fft.irfft(X, n=R.shape[1], axis=1)


def zscore(R):
    R = np.asarray(R, np.float64)
    return ((R - R.mean(-1, keepdims=True)) / (R.std(-1, keepdims=True) + 1e-12)).astype(np.float32)


def _spec_block(R):
    _, _, S = spectrogram(np.asarray(R, np.float64), fs=1.0, window="hann",
                          nperseg=NPERSEG, noverlap=NOVERLAP, axis=-1)
    img = np.log10(S + 1e-12)
    mu = img.mean(axis=(-2, -1), keepdims=True)
    sd = img.std(axis=(-2, -1), keepdims=True) + 1e-12
    return ((img - mu) / sd).astype(np.float32)


def to_spec(R, chunk=2000):
    """Log-magnitude STFT spectrogram (Hann 64/32), z-normalized, shape (n, 33, 92); computed in chunks."""
    R = np.atleast_2d(R)
    first = _spec_block(R[:min(chunk, len(R))])
    out = np.empty((len(R),) + first.shape[1:], np.float32)
    out[:len(first)] = first
    for i in range(len(first), len(R), chunk):
        out[i:i + chunk] = _spec_block(R[i:i + chunk])
    return out


def features(H):
    """117 features: Welch spectrum (33), histogram (20), normalized autocorrelation (lags 1-64)."""
    H = np.asarray(H, np.float64)
    _, p = welch(H, fs=1.0, window="hann", nperseg=64, axis=-1)
    psd = np.log10(p + 1e-12)
    lo, hi = np.percentile(H, [0.5, 99.5], axis=1)
    hist = np.stack([np.histogram(x, bins=20, range=(a, b + 1e-12), density=True)[0]
                     for x, a, b in zip(H, lo, hi)])
    x0 = H - H.mean(1, keepdims=True)
    S = np.fft.rfft(x0, n=2 * H.shape[1], axis=1)
    ac = np.fft.irfft(np.abs(S) ** 2, axis=1)[:, :65]
    return np.hstack([psd, hist, ac[:, 1:] / (ac[:, :1] + 1e-12)]).astype(np.float32), psd.shape[1]


def features_chunked(R, pre=None, chunk=4000, desc="ознаки"):
    out = []
    for i in tqdm(range(0, len(R), chunk), desc=desc):
        x = np.asarray(R[i:i + chunk], np.float64)
        if pre is not None:
            x = pre(x)
        out.append(features(zscore(x))[0])
    return np.concatenate(out)


def lda_fit_predict(Ftr, ytr, Fte):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ftr)
    lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(sc.transform(Ftr), ytr)
    return lda.predict(sc.transform(Fte))


def fisher(Fm, y):
    cls = np.unique(y)
    means = np.stack([Fm[y == c].mean(0) for c in cls])
    within = np.mean([Fm[y == c].var(0) for c in cls], 0)
    return float(np.mean(means.var(0) / (within + 1e-12)))


class Correlator:
    """Correlation receiver: (7) with exact references, (9) normalized correlation after excision."""
    def __init__(self, refs):
        self.refs = refs
        self.half = 0.5 * np.sum(refs ** 2, 1)
        self.c = refs - refs.mean(1, keepdims=True)
        self.cn = np.sum(self.c ** 2, 1)

    def coherent(self, R):
        return np.argmax(np.atleast_2d(R) @ self.refs.T - self.half, 1)

    def coherent_excised(self, R):
        Z = self.c / np.sqrt(self.cn)[:, None]
        return np.argmax(excise(R) @ Z.T, 1)


def union_bound_acc(refs, snr_db):
    """Lower bound on correlation-receiver accuracy from the union bound (8)."""
    from scipy.stats import norm
    D = np.sqrt(np.maximum(((refs[:, None, :] - refs[None, :, :]) ** 2).sum(-1), 0))
    np.fill_diagonal(D, np.inf)
    out = []
    for s in snr_db:
        sigma = np.sqrt(refs.var(1).mean() / 10 ** (s / 10))
        out.append(max(0.0, 1 - float(norm.sf(D / (2 * sigma)).sum(1).mean())))
    return out


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    m = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return max(0.0, c - m), min(1.0, c + m)


def acc(correct, chance=None):
    """Accuracy with Wilson interval, binomial p-value against chance and Clopper-Pearson upper limit."""
    k, n = int(np.sum(correct)), int(np.size(correct))
    lo, hi = wilson(k, n)
    p0 = 1 / C["n_classes"] if chance is None else chance
    return dict(acc=k / n, k=k, n=n, ci_lo=lo, ci_hi=hi,
                p=float(binomtest(k, n, p0, alternative="greater").pvalue),
                upper95=1.0 if k == n else float(beta_dist.ppf(0.95, k + 1, n - k)))


def per_snr(pred, y, snr, chance=None):
    out = {f"{s:g}": acc(pred[snr == s] == y[snr == s], chance) for s in SNR_TEST if np.any(snr == s)}
    out["all"] = acc(pred == y, chance)
    return out


def two_prop_p(k1, n1, k2, n2):
    """One-sided z-test that accuracy 1 exceeds accuracy 2 (independent samples)."""
    from scipy.stats import norm
    p = (k1 + k2) / (n1 + n2)
    se = np.sqrt(max(p * (1 - p) * (1 / n1 + 1 / n2), 1e-300))
    return float(norm.sf((k1 / n1 - k2 / n2) / se))


def mcnemar_p(ok1, ok2):
    """Exact one-sided McNemar test that method 1 is more accurate than method 2 on the same signals."""
    from scipy.stats import binomtest
    ok1, ok2 = np.asarray(ok1, bool), np.asarray(ok2, bool)
    b, c = int(np.sum(ok1 & ~ok2)), int(np.sum(~ok1 & ok2))
    p = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
    return float(p), b, c


def save_preds(name, preds):
    """Save per-signal predictions (used by the paired tests)."""
    names = list(preds)
    save_npz_atomic(P(name), names=np.array(names), **{f"p{i}": np.asarray(preds[n], np.int16) for i, n in enumerate(names)})


def load_preds(name):
    if not os.path.exists(P(name)):
        return None
    d = np.load(P(name))
    return {str(n): d[f"p{i}"] for i, n in enumerate(d["names"])}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


if nn is not None:
    class _Res(nn.Module):
        def __init__(self, i, o, s=1):
            super().__init__()
            self.conv = nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.Mish(),
                                      nn.Conv2d(o, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o))
            self.sc = nn.Sequential() if (s == 1 and i == o) else \
                nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

        def forward(self, x):
            return F.mish(self.conv(x) + self.sc(x))

    class ChaosResNetL(nn.Module):
        """2D residual network on spectrograms (9.12 M parameters)."""
        def __init__(self, nc):
            super().__init__()
            self.f = nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.Mish(),
                                   _Res(64, 128, 2), _Res(128, 256, 2), _Res(256, 512, 2),
                                   nn.AdaptiveAvgPool2d((2, 4)), nn.Flatten())
            self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(4096, 1024), nn.Mish(),
                                      nn.Dropout(0.3), nn.Linear(1024, nc))

        def forward(self, x):
            return self.head(self.f(x))

    class CNN1D(nn.Module):
        """1D convolutional network on raw samples (0.45 M parameters)."""
        def __init__(self, nc):
            super().__init__()
            def blk(i, o, k):
                return nn.Sequential(nn.Conv1d(i, o, k, 2, k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU())
            self.f = nn.Sequential(blk(1, 32, 7), blk(32, 64, 5), blk(64, 128, 5),
                                   blk(128, 128, 3), blk(128, 256, 3), blk(256, 256, 3))
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, nc))

        def forward(self, x):
            h = self.f(x)
            return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))

    class GRUNet(nn.Module):
        """Bidirectional two-layer GRU over 300 steps of 10 samples (0.50 M parameters)."""
        FRAME = 10

        def __init__(self, nc, hidden=128):
            super().__init__()
            self.inp = nn.Sequential(nn.Linear(self.FRAME, 64), nn.LayerNorm(64), nn.ReLU())
            self.gru = nn.GRU(64, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * hidden, nc))

        def forward(self, x):
            x = x.reshape(x.shape[0], -1, self.FRAME)
            h, _ = self.gru(self.inp(x))
            H = h.shape[-1] // 2
            last = torch.cat([h[:, -1, :H], h[:, 0, H:]], 1)
            return self.head(torch.cat([last, h.mean(1)], 1))

    ARCHS = {"resnet": ChaosResNetL, "cnn1d": CNN1D, "gru": GRUNet}


def net_input(arch, R):
    """Network input from raw (or already z-normalized) samples."""
    return to_spec(R) if arch == "resnet" else zscore(R)


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict(model, X, dev, bs=512):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(np.asarray(X[i:i + bs], np.float32)).unsqueeze(1).to(dev)
            out.append(model(xb).argmax(1).cpu().numpy())
    return np.concatenate(out)


def save_npz_atomic(path, _unused=None, arr=None, **arrays):
    """Write .npz/.npy through a temporary file so that an interruption leaves no truncated file."""
    tmp = path + ".tmp" + (".npy" if arr is not None else ".npz")
    if arr is not None:
        np.save(tmp, arr)
    else:
        np.savez(tmp, **arrays)
    os.replace(tmp, path)


def save_json(name, obj):
    tmp = P(name) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False, default=float)
    os.replace(tmp, P(name))


def load_json(name, default=None):
    path = P(name)
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return default if default is not None else {}
