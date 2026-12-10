#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HopeCryNet and SurProtoFed: grouped evaluation and federated training on two DBL cry corpora.

Protocol (applies to every experiment in this file)
  * Splits are grouped by recording ID (Dataset 2: the ID token before the first
    underscore of the file name; Dataset 1: one group per clip, because the
    instructional videos carry no infant identity). No ID appears in more than
    one partition.
  * Each split seed gives train 70% / validation 10% / test 20%, stratified by class.
  * The validation set is the only data used for early stopping, checkpoint
    choice, federated round choice and the MFO fitness. The test set is scored
    once, with the chosen checkpoint.
  * Augmented copies (6 per clip, each of the six transforms applied with p = 0.5)
    are generated once, off-line, and only for training clips.
  * Federated clients receive whole recording IDs, so one infant never sits in
    two clients. Prototypes are computed locally on each client and only the
    class means are sent to the server.

Usage (server, Python 3.10+, torch, librosa, scikit-learn >= 1.0):
  python pipeline.py --data_root data --out out --phase features
  python pipeline.py ... --phase smoke                 (2-minute check, writes nothing final)
  python pipeline.py ... --phase run --shard 0/3       (three terminals: 0/3, 1/3, 2/3)
  python pipeline.py ... --phase report                (tables and statistics)

Every job writes out/jobs/<job_id>.json and is skipped if that file exists,
so an interrupted shard can simply be started again.
"""
import os, sys, re, json, math, time, copy, random, argparse, csv, gc
from collections import defaultdict, Counter

import numpy as np

# ----------------------------------------------------------------------------
# 0. Configuration
# ----------------------------------------------------------------------------
CLASS_NAMES = ["eairh", "eh", "heh", "neh", "owh"]
DS_FOLDERS = {"ds1": "dunstan  337", "ds2": "1214 Collected Data"}
SPLIT_SEEDS = [42, 123, 456, 789, 1024]          # centralised: 5 grouped splits
FED_SEEDS = [42, 123, 456]                       # federated: first 3 splits
ABL_SEEDS = [42, 123, 456]                       # ablations: first 3 splits

CFG = dict(
    sr=16000, duration=2.0, n_mfcc=40, max_time_steps=200, hop_length=512,
    n_fft=2048, aug_per_sample=6,
    embed_dim=64, num_heads=4, window_size=16, ltm_hidden=64, persistent_tokens=4,
    cms_levels=3, ib_beta_max=1e-3, kan_grid=5, kan_order=3, num_classes=5,
    dropout=0.3,
    num_clients=5, fed_rounds=30, local_epochs=2, dirichlet_alpha=0.5,
    fedprox_mu=0.01, mfo_pop=10, mfo_iter=8,
    batch_size=32, lr=3e-4, weight_decay=1e-4, epochs=200, patience=30,
    label_smoothing=0.05, grad_clip=1.0,
)

ABLATIONS = {
    # name: dict of switches (all True in the full model)
    "full": {},
    "no_cms": {"cms": False},
    "no_ltm": {"ltm": False},
    "head_mlp": {"kan": False},
    "no_ib": {"ib": False},
    "no_selfmod": {"selfmod": False},
    "no_persistent": {"persistent": False},
    "no_aug": {"aug": False},
    "no_cms_no_ltm": {"cms": False, "ltm": False},
    "head_mlp_no_ltm": {"kan": False, "ltm": False},
    "head_mlp_no_cms": {"kan": False, "cms": False},
}
# Candidate front-ends, fixed in advance and selected on the mean VALIDATION macro-F1 over the five splits.
CANDS = {
    "stem_gn": {"stem": "gn"},                  # two conv blocks (GroupNorm) + max-pool before attention
    "stem_bn": {"stem": "bn"},                  # same with BatchNorm
    "stem_gn_mlp": {"stem": "gn", "kan": False},
    # round 2: three conv blocks as in the 1-D CNN (64-128-128, pool 2 each), projected to the embedding
    "cnn3_bn": {"stem": "bn3"},
    "cnn3_gn": {"stem": "gn3"},
}
FED_SW = {}                                      # HopeCryNet switches used in federated runs
FED_ALGS_MAIN = ["fedavg", "fedprox", "scaffold", "fedproto", "fedbn",
                 "surprotofed", "surprotofed_nomfo", "surprotofed_nosurprise"]
FED_ALGS_WARM = ["fedavg", "surprotofed"]
FED_SEC = ["fedavg", "surprotofed"]              # alpha sweep, partial participation
BASELINES = ["conv1d", "bilstm"]
DS1_FULL = {}                                    # set when DS1 uses a different validated front-end


# ----------------------------------------------------------------------------
# 1. Data: file list, groups, sources
# ----------------------------------------------------------------------------
def id_token(fname):
    return os.path.splitext(fname)[0].split("_")[0]


def heuristic_source(tok):
    """Same rule as metadata.csv (the per-clip provenance is not recorded)."""
    if re.fullmatch(r"1\d{3}", tok) or re.fullmatch(r"000\d{3}", tok):
        return "cryceleb_likely"
    if re.fullmatch(r"\d{1,3}", tok):
        return "online_or_volunteer"
    return "unknown"


def list_dataset(data_root, ds):
    root = os.path.join(data_root, DS_FOLDERS[ds])
    rows = []
    for ci, c in enumerate(CLASS_NAMES):
        d = os.path.join(root, c)
        if not os.path.isdir(d):
            raise FileNotFoundError("Missing class folder: " + d)
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".wav"):
                continue
            if ds == "ds1":
                group = "ds1_%s_%s" % (c, os.path.splitext(fn)[0])
                src = "dunstan_video"
            else:
                tok = id_token(fn)
                group = "ds2_" + tok
                src = heuristic_source(tok)
            rows.append(dict(path=os.path.join(d, fn), file=fn, label=ci,
                             group=group, source=src))
    return rows


# ----------------------------------------------------------------------------
# 2. Features (computed once, cached)
# ----------------------------------------------------------------------------
def _fix_len(y, n):
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def _mfcc(y, cfg):
    import librosa
    m = librosa.feature.mfcc(y=y, sr=cfg["sr"], n_mfcc=cfg["n_mfcc"],
                             n_fft=cfg["n_fft"], hop_length=cfg["hop_length"]).T
    m = (m - m.mean()) / (m.std() + 1e-8)
    T = cfg["max_time_steps"]
    if m.shape[0] < T:
        m = np.pad(m, ((0, T - m.shape[0]), (0, 0)))
    return m[:T].astype(np.float32)


def _augment(y, sr, rng):
    import librosa

    def tmask(v):
        s = rng.randint(0, max(1, len(v) - int(sr * 0.3)))
        e = min(len(v), s + int(sr * rng.uniform(0.05, 0.2)))
        v = v.copy(); v[s:e] = 0
        return v
    augs = [
        lambda v: v + rng.randn(len(v)).astype(np.float32) * rng.uniform(0.002, 0.02),
        lambda v: librosa.effects.pitch_shift(v, sr=sr, n_steps=rng.uniform(-2.5, 2.5)),
        lambda v: librosa.effects.time_stretch(v, rate=rng.uniform(0.85, 1.15)),
        lambda v: np.roll(v, rng.randint(-int(sr * 0.3), int(sr * 0.3))),
        lambda v: v * rng.uniform(0.6, 1.4),
        tmask,
    ]
    for fn in augs:
        if rng.rand() < 0.5:
            try:
                y = fn(y)
            except Exception:
                pass
    return y.astype(np.float32)


def _features_one(args):
    path, idx, cfg = args
    import librosa
    rng = np.random.RandomState(1000 + idx)
    n = int(cfg["sr"] * cfg["duration"])
    y, _ = librosa.load(path, sr=cfg["sr"], duration=cfg["duration"], res_type="scipy")
    if len(y) == 0:
        y = np.zeros(n, np.float32)
    y = _fix_len(y, n)
    base = _mfcc(y, cfg)
    augs = np.stack([_mfcc(_fix_len(_augment(y.copy(), cfg["sr"], rng), n), cfg)
                     for _ in range(cfg["aug_per_sample"])])
    return base, augs


def build_features(data_root, out, ds, n_jobs):
    fp = os.path.join(out, "features_%s.npz" % ds)
    if os.path.exists(fp):
        print("[features] exists:", fp)
        return
    rows = list_dataset(data_root, ds)
    print("[features] %s: %d clips, %d groups" % (ds, len(rows), len(set(r["group"] for r in rows))))
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_features_one)((r["path"], i, CFG)) for i, r in enumerate(rows))
    base = np.stack([r[0] for r in res]); aug = np.stack([r[1] for r in res])
    np.savez(fp, base=base, aug=aug,
             label=np.array([r["label"] for r in rows], np.int64),
             group=np.array([r["group"] for r in rows]),
             source=np.array([r["source"] for r in rows]),
             fname=np.array([r["file"] for r in rows]))
    print("[features] saved %s base=%s aug=%s in %.0fs" % (fp, base.shape, aug.shape, time.time() - t0))


_FEAT = {}


def load_features(out, ds):
    if ds not in _FEAT:
        z = np.load(os.path.join(out, "features_%s.npz" % ds), allow_pickle=False)
        _FEAT[ds] = {k: z[k] for k in z.files}
    return _FEAT[ds]


# ----------------------------------------------------------------------------
# 3. Grouped splits
# ----------------------------------------------------------------------------
def grouped_split(y, groups, seed, test_frac=0.2, val_frac_of_rest=0.125):
    """Stratified grouped train / val / test split (70/10/20)."""
    from sklearn.model_selection import StratifiedGroupKFold
    idx = np.arange(len(y))
    k_test = int(round(1 / test_frac))
    sgk = StratifiedGroupKFold(n_splits=k_test, shuffle=True, random_state=seed)
    tr_all, te = next(sgk.split(idx, y, groups))
    k_val = int(round(1 / val_frac_of_rest))
    sgk2 = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=seed + 1)
    a, b = next(sgk2.split(tr_all, y[tr_all], groups[tr_all]))
    tr, va = tr_all[a], tr_all[b]
    check_disjoint(groups, tr, va, te)
    return tr, va, te


def grouped_cv(y, groups, seed=42, k=5):
    from sklearn.model_selection import StratifiedGroupKFold
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = []
    for tr_all, te in sgk.split(np.arange(len(y)), y, groups):
        sgk2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=seed + 1)
        a, b = next(sgk2.split(tr_all, y[tr_all], groups[tr_all]))
        tr, va = tr_all[a], tr_all[b]
        check_disjoint(groups, tr, va, te)
        folds.append((tr, va, te))
    return folds


def check_disjoint(groups, *parts):
    sets = [set(groups[p].tolist()) for p in parts]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            inter = sets[i] & sets[j]
            assert not inter, "group leakage between partitions: %s" % list(inter)[:5]


def make_xy(F, idx, aug=True):
    """Original clips + their augmented copies (training only)."""
    X = [F["base"][idx]]; Y = [F["label"][idx]]; G = [F["group"][idx]]
    if aug:
        a = F["aug"][idx]                       # (n, A, T, M)
        n, A = a.shape[:2]
        X.append(a.reshape((n * A,) + a.shape[2:]))
        Y.append(np.repeat(F["label"][idx], A)); G.append(np.repeat(F["group"][idx], A))
    return np.concatenate(X), np.concatenate(Y), np.concatenate(G)


# ----------------------------------------------------------------------------
# 4. Model (same architecture as the paper; switches only for ablations)
# ----------------------------------------------------------------------------
def build_torch():
    import torch, torch.nn as nn, torch.nn.functional as F
    g = globals()
    g["torch"], g["nn"], g["F"] = torch, nn, F

    class SWA(nn.Module):
        def __init__(s, d, h, w, dr=0.1):
            super().__init__(); s.h, s.hd, s.w = h, d // h, w
            s.qkv = nn.Linear(d, 3 * d); s.proj = nn.Linear(d, d)
            s.drop = nn.Dropout(dr); s.norm = nn.LayerNorm(d); s._mask = {}

        def mask(s, T, dev):
            key = (T, str(dev))
            if key not in s._mask:
                i = torch.arange(T, device=dev)
                ok = (i[None, :] <= i[:, None]) & (i[None, :] >= i[:, None] - s.w)
                m = torch.full((T, T), -1e9, device=dev); m[ok] = 0.0
                s._mask[key] = m
            return s._mask[key]

        def forward(s, x):
            B, T, D = x.shape; r = x; x = s.norm(x)
            qkv = s.qkv(x).reshape(B, T, 3, s.h, s.hd).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            a = s.drop(F.softmax((q @ k.transpose(-2, -1)) / math.sqrt(s.hd) + s.mask(T, x.device), -1))
            return r + s.proj((a @ v).transpose(1, 2).reshape(B, T, D)), a

    class LTM(nn.Module):
        def __init__(s, d, h=64):
            super().__init__(); s.mem = nn.Sequential(nn.Linear(d, h), nn.GELU(), nn.Linear(h, d))
            s.kp = nn.Linear(d, d); s.vp = nn.Linear(d, d)
            s.g = nn.Sequential(nn.Linear(d, d), nn.Sigmoid()); s.n = nn.LayerNorm(d)

        def forward(s, x):
            h = s.n(x); k, v = s.kp(h), s.vp(h); p = s.mem(k)
            su = (p - v).pow(2).mean(-1, keepdim=True); g = s.g(su.expand_as(h) * h)
            return g * p + (1 - g) * x, su.squeeze(-1)

    class IBG(nn.Module):
        def __init__(s, d, on=True):
            super().__init__(); s.on = on; s.n = nn.LayerNorm(d)
            s.mu = nn.Linear(d, d); s.lv = nn.Linear(d, d) if on else None

        def forward(s, x):
            h = s.n(x); mu = s.mu(h)
            if not s.on:
                z0 = torch.zeros((), device=x.device)
                return mu, z0, None, mu
            lv = s.lv(h)
            z = mu + (0.5 * lv).exp() * torch.randn_like(lv) if s.training else mu
            kld = -0.5 * (1 + lv - mu.pow(2) - lv.exp())          # (..., d)
            return z, kld.sum(-1).mean(), kld, mu

    class CMS(nn.Module):
        def __init__(s, d, L=3, ib=True):
            super().__init__(); s.L = L
            s.lvs = nn.ModuleList([nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
                                   for _ in range(L)])
            s.ibs = nn.ModuleList([IBG(d, ib) for _ in range(L)])
            s.w = nn.Parameter(torch.ones(L) / L)

        def forward(s, x):
            B, T, D = x.shape; w = F.softmax(s.w, 0); tk = 0.0; outs = []; info = []
            for i, (l, ib) in enumerate(zip(s.lvs, s.ibs)):
                st = 2 ** i
                xi = x[:, ::st, :] if (st > 1 and T > st) else x
                h, kl, kld, mu = ib(l(xi))
                if h.shape[1] != T:
                    h = F.interpolate(h.transpose(1, 2), size=T, mode="linear",
                                      align_corners=False).transpose(1, 2)
                tk = tk + kl; outs.append(h * w[i]); info.append((kld, mu))
            return sum(outs), tk, w, info

    class SM(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.m = nn.Sequential(nn.Linear(d * 2, d), nn.GELU(), nn.Linear(d, d), nn.Tanh())
            s.g = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())

        def forward(s, a, b):
            return a + s.g(a) * s.m(torch.cat([a, b], -1))

    class KAN(nn.Module):
        def __init__(s, i, o, g=5, p=3):
            super().__init__(); nb = g + p
            s.c = nn.Parameter(torch.randn(i, o, nb) * 0.05); s.r = nn.Linear(i, o)
            k = torch.linspace(-1.5, 1.5, g + 2 * p + 1)
            s.register_buffer("ct", k[:nb]); s.register_buffer("wd", (k[1] - k[0]) * (p + 1) / 2 * torch.ones(1))

        def forward(s, x):
            b = torch.exp(-0.5 * ((torch.tanh(x).unsqueeze(-1) - s.ct) / (s.wd + 1e-6)).pow(2))
            return torch.einsum("bin,ion->bo", b, s.c) + s.r(x)

    class Head(nn.Module):
        def __init__(s, d, nc, cfg, kan=True, ib=True):
            super().__init__(); s.ib = IBG(d, ib); s.n = nn.LayerNorm(d); s.dr = nn.Dropout(0.2)
            if kan:
                s.l1 = KAN(d, d, cfg["kan_grid"], cfg["kan_order"]); s.l2 = KAN(d, nc, cfg["kan_grid"], cfg["kan_order"])
            else:
                s.l1 = nn.Linear(d, d); s.l2 = nn.Linear(d, nc)

        def forward(s, x):
            z, kl, kld, mu = s.ib(x)
            return s.l2(s.dr(F.gelu(s.n(s.l1(z))))), kl

    class AN(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.rc = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Linear(d * 2, d))
            s.sc = nn.Sequential(nn.Linear(d, 32), nn.GELU(), nn.Linear(32, 1), nn.Sigmoid())

        def forward(s, z):
            return s.sc(z).squeeze(-1), F.mse_loss(s.rc(z), z.detach(), reduction="none").mean()

    class ConvStem(nn.Module):
        """Local spectral-temporal features: two Conv1d blocks over time, then max-pool by 2."""
        def __init__(s, M, D, kind, dr):
            super().__init__()
            mk = (lambda c: nn.GroupNorm(8, c)) if kind.startswith("gn") else (lambda c: nn.BatchNorm1d(c))
            s.deep = kind.endswith("3")
            ch = [(M, 64), (64, 128), (128, 128)] if s.deep else [(M, D), (D, D)]
            s.conv = nn.ModuleList([nn.Conv1d(i, o, 5, padding=2) for i, o in ch])
            s.norm = nn.ModuleList([mk(o) for _, o in ch])
            s.pool = nn.MaxPool1d(2); s.dr = nn.Dropout(dr)
            s.proj = nn.Linear(128, D) if s.deep else None

        def forward(s, x):
            h = x.transpose(1, 2)
            for c, n in zip(s.conv, s.norm):
                h = F.gelu(n(c(h)))
                if s.deep:
                    h = s.pool(h)
            if not s.deep:
                h = s.pool(h)
            h = h.transpose(1, 2)
            if s.deep:
                h = s.proj(h)
            return s.dr(h)

    class HopeCryNet(nn.Module):
        def __init__(s, cfg, sw=None):
            super().__init__(); sw = dict(sw or {}); s.sw = sw; D = cfg["embed_dim"]
            on = lambda k: sw.get(k, True)
            if sw.get("stem"):
                s.inp = ConvStem(cfg["n_mfcc"], D, sw["stem"], cfg["dropout"])
            else:
                s.inp = nn.Sequential(nn.Linear(cfg["n_mfcc"], D), nn.GELU(), nn.LayerNorm(D), nn.Dropout(cfg["dropout"]))
            s.P = cfg["persistent_tokens"] if on("persistent") else 0
            s.pm = nn.Parameter(torch.randn(1, s.P, D) * 0.02) if s.P else None
            s.stm = SWA(D, cfg["num_heads"], cfg["window_size"], cfg["dropout"])
            s.ltm = LTM(D, cfg["ltm_hidden"]) if on("ltm") else None
            s.sm = SM(D) if (on("selfmod") and on("ltm")) else None
            s.cms = CMS(D, cfg["cms_levels"], on("ib")) if on("cms") else None
            s.pa = nn.Linear(D, 1); s.pn = nn.LayerNorm(D)
            s.cls = Head(D, cfg["num_classes"], cfg, kan=on("kan"), ib=on("ib"))
            s.anom = AN(D)

        def forward(s, x, inter=False):
            x = s.inp(x)
            if s.P:
                x = torch.cat([s.pm.expand(x.size(0), -1, -1), x], 1)
            so, sa = s.stm(x)
            if s.ltm is not None:
                lo, surp = s.ltm(so)
                mod = s.sm(so, lo) if s.sm is not None else lo
            else:
                surp = torch.zeros(so.shape[:2], device=so.device); mod = so
            ckl = torch.zeros((), device=x.device); info = None
            if s.cms is not None:
                mod, ckl, cw, info = s.cms(mod)
            h = s.pn(mod); pw = F.softmax(s.pa(h), 1); pooled = (h * pw).sum(1)
            logits, hkl = s.cls(pooled)
            an, rl = s.anom(pooled)
            out = {"logits": logits, "kl": ckl + hkl, "recon": rl, "surprise": surp,
                   "pooled": pooled, "attn": pw.squeeze(-1), "anomaly": an}
            if inter:
                out["cms_info"] = info
                out["cms_w"] = F.softmax(s.cms.w, 0) if s.cms is not None else None
            return out

    # ---- external baselines (simple, fully specified) ----
    class Conv1D(nn.Module):
        def __init__(s, cfg):
            super().__init__(); M = cfg["n_mfcc"]; nc = cfg["num_classes"]
            L = []
            for i, o in [(M, 64), (64, 128), (128, 128)]:
                L += [nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
            s.f = nn.Sequential(*L); s.dr = nn.Dropout(0.3); s.fc = nn.Linear(128, nc)

        def forward(s, x, inter=False):
            h = s.f(x.transpose(1, 2)).mean(-1)
            return {"logits": s.fc(s.dr(h)), "kl": torch.zeros((), device=x.device),
                    "recon": torch.zeros((), device=x.device), "pooled": h}

    class BiLSTM(nn.Module):
        def __init__(s, cfg, conv=False):
            super().__init__(); M = cfg["n_mfcc"]; nc = cfg["num_classes"]; s.conv = conv
            if conv:
                s.c = nn.Sequential(nn.Conv1d(M, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
                                    nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2))
                M = 64
            s.r = nn.LSTM(M, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
            s.fc = nn.Linear(256, nc)

        def forward(s, x, inter=False):
            if s.conv:
                x = s.c(x.transpose(1, 2)).transpose(1, 2)
            h, _ = s.r(x); h = h.mean(1)
            return {"logits": s.fc(h), "kl": torch.zeros((), device=x.device),
                    "recon": torch.zeros((), device=x.device), "pooled": h}

    g["HopeCryNet"], g["Conv1D"], g["BiLSTM"] = HopeCryNet, Conv1D, BiLSTM
    g["DEVICE"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True


def set_variant(v, fed_sel=None):
    """Make CANDS[v] the full model: every ablation and every federated run is built on top of it."""
    base = dict(CANDS[v])
    for k in list(ABLATIONS):
        ABLATIONS[k] = dict(base, **ABLATIONS[k])
    FED_SW.clear(); FED_SW.update({k: x for k, x in base.items() if k != "aug"})
    for alg in ("surprotofed_v2", "surprotofed_v2sc"):
        if alg not in FED_ALGS_MAIN:
            FED_ALGS_MAIN.append(alg)
    if fed_sel:
        for a_ in (fed_sel + "_nomfo", fed_sel + "_nosurprise"):   # ablations of the selected procedure
            if fed_sel != "surprotofed" and a_ not in FED_ALGS_MAIN:
                FED_ALGS_MAIN.append(a_)
        for L in (FED_ALGS_WARM, FED_SEC):
            L[:] = [fed_sel if x == "surprotofed" else x for x in L]
    if "scaffold" not in FED_SEC:
        FED_SEC.append("scaffold")


def make_model(kind, sw=None):
    if kind == "hopecrynet":
        return HopeCryNet(CFG, sw)
    if kind == "conv1d":
        return Conv1D(CFG)
    if kind == "bilstm":
        return BiLSTM(CFG, conv=False)
    if kind == "cnn_bilstm":
        return BiLSTM(CFG, conv=True)
    raise ValueError(kind)


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def loader(X, Y, shuffle, bs=None, drop=False, seed=0):
    from torch.utils.data import TensorDataset, DataLoader
    gen = torch.Generator(); gen.manual_seed(seed)
    return DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(Y)),
                      batch_size=bs or CFG["batch_size"], shuffle=shuffle, drop_last=drop,
                      generator=gen if shuffle else None, num_workers=0, pin_memory=True)


# ----------------------------------------------------------------------------
# 5. Evaluation helpers
# ----------------------------------------------------------------------------
def predict(model, X):
    model.eval(); P = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i:i + 256]).to(DEVICE)
            P.append(F.softmax(model(xb)["logits"], -1).cpu().numpy())
    return np.concatenate(P)


def metrics(y, prob):
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                                 precision_recall_fscore_support, roc_auc_score,
                                 average_precision_score, confusion_matrix)
    pred = prob.argmax(1); K = len(CLASS_NAMES)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(K), zero_division=0)
    yb = np.eye(K)[y]
    roc, pr = [], []
    for k in range(K):
        if yb[:, k].min() == yb[:, k].max():
            roc.append(float("nan")); pr.append(float("nan"))
        else:
            roc.append(float(roc_auc_score(yb[:, k], prob[:, k])))
            pr.append(float(average_precision_score(yb[:, k], prob[:, k])))
    return dict(acc=float(accuracy_score(y, pred)), bacc=float(balanced_accuracy_score(y, pred)),
                f1_macro=float(f1_score(y, pred, average="macro", zero_division=0)),
                f1_weighted=float(f1_score(y, pred, average="weighted", zero_division=0)),
                prec=p.tolist(), rec=r.tolist(), f1=f.tolist(), support=s.tolist(),
                roc_auc=roc, pr_auc=pr, macro_roc_auc=float(np.nanmean(roc)), macro_pr_auc=float(np.nanmean(pr)),
                cm=confusion_matrix(y, pred, labels=range(K)).tolist())


def val_score(y, prob):
    from sklearn.metrics import f1_score
    pred = prob.argmax(1)
    return (f1_score(y, pred, average="macro", zero_division=0), float((pred == y).mean()))


# ----------------------------------------------------------------------------
# 6. Centralised training (selection on validation only)
# ----------------------------------------------------------------------------
def train_central(model, Xtr, Ytr, Xva, Yva, seed, max_epochs=None, log_kl=False):
    set_seed(seed); model = model.to(DEVICE)
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
    opt = AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sch = CosineAnnealingWarmRestarts(opt, T_0=20, T_mult=2, eta_min=1e-6)
    cc = np.bincount(Ytr, minlength=CFG["num_classes"]).astype(np.float64)
    w = torch.tensor(len(Ytr) / (CFG["num_classes"] * cc + 1e-6), dtype=torch.float32, device=DEVICE)
    ce = nn.CrossEntropyLoss(weight=w, label_smoothing=CFG["label_smoothing"])
    tl = loader(Xtr, Ytr, True, drop=True, seed=seed)
    best, best_state, pc, hist = (-1, -1), None, 0, defaultdict(list)
    E = max_epochs or CFG["epochs"]; t0 = time.time()
    for ep in range(1, E + 1):
        beta = min(CFG["ib_beta_max"], CFG["ib_beta_max"] * ep / 30.0)
        model.train(); tot, n = 0.0, 0
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
            opt.zero_grad(set_to_none=True); o = model(xb)
            loss = ce(o["logits"], yb) + beta * o["kl"] + 0.05 * o["recon"]
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"]); opt.step()
            tot += loss.item() * len(yb); n += len(yb)
        sch.step()
        pv = predict(model, Xva); sc = val_score(Yva, pv)
        hist["epoch"].append(ep); hist["train_loss"].append(tot / max(n, 1))
        hist["val_f1"].append(sc[0]); hist["val_acc"].append(sc[1])
        if sc > best:
            best, pc = sc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            hist["best_epoch"] = ep
        else:
            pc += 1
        if pc >= CFG["patience"]:
            break
    model.load_state_dict(best_state)
    hist["epochs_run"] = ep; hist["time_s"] = time.time() - t0
    hist["opt_steps_per_epoch"] = len(tl); hist["train_samples"] = int(len(Ytr))
    return model, dict(hist)


# ----------------------------------------------------------------------------
# 7. Federated learning
# ----------------------------------------------------------------------------
def dirichlet_groups(y, groups, n_clients, alpha, seed, floor=0.05):
    """Dirichlet label skew over recording IDs: every ID goes to one client."""
    rng = np.random.RandomState(seed)
    ug = np.unique(groups)
    glabel = {gname: Counter(y[groups == gname].tolist()).most_common(1)[0][0] for gname in ug}
    clients = [[] for _ in range(n_clients)]
    for c in range(CFG["num_classes"]):
        gs = [gname for gname in ug if glabel[gname] == c]; rng.shuffle(gs)
        p = np.maximum(rng.dirichlet([alpha] * n_clients), floor); p /= p.sum()
        cuts = (np.cumsum(p) * len(gs)).astype(int)[:-1]
        for k, part in enumerate(np.split(np.array(gs, dtype=object), cuts)):
            clients[k].extend(part.tolist())
    out = []
    for cg in clients:
        s = set(cg)
        ix = np.array([i for i, gname in enumerate(groups.tolist()) if gname in s], dtype=np.int64)
        if len(ix):
            out.append(ix)
    return out


class MFO(object):
    def __init__(s, n, d, it, rng):
        s.n, s.d, s.it, s.rng = n, d, it, rng

    def optimize(s, fn):
        m = s.rng.uniform(0.05, 1.0, (s.n, s.d)); f = np.array([fn(x) for x in m])
        ix = np.argsort(f); fl, ff = m[ix].copy(), f[ix].copy(); b, bf = fl[0].copy(), ff[0]
        for t in range(s.it):
            nf = max(1, int(s.n - t * (s.n - 1) / s.it)); a = -1 + t * (-1) / s.it
            for i in range(s.n):
                j = i % nf; dd = abs(fl[j] - m[i]); r = s.rng.uniform(a, 1, s.d)
                m[i] = np.clip(dd * np.exp(r) * np.cos(2 * np.pi * r) + fl[j], 0.05, 2.0)
            f = np.array([fn(x) for x in m]); cb = np.vstack([m, fl]); cf = np.concatenate([f, ff])
            ix = np.argsort(cf)[:s.n]; fl, ff = cb[ix].copy(), cf[ix].copy()
            if ff[0] < bf:
                b, bf = fl[0].copy(), ff[0]
        b = np.maximum(b, 1e-6)
        return b / b.sum()


def is_norm_key(k):
    return (".n." in k or ".norm." in k or k.startswith("pn.") or ".pn." in k or "inp.2." in k
            or re.search(r"lvs\.\d+\.3\.", k) is not None)


def run_federated(alg, F_, tr, va, te, seed, alpha, init_state=None, part=1.0,
                  client_idx=None, rounds=None, local_epochs=None):
    """Returns test metrics of the round with the best VALIDATION macro-F1."""
    set_seed(seed); rng = np.random.RandomState(seed)
    R = rounds or CFG["fed_rounds"]; LE = local_epochs or CFG["local_epochs"]
    if client_idx is None:
        cl = dirichlet_groups(F_["label"][tr], F_["group"][tr], CFG["num_clients"], alpha, seed)
        client_idx = [tr[c] for c in cl]
    data = []
    for ci in client_idx:
        X, Y, _ = make_xy(F_, ci, aug=True)
        data.append((X, Y))
    Xva, Yva = F_["base"][va], F_["label"][va]; Xte, Yte = F_["base"][te], F_["label"][te]
    gm = HopeCryNet(CFG, FED_SW).to(DEVICE)
    if init_state is not None:
        gm.load_state_dict(init_state)
    nC = len(data)
    keys = list(gm.state_dict().keys())
    use_proto = alg in ("fedproto",) or alg.startswith("surprotofed")
    v2 = alg.startswith("surprotofed_v2")
    scaf = alg == "scaffold" or alg.startswith("surprotofed_v2sc")
    pw = 0.1 if v2 else 0.3
    local_norm = {}
    if alg == "fedbn":
        local_norm = {c: {k: v.clone() for k, v in gm.state_dict().items() if is_norm_key(k)} for c in range(nC)}
    c_glob = {k: torch.zeros_like(v) for k, v in gm.state_dict().items() if v.dtype.is_floating_point}
    c_loc = [copy.deepcopy(c_glob) for _ in range(nC)] if scaf else None

    def client_protos(model, X, Y):
        """Run on the client: class means of pooled embeddings (only these leave the client)."""
        model.eval(); P = torch.zeros(CFG["num_classes"], CFG["embed_dim"]); cnt = torch.zeros(CFG["num_classes"])
        with torch.no_grad():
            for i in range(0, len(X), 256):
                o = model(torch.from_numpy(X[i:i + 256]).to(DEVICE))["pooled"].cpu()
                yb = torch.from_numpy(Y[i:i + 256])
                for k in range(CFG["num_classes"]):
                    m = yb == k
                    if m.any():
                        P[k] += o[m].sum(0); cnt[k] += m.sum()
        return P, cnt

    def server_protos(plist):
        S = sum(p for p, _ in plist); C = sum(c for _, c in plist)
        return F.normalize(S / C.clamp(min=1).unsqueeze(1), dim=-1).to(DEVICE)

    protos = server_protos([client_protos(gm, X, Y) for X, Y in data]) if use_proto else None
    hist = defaultdict(list); best = (-1, -1); best_state = None
    from torch.optim import AdamW
    nsel = max(1, int(round(nC * part)))
    for rnd in range(1, R + 1):
        gstate = {k: v.detach().clone() for k, v in gm.state_dict().items()}
        sel = sorted(rng.choice(nC, nsel, replace=False).tolist()) if nsel < nC else list(range(nC))
        states, models, plist, sizes = [], [], [], []
        for c in sel:
            X, Y = data[c]; cm = copy.deepcopy(gm)
            if alg == "fedbn":
                sd = cm.state_dict(); sd.update(local_norm[c]); cm.load_state_dict(sd)
            cm.train(); opt = AdamW(cm.parameters(), lr=CFG["lr"] * 0.5, weight_decay=CFG["weight_decay"])
            ce = nn.CrossEntropyLoss(label_smoothing=CFG["label_smoothing"])
            dl = loader(X, Y, True, seed=seed * 100 + rnd * 10 + c); steps = 0
            pnames = dict(cm.named_parameters())
            gsum = {n: torch.zeros_like(p_) for n, p_ in pnames.items()} if scaf else None
            for _ in range(LE):
                for xb, yb in dl:
                    xb, yb = xb.to(DEVICE, non_blocking=True), yb.to(DEVICE, non_blocking=True)
                    opt.zero_grad(set_to_none=True); o = cm(xb); loss = ce(o["logits"], yb)
                    if alg == "fedprox" or alg.startswith("surprotofed"):
                        loss = loss + (CFG["fedprox_mu"] / 2) * sum(
                            (p - gstate[n]).pow(2).sum() for n, p in pnames.items())
                    if use_proto:
                        loss = loss + pw * F.cross_entropy(
                            F.normalize(o["pooled"], dim=-1) @ protos.T / 0.2, yb)
                    if alg.startswith("surprotofed"):
                        loss = loss + 5e-4 * o["kl"] + 0.02 * o["recon"]
                    loss.backward(); nn.utils.clip_grad_norm_(cm.parameters(), CFG["grad_clip"])
                    if scaf:
                        # Option I of SCAFFOLD: the client control variate is the mean local gradient,
                        # which stays on the gradient scale when AdamW is used for the local steps.
                        for n, p in pnames.items():
                            if p.grad is not None:
                                gsum[n].add_(p.grad.detach())
                                p.grad.add_(c_glob[n] - c_loc[c][n])
                    opt.step(); steps += 1
            sd = {k: v.detach().clone() for k, v in cm.state_dict().items()}
            if scaf:
                for n in pnames:
                    c_new = gsum[n] / max(steps, 1)
                    c_loc[c][n + "__delta"] = c_new - c_loc[c][n]; c_loc[c][n] = c_new
            if alg == "fedbn":
                local_norm[c] = {k: sd[k].clone() for k in local_norm[c]}
            states.append(sd); models.append(cm); sizes.append(len(Y))
            if use_proto:
                plist.append(client_protos(cm, X, Y))
        # ---------------- aggregation ----------------
        sizes = np.array(sizes, np.float64); wts = sizes / sizes.sum()
        if alg.startswith("surprotofed") and not alg.endswith("_nosurprise"):
            sup = []
            for cm, c in zip(models, sel):
                X, _ = data[c]; cm.eval(); s_ = 0.0
                with torch.no_grad():
                    for i in range(0, len(X), 256):
                        s_ += cm(torch.from_numpy(X[i:i + 256]).to(DEVICE))["surprise"].mean(1).sum().item()
                sup.append(s_ / len(X))
            sup = np.array(sup)
            sn = (sup - sup.min()) / (sup.max() - sup.min() + 1e-8) if sup.std() > 1e-8 else np.zeros(len(sup))
            sw = np.exp(2.0 * sn); sw /= sw.sum()
        else:
            sw = wts.copy()
        new = {}
        for k in keys:
            st = torch.stack([s[k].float() for s in states])
            if alg.startswith("surprotofed"):
                if k.startswith("stm.") and not v2:
                    new[k] = 0.5 * gstate[k].float() + 0.5 * sum(sw[i] * st[i] for i in range(len(sel)))
                else:
                    new[k] = sum(sw[i] * st[i] for i in range(len(sel)))
            else:
                new[k] = sum(wts[i] * st[i] for i in range(len(sel)))
            new[k] = new[k].to(gstate[k].dtype)
        if (alg in ("surprotofed", "surprotofed_nosurprise") or v2) and not alg.endswith("_nomfo"):
            cms_keys = [k for k in keys if k.startswith("cms.")]
            stacks = {k: torch.stack([s[k].float() for s in states]) for k in cms_keys}
            Xv_t = torch.from_numpy(Xva).to(DEVICE); Yv_t = torch.from_numpy(Yva).to(DEVICE)

            def fit(wv):
                wv = np.maximum(wv, 1e-6); wv = wv / wv.sum(); ts = dict(new)
                for k in cms_keys:
                    ts[k] = sum(float(wv[i]) * stacks[k][i] for i in range(len(sel)))
                gm.load_state_dict(ts); gm.eval()
                with torch.no_grad():
                    return F.cross_entropy(gm(Xv_t)["logits"], Yv_t).item()
            mw = MFO(CFG["mfo_pop"], len(sel), CFG["mfo_iter"], rng).optimize(fit)
            for k in cms_keys:
                new[k] = sum(float(mw[i]) * stacks[k][i] for i in range(len(sel)))
            hist["mfo_w"].append(mw.tolist())
        if alg == "fedbn":
            for k in local_norm[0]:     # server copy for evaluation: mean of client-local norms
                new[k] = sum(local_norm[c][k].float() for c in range(nC)) / nC
        if scaf:
            for n in c_glob:
                ds_ = [c_loc[c].pop(n + "__delta") for c in sel if (n + "__delta") in c_loc[c]]
                if ds_:
                    c_glob[n] = c_glob[n] + sum(ds_) / nC
        gm.load_state_dict(new)
        if use_proto:
            protos = server_protos(plist)
        pv = predict(gm, Xva); sc = val_score(Yva, pv)
        hist["round"].append(rnd); hist["val_f1"].append(sc[0]); hist["val_acc"].append(sc[1])
        hist["client_w"].append(sw.tolist())
        if sc > best:
            best = sc; best_state = {k: v.detach().cpu().clone() for k, v in gm.state_dict().items()}
            hist["best_round"] = rnd
        del models, states
    gm.load_state_dict(best_state)
    pt = predict(gm, Xte)
    hist["client_sizes"] = [int(len(d[1])) for d in data]
    hist["client_class_counts"] = [np.bincount(F_["label"][ci], minlength=5).tolist() for ci in client_idx]
    return pt, dict(hist), gm


# ----------------------------------------------------------------------------
# 8. Job list
# ----------------------------------------------------------------------------
def job_list():
    J = []
    for ds in ["ds1", "ds2"]:
        for s in SPLIT_SEEDS:
            J.append(dict(id="central_%s_s%d" % (ds, s), kind="central", ds=ds, seed=s, model="hopecrynet", abl="full"))
        for f in range(5):
            J.append(dict(id="cv_%s_f%d" % (ds, f), kind="cv", ds=ds, fold=f, seed=42, model="hopecrynet", abl="full"))
        for b in BASELINES:
            for s in SPLIT_SEEDS:
                J.append(dict(id="base_%s_%s_s%d" % (b, ds, s), kind="central", ds=ds, seed=s, model=b, abl="full"))
    for c in CANDS:
        for ds in ["ds2", "ds1"]:
            for s in SPLIT_SEEDS:
                J.append(dict(id="cand_%s_%s_s%d" % (c, ds, s), kind="central", ds=ds, seed=s, model="hopecrynet", abl=c))
    for a in ABLATIONS:
        if a == "full":
            continue
        for s in ABL_SEEDS:
            J.append(dict(id="abl_%s_ds2_s%d" % (a, s), kind="central", ds="ds2", seed=s, model="hopecrynet", abl=a))
    for s in [42, 123, 456]:
        J.append(dict(id="xcorpus_ds2to1_s%d" % s, kind="xcorpus", src="ds2", dst="ds1", seed=s))
        J.append(dict(id="xcorpus_ds1to2_s%d" % s, kind="xcorpus", src="ds1", dst="ds2", seed=s))
    for s in FED_SEEDS:
        for alg in FED_ALGS_MAIN:
            J.append(dict(id="fed_%s_cold_a0.5_s%d" % (alg, s), kind="fed", ds="ds2", alg=alg, init="cold", alpha=0.5, seed=s, part=1.0))
        for alg in FED_ALGS_WARM:
            J.append(dict(id="fed_%s_warm_a0.5_s%d" % (alg, s), kind="fed", ds="ds2", alg=alg, init="warm", alpha=0.5, seed=s, part=1.0))
        for a in [0.1, 1.0]:
            for alg in FED_SEC:
                J.append(dict(id="fed_%s_cold_a%s_s%d" % (alg, a, s), kind="fed", ds="ds2", alg=alg, init="cold", alpha=a, seed=s, part=1.0))
        for p in [0.6]:
            for alg in FED_SEC:
                J.append(dict(id="fed_%s_cold_a0.5_p%s_s%d" % (alg, p, s), kind="fed", ds="ds2", alg=alg, init="cold", alpha=0.5, seed=s, part=p))
        for alg in ["fedavg", "fedproto"] + [x for x in FED_SEC if x not in ("fedavg",)]:
            J.append(dict(id="fedsrc_%s_s%d" % (alg, s), kind="fedsrc", alg=alg, seed=s))
    # warm-start jobs need the matching centralised run: put them last
    J.sort(key=lambda j: (j.get("init") == "warm", j["kind"] == "fed", j["id"]))
    return J


def run_job(j, out, quick=False):
    t0 = time.time(); res = dict(job=j)
    E = 2 if quick else None; R = 2 if quick else None; LE = 1 if quick else None
    if j["kind"] in ("central", "cv"):
        F_ = load_features(out, j["ds"])
        if j["kind"] == "central":
            tr, va, te = grouped_split(F_["label"], F_["group"], j["seed"])
        else:
            tr, va, te = grouped_cv(F_["label"], F_["group"], 42)[j["fold"]]
        sw = ABLATIONS[j["abl"]] if j["abl"] in ABLATIONS else CANDS[j["abl"]]
        if j["abl"] == "full" and j["ds"] == "ds1" and DS1_FULL:
            sw = DS1_FULL
        Xtr, Ytr, _ = make_xy(F_, tr, aug=sw.get("aug", True))
        model = make_model(j["model"], {k: v for k, v in sw.items() if k != "aug"})
        model, h = train_central(model, Xtr, Ytr, F_["base"][va], F_["label"][va], j["seed"], E)
        pt = predict(model, F_["base"][te])
        res.update(hist=h, n_params=int(sum(p.numel() for p in model.parameters())))
        if j["model"] == "hopecrynet" and (j["abl"] == "full" or j["abl"] in CANDS) and j["kind"] == "central":
            torch.save(model.state_dict(), os.path.join(out, "models", j["id"] + ".pt"))
    elif j["kind"] == "xcorpus":
        S, D = load_features(out, j["src"]), load_features(out, j["dst"])
        tr, va, _ = grouped_split(S["label"], S["group"], j["seed"])
        Xtr, Ytr, _ = make_xy(S, tr, aug=True)
        swx = DS1_FULL if (j["src"] == "ds1" and DS1_FULL) else ABLATIONS["full"]
        model, h = train_central(make_model("hopecrynet", swx), Xtr, Ytr, S["base"][va], S["label"][va], j["seed"], E)
        te = np.arange(len(D["label"])); pt = predict(model, D["base"]); F_ = D
        res.update(hist=h)
    elif j["kind"] == "fed":
        F_ = load_features(out, j["ds"])
        tr, va, te = grouped_split(F_["label"], F_["group"], j["seed"])
        init = None
        if j["init"] == "warm":
            mp = os.path.join(out, "models", "central_%s_s%d.pt" % (j["ds"], j["seed"]))
            if not os.path.exists(mp):
                raise RuntimeError("warm start needs " + mp)
            init = torch.load(mp, map_location=DEVICE)
        pt, h, _ = run_federated(j["alg"], F_, tr, va, te, j["seed"], j["alpha"], init, j["part"],
                                 rounds=R, local_epochs=LE)
        res.update(hist=h)
    elif j["kind"] == "fedsrc":
        # clients = recording sources (DS1 studio video + three DS2 source groups)
        A, B = load_features(out, "ds1"), load_features(out, "ds2")
        F_ = {k: np.concatenate([A[k], B[k]]) for k in ["base", "aug", "label", "group", "source"]}
        tr, va, te = grouped_split(F_["label"], F_["group"], j["seed"])
        clients = []
        for src in ["dunstan_video", "cryceleb_likely", "online_or_volunteer", "unknown"]:
            ci = tr[F_["source"][tr] == src]
            if len(ci):
                clients.append(ci)
        pt, h, _ = run_federated(j["alg"], F_, tr, va, te, j["seed"], 0.5, None, 1.0, client_idx=clients,
                                 rounds=R, local_epochs=LE)
        h["client_sources"] = ["dunstan_video", "cryceleb_likely", "online_or_volunteer", "unknown"]
        res.update(hist=h)
    else:
        raise ValueError(j["kind"])
    y = F_["label"][te]
    res["test"] = metrics(y, pt)
    res["test_idx"] = te.tolist(); res["test_prob"] = np.round(pt, 5).tolist()
    res["test_group"] = F_["group"][te].tolist(); res["test_source"] = F_["source"][te].tolist()
    if j["kind"] in ("central", "cv", "fed", "fedsrc"):
        res["n_train_clips"] = int(len(tr)); res["n_val_clips"] = int(len(va)); res["n_test_clips"] = int(len(te))
    res["time_s"] = time.time() - t0
    return res


def run_shard(out, shard, quick=False, only=None):
    build_torch()
    k, n = [int(v) for v in shard.split("/")]
    jobs = job_list()
    if only:
        jobs = [j for j in jobs if re.search(only, j["id"])]
    mine = [j for i, j in enumerate(jobs) if i % n == k]
    os.makedirs(os.path.join(out, "jobs"), exist_ok=True); os.makedirs(os.path.join(out, "models"), exist_ok=True)
    print("[run] shard %s: %d of %d jobs on %s" % (shard, len(mine), len(jobs), DEVICE))
    pending = list(mine); waited = 0
    while pending:
        j = pending.pop(0)
        fp = os.path.join(out, "jobs", j["id"] + ".json")
        if os.path.exists(fp):
            continue
        if j.get("init") == "warm":
            mp = os.path.join(out, "models", "central_%s_s%d.pt" % (j["ds"], j["seed"]))
            if not os.path.exists(mp):
                if waited > 7200:
                    print("[run] giving up on", j["id"]); continue
                pending.append(j); time.sleep(30); waited += 30; continue
        t0 = time.time()
        res = run_job(j, out)
        tmp = fp + ".tmp"
        with open(tmp, "w") as f:
            json.dump(res, f)
        os.replace(tmp, fp)
        print("[run] %-40s acc=%.3f f1m=%.3f  %.0fs" % (j["id"], res["test"]["acc"], res["test"]["f1_macro"], time.time() - t0))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def smoke(out):
    """Fast end-to-end check of every job kind (2 epochs / 2 rounds). Writes to out/smoke only."""
    build_torch()
    so = os.path.join(out, "smoke"); os.makedirs(os.path.join(so, "models"), exist_ok=True)
    for ds in ["ds1", "ds2"]:
        F_ = load_features(out, ds)
        tr, va, te = grouped_split(F_["label"], F_["group"], 42)
        print("[smoke] %s split clips tr/va/te = %d/%d/%d, groups %d/%d/%d" % (
            ds, len(tr), len(va), len(te), len(set(F_["group"][tr])), len(set(F_["group"][va])), len(set(F_["group"][te]))))
    picks = ["central_ds2_s42", "cv_ds1_f0", "base_bilstm_ds1_s42", "abl_head_mlp_no_cms_ds2_s42",
             "abl_no_ib_ds2_s42", "xcorpus_ds2to1_s42", "fed_scaffold_cold_a0.5_s42", "fed_fedbn_cold_a0.5_s42",
             "fed_surprotofed_cold_a0.5_s42", "fed_surprotofed_cold_a0.5_p0.6_s42", "fedsrc_surprotofed_s42"]
    jobs = {j["id"]: j for j in job_list()}
    for pid in picks:
        t0 = time.time()
        r = run_job(jobs[pid], out, quick=True) if not pid.startswith("central") else None
        if r is None:   # central: also saves a model for a warm-start check
            j = jobs[pid]; F_ = load_features(out, j["ds"]); tr, va, te = grouped_split(F_["label"], F_["group"], 42)
            Xtr, Ytr, _ = make_xy(F_, tr); m, h = train_central(make_model("hopecrynet", ABLATIONS["full"]), Xtr, Ytr, F_["base"][va], F_["label"][va], 42, 2)
            print("[smoke] params:", sum(p.numel() for p in m.parameters()))
            r = {"test": metrics(F_["label"][te], predict(m, F_["base"][te]))}
        print("[smoke] %-38s ok  acc=%.3f  %.0fs" % (pid, r["test"]["acc"], time.time() - t0))
    print("[smoke] all job kinds ran. Per-epoch time decides the ETA; see the central line above.")


# ----------------------------------------------------------------------------
# 9. Report: tables, statistics, figures
# ----------------------------------------------------------------------------
def load_jobs(out):
    R = {}
    d = os.path.join(out, "jobs")
    for fn in os.listdir(d):
        if fn.endswith(".json"):
            with open(os.path.join(d, fn)) as f:
                R[fn[:-5]] = json.load(f)
    return R


def ms(v, scale=100.0, nd=1):
    v = np.array(v, float) * scale
    return "%.*f$\\pm$%.*f" % (nd, v.mean(), nd, v.std(ddof=1) if len(v) > 1 else 0.0)


def mcnemar_exact(y, pa, pb):
    a = pa == y; b = pb == y; n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b))
    if n01 + n10 == 0:
        return 1.0, n01, n10
    try:
        from scipy.stats import binomtest
        return float(binomtest(n01, n01 + n10, 0.5).pvalue), n01, n10
    except ImportError:
        from scipy.stats import binom_test
        return float(binom_test(n01, n01 + n10, 0.5)), n01, n10


def holm(ps):
    ps = np.array(ps, float); o = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def cluster_boot(y, pred, groups, n=10000, seed=0):
    rng = np.random.RandomState(seed); ug = np.unique(groups)
    idx = {gname: np.where(groups == gname)[0] for gname in ug}; acc = []
    for _ in range(n):
        s = rng.choice(ug, len(ug), replace=True); ii = np.concatenate([idx[gname] for gname in s])
        acc.append(np.mean(pred[ii] == y[ii]))
    return np.percentile(acc, 2.5), np.percentile(acc, 97.5)


def report(out, data_root):
    R = load_jobs(out); rep = os.path.join(out, "report"); os.makedirs(rep, exist_ok=True)
    lines = []; summary = {}

    def P(s=""):
        print(s); lines.append(s)

    def labels_of(ds):
        return load_features(out, ds)["label"]

    def get(prefix, seeds, key="acc"):
        return [R["%s_s%d" % (prefix, s)]["test"][key] for s in seeds if "%s_s%d" % (prefix, s) in R]

    P("== Data and splits ==")
    for ds in ["ds1", "ds2"]:
        F_ = load_features(out, ds)
        r = R.get("central_%s_s42" % ds)
        if r:
            P("%s: clips %d, groups %d | seed-42 split clips tr/va/te %d/%d/%d | train samples incl. aug %d | "
              "optimizer steps/epoch %d" % (ds, len(F_["label"]), len(set(F_["group"].tolist())), r["n_train_clips"],
                                            r["n_val_clips"], r["n_test_clips"], r["hist"]["train_samples"],
                                            r["hist"]["opt_steps_per_epoch"]))
    P(); P("== Table: centralised (5 grouped splits) ==")
    for ds in ["ds1", "ds2"]:
        row = {}
        for k in ["acc", "bacc", "f1_macro", "macro_roc_auc", "macro_pr_auc"]:
            v = get("central_" + ds, SPLIT_SEEDS, k); row[k] = (float(np.mean(v)), float(np.std(v, ddof=1))) if len(v) > 1 else None
            P("  %s %-14s %s  (n=%d)" % (ds, k, ms(v) if v else "-", len(v)))
        summary["central_" + ds] = row
        cvv = [R["cv_%s_f%d" % (ds, f)]["test"]["acc"] for f in range(5) if "cv_%s_f%d" % (ds, f) in R]
        P("  %s grouped 5-fold CV acc: %s  folds=%s" % (ds, ms(cvv) if cvv else "-", [round(100 * v, 1) for v in cvv]))
        summary["cv_" + ds] = [100 * v for v in cvv]
    P(); P("== Per-class (DS2, mean over 5 splits) ==")
    for k, c in enumerate(CLASS_NAMES):
        vals = {m: np.mean([R["central_ds2_s%d" % s]["test"][m][k] for s in SPLIT_SEEDS if "central_ds2_s%d" % s in R])
                for m in ["prec", "rec", "f1", "roc_auc", "pr_auc"]}
        P("  %-6s P=%.3f R=%.3f F1=%.3f ROC=%.3f PR=%.3f" % (c, vals["prec"], vals["rec"], vals["f1"], vals["roc_auc"], vals["pr_auc"]))
    P(); P("== Source-wise accuracy, DS2 centralised (pooled over 5 splits; source labels are heuristic) ==")
    acc_src = defaultdict(list)
    for s in SPLIT_SEEDS:
        r = R.get("central_ds2_s%d" % s)
        if not r:
            continue
        y = labels_of("ds2")[r["test_idx"]]; p = np.array(r["test_prob"]).argmax(1)
        for src in set(r["test_source"]):
            m = np.array(r["test_source"]) == src
            acc_src[src].append((int((p[m] == y[m]).sum()), int(m.sum())))
    for src, v in acc_src.items():
        c = sum(a for a, _ in v); n = sum(b for _, b in v)
        P("  %-22s %5.1f%%  (%d test clips over 5 splits)" % (src, 100.0 * c / n, n))
    P(); P("== Baselines and statistics (per split: exact McNemar vs HopeCryNet, Holm over baselines) ==")
    for ds in ["ds1", "ds2"]:
        y = labels_of(ds)
        P("  %s HopeCryNet acc %s f1m %s" % (ds, ms(get("central_" + ds, SPLIT_SEEDS)), ms(get("central_" + ds, SPLIT_SEEDS, "f1_macro"))))
        pv_all = defaultdict(list)
        for b in BASELINES:
            P("  %s %-12s acc %s f1m %s" % (ds, b, ms(get("base_%s_%s" % (b, ds), SPLIT_SEEDS)),
                                             ms(get("base_%s_%s" % (b, ds), SPLIT_SEEDS, "f1_macro"))))
        for s in SPLIT_SEEDS:
            ra = R.get("central_%s_s%d" % (ds, s))
            if not ra:
                continue
            yy = y[ra["test_idx"]]; pa = np.array(ra["test_prob"]).argmax(1); ps = []
            for b in BASELINES:
                rb = R.get("base_%s_%s_s%d" % (b, ds, s))
                ps.append(mcnemar_exact(yy, pa, np.array(rb["test_prob"]).argmax(1))[0] if rb else 1.0)
            for b, pa_ in zip(BASELINES, holm(ps)):
                pv_all[b].append(pa_)
        for b in BASELINES:
            if pv_all[b]:
                P("    McNemar(Holm) HopeCryNet vs %-12s median p=%.4f, significant (p<0.05) in %d/%d splits" % (
                    b, np.median(pv_all[b]), sum(np.array(pv_all[b]) < 0.05), len(pv_all[b])))
        try:
            from scipy.stats import friedmanchisquare
            M = np.array([[R["central_%s_s%d" % (ds, s)]["test"]["acc"]] +
                          [R["base_%s_%s_s%d" % (b, ds, s)]["test"]["acc"] for b in BASELINES] for s in SPLIT_SEEDS])
            st, p = friedmanchisquare(*M.T)
            P("    Friedman over %d methods, blocks = 5 grouped splits: chi2=%.2f p=%.4f" % (len(BASELINES) + 1, st, p))
        except Exception as e:
            P("    Friedman: not available (%s)" % e)
        r = R.get("central_%s_s42" % ds)
        if r:
            yy = y[r["test_idx"]]; pa = np.array(r["test_prob"]).argmax(1)
            lo, hi = cluster_boot(yy, pa, np.array(r["test_group"]))
            P("    split 42 accuracy %.1f%%, 95%% CI by recording-ID bootstrap [%.1f, %.1f]" % (100 * np.mean(pa == yy), 100 * lo, 100 * hi))
    P(); P("== Ablations, DS2 (3 grouped splits; delta vs full model on the same splits) ==")
    full = {s: R["central_ds2_s%d" % s]["test"]["acc"] for s in ABL_SEEDS if "central_ds2_s%d" % s in R}
    abl = {}
    for a in ABLATIONS:
        if a == "full":
            continue
        v = {s: R["abl_%s_ds2_s%d" % (a, s)]["test"]["acc"] for s in ABL_SEEDS if "abl_%s_ds2_s%d" % (a, s) in R}
        common = [s for s in v if s in full]
        if not common:
            continue
        d = [v[s] - full[s] for s in common]; abl[a] = 100 * np.mean(d)
        y = labels_of("ds2"); ps = []
        for s in common:
            ra, rb = R["central_ds2_s%d" % s], R["abl_%s_ds2_s%d" % (a, s)]
            ps.append(mcnemar_exact(y[ra["test_idx"]], np.array(ra["test_prob"]).argmax(1), np.array(rb["test_prob"]).argmax(1))[0])
        P("  %-18s acc %s  delta %+.1f pp  McNemar p per split %s" % (a, ms([v[s] for s in common]), abl[a], [round(p, 4) for p in ps]))
    for pair, (a, b) in {"no_cms_no_ltm": ("no_cms", "no_ltm"), "head_mlp_no_ltm": ("head_mlp", "no_ltm"),
                         "head_mlp_no_cms": ("head_mlp", "no_cms")}.items():
        if pair in abl and a in abl and b in abl:
            add = abl[a] + abl[b]; inter = abl[pair] - add
            kind = "additive" if abs(inter) < 0.5 else ("super-additive (larger joint loss)" if inter < 0 else "sub-additive (redundant)")
            P("  interaction %-16s joint %+.1f vs additive %+.1f -> interaction %+.1f pp: %s" % (pair, abl[pair], add, inter, kind))
    summary["ablation_delta_pp"] = abl
    P(); P("== Cross-corpus (train on one dataset, test on all clips of the other) ==")
    for k in ["ds2to1", "ds1to2"]:
        v = [R["xcorpus_%s_s%d" % (k, s)]["test"]["acc"] for s in [42, 123, 456] if "xcorpus_%s_s%d" % (k, s) in R]
        f = [R["xcorpus_%s_s%d" % (k, s)]["test"]["f1_macro"] for s in [42, 123, 456] if "xcorpus_%s_s%d" % (k, s) in R]
        P("  %s acc %s  macro-F1 %s" % (k, ms(v) if v else "-", ms(f) if f else "-"))
    P(); P("== Federated, DS2, 3 grouped splits ==")
    cen = {s: R["central_ds2_s%d" % s]["test"]["acc"] for s in FED_SEEDS if "central_ds2_s%d" % s in R}
    P("  centralised reference on these splits: %s" % ms(list(cen.values())))
    fedtab = {}
    for init in ["cold", "warm"]:
        for alg in FED_ALGS_MAIN:
            v = get("fed_%s_%s_a0.5" % (alg, init), FED_SEEDS); f = get("fed_%s_%s_a0.5" % (alg, init), FED_SEEDS, "f1_macro")
            if not v:
                continue
            br = [R["fed_%s_%s_a0.5_s%d" % (alg, init, s)]["hist"]["best_round"] for s in FED_SEEDS if "fed_%s_%s_a0.5_s%d" % (alg, init, s) in R]
            gap = 100 * (np.mean(list(cen.values())) - np.mean(v)) if cen else float("nan")
            fedtab["%s_%s" % (alg, init)] = (100 * np.mean(v), 100 * np.std(v, ddof=1) if len(v) > 1 else 0)
            P("  %-5s %-24s acc %s  f1m %s  gap to central %.1f pp  best val round %s" % (init, alg, ms(v), ms(f), gap, br))
    summary["fed"] = fedtab
    P(); P("  rounds to reach 90%% of the final validation macro-F1 (cold, mean over splits):")
    for alg in FED_ALGS_MAIN:
        rs = []
        for s in FED_SEEDS:
            r = R.get("fed_%s_cold_a0.5_s%d" % (alg, s))
            if r:
                vf = np.array(r["hist"]["val_f1"]); tgt = 0.9 * vf.max(); rs.append(int(np.argmax(vf >= tgt)) + 1)
        if rs:
            P("    %-24s %s" % (alg, rs))
    SEL = next((x for x in FED_SEC if x.startswith("surprotofed")), "surprotofed")
    P(); P("  McNemar %s (cold) vs others (cold), Holm per split:" % SEL)
    y = labels_of("ds2")
    for s in FED_SEEDS:
        ra = R.get("fed_%s_cold_a0.5_s%d" % (SEL, s))
        if not ra:
            continue
        yy = y[ra["test_idx"]]; pa = np.array(ra["test_prob"]).argmax(1); names, ps = [], []
        for alg in FED_ALGS_MAIN:
            if alg == SEL:
                continue
            rb = R.get("fed_%s_cold_a0.5_s%d" % (alg, s))
            if rb:
                names.append(alg); ps.append(mcnemar_exact(yy, pa, np.array(rb["test_prob"]).argmax(1))[0])
        P("    split %d: %s" % (s, ", ".join("%s p=%.3f" % (n_, p) for n_, p in zip(names, holm(ps)))))
    P(); P("== Non-IID (cold) ==")
    for alg in FED_SEC:
        row = []
        for a in [0.1, 0.5, 1.0]:
            v = get("fed_%s_cold_a%s" % (alg, a), FED_SEEDS); row.append(ms(v) if v else "-")
        P("  %-12s %s" % (alg, " | ".join(row)))
    P(); P("== Partial participation (cold) ==")
    for alg in FED_SEC:
        row = [ms(get("fed_%s_cold_a0.5" % alg, FED_SEEDS))]
        for p in [0.6]:
            v = get("fed_%s_cold_a0.5_p%s" % (alg, p), FED_SEEDS); row.append(ms(v) if v else "-")
        P("  %-12s %s" % (alg, " | ".join(row)))
    P(); P("== Source-partitioned federation (clients = recording sources) ==")
    for alg in ["fedavg", "fedproto"] + [x for x in FED_SEC if x != "fedavg"]:
        v = get("fedsrc_" + alg, FED_SEEDS); f = get("fedsrc_" + alg, FED_SEEDS, "f1_macro")
        if v:
            P("  %-12s acc %s  f1m %s" % (alg, ms(v), ms(f)))
            accs = defaultdict(list)
            for s in FED_SEEDS:
                r = R.get("fedsrc_%s_s%d" % (alg, s))
                if not r:
                    continue
                lab =np.concatenate([labels_of("ds1"), labels_of("ds2")])[r["test_idx"]]
                p = np.array(r["test_prob"]).argmax(1); srcs = np.array(r["test_source"])
                for src in set(srcs.tolist()):
                    m = srcs == src; accs[src].append(np.mean(p[m] == lab[m]))
            P("     per-source acc: " + ", ".join("%s %.1f" % (k, 100 * np.mean(v_)) for k, v_ in accs.items()))
    with open(os.path.join(rep, "report.txt"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(rep, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("\n[report] written to", rep)


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", required=True, choices=["features", "smoke", "run", "report", "list"])
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--only", default=None, help="regex on job ids")
    ap.add_argument("--n_jobs", type=int, default=8)
    ap.add_argument("--variant", default=None, help="CANDS key used as the full HopeCryNet ")
    ap.add_argument("--variant_ds1", default=None, help="CANDS key used as the full model on DS1")
    ap.add_argument("--fed_sel", default=None, help="SurProtoFed variant used in the secondary federated settings")
    a = ap.parse_args()
    if a.variant:
        set_variant(a.variant, a.fed_sel)
    if a.variant_ds1:
        DS1_FULL.update(CANDS[a.variant_ds1])
    os.makedirs(a.out, exist_ok=True)
    if a.phase == "features":
        for ds in ["ds1", "ds2"]:
            build_features(a.data_root, a.out, ds, a.n_jobs)
    elif a.phase == "list":
        js = job_list(); print(len(js), "jobs"); print(Counter(j["kind"] for j in js))
    elif a.phase == "smoke":
        smoke(a.out)
    elif a.phase == "run":
        run_shard(a.out, a.shard, only=a.only)
    else:
        build_torch(); report(a.out, a.data_root)
