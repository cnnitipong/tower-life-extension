from __future__ import annotations

import struct

import numpy as np


def write_bts(fn, u, y, z, dt, uhub, zhub, periodic=True, info="turbgen.py (Veers, IEC Kaimal)", alpha=0.2):
    nffc, nt, ny, nz = u.shape
    dy, dz = y[1] - y[0], z[1] - z[0]
    jy = int(np.argmin(np.abs(y)))
    ztw = z[0] - dz * np.arange(1, int(z[0] // dz) + 1)
    ztw = ztw[ztw > 0.5]
    fluct = u[:, :, jy, 0] - np.array([u[k, :, jy, 0].mean() for k in range(3)])[:, None]
    tw = np.repeat(fluct[:, :, None], len(ztw), axis=2)
    tw[0] += (uhub * (ztw / zhub) ** alpha)[None, :]
    ntw = len(ztw)
    intmin, intmax = -32768, 32767
    slope, off = np.zeros(3, np.float32), np.zeros(3, np.float32)
    for k in range(3):
        vmin, vmax = min(float(u[k].min()), float(tw[k].min())), max(float(u[k].max()), float(tw[k].max()))
        rng = max(vmax - vmin, 1e-6)
        slope[k] = (intmax - intmin) / rng
        off[k] = intmin - slope[k] * vmin
    with open(fn, "wb") as f:
        f.write(struct.pack("<h4l", 8 if periodic else 7, nz, ny, ntw, nt))
        f.write(struct.pack("<6f", dz, dy, dt, uhub, zhub, z[0]))
        f.write(struct.pack("<6f", slope[0], off[0], slope[1], off[1], slope[2], off[2]))
        b = info.encode("ascii")
        f.write(struct.pack("<l", len(b))); f.write(b)
        a = np.empty((nt, nz * ny + ntw, 3), np.float32)
        for k in range(3):
            a[:, :nz * ny, k] = (np.transpose(u[k], (0, 2, 1)) * slope[k] + off[k]).reshape(nt, nz * ny)
            a[:, nz * ny:, k] = tw[k] * slope[k] + off[k]
        np.clip(np.round(a), intmin, intmax).astype("<i2").tofile(f)


def read_bts(fn):
    with open(fn, "rb") as f:
        ID, nz, ny, ntw, nt = struct.unpack("<h4l", f.read(18))
        dz, dy, dt, uhub, zhub, zb = struct.unpack("<6f", f.read(24))
        so = struct.unpack("<6f", f.read(24))
        nch = struct.unpack("<l", f.read(4))[0]
        info = f.read(nch).decode("ascii", "replace")
        n = 3 * (ny * nz + ntw) * nt
        raw = np.fromfile(f, "<i2", n).astype(np.float64)
    raw = raw.reshape(nt, ny * nz + ntw, 3)
    grid = raw[:, :ny * nz, :].reshape(nt, nz, ny, 3)
    u = np.empty((3, nt, ny, nz))
    for k in range(3):
        u[k] = np.transpose((grid[..., k] - so[2 * k + 1]) / so[2 * k], (0, 2, 1))
    y = (np.arange(ny) - (ny - 1) / 2) * dy
    z = zb + np.arange(nz) * dz
    return dict(ID=ID, u=u, y=y, z=z, dt=dt, uhub=uhub, zhub=zhub, info=info)


def kaimal(f, sig, L, U):
    return 4 * sig ** 2 * L / U / (1 + 6 * f * L / U) ** (5 / 3)


def generate(U, Iref, seed, T=660.0, dt=0.05, n=21, width=145.0, zhub=90.0, alpha=0.2, wake=None):
    rng = np.random.default_rng(seed)
    nt = int(round(T / dt)); nt += nt % 2
    y = np.linspace(-width / 2, width / 2, n)
    z = zhub + np.linspace(-width / 2, width / 2, n)
    Y, Z = np.meshgrid(y, z, indexing="ij")
    pts = np.c_[Y.ravel(), Z.ravel()]
    npnt = len(pts)
    r = np.sqrt(((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1))
    Lam = 0.7 * min(zhub, 60.0)
    sig1 = Iref * (0.75 * U + 5.6)
    sigs = (sig1, 0.8 * sig1, 0.5 * sig1)
    Ls = (8.1 * Lam, 2.7 * Lam, 0.66 * Lam)
    Lc = 8.1 * Lam
    f = np.fft.rfftfreq(nt, dt)[1:]
    df = f[0]
    out = np.zeros((3, nt, n, n))
    for k in range(3):
        S = kaimal(f, sigs[k], Ls[k], U)
        X = np.zeros((len(f) + 1, npnt), complex)
        ph = np.exp(2j * np.pi * rng.random((len(f), npnt)))
        if k == 0:
            amp = np.sqrt(S * df / 2)
            for j0 in range(0, len(f), 64):
                fj = f[j0:j0 + 64]
                C = np.exp(-12 * np.sqrt((fj[:, None, None] * r[None] / U) ** 2 + (0.12 * r[None] / Lc) ** 2))
                Hc = np.linalg.cholesky(C + 1e-10 * np.eye(npnt)[None])
                X[1 + j0:1 + j0 + len(fj)] = amp[j0:j0 + 64, None] * np.einsum("fij,fj->fi", Hc, ph[j0:j0 + 64])
        else:
            X[1:] = np.sqrt(S * df / 2)[:, None] * ph
        x = np.fft.irfft(X, n=nt, axis=0) * nt
        x -= x.mean(0)
        out[k] = x.reshape(nt, n, n)
    prof = U * (Z / zhub) ** alpha
    out[0] += prof[None]
    if wake is not None:
        out = _add_wake(out, y, z, dt, U, Iref, zhub, wake, rng)
    return out, y, z


def _add_wake(u, y, z, dt, U, Iamb, zhub, wk, rng):
    D, xD, Ct = wk["D"], wk["x_D"], wk["Ct"]
    x = xD * D
    beta = 0.5 * (1 + np.sqrt(1 - Ct)) / np.sqrt(1 - Ct)
    kst = 0.38 * Iamb + 0.004
    sig = D * (kst * x / D + 0.2 * np.sqrt(beta))
    C = 1 - np.sqrt(max(1 - Ct / (8 * (sig / D) ** 2), 0.0))
    nt = u.shape[1]
    vbar = u[1].mean((1, 2)); wbar = u[2].mean((1, 2))
    fc = U / (2 * D)
    F = np.fft.rfftfreq(nt, dt)
    lp = lambda s: np.fft.irfft(np.fft.rfft(s) * (F < fc), n=nt)
    yc = lp(vbar) * x / U
    zc = zhub + lp(wbar) * x / U
    Y, Z = np.meshgrid(y, z, indexing="ij")
    for it in range(nt):
        rr2 = (Y - yc[it]) ** 2 + (Z - zc[it]) ** 2
        u[0, it] -= U * C * np.exp(-rr2 / (2 * sig ** 2))
    Iadd = wk.get("I_add", 0.0)
    if Iadd > 0:
        extra, _, _ = generate(U, Iadd / (0.75 * U + 5.6), int(rng.integers(1 << 30)), T=nt * dt, dt=dt,
                               n=len(y), width=y[-1] - y[0], zhub=zhub, alpha=0.0)
        extra[0] -= U
        for it in range(nt):
            env = np.exp(-((Y - yc[it]) ** 2 + (Z - zc[it]) ** 2) / (2 * (1.5 * sig) ** 2))
            u[:, it] += extra[:, it] * env[None]
    return u
