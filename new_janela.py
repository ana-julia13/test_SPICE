import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import spiceypy as sp

MK = "/pho/figaro/estec/juice/kernels/mk/juice_crema_5_2_v473_20260923_005.tm"

INI, FIM = "2032-05-09 00:00", "2032-05-11 00:00"

PASSO, DUR_MIN, PX_LIM, LAT_MAX, F_SUL, F_NORTE = 60, 600, 10, 10, 70, 110

LUAS = {"METIS": 3, "ADRASTEA": 2, "AMALTHEA": 10, "THEBE": 6}  # lua: pixels mínimos

GAL = ["IO", "EUROPA", "GANYMEDE", "CALLISTO"]

cwd = os.getcwd(); os.chdir(os.path.dirname(MK)); sp.furnsh(MK); os.chdir(cwd)

IFOV = sp.gdpool("INS-28200_IFOV", 0, 1)[0]
ets = np.arange(sp.str2et(INI), sp.str2et(FIM), PASSO)
datas = sp.et2datetime(ets)  # eixo x dos gráficos
R = lambda c: sp.bodvrd(c, "RADII", 3)[1]
pos = lambda c, f="J2000": np.array(sp.spkpos(c, ets, f, "LT+S", "JUICE")[0])
occ = lambda a, b, obs: np.array([sp.occult(a, "ELLIPSOID", f"IAU_{a}", b, "ELLIPSOID", f"IAU_{b}", "LT", obs, t) for t in ets])

def sep(a, Ra, b, Rb):  # pixels entre os limbos de a e b, vistos da JUICE
    pa, pb = pos(a), pos(b)
    da, db = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1)
    th = np.arccos(np.clip((pa * pb).sum(1) / (da * db), -1, 1))
    return (th - np.arcsin(Rb / db) - np.arcsin(Ra / da)) / IFOV

def painel_janela(a, mj):  # faixa verde com as janelas, igual nas duas figuras
    a.fill_between(datas, 0, 1, where=mj, color="tab:green", lw=0)
    a.set_yticks([.5], [f"JANELA (≥ {DUR_MIN // 60} min)"], fontsize=8); a.set_ylim(0, 1); a.set_xlim(datas[0], datas[-1])
    a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(a.xaxis.get_major_locator())); a.set_xlabel("data (UTC)")

for lua, px_min in LUAS.items():
    Rl = R(lua).mean()
    v = -pos(lua, f"IAU_{lua}"); d = np.linalg.norm(v, axis=1)  # lua → JUICE
    px = 2 * Rl / (d * IFOV)
    lat = np.degrees(np.arcsin(v[:, 2] / d))
    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
    s = np.array(sp.spkpos("SUN", ets, f"IAU_{lua}", "LT+S", lua)[0]); ds = np.linalg.norm(s, axis=1)  # lua → Sol
    lat_sol = np.degrees(np.arcsin(s[:, 2] / ds))
    lon_sol = np.degrees(np.arctan2(s[:, 1], s[:, 0])) % 360
    fase = np.degrees([sp.phaseq(t, lua, "SUN", "JUICE", "LT+S") for t in ets])
    fmax = np.where(lat < 0, F_SUL, F_NORTE)
    prob = {"ocultada": np.any([occ(lua, c, "JUICE") < 0 for c in ["JUPITER"] + GAL], axis=0),
            "eclipse": occ("JUPITER", "SUN", lua) > 0,
            "perto de Júpiter": sep(lua, Rl, "JUPITER", R("JUPITER")[0]) < PX_LIM,
            "perto de galileana": np.min([sep(lua, Rl, g, max(R(g))) for g in GAL], axis=0) < PX_LIM,
            "fase alta": fase > fmax,
            f"|lat| > {LAT_MAX}°": abs(lat) > LAT_MAX}
    livre = ~np.any(list(prob.values()), axis=0)
    dl = np.diff(np.r_[0, livre.astype(int), 0])
    jan = [(i, j) for i, j in zip(np.where(dl == 1)[0], np.where(dl == -1)[0] - 1) if ets[j] - ets[i] >= DUR_MIN]

    mj = np.zeros(len(ets), bool)
    with open(f"janelas_{lua.lower()}.csv", "w") as f:
        f.write("inicio_utc,fim_utc,duracao_min,dist_km,pixels,fase,lat,lon,lat_sol,lon_sol\n")
        for i, j in jan:
            m = (i + j) // 2; mj[i:j + 1] = True
            f.write(f"{sp.et2utc(ets[i], 'ISOC', 0)},{sp.et2utc(ets[j], 'ISOC', 0)},{(ets[j] - ets[i]) / 60:.0f},"
                    f"{d[m]:.0f},{px[m]:.1f},{fase[m]:.1f},{lat[m]:.1f},{lon[m]:.1f},{lat_sol[m]:.1f},{lon_sol[m]:.1f}\n")
    print(f"{lua}: {len(jan)} janela(s)")
    titulo = f"{lua.capitalize()} – D ≈ {2 * Rl:.0f} km ({os.path.basename(MK)})"

    # figura 1: distância, pixels, fase, problemas e janela
    fig, ax = plt.subplots(5, 1, figsize=(12, 13), sharex=True, gridspec_kw={"height_ratios": [1, 1, 1, 1.4, .35]})
    for a, y, nome, cor in zip(ax, [d, px, fase], ["distância [km]", "pixels", "fase α [°]"], ["tab:blue", "tab:orange", "tab:purple"]):
        a.plot(datas, y, "-", c=cor, lw=.6); a.set_ylabel(nome); a.grid(alpha=.3)
    ax[0].set_yscale("log"); ax[1].axhline(px_min, c="gray", ls="--", lw=.8); ax[1].set_ylim(bottom=0)
    ax[2].plot(datas, fmax, "r--", lw=.8); ax[2].set_ylim(0, 180)
    for k, mk in enumerate(prob.values()):
        ax[3].fill_between(datas, k - .35, k + .35, where=mk, color="tab:red", alpha=.8, lw=0)
    ax[3].set_yticks(range(len(prob)), list(prob), fontsize=8); ax[3].invert_yaxis()
    painel_janela(ax[4], mj)
    for a in ax: a.grid(True, axis="x", alpha=.6)
    ax[0].set_title(titulo)
    fig.tight_layout(); fig.savefig(f"janelas_{lua.lower()}.png", dpi=150); plt.close(fig)

    # figura 2: latitudes e longitudes (sub-nave e subsolar) e janela
    fig, ax = plt.subplots(3, 1, figsize=(12, 9), sharex=True, gridspec_kw={"height_ratios": [1, 1, .35]})
    ax[0].plot(datas, lat, "-", c="tab:green", lw=.8, label="sub-nave"); ax[0].plot(datas, lat_sol, "-", c="tab:orange", lw=.8, label="subsolar")
    ax[0].axhspan(-LAT_MAX, LAT_MAX, color="tab:green", alpha=.15); ax[0].axhline(0, c="gray", lw=.6); ax[0].set_ylabel("latitude [°]")
    ax[1].plot(datas, lon, ".", c="tab:green", ms=1.5, label="sub-nave"); ax[1].plot(datas, lon_sol, ".", c="tab:orange", ms=1.5, label="subsolar")
    ax[1].set_ylim(0, 360); ax[1].set_yticks(range(0, 361, 90)); ax[1].set_ylabel("longitude [°E]")
    for a in ax[:2]: a.legend(loc="upper right", fontsize=8, markerscale=6); a.grid(alpha=.3)
    painel_janela(ax[2], mj)
    for a in ax: a.grid(True, axis="x", alpha=.6)
    ax[0].set_title(titulo)
    fig.tight_layout(); fig.savefig(f"latlon_{lua.lower()}.png", dpi=150); plt.close(fig)
