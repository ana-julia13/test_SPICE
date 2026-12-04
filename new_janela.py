import os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
import spiceypy as sp

MK = "/pho/figaro/estec/juice/kernels/mk/juice_crema_5_2_v474_20261204_001.tm" #juice_crema_5_2_v473_20260923_005.tm

INI, FIM = "2032-02-06 19:00", "2032-02-07 12:00"

PASSO, DUR_MIN, PX_LIM, LAT_MAX, F_SUL, F_NORTE = 60, 600, 10, 10, 70, 70

LUAS = {"METIS": 3, "ADRASTEA": 2, "AMALTHEA": 10, "THEBE": 6}  # lua: pixels mínimos

GAL = ["IO", "EUROPA", "GANYMEDE", "CALLISTO"]

# carrega o MK da pasta dele, anota o caminho COMPLETO de cada kernel, e recarrega com esses caminhos
# (com '../spk/...' relativo o SPICE se perde quando reabre arquivo depois do chdir de volta)
cwd = os.getcwd(); os.chdir(os.path.dirname(MK)); sp.furnsh(MK)
kernels = [os.path.abspath(sp.kdata(i, "ALL")[0]) for i in range(sp.ktotal("ALL")) if sp.kdata(i, "ALL")[1] != "META"]
os.chdir(cwd); sp.kclear()
for k in kernels: sp.furnsh(k)

IFOV = sp.gdpool("INS-28200_IFOV", 0, 1)[0]
ets = np.arange(sp.str2et(INI), sp.str2et(FIM), PASSO)
datas = sp.et2datetime(ets)

R = lambda c: sp.bodvrd(c, "RADII", 3)[1] #sp.bodvrd resulta em (n, valores), [1] pega os raios dos satelites 

#print("pasta atual:", os.getcwd())
#print("arquivo existe aqui", os.path.exists(".../spk/juice_crema_5_2_v01.bsp"))

pos = lambda c, f="J2000": np.array(sp.spkpos(c, ets, f, "LT+S", "JUICE")[0]) #'c' é o corpo 'f' é o frame; 
#o resultado de sp.spkpos é a posiçao xyz e tempo ([0] pega so a posiçao)
#é o vetor da JUICE até a lua, fram é j2000

occ = lambda a, b, obs: np.array([sp.occult(a, "ELLIPSOID", f"IAU_{a}", b, "ELLIPSOID", f"IAU_{b}", "LT", obs, t) for t in ets])
#chama sp.occult pra cada instante t ali noq a gente definiu como ets (inicio ao fim)

def sep(a, Ra, b, Rb):  # pixels entre os limbos de a e b, vistos da JUICE
    pa, pb = pos(a), pos(b)
    da, db = np.linalg.norm(pa, axis=1), np.linalg.norm(pb, axis=1) #norma, distancia d 
    th = np.arccos(np.clip((pa * pb).sum(1) / (da * db), -1, 1)) #clip deixa entre 1 e -1 acho
    return (th - np.arcsin(Rb / db) - np.arcsin(Ra / da)) / IFOV #arcsin R/d é o raio angular

for lua, px_min in LUAS.items(): #vai fazer isso tudo pra cada lua
    Rl = R(lua).mean() #raio medio da lua

    v = -pos(lua, f"IAU_{lua}"); d = np.linalg.norm(v, axis=1) #distancia lua juice (juice foi definido ali na linha 23 em 'pos')
    #o vetor v é oq sai do centro da lua até a JUICE, d é a norma do vetor v 

    px = 2 * Rl / (d * IFOV)

    lat = np.degrees(np.arcsin(v[:, 2] / d)) #arcsin z/d

    lon = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360 #arctan2 (y,x) 

    s = np.array(sp.spkpos("SUN", ets, f"IAU_{lua}", "LT+S", lua)[0]); ds = np.linalg.norm(s, axis=1)  # s é o vetor lua → Sol, ds é a norma do vetor s

    lat_sol = np.degrees(np.arcsin(s[:, 2] / ds)) #arcsin zs/ds

    lon_sol = np.degrees(np.arctan2(s[:, 1], s[:, 0])) % 360 #arctan2 (ys,xs) 

    fase = np.degrees([sp.phaseq(t, lua, "SUN", "JUICE", "LT+S") for t in ets])  #spiceypy.phaseq (et, target, illmn, obsrvr, abcorr)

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

    fig, ax = plt.subplots(7, 1, figsize=(12, 17), sharex=True, gridspec_kw={"height_ratios": [1] * 5 + [1.4, .35]})
    for a, y, nome, cor, fmt in zip(ax, [d, px, lat, lon, fase], ["distance [km]", "pixels", "lat. sub-S/C [°]", "lon. sub-S/C [°E]", "Phase angle α [°]"],
                                    ["tab:blue", "tab:orange", "tab:green", "tab:brown", "tab:purple"], ["-", "-", "-", ".", "-"]):
        a.plot(datas, y, fmt, c=cor, lw=.6, ms=1.5, label="sub-S/C"); a.set_ylabel(nome); a.grid(alpha=.3)
    ax[2].plot(datas, lat_sol, "-", c="gold", lw=.8, label="subsolar"); ax[3].plot(datas, lon_sol, ".", c="gold", ms=1.5, label="subsolar")
    ax[2].set_ylabel("latitude [°]"); ax[3].set_ylabel("longitude [°E]")
    for a in ax[2:4]: a.legend(loc="upper right", fontsize=8, markerscale=6)
    ax[0].set_yscale("log"); ax[1].axhline(px_min, c="gray", ls="--", lw=.8); ax[1].set_ylim(bottom=0)
    ax[2].axhspan(-LAT_MAX, LAT_MAX, color="tab:green", alpha=.15); ax[2].axhline(0, c="gray", lw=.6)
    ax[3].set_ylim(0, 360); ax[3].set_yticks(range(0, 361, 90))
    ax[4].plot(datas, fmax, "r--", lw=.8); ax[4].set_ylim(0, 180)
    for k, m in enumerate(prob.values()):
        ax[5].fill_between(datas, k - .35, k + .35, where=m, color="tab:red", alpha=.8, lw=0)
    ax[5].set_yticks(range(len(prob)), list(prob), fontsize=8); ax[5].invert_yaxis()
    ax[6].fill_between(datas, 0, 1, where=mj, color="tab:green", lw=0)
    ax[6].set_yticks([.5], [f"JANELA (≥ {DUR_MIN // 60} min)"], fontsize=8); ax[6].set_ylim(0, 1); ax[6].set_xlim(datas[0], datas[-1])
    ax[6].xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax[6].xaxis.get_major_locator())); ax[6].set_xlabel("data (UTC)")
    for a in ax: a.grid(True, axis="x", alpha=.6)
    ax[0].set_title(f"{lua.capitalize()} – D ≈ {2 * Rl:.0f} km ({os.path.basename(MK)})")
    fig.tight_layout(); fig.savefig(f"janelas_{lua.lower()}.png", dpi=150); plt.close(fig) 
