"""
Expériences du rapport : produit les figures (../figures) et les tableaux
LaTeX (../tableaux). Lancer :  python3 experiences.py
Durée : quelques minutes. Les graines aléatoires sont fixées : les résultats
sont reproductibles à l'identique.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from skimage import color, data
from skimage.metrics import structural_similarity

from debruitage import (debruiter_fourier, debruiter_oracle, debruiter_ondelettes,
                        meilleur_fourier, psnr, seuil_doux, seuil_dur, sigma_mad,
                        C_MAD)
from ondelettes import dwt1, filtres, idwt1, wavedec2

ICI = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(ICI, "..", "figures")
TAB = os.path.join(ICI, "..", "tableaux")
os.makedirs(FIG, exist_ok=True)
os.makedirs(TAB, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})
COUL = {"Fourier idéal": "#9aa0a6", "Fourier gaussien": "#5f6368",
        "VisuShrink dur": "#f4a259", "VisuShrink doux": "#d1495b",
        "BayesShrink dur": "#7fb3d5", "BayesShrink doux": "#1f5f99",
        "Oracle": "#2e7d32"}



def sauver_fig(fig, nom):
    """Enregistre la figure en PDF (pour le rapport LaTeX) et en PNG
    (pour l'afficher dans le notebook)."""
    nom = nom[:-4] if nom.endswith(".pdf") else nom
    fig.savefig(os.path.join(FIG, nom + ".pdf"))
    fig.savefig(os.path.join(FIG, nom + ".png"), dpi=110)


SIGMAS = [10, 20, 30]
N_TIRAGES = 5
J = 4


def ssim(x, x_hat):
    return structural_similarity(x, x_hat, data_range=255.0)


def images():
    cam = data.camera().astype(float)
    astro = 255.0 * color.rgb2gray(data.astronaut())
    shepp = 255.0 * data.shepp_logan_phantom()          # 400 x 400, valeurs dans [0, 1]
    return {"Cameraman": cam, "Astronaute": astro, "Shepp-Logan": shepp}


# =============================================================== figures de théorie
def figure_seuillage():
    y = np.linspace(-3, 3, 601)
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0), sharey=True)
    for a, f, titre in [(ax[0], seuil_dur, "Seuillage dur"), (ax[1], seuil_doux, "Seuillage doux")]:
        a.plot(y, y, ":", color="#9aa0a6", lw=1, label="identité")
        a.plot(y, f(y, 1.0), color="#1f5f99", lw=2, label=r"$\eta_\lambda(y)$")
        a.axvline(1, color="#d1495b", lw=0.8, ls="--")
        a.axvline(-1, color="#d1495b", lw=0.8, ls="--")
        a.set_title(titre)
        a.set_xlabel(r"coefficient observé $y$  ($\lambda = 1$)")
        a.legend(frameon=False, loc="upper left")
    ax[0].set_ylabel("coefficient estimé")
    sauver_fig(fig, "seuillage.pdf")
    plt.close(fig)


def figure_decomposition(img):
    c = wavedec2(img, "db4", 2)
    LL2, (H2, V2, D2), (H1, V1, D1) = c

    def norm(b, approx=False):
        if approx:
            return (b - b.min()) / (b.max() - b.min())
        return np.clip(np.abs(b) / (np.percentile(np.abs(b), 99.5) + 1e-12), 0, 1)

    n = img.shape[0]
    mos = np.ones((n, n))
    q, h = n // 4, n // 2
    mos[:q, :q] = norm(LL2, True)
    mos[:q, q:h] = 1 - norm(H2)
    mos[q:h, :q] = 1 - norm(V2)
    mos[q:h, q:h] = 1 - norm(D2)
    mos[:h, h:] = 1 - norm(H1)
    mos[h:, :h] = 1 - norm(V1)
    mos[h:, h:] = 1 - norm(D1)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(img, cmap="gray", vmin=0, vmax=255)
    ax[0].set_title("Image (Cameraman)")
    ax[1].imshow(mos, cmap="gray", vmin=0, vmax=1)
    for t in (q, h):
        ax[1].axhline(t - 0.5, color="#d1495b", lw=0.8, xmax=1 if t == h else 0.5)
        ax[1].axvline(t - 0.5, color="#d1495b", lw=0.8, ymax=1 if t == h else 0.5)
    lab = dict(color="#d1495b", fontsize=9, ha="center", va="center",
               bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    for (x0, y0, t) in [(q / 2, q / 2, "LL$_2$"), (1.5 * q, q / 2, "H$_2$"),
                        (q / 2, 1.5 * q, "V$_2$"), (1.5 * q, 1.5 * q, "D$_2$"),
                        (1.5 * h, h / 2, "H$_1$"), (h / 2, 1.5 * h, "V$_1$"),
                        (1.5 * h, 1.5 * h, "D$_1$")]:
        s_ = q if "2" in t else h
        ax[1].text(x0 - 0.5 * s_ + 0.12 * q, y0 - 0.5 * s_ + 0.12 * q, t, **lab)
    ax[1].set_title("Décomposition db4 sur 2 niveaux")
    for a in ax:
        a.axis("off")
    sauver_fig(fig, "decomposition.pdf")
    plt.close(fig)


def figure_parcimonie(img):
    """PSNR de l'approximation non linéaire à K termes (on garde les K plus
    grands coefficients) en fonction de K/N, en ondelettes et en Fourier."""
    N = img.size
    c = wavedec2(img, "db4", J)
    vec_o = np.concatenate([c[0].ravel()] + [b.ravel() for d in c[1:] for b in d])
    vec_f = np.fft.fft2(img, norm="ortho").ravel()
    fracs = np.logspace(-3, -0.3, 40)
    res = {}
    for nom, v in [("Ondelettes db4", vec_o), ("Fourier", vec_f)]:
        e2 = np.sort(np.abs(v) ** 2)[::-1]
        reste = np.concatenate([np.cumsum(e2[::-1])[::-1], [0.0]])   # reste[K] = somme_{i>=K}
        res[nom] = [10 * np.log10(255 ** 2 / (reste[int(f * N)] / N)) for f in fracs]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    ax.semilogx(100 * fracs, res["Ondelettes db4"], color="#1f5f99", lw=2, label="Ondelettes db4")
    ax.semilogx(100 * fracs, res["Fourier"], color="#5f6368", lw=2, ls="--", label="Fourier")
    ax.set_xlabel("pourcentage de coefficients conservés (échelle log)")
    ax.set_ylabel("PSNR de l'approximation (dB)")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    sauver_fig(fig, "parcimonie.pdf")
    plt.close(fig)
    # valeurs citées dans le texte : PSNR à 2 %, 5 % et 10 % des coefficients
    out = {}
    for nom, v in [("ondelettes", vec_o), ("fourier", vec_f)]:
        e2 = np.sort(np.abs(v) ** 2)[::-1]
        for p in (2, 5, 10):
            K = int(p / 100 * N)
            out[f"{nom}_{p}"] = float(10 * np.log10(255 ** 2 / (e2[K:].sum() / N)))
    return out


def debruiter_1d(y, nom, J1, lam, eta=seuil_dur):
    h, g = filtres(nom)
    a, dets = y.copy(), []
    for _ in range(J1):
        a, d = dwt1(a, h, g)
        dets.append(eta(d, lam))
    for d in reversed(dets):
        a = idwt1(a, d, h, g)
    return a


def figure_gibbs_1d():
    """Signal 1D régulier par morceaux : Fourier idéal vs ondelettes."""
    n = 1024
    t = np.arange(n) / n
    x = (np.where(t < 0.25, 0.0, 0.0) + 40 * (t >= 0.25) - 70 * (t >= 0.5)
         + 30 * (t >= 0.75) + 25 * np.sin(4 * np.pi * t))
    rng = np.random.default_rng(1)
    sig = 6.0
    y = x + sig * rng.normal(size=n)
    Y = np.fft.fft(y)
    f = np.abs(np.fft.fftfreq(n))
    best = min(np.linspace(0.005, 0.5, 200),
               key=lambda fc: np.mean((np.real(np.fft.ifft(Y * (f <= fc))) - x) ** 2))
    xf = np.real(np.fft.ifft(Y * (f <= best)))
    xo = debruiter_1d(y, "db4", 4, sig * np.sqrt(2 * np.log(n)))
    fig, ax = plt.subplots(3, 1, figsize=(7.5, 6), sharex=True)
    ax[0].plot(t, y, color="#9aa0a6", lw=0.6, label="observé")
    ax[0].plot(t, x, color="black", lw=1.2, label="signal propre")
    ax[0].set_title(f"Signal bruité ($\\sigma = {sig:g}$)")
    ax[1].plot(t, x, color="black", lw=0.8)
    ax[1].plot(t, xf, color="#5f6368", lw=1.4)
    ax[1].set_title(f"Passe-bas idéal, coupure optimale $f_c = {best:.3f}$ : "
                    f"oscillations aux sauts (EQM = {np.mean((xf - x) ** 2):.1f})")
    ax[2].plot(t, x, color="black", lw=0.8)
    ax[2].plot(t, xo, color="#1f5f99", lw=1.4)
    ax[2].set_title(f"Ondelettes db4, VisuShrink dur : sauts conservés "
                    f"(EQM = {np.mean((xo - x) ** 2):.1f})")
    ax[0].legend(frameon=False, ncol=2, loc="lower left")
    ax[2].set_xlabel("$t$")
    fig.tight_layout()
    sauver_fig(fig, "gibbs_1d.pdf")
    plt.close(fig)


# =============================================================== risque bayésien
def etude_bayes():
    """Risque bayésien r(lambda) = E[(eta_S(X+V) - X)^2] pour X de loi gaussienne
    généralisée (forme beta, écart-type sigma_X = 1) et V ~ N(0, sigma^2).
    Estimé par Monte-Carlo avec les mêmes tirages pour tous les lambda."""
    from scipy.special import gamma as G
    rng = np.random.default_rng(2)
    M = 1_000_000
    lignes, courbes = [], {}
    for beta in (1.0, 0.5):
        alpha = np.sqrt(G(1 / beta) / G(3 / beta))          # pour que Var(X) = 1
        X = alpha * rng.gamma(1 / beta, 1.0, M) ** (1 / beta) * rng.choice([-1.0, 1.0], M)
        Z = rng.normal(size=M)
        for s in (0.25, 0.5, 1.0, 2.0):
            Y = X + s * Z
            lams = np.linspace(0, max(6 * s ** 2, 3 * s), 181)
            r = np.array([np.mean((seuil_doux(Y, l) - X) ** 2) for l in lams])
            i = int(np.argmin(r))
            lb = s ** 2 / 1.0
            rb = np.mean((seuil_doux(Y, lb) - X) ** 2)
            lignes.append(dict(beta=beta, s=s, lam_opt=lams[i], r_opt=r[i],
                               lam_b=lb, r_b=rb))
            if beta == 1.0:
                courbes[s] = (lams, r, lams[i], r[i], lb, rb)
    fig, ax = plt.subplots(1, 3, figsize=(9, 2.9))
    for a, s in zip(ax, (0.25, 0.5, 1.0)):
        lams, r, lo, ro, lb, rb = courbes[s]
        a.plot(lams, r, color="#1f5f99", lw=2)
        a.plot([lo], [ro], "o", color="#2e7d32", label=f"optimum $\\lambda^*$ = {lo:.3f}")
        a.plot([lb], [rb], "x", color="#d1495b", ms=9, mew=2,
               label=f"BayesShrink $\\sigma^2/\\sigma_X$ = {lb:.3f}")
        a.set_title(f"$\\sigma / \\sigma_X = {s:g}$")
        a.set_xlabel(r"seuil $\lambda$")
        a.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax[0].set_ylabel(r"risque $r(\lambda)$")
    fig.tight_layout()
    sauver_fig(fig, "risque_bayes.pdf")
    plt.close(fig)
    with open(os.path.join(TAB, "bayes.tex"), "w") as f:
        f.write("\\begin{tabular}{ccccccc}\n\\toprule\n"
                "$\\beta$ & $\\sigma/\\sigma_X$ & $\\lambda^*$ & $\\lambda_B=\\sigma^2/\\sigma_X$ & "
                "$r(\\lambda^*)$ & $r(\\lambda_B)$ & écart de risque \\\\\n\\midrule\n")
        for L in lignes:
            f.write(f"{L['beta']:g} & {L['s']:g} & {L['lam_opt']:.3f} & {L['lam_b']:.3f} & "
                    f"{L['r_opt']:.4f} & {L['r_b']:.4f} & "
                    f"{100 * (L['r_b'] / L['r_opt'] - 1):+.1f}\\,\\% \\\\\n".replace(".", "{,}"))
        f.write("\\bottomrule\n\\end{tabular}\n")
    return lignes


# =============================================================== expériences principales
METHODES = ["Fourier idéal", "Fourier gaussien", "VisuShrink dur", "VisuShrink doux",
            "BayesShrink dur", "BayesShrink doux", "Oracle"]


def une_experience(x, sigma, graine, ondelette):
    rng = np.random.default_rng(graine)
    y = x + sigma * rng.normal(size=x.shape)          # pas d'écrêtage : modèle exact
    out, fc = {}, {}
    if ondelette == "db4":                            # Fourier ne dépend pas de l'ondelette
        for nom, t in [("Fourier idéal", "ideal"), ("Fourier gaussien", "gauss")]:
            xh, fc[nom] = meilleur_fourier(y, x, t)
            out[nom] = xh
    sig_hat = None
    for regle, nr in [("visu", "VisuShrink"), ("bayes", "BayesShrink")]:
        for s in ("dur", "doux"):
            xh, sig_hat = debruiter_ondelettes(y, regle, s, ondelette, J)
            out[f"{nr} {s}"] = xh
    out["Oracle"] = debruiter_oracle(y, x, sigma, ondelette, J)
    return y, out, sig_hat, fc


def experiences_principales(imgs):
    res = {}            # res[(image, sigma, ondelette, méthode)] = liste de (psnr, ssim)
    sig_est = {}        # estimations MAD de sigma
    fcs = {}
    for nom_img, x in imgs.items():
        for sigma in SIGMAS:
            for ond in ("db4", "sym8"):
                for k in range(N_TIRAGES):
                    graine = 1000 * SIGMAS.index(sigma) + k   # même bruit pour db4 et sym8
                    y, out, sh, fc = une_experience(x, sigma, graine, ond)
                    if ond == "db4":
                        res.setdefault((nom_img, sigma, "-", "Bruitée"), []).append(
                            (psnr(x, y), ssim(x, y)))
                        sig_est.setdefault((nom_img, sigma), []).append(sh)
                        for m, v in fc.items():
                            fcs.setdefault((nom_img, sigma, m), []).append(v)
                    for m, xh in out.items():
                        o = "-" if m.startswith("Fourier") else ond
                        res.setdefault((nom_img, sigma, o, m), []).append((psnr(x, xh), ssim(x, xh)))
            print(f"  {nom_img} sigma={sigma} fait")
    return res, sig_est, fcs


def moy(res, cle):
    a = np.array(res[cle])
    return a[:, 0].mean(), a[:, 1].mean(), a[:, 0].std()


def ecrire_tableaux(res, sig_est, fcs, imgs):
    lignes_m = ["Bruitée", "Fourier idéal", "Fourier gaussien", "VisuShrink dur",
                "VisuShrink doux", "BayesShrink dur", "BayesShrink doux", "Oracle"]
    for nom_img in imgs:
        f = open(os.path.join(TAB, f"resultats_{nom_img.replace('-', '').lower()}.tex"), "w")
        f.write("\\begin{tabular}{l" + "cc" * len(SIGMAS) + "}\n\\toprule\n")
        f.write(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\sigma = {s}$}}" for s in SIGMAS)
                + " \\\\\n")
        f.write("".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(SIGMAS))) + "\n")
        f.write("Méthode" + " & PSNR & SSIM" * len(SIGMAS) + " \\\\\n\\midrule\n")
        for m in lignes_m:
            onds = ["-"] if m in ("Bruitée", "Fourier idéal", "Fourier gaussien") else ["db4", "sym8"]
            for o in onds:
                lab = m if o == "-" else f"{m} ({o})"
                if m == "Oracle" and o == "sym8":
                    continue
                cells = []
                for s in SIGMAS:
                    p, q, _ = moy(res, (nom_img, s, o, m))
                    # meilleure méthode réelle (hors oracle) en gras
                    reel = [(moy(res, (nom_img, s, oo, mm))[0], (mm, oo))
                            for mm in lignes_m[1:-1]
                            for oo in (["-"] if mm.startswith("Fourier") else ["db4", "sym8"])]
                    reel_s = [(moy(res, (nom_img, s, oo, mm))[1], (mm, oo))
                              for mm in lignes_m[1:-1]
                              for oo in (["-"] if mm.startswith("Fourier") else ["db4", "sym8"])]
                    bp = max(reel)[1] == (m, o)
                    bs = max(reel_s)[1] == (m, o)
                    cp = f"{p:.2f}".replace(".", "{,}")
                    cq = f"{q:.3f}".replace(".", "{,}")
                    cells.append(("\\textbf{" + cp + "}") if bp else cp)
                    cells.append(("\\textbf{" + cq + "}") if bs else cq)
                if m == "Oracle":
                    f.write("\\midrule\n\\textit{Oracle (db4, référence)}")
                    f.write(" & " + " & ".join("\\textit{" + c + "}" for c in cells) + " \\\\\n")
                else:
                    f.write(lab + " & " + " & ".join(cells) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        f.close()
    # estimation de sigma
    with open(os.path.join(TAB, "sigma_mad.tex"), "w") as f:
        f.write("\\begin{tabular}{l" + "c" * len(SIGMAS) + "}\n\\toprule\n")
        f.write("Image & " + " & ".join(f"$\\sigma = {s}$" for s in SIGMAS) + " \\\\\n\\midrule\n")
        for nom_img in imgs:
            f.write(nom_img + " & " + " & ".join(
                f"{np.mean(sig_est[(nom_img, s)]):.2f}".replace(".", "{,}") for s in SIGMAS) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    resume = {"sigma_mad": {f"{k[0]}|{k[1]}": float(np.mean(v)) for k, v in sig_est.items()},
              "fc": {f"{k[0]}|{k[1]}|{k[2]}": float(np.mean(v)) for k, v in fcs.items()},
              "res": {"|".join(map(str, k)): [float(np.mean(np.array(v)[:, 0])),
                                               float(np.mean(np.array(v)[:, 1])),
                                               float(np.std(np.array(v)[:, 0]))]
                      for k, v in res.items()}}
    with open(os.path.join(TAB, "resume.json"), "w") as f:
        json.dump(resume, f, indent=1, ensure_ascii=False)
    return resume


def figure_psnr_sigma(res, imgs):
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.3))
    ms = ["Fourier gaussien", "VisuShrink doux", "BayesShrink dur", "BayesShrink doux", "Oracle"]
    for a, nom_img in zip(ax, imgs):
        for m in ms:
            o = "-" if m.startswith("Fourier") else "sym8" if m != "Oracle" else "db4"
            v = [moy(res, (nom_img, s, o, m))[0] for s in SIGMAS]
            a.plot(SIGMAS, v, marker="o", color=COUL[m], lw=1.8, ms=4,
                   ls=":" if m == "Oracle" else "-", label=m)
        v = [moy(res, (nom_img, s, "-", "Bruitée"))[0] for s in SIGMAS]
        a.plot(SIGMAS, v, "s--", color="#cccccc", ms=3, lw=1, label="Bruitée")
        a.set_title(nom_img)
        a.set_xticks(SIGMAS)
        a.set_xlabel(r"$\sigma$")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("PSNR (dB)")
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    sauver_fig(fig, "psnr_sigma.pdf")
    plt.close(fig)


def figure_visuelle(x, sigma=20, ond="sym8", zone=(slice(60, 260), slice(170, 370)),
                    nom_fichier="visuel_cameraman.pdf", quatrieme="Fourier idéal"):
    graine = 1000 * SIGMAS.index(sigma)
    y, out, _, _ = une_experience(x, sigma, graine, "db4")
    _, out2, _, _ = une_experience(x, sigma, graine, ond)
    panneaux = [("Originale", x), (f"Bruitée ($\\sigma$ = {sigma})", y),
                ("Fourier gaussien", out["Fourier gaussien"]),
                (quatrieme if quatrieme.startswith("Fourier") else f"{quatrieme} ({ond})",
                 out[quatrieme] if quatrieme.startswith("Fourier") else out2[quatrieme]),
                (f"VisuShrink doux ({ond})", out2["VisuShrink doux"]),
                (f"BayesShrink doux ({ond})", out2["BayesShrink doux"])]
    fig, ax = plt.subplots(2, 3, figsize=(9, 6.3))
    for a, (t, im) in zip(ax.ravel(), panneaux):
        a.imshow(np.clip(im[zone], 0, 255), cmap="gray", vmin=0, vmax=255)
        if t != "Originale":
            t += f"\n{psnr(x, im):.2f} dB, SSIM {ssim(x, im):.3f}"
        a.set_title(t, fontsize=9)
        a.axis("off")
    fig.tight_layout()
    sauver_fig(fig, nom_fichier)
    plt.close(fig)
    if "cameraman" not in nom_fichier:
        return
    # cartes d'erreur (utilisées pour Cameraman seulement)
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.4))
    for a, (t, im) in zip(ax, [("Fourier gaussien", out["Fourier gaussien"]),
                               ("VisuShrink doux", out2["VisuShrink doux"]),
                               ("BayesShrink doux", out2["BayesShrink doux"])]):
        a.imshow(np.abs(im - x)[zone], cmap="magma", vmin=0, vmax=60)
        a.set_title(f"$|\\hat x - x|$ : {t}", fontsize=9)
        a.axis("off")
    fig.tight_layout()
    sauver_fig(fig, "erreur_" + nom_fichier)
    plt.close(fig)


if __name__ == "__main__":
    imgs = images()
    print("Figures de théorie...")
    figure_seuillage()
    figure_gibbs_1d()
    figure_decomposition(imgs["Cameraman"])
    parc = figure_parcimonie(imgs["Cameraman"])
    print("Étude du risque bayésien...")
    bayes = etude_bayes()
    print("Expériences principales...")
    res, sig_est, fcs = experiences_principales(imgs)
    resume = ecrire_tableaux(res, sig_est, fcs, imgs)
    figure_psnr_sigma(res, imgs)
    figure_visuelle(imgs["Cameraman"])
    figure_visuelle(imgs["Shepp-Logan"], zone=(slice(40, 240), slice(100, 300)),
                    nom_fichier="visuel_shepp.pdf", quatrieme="VisuShrink dur")
    with open(os.path.join(TAB, "divers.json"), "w") as f:
        json.dump({"parcimonie": parc, "bayes": bayes,
                   "seuil_visu_512": float(np.sqrt(2 * np.log(512 * 512))),
                   "seuil_visu_400": float(np.sqrt(2 * np.log(400 * 400))),
                   "C_MAD": C_MAD}, f, indent=1)
    print("Terminé.")
