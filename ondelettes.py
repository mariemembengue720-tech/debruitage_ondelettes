"""
Transformée en ondelettes orthogonale discrète (algorithme de Mallat),
avec prolongement périodique des bords, écrite en NumPy.

Ce module reproduit pywt.wavedec2 / pywt.waverec2 en mode 'periodization'
(à une convention de signe et de décalage des filtres près, sans effet
sur le débruitage). Il est volontairement court pour être lu et expliqué.
"""
import numpy as np

# Filtres passe-bas h (coefficients de décomposition, identiques à
# pywt.Wavelet(nom).dec_lo). Leur validité est vérifiée par verifier_filtre().
FILTRES = {
    "haar": np.array([1.0, 1.0]) / np.sqrt(2.0),
    "db4": np.array([
        -0.010597401784997278, 0.032883011666982945, 0.030841381835986965,
        -0.18703481171888114, -0.02798376941698385, 0.6308807679295904,
        0.7148465705525415, 0.23037781330885523]),
    "sym8": np.array([
        -0.0033824159510061256, -0.0005421323317911481, 0.03169508781149298,
        0.007607487324917605, -0.1432942383508097, -0.061273359067658524,
        0.4813596512583722, 0.7771857517005235, 0.3644418948353314,
        -0.05194583810770904, -0.027219029917056003, 0.049137179673607506,
        0.003808752013890615, -0.01495225833704823, -0.0003029205147213668,
        0.0018899503327594609]),
}


def filtres(nom):
    """Renvoie (h, g) : passe-bas et passe-haut.

    g[m] = (-1)^m h[L-1-m] : c'est la relation g[n] = (-1)^(1-n) h[1-n]
    du cours, décalée d'un nombre pair d'échantillons pour que g ait le
    même support {0, ..., L-1} que h. Un décalage pair ne change que la
    position des coefficients, pas l'orthogonalité.
    """
    h = FILTRES[nom]
    L = len(h)
    g = np.array([(-1) ** m * h[L - 1 - m] for m in range(L)])
    return h, g


def verifier_filtre(nom, p):
    """Vérifie numériquement les conditions d'une ondelette orthogonale
    à p moments nuls. Renvoie le plus grand écart constaté."""
    h, g = filtres(nom)
    L = len(h)
    ecarts = [abs(h.sum() - np.sqrt(2.0))]                 # sum h = sqrt(2)
    for k in range(L // 2):                                # sum h[n]h[n+2k] = delta_k
        ecarts.append(abs(np.dot(h[: L - 2 * k], h[2 * k:]) - (k == 0)))
    n = np.arange(L) / L                                   # moments nuls de g
    ecarts += [abs(np.sum(n ** q * g)) for q in range(p)]
    return max(ecarts)


# ---------------------------------------------------------------- 1D
def dwt1(x, h, g):
    """Un niveau sur la dernière dimension de x (longueur paire N).
    a[k] = sum_m h[m] x[(2k+m) mod N],  d[k] = sum_m g[m] x[(2k+m) mod N]."""
    N = x.shape[-1]
    k = np.arange(N // 2)
    a = np.zeros(x.shape[:-1] + (N // 2,))
    d = np.zeros_like(a)
    for m in range(len(h)):
        xs = x[..., (2 * k + m) % N]
        a += h[m] * xs
        d += g[m] * xs
    return a, d


def idwt1(a, d, h, g):
    """Inverse d'un niveau : x[(2k+m) mod N] += h[m] a[k] + g[m] d[k].
    C'est l'adjoint de dwt1, donc son inverse car la transformée est orthogonale."""
    N = 2 * a.shape[-1]
    k = np.arange(N // 2)
    x = np.zeros(a.shape[:-1] + (N,))
    for m in range(len(h)):
        np.add.at(x, (..., (2 * k + m) % N), h[m] * a + g[m] * d)
    return x


# ---------------------------------------------------------------- 2D
def dwt2(x, h, g):
    """Un niveau 2D séparable : lignes, puis colonnes.
    Renvoie LL et les détails (H, V, D)."""
    aL, dL = dwt1(x, h, g)                     # filtrage le long des lignes
    LL, LH = dwt1(aL.swapaxes(0, 1), h, g)     # puis le long des colonnes
    HL, HH = dwt1(dL.swapaxes(0, 1), h, g)
    LL, LH, HL, HH = (c.swapaxes(0, 1) for c in (LL, LH, HL, HH))
    # LH : passe-bas horizontal, passe-haut vertical -> contours horizontaux (H)
    # HL : passe-haut horizontal, passe-bas vertical -> contours verticaux (V)
    return LL, (LH, HL, HH)


def idwt2(LL, details, h, g):
    LH, HL, HH = (c.swapaxes(0, 1) for c in details)
    aL = idwt1(LL.swapaxes(0, 1), LH, h, g).swapaxes(0, 1)
    dL = idwt1(HL, HH, h, g).swapaxes(0, 1)
    return idwt1(aL, dL, h, g)


def wavedec2(x, nom, J):
    """Décomposition sur J niveaux.
    Renvoie [LL_J, (H_J, V_J, D_J), ..., (H_1, V_1, D_1)] comme pywt."""
    h, g = filtres(nom)
    if x.shape[0] % 2 ** J or x.shape[1] % 2 ** J:
        raise ValueError("les dimensions doivent être divisibles par 2^J")
    coeffs = []
    a = np.asarray(x, dtype=float)
    for _ in range(J):
        a, det = dwt2(a, h, g)
        coeffs.insert(0, det)
    coeffs.insert(0, a)
    return coeffs


def waverec2(coeffs, nom):
    h, g = filtres(nom)
    a = coeffs[0]
    for det in coeffs[1:]:
        a = idwt2(a, det, h, g)
    return a


if __name__ == "__main__":
    # Vérifications : filtres, reconstruction parfaite, conservation de l'énergie.
    rng = np.random.default_rng(0)
    for nom, p in [("haar", 1), ("db4", 4), ("sym8", 8)]:
        x = rng.normal(size=(64, 96))
        c = wavedec2(x, nom, 3)
        energie = np.sum(c[0] ** 2) + sum(np.sum(b ** 2) for d in c[1:] for b in d)
        print(f"{nom:5s} filtre: {verifier_filtre(nom, p):.1e}  "
              f"reconstruction: {np.abs(waverec2(c, nom) - x).max():.1e}  "
              f"énergie: {abs(energie - np.sum(x ** 2)) / np.sum(x ** 2):.1e}")
    # Exemple de Haar du rapport : x = (4, 6, 10, 12)
    h, g = filtres("haar")
    a1, d1 = dwt1(np.array([4.0, 6.0, 10.0, 12.0]), h, g)
    a2, d2 = dwt1(a1, h, g)
    print("Haar : a1 =", a1.round(2), "d1 =", d1.round(2), "a2 =", a2, "d2 =", d2)
