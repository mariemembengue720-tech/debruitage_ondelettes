"""
Méthodes de débruitage : seuillage en ondelettes (dur, doux, VisuShrink,
BayesShrink, oracle) et filtrage de Fourier (passe-bas idéal et gaussien).
"""
import numpy as np
from ondelettes import wavedec2, waverec2

# Constante de la MAD : Phi^{-1}(3/4), médiane de |Z| pour Z ~ N(0, 1).
C_MAD = 0.6744897501960817


# ------------------------------------------------- fonctions de seuillage
def seuil_dur(y, lam):
    """eta_H(y) = y si |y| > lambda, 0 sinon."""
    return y * (np.abs(y) > lam)


def seuil_doux(y, lam):
    """eta_S(y) = signe(y) * max(|y| - lambda, 0)."""
    return np.sign(y) * np.maximum(np.abs(y) - lam, 0.0)


SEUILLAGES = {"dur": seuil_dur, "doux": seuil_doux}


# ------------------------------------------------- estimation de sigma
def sigma_mad(coeffs):
    """sigma_hat = mediane(|D_1|) / 0.6745, sur la sous-bande diagonale
    la plus fine D_1 (presque uniquement du bruit)."""
    D1 = coeffs[-1][2]
    return np.median(np.abs(D1)) / C_MAD


# ------------------------------------------------- règles de seuil
def seuil_visushrink(sigma, n_pixels):
    """Seuil universel de Donoho et Johnstone : sigma * sqrt(2 ln N)."""
    return sigma * np.sqrt(2.0 * np.log(n_pixels))


def seuil_bayesshrink(bande, sigma):
    """Seuil de Chang, Yu et Vetterli : sigma^2 / sigma_X pour une sous-bande.
    sigma_X^2 = max(moyenne(Y^2) - sigma^2, 0). Si sigma_X = 0, la sous-bande
    est considérée comme du bruit pur : seuil = max|Y| (tout est annulé)."""
    var_x = max(np.mean(bande ** 2) - sigma ** 2, 0.0)
    if var_x == 0.0:
        return np.abs(bande).max()
    return sigma ** 2 / np.sqrt(var_x)


# ------------------------------------------------- débruiteurs
def debruiter_ondelettes(y, regle="bayes", seuillage="doux", ondelette="db4",
                         J=4, sigma=None):
    """Débruite y par seuillage des coefficients de détail.
    regle : 'visu' (un seuil pour toutes les sous-bandes) ou 'bayes'
    (un seuil par sous-bande). L'approximation LL_J n'est jamais seuillée.
    sigma : si None, il est estimé par la MAD. Renvoie (x_hat, sigma_hat)."""
    c = wavedec2(y, ondelette, J)
    if sigma is None:
        sigma = sigma_mad(c)
    eta = SEUILLAGES[seuillage]
    sortie = [c[0]]
    for niveau in c[1:]:
        nouv = []
        for bande in niveau:
            if regle == "visu":
                lam = seuil_visushrink(sigma, y.size)
            elif regle == "bayes":
                lam = seuil_bayesshrink(bande, sigma)
            else:
                raise ValueError(regle)
            nouv.append(eta(bande, lam))
        sortie.append(tuple(nouv))
    return waverec2(sortie, ondelette), sigma


def debruiter_oracle(y, x, sigma, ondelette="db4", J=4):
    """Projection oracle (référence théorique, inutilisable en pratique) :
    on garde le coefficient observé si et seulement si le VRAI coefficient
    vérifie |c| > sigma."""
    cy, cx = wavedec2(y, ondelette, J), wavedec2(x, ondelette, J)
    sortie = [cy[0]]
    for ny, nx in zip(cy[1:], cx[1:]):
        sortie.append(tuple(by * (np.abs(bx) > sigma) for by, bx in zip(ny, nx)))
    return waverec2(sortie, ondelette)


def masque_fourier(forme, fc, type_filtre):
    """Masque H(rho) sur la grille des fréquences normalisées de numpy.fft
    (fréquences dans [-1/2, 1/2], rho = distance à la fréquence nulle)."""
    fy = np.fft.fftfreq(forme[0])[:, None]
    fx = np.fft.fftfreq(forme[1])[None, :]
    rho = np.sqrt(fx ** 2 + fy ** 2)
    if type_filtre == "ideal":
        return (rho <= fc).astype(float)
    if type_filtre == "gauss":
        return np.exp(-rho ** 2 / (2.0 * fc ** 2))
    raise ValueError(type_filtre)


def debruiter_fourier(y, fc, type_filtre="gauss"):
    """x_hat = TFD^{-1}( H . TFD(y) ). Le masque est symétrique (H(-f) = H(f)),
    donc le résultat est réel ; on enlève une partie imaginaire d'arrondi."""
    H = masque_fourier(y.shape, fc, type_filtre)
    return np.real(np.fft.ifft2(H * np.fft.fft2(y)))


def meilleur_fourier(y, x, type_filtre, grille=None):
    """Choisit la fréquence de coupure qui maximise le PSNR en connaissant
    l'image propre x (réglage oracle, volontairement favorable à Fourier)."""
    if grille is None:
        grille = np.linspace(0.01, 0.5, 99)
    erreurs = [np.mean((debruiter_fourier(y, fc, type_filtre) - x) ** 2) for fc in grille]
    fc = grille[int(np.argmin(erreurs))]
    return debruiter_fourier(y, fc, type_filtre), fc


# ------------------------------------------------- mesures
def psnr(x, x_hat, L=255.0):
    """PSNR = 10 log10(L^2 / EQM), en dB."""
    return 10.0 * np.log10(L ** 2 / np.mean((x - x_hat) ** 2))
