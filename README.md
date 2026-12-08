# Débruitage d'images par seuillage en ondelettes

**Approches statistiques et comparaison avec le filtrage de Fourier**

Marieme Mbengue — Master 2 Ingénierie Mathématique et Data Science, Université de Haute-Alsace (Mulhouse)
Enseignant : Zakaria Belhachmi — Décembre 2026

## Objectif

Comparer le débruitage d'images par seuillage des coefficients d'ondelettes
(VisuShrink, BayesShrink, seuillage dur et doux) au filtrage passe-bas de Fourier,
sur des images corrompues par un bruit blanc gaussien, avec les mesures PSNR et SSIM.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `projet_debruitage.ipynb` | Notebook exécuté : construction du code étape par étape, avec les résultats |
| `ondelettes.py` | Transformée en ondelettes orthogonale (algorithme de Mallat), filtres db4 et sym8 |
| `debruitage.py` | Seuillage dur et doux, estimation de σ (MAD), VisuShrink, BayesShrink, Fourier, PSNR |
| `experiences.py` | Expériences complètes : 3 images, σ = 10, 20, 30, 2 ondelettes, 5 tirages |
| `rapport.pdf` | Rapport du projet |
| `presentation.pdf` | Présentation de la soutenance |

## Exécution

Bibliothèques : NumPy, SciPy, Matplotlib, scikit-image, pandas.

- **Notebook** : ouvrir `projet_debruitage.ipynb` dans Google Colab (lien en haut du notebook) et tout exécuter.
- **Expériences complètes** : placer les trois fichiers `.py` dans un même dossier, puis lancer `python experiences.py` (environ 3 minutes).

Les graines aléatoires sont fixées : les résultats sont reproductibles.

## Résultat principal

Le seuillage doux avec BayesShrink obtient le meilleur PSNR dans les 9 configurations testées
(3 images × 3 niveaux de bruit), devant un filtre de Fourier dont la fréquence de coupure
est pourtant réglée de façon optimale en connaissant l'image propre.
Exemple (Cameraman, σ = 20) : 28,20 dB pour BayesShrink doux contre 27,96 dB pour Fourier gaussien,
à partir d'une image bruitée à 22,12 dB.# debruitage_ondelettes
