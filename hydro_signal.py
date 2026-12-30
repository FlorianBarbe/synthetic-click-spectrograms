"""Scènes ultrasonores synthétiques, calculées en mémoire.

Une paire a le même fond et le même niveau nominal. Seul le second signal
reçoit un train de clics. L'amplitude crête de l'enveloppe des clics, en dB
relatifs à la valeur efficace du fond, ne représente pas une pression calibrée.
Ce modèle ne reproduit ni la réponse d'un hydrophone ni une espèce animale.

Une carte RVB contient 16 blocs successifs de 10 ms (32 colonnes chacun).
Chaque colonne est centrée sur un pas de 120 échantillons, soit 312,5 µs.
Les fenêtres recouvrent les limites internes des blocs. Les lignes vont de
192 kHz en haut à 1,5 kHz en bas, par pas de 1,5 kHz, sans composante continue.

Les puissances spectrales sont divisées par la somme des carrés de la fenêtre.
La référence de 0 dB est la puissance moyenne par case d'un bruit blanc de
variance unitaire. Les trois canaux sont quantifiés linéairement en dB.

* R : puissance sur 256 échantillons, de −24 à +24 dB.
* V : maximum sur quatre fenêtres de 64 échantillons, de −12 à +24 dB.
* B : excès du maximum court par rapport à la moyenne des maxima courts de
  même fréquence à ±2 et ±3 colonnes, de +3 à +21 dB.

Les bornes sont fixes pour toutes les cartes. Le calcul de la représentation
ne connaît ni la classe, ni les positions des clics, ni le témoin de la paire.
"""
import numpy as np


FREQUENCE = 384_000
BLOCS = 16
_TAILLE = FREQUENCE * BLOCS // 100
_NIVEAUX = (5., 9., 13., 17.)


def _parametres(i, graine):
    if type(i) is not int or not 0 <= i < 24:
        raise ValueError("Indice de scène attendu de 0 à 23.")
    if type(graine) is not int or not 0 <= graine < 2**31:
        raise ValueError("Graine entière attendue de 0 à 2³¹ − 1.")
    return i // 2, bool(i % 2)


def _generateur(graine, paire, flux):
    # Le générateur global de NumPy reste intact. Le flux du fond ne dépend
    # jamais de la présence du train, même si sa durée ou sa cadence change.
    return np.random.Generator(np.random.PCG64([graine, paire, flux]))


def _positions(graine, paire):
    alea = _generateur(graine, paire, 1)
    position = alea.uniform(.004, .016)
    intervalle = alea.uniform(.0065, .012)
    positions = []
    while position < .157:
        positions.append(round(position * FREQUENCE))
        position += intervalle * alea.uniform(.88, 1.12)
    return positions


def scene(i: int, *, graine: int = 42) -> dict:
    """Métadonnées d’évaluation, séparées des octets de la carte."""
    paire, ajout = _parametres(i, graine)
    return dict(paire=paire, ajout=ajout, niveau_db=_NIVEAUX[paire % 4],
                clics=len(_positions(graine, paire)) if ajout else 0)


def _fond(graine, paire):
    alea = _generateur(graine, paire, 0)
    t = np.arange(_TAILLE) / FREQUENCE
    blanc = alea.standard_normal(_TAILLE)
    grave = np.convolve(alea.standard_normal(_TAILLE + 16), np.ones(17) / np.sqrt(17),
                        mode="valid")
    enveloppe = 1 + .17 * np.sin(2 * np.pi * alea.uniform(3, 10) * t + alea.uniform(0, 6))
    fond = enveloppe * (alea.uniform(.38, .68) * blanc + .65 * grave)
    # Toniques et brève perturbation basse fréquence, présentes dans les deux classes.
    fond += .43 * np.sin(2 * np.pi * alea.uniform(300, 1800) * t)
    f0, pente = alea.uniform(42000, 152000), alea.uniform(-18000, 18000)
    fond += .15 * np.sin(2 * np.pi * (f0 * t + .5 * pente * t * t))
    dt = t - alea.uniform(.01, .15)
    fond += 1.8 * np.cos(2 * np.pi * alea.uniform(5000, 18000) * dt) * np.exp(-.5 * (dt/.001)**2)
    return fond / np.sqrt(np.mean(fond * fond))


def signal(i: int, *, graine: int = 42) -> np.ndarray:
    """Génère les 61 440 échantillons d’une scène mono en virgule flottante."""
    paire, ajout = _parametres(i, graine)
    signal = _fond(graine, paire)
    if ajout:
        alea = _generateur(graine, paire, 2)
        amplitude = 10 ** (_NIVEAUX[paire % 4] / 20)
        porteuse = alea.uniform(70000, 131000)
        # Impulsions sinusoïdales modulées par une gaussienne, phase et
        # fréquence variables. Leurs positions ne suivent pas la grille FFT.
        n = np.arange(-32, 33)
        for centre in _positions(graine, paire):
            sigma = alea.uniform(3.8, 6.2)
            f = porteuse + alea.uniform(-8000, 8000)
            phase = alea.uniform(0, 2 * np.pi)
            clic = np.exp(-.5 * (n/sigma)**2) * np.cos(2 * np.pi * f * n / FREQUENCE + phase)
            signal[centre - 32:centre + 33] += amplitude * clic
    return signal


def _puissance(signal, longueur, pas):
    marge = (longueur - pas) // 2
    tampon = np.pad(signal, (marge, marge), mode="reflect")
    trames = np.lib.stride_tricks.sliding_window_view(tampon, longueur)[::pas]
    fenetre = np.hanning(longueur)
    spectre = np.fft.rfft(trames * fenetre, n=256, axis=1)[:, 1:]
    return np.abs(spectre)**2 / np.sum(fenetre**2)


def _quantifier(puissance, bas, haut):
    db = 10 * np.log10(np.maximum(puissance, 1e-12))
    return np.rint(np.clip((db - bas) / (haut - bas), 0, 1) * 255).astype(np.uint8)


def _carte(signal):
    longue = _puissance(signal, 256, 120)
    courte = _puissance(signal, 64, 30).reshape(512, 4, 128).max(axis=1)
    p = np.pad(courte, ((3, 3), (0, 0)), mode="reflect")
    voisinage = (p[:-6] + p[1:-5] + p[5:-1] + p[6:]) / 4
    contraste = courte / np.maximum(voisinage, 1e-12)
    rvb = np.stack((_quantifier(longue, -24, 24), _quantifier(courte, -12, 24),
                    _quantifier(contraste, 3, 21)), axis=-1)
    return rvb.transpose(1, 0, 2)[::-1].tobytes(order="C")


def carte(i: int, *, graine: int = 42) -> bytes:
    """512 × 128 pixels RVB8 bruts en ordre de lecture, sans en-tête."""
    return _carte(signal(i, graine=graine))
