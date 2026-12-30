"""Vérification en mémoire de la simulation acoustique et des axes de la carte."""
import struct
import unittest
import zlib

import numpy as np

import hydro_signal as hydro
from compare import comparison_png


def _pixels(data):
    return np.frombuffer(data, np.uint8).reshape(128, 512, 3)


def _reduction(data):
    return (_pixels(data).reshape(32, 4, 128, 4, 3).sum(axis=(1, 3)) + 8) // 16


class HydroSignalTest(unittest.TestCase):
    def test_api_et_types_stricts(self):
        for action in (hydro.scene, hydro.carte, hydro.signal):
            for invalide in (-1, 24, 1., False, None, "1", np.int64(0)):
                with self.subTest(i=invalide), self.assertRaises(ValueError):
                    action(invalide)
            for invalide in (-1, 2**31, 42., True, None, "42"):
                with self.subTest(graine=invalide), self.assertRaises(ValueError):
                    action(0, graine=invalide)
            with self.assertRaises(TypeError):
                action(0, 42)
        for graine in (0, 2**31 - 1):
            self.assertEqual(len(hydro.carte(23, graine=graine)), 512*128*3)

    def test_determinisme_et_graines_distinctes(self):
        carte = hydro.carte(7)
        self.assertIs(type(carte), bytes)
        self.assertEqual(carte, hydro.carte(7, graine=42))
        self.assertNotEqual(carte, hydro.carte(7, graine=43))
        self.assertNotEqual(hydro.carte(6), hydro.carte(6, graine=43))
        self.assertEqual(hydro.scene(7), hydro.scene(7, graine=42))

    def test_paires_sur_le_meme_fond_et_ultrasons(self):
        niveaux = []
        for paire in range(12):
            i = 2 * paire
            temoin = hydro.scene(i)
            ajout = hydro.scene(i + 1)
            self.assertIs(type(temoin["niveau_db"]), float)
            self.assertEqual(temoin, dict(paire=paire, ajout=False, clics=0,
                                          niveau_db=ajout["niveau_db"]))
            self.assertEqual(ajout, {**temoin, "ajout": True, "clics": ajout["clics"]})
            self.assertIs(type(ajout["clics"]), int)
            self.assertGreater(ajout["clics"], 1)
            niveaux.append(ajout["niveau_db"])
            fond = hydro.signal(i, graine=42)
            signal = hydro.signal(i+1, graine=42)
            self.assertEqual(len(signal), 16 * 3840)
            self.assertAlmostEqual(np.mean(fond**2), 1.)
            difference = signal - fond
            # Les échantillons modifiés se limitent aux trains. Regrouper les
            # impulsions sans utiliser le générateur interne de positions.
            actifs = np.flatnonzero(difference)
            groupes = np.split(actifs, np.flatnonzero(np.diff(actifs) > 65) + 1)
            self.assertEqual(len(groupes), ajout["clics"])
            self.assertTrue(all(g[-1] - g[0] <= 64 for g in groupes))
            frequences = np.fft.rfftfreq(len(signal), 1 / 384000)
            energie = np.abs(np.fft.rfft(difference))**2
            self.assertGreater(energie[frequences > 20000].sum(), .99 * energie.sum())
        self.assertEqual(niveaux, [5., 9., 13., 17.] * 3)

    def test_ordre_frequences_temps_et_bornes(self):
        temps = np.arange(61440) / 384000
        # 96 kHz et 120 kHz correspondent aux cases FFT 64 et 80.
        valeurs = np.sin(2 * np.pi * temps * np.where(temps < .08, 96000, 120000))
        image = _pixels(hydro._carte(valeurs))
        self.assertEqual(int(image[:, 20:220, 0].mean(axis=1).argmax()), 128-64)
        self.assertEqual(int(image[:, 285:495, 0].mean(axis=1).argmax()), 128-80)
        self.assertEqual(hydro._carte(np.zeros(61440)), bytes(512*128*3))
        sature = _pixels(hydro._carte(valeurs * 10_000))
        self.assertEqual(int(sature[64, 30, 0]), 255)
        self.assertEqual(int(sature[48, 430, 1]), 255)

    def test_pas_de_marqueur_global_et_clics_apres_reduction(self):
        avant, apres = hydro.carte(2), hydro.carte(3)
        difference = hydro.signal(3, graine=42) - hydro.signal(2, graine=42)
        # Aucun changement sur les colonnes hors de portée des fenêtres
        # spectrales et du contraste temporel. Pas de recadrage par classe.
        masque = np.any(difference.reshape(512, 120) != 0, axis=1)
        hors_portee = np.convolve(masque, np.ones(11), mode="same") == 0
        self.assertTrue(hors_portee.any())
        self.assertTrue(np.array_equal(_pixels(avant)[:, hors_portee], _pixels(apres)[:, hors_portee]))
        for i in range(0, 24, 2):
            a, b = _reduction(hydro.carte(i)), _reduction(hydro.carte(i+1))
            self.assertEqual(a.shape, (32, 128, 3))
            self.assertFalse(np.array_equal(a, b))
            # Le contraste transitoire ultrasonore reste mesurable sur ces paires.
            self.assertGreater(b[6:23, :, 2].sum(), a[6:23, :, 2].sum())

    def test_png_contient_la_paire_sans_modifier_les_pixels(self):
        image = comparison_png(4, seed=10)
        self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
        chunks = {}
        offset = 8
        while offset < len(image):
            size, tag = struct.unpack_from(">I4s", image, offset)
            block = image[offset + 8:offset + 8 + size]
            crc, = struct.unpack_from(">I", image, offset + 8 + size)
            self.assertEqual(zlib.crc32(tag + block), crc)
            chunks[tag] = block
            offset += size + 12
        self.assertEqual(list(chunks), [b"IHDR", b"IDAT", b"IEND"])
        self.assertEqual(struct.unpack(">IIBBBBB", chunks[b"IHDR"]), (512, 257, 8, 2, 0, 0, 0))
        rows = np.frombuffer(zlib.decompress(chunks[b"IDAT"]), np.uint8).reshape(257, 1537)
        self.assertTrue(np.all(rows[:, 0] == 0))
        self.assertTrue(np.all(rows[128, 1:] == 255))
        self.assertEqual(rows[:128, 1:].tobytes(), hydro.carte(8, graine=10))
        self.assertEqual(rows[129:, 1:].tobytes(), hydro.carte(9, graine=10))

    def test_limites_de_la_paire(self):
        for invalide in (-1, 12, 0.5, True):
            with self.subTest(paire=invalide), self.assertRaises(ValueError):
                comparison_png(invalide)


if __name__ == "__main__":
    unittest.main()
