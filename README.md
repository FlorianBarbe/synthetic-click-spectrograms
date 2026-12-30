# Spectrogrammes de clics ultrasonores synthétiques

Comment isoler la trace d’une impulsion dans un fond sonore fluctuant ? Ce générateur produit deux signaux qui partagent exactement le même fond. Il ajoute au second un train de clics ultrasonores, puis calcule leurs spectrogrammes en appliquant la même échelle de couleur. On peut ainsi attribuer les différences visibles aux impulsions ajoutées.

Le calcul fonctionne sur CPU avec Python 3.10 ou plus récent et NumPy. Il ne demande ni enregistrement, ni capteur, ni GPU.

## Essayer

Dans le dossier du projet, avec un environnement virtuel Python activé, lancer les commandes suivantes.

```sh
python -m pip install -r requirements.txt
python compare.py --paire 0 --graine 42 --sortie comparaison.png
```

Ouvrir `comparaison.png`. L’image du haut montre le fond seul. L’image du bas montre le même fond avec les clics. Une ligne blanche sépare les deux cartes. La commande refuse d’écraser un fichier existant.

Changer `--paire` entre 0 et 11 pour varier le fond et le niveau des impulsions. Choisir `--graine` entre 0 et 2³¹ − 1 pour produire une nouvelle série. Garder la même graine et les mêmes versions des dépendances pour reprendre une expérience.

## Lire les cartes

Chaque carte représente 160 ms de signal mono à 384 kHz. Les 512 colonnes suivent le temps de gauche à droite. Les 128 lignes couvrent les fréquences de 192 kHz en haut à 1,5 kHz en bas. La composante continue est exclue.

| Canal | Grandeur représentée | Échelle |
| --- | --- | --- |
| Rouge | Puissance sur une fenêtre de Hann de 256 échantillons | −24 à +24 dB |
| Vert | Maximum sur quatre fenêtres plus courtes de 64 échantillons | −12 à +24 dB |
| Bleu | Rapport entre le maximum court et la moyenne des maxima voisins, à deux et trois colonnes de distance | +3 à +21 dB |

Les fenêtres courtes sont complétées par des zéros avant la FFT à 256 points. Chaque puissance est normalisée par l’énergie de la fenêtre. Un bruit blanc de variance unitaire fixe la référence de puissance des canaux rouge et vert. Les valeurs hors plage sont écrêtées.

## Utiliser le module Python

Chaque paire `p` associe la scène témoin `2*p` et la scène enrichie `2*p+1`. Les métadonnées sont séparées des pixels.

```python
import numpy as np
from hydro_signal import carte, scene, signal

p = 3
fond = signal(2 * p, graine=42)
avec_clics = signal(2 * p + 1, graine=42)
impulsions = avec_clics - fond
pixels = np.frombuffer(carte(2 * p + 1, graine=42), np.uint8).reshape(128, 512, 3)
infos = scene(2 * p + 1, graine=42)
assert impulsions.shape == (61440,)
assert infos["clics"] > 0
```

Le niveau nominal `niveau_db` compare l’amplitude crête de l’enveloppe des clics à la valeur efficace du fond. Les niveaux 5, 9, 13 et 17 dB se répètent sur les douze paires. Ils ne mesurent aucune pression acoustique réelle. Le modèle ne simule ni une espèce animale ni la réponse d’un hydrophone.

Pour évaluer un détecteur, conserver les deux scènes de chaque paire dans le même groupe lors du découpage entre entraînement et test. Sinon, le même fond pourrait apparaître des deux côtés.

## Vérifier

```sh
python -m unittest -v
```

Les tests couvrent la reproductibilité, les limites des paramètres, les impulsions, l’orientation des axes, le contraste local et le contenu du PNG décodé.
