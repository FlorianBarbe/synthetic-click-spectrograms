"""Export PNG de deux spectrogrammes synthétiques sur une même image."""
import argparse
from pathlib import Path
import struct
import zlib

from hydro_signal import carte


def _chunk(tag, payload):
    crc = zlib.crc32(tag + payload)
    return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)


def comparison_png(pair: int, seed: int = 42) -> bytes:
    """Place le témoin au-dessus de la scène contenant les clics."""
    if type(pair) is not int or not 0 <= pair < 12:
        raise ValueError("Indice de paire attendu de 0 à 11.")
    upper = carte(2 * pair, graine=seed)
    lower = carte(2 * pair + 1, graine=seed)
    width, height = 512, 257
    stride = 3 * width
    pixels = upper + b"\xff" * stride + lower
    # Le premier octet de chaque ligne indique le filtre PNG 0 (sans filtre).
    rows = b"".join(b"\0" + pixels[i:i + stride] for i in range(0, len(pixels), stride))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", header)
            + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b""))


def main():
    parser = argparse.ArgumentParser(description="Compare deux spectrogrammes synthétiques.")
    parser.add_argument("--paire", type=int, default=0, choices=range(12))
    parser.add_argument("--graine", type=int, default=42)
    parser.add_argument("--sortie", type=Path, default=Path("comparaison.png"))
    args = parser.parse_args()
    if args.sortie.suffix.lower() != ".png":
        parser.error("Indiquer un fichier de sortie PNG.")
    try:
        png = comparison_png(args.paire, args.graine)
        with args.sortie.open("xb") as file:
            file.write(png)
    except FileExistsError:
        parser.error("Fichier existant. Choisir un autre nom avec --sortie.")
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
