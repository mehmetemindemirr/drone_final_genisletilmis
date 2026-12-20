#!/usr/bin/env python3
"""Kaydedilmis bir kareden pad rengini (HSV) olcer ve --blue-*/--red-* bayrak onerir.

1) Merkezi secmek icin izgarali kopya al:
     python3 tools/renk_olc.py /cikti/kare.jpg --izgara /cikti/izgara.jpg
2) Pad'in merkezi (x, y) ve yaricapi (r) PIKSEL (tam cozunurluk) ile olc:
     python3 tools/renk_olc.py /cikti/kare.jpg --renk kirmizi --x 640 --y 480 --r 60
"""
import argparse
import sys

import cv2
import numpy as np


def stats(hsv, mask):
    px = hsv[mask > 0]
    if len(px) == 0:
        return None
    return {n: (int(np.percentile(px[:, i], 5)), int(np.median(px[:, i])), int(np.percentile(px[:, i], 95)))
            for i, n in enumerate("HSV")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("resim")
    ap.add_argument("--renk", choices=("kirmizi", "mavi"))
    ap.add_argument("--x", type=int)
    ap.add_argument("--y", type=int)
    ap.add_argument("--r", type=int, default=50)
    ap.add_argument("--izgara", help="merkez secmek icin cizgili kopya kaydet")
    a = ap.parse_args(argv)

    img = cv2.imread(a.resim)
    if img is None:
        sys.exit("resim acilamadi: " + a.resim)
    h, w = img.shape[:2]
    print(f"boyut: {w}x{h}")
    if a.izgara:
        g = img.copy()
        for i in range(1, 8):
            cv2.line(g, (i * w // 8, 0), (i * w // 8, h), (0, 255, 255), 1)
            cv2.putText(g, str(i * w // 8), (i * w // 8 + 3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        for j in range(1, 6):
            cv2.line(g, (0, j * h // 6), (w, j * h // 6), (0, 255, 255), 1)
            cv2.putText(g, str(j * h // 6), (3, j * h // 6 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imwrite(a.izgara, g)
        print("izgara kaydedildi:", a.izgara)
        return
    if None in (a.x, a.y) or not a.renk:
        sys.exit("--renk, --x, --y gerekli (ya da --izgara)")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    yy, xx = np.mgrid[0:h, 0:w]
    d2 = (xx - a.x) ** 2 + (yy - a.y) ** 2
    pad = np.uint8(d2 <= (0.8 * a.r) ** 2) * 255                       # kenar bulanikligini disarida birak
    zemin = np.uint8((d2 >= (1.4 * a.r) ** 2) & (d2 <= (2.6 * a.r) ** 2)) * 255

    sp, sz = stats(hsv, pad), stats(hsv, zemin)
    if not sp or not sz:
        sys.exit("bolge bos: x/y/r kare disina tasiyor")
    print("\nPAD   (yuzde5 / medyan / yuzde95)  H=%s S=%s V=%s" % (sp["H"], sp["S"], sp["V"]))
    print("ZEMIN (yuzde5 / medyan / yuzde95)  H=%s S=%s V=%s" % (sz["H"], sz["S"], sz["V"]))

    smin = max(20, int(sp["S"][0] * 0.85))
    vmin = max(30, int(sp["V"][0] * 0.85))
    hlo, hhi = max(0, sp["H"][0] - 4), min(179, sp["H"][2] + 4)
    if a.renk == "mavi":
        flags = f"--blue-smin {smin} --blue-vmin {vmin} --blue-hmin {hlo} --blue-hmax {hhi}"
    elif sp["H"][1] > 90:      # kirmizi H=0 etrafinda dolanir; pad tonu 90 ustundeyse pembe/magenta ucu
        flags = f"--red-smin {smin} --red-vmin {vmin} --red-hmin {hlo}"
    else:
        flags = f"--red-smin {smin} --red-vmin {vmin} --red-hmax {hhi}"
    print("\nONERILEN BAYRAKLAR:", flags)
    ok_s, ok_v = sz["S"][2] < smin, sz["V"][2] < vmin
    print("zemin (yuzde95) doygunluk < smin:", ok_s, " | parlaklik < vmin:", ok_v)
    if not (ok_s or ok_v):
        print("UYARI: zemin ve pad ayni aralikta; bu bayraklarla zemin de maskeye girer. "
              "Sadece renk esigiyle ayrilmaz, fiziksel cozum (IR filtreli kamera) gerekir.")


if __name__ == "__main__":
    main()
