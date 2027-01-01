#!/usr/bin/env python3
"""make_digit_templates.py - builds digit_templates.h, the shapes that sudoku100.h uses to read
numbers from a picture of a Sudoku (any font, not only the one the program draws itself).

It draws the digits 0-9 in many fonts that are installed on this computer (normal, bold, light and
small sizes), shrinks each one to a 8x12 picture and writes them as text. The generated header is
part of the program, so the fonts do not have to be installed on the computer that runs it.

Usage:  python3 make_digit_templates.py [--holdout]      (--holdout leaves every 4th font out, for testing)
Needs:  Pillow, numpy (and matplotlib for the DejaVu fonts, if it is installed)
"""
import os, sys, glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H = 8, 12
S = '/System/Library/Fonts/'
U = S + 'Supplemental/'
NAMES = ['Arial.ttf', 'Arial Bold.ttf', 'Arial Italic.ttf', 'Arial Narrow.ttf', 'Arial Rounded Bold.ttf', 'Arial Black.ttf',
         'Verdana.ttf', 'Verdana Bold.ttf', 'Tahoma.ttf', 'Tahoma Bold.ttf', 'Trebuchet MS.ttf', 'Georgia.ttf', 'Georgia Bold.ttf',
         'Times New Roman.ttf', 'Times New Roman Bold.ttf', 'Courier New.ttf', 'Courier New Bold.ttf', 'Comic Sans MS.ttf',
         'Impact.ttf', 'Andale Mono.ttf', 'Microsoft Sans Serif.ttf', 'Futura.ttc', 'GillSans.ttc', 'Baskerville.ttc',
         'Didot.ttc', 'Palatino.ttc', 'Charter.ttc', 'Cochin.ttc', 'AmericanTypewriter.ttc', 'Hoefler Text.ttc',
         'Iowan Old Style.ttc', 'Athelas.ttc', 'Copperplate.ttc', 'DIN Alternate Bold.ttf', 'Chalkboard.ttc', 'Rockwell.ttc',
         'Century Gothic.ttf', 'Lucida Sans Unicode.ttf', 'Bodoni 72.ttc', 'BigCaslon.ttf', 'Marion.ttc', 'Tahoma.ttf',
         'Charter.ttc', 'Euphemia.ttc', 'Galvji.ttc', 'Kefa.ttc', 'Skia.ttf', 'Verdana Italic.ttf', 'Georgia Italic.ttf']
BASE = ['Helvetica.ttc', 'HelveticaNeue.ttc', 'Avenir.ttc', 'AvenirNext.ttc', 'Optima.ttc', 'Menlo.ttc', 'Monaco.ttf', 'SFNS.ttf',
        'SFNSMono.ttf', 'SFCompact.ttf', 'SFNSRounded.ttf', 'Geneva.ttf', 'LucidaGrande.ttc', 'MarkerFelt.ttc', 'Noteworthy.ttc',
        'Courier.ttc', 'Times.ttc', 'NewYork.ttf', 'Avenir Next Condensed.ttc']
paths = [U + n for n in NAMES] + [S + n for n in BASE]
try:
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), 'mpl-data', 'fonts', 'ttf')
    paths += [os.path.join(d, n) for n in ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf', 'DejaVuSansMono.ttf', 'DejaVuSerif.ttf',
                                              'STIXGeneral.ttf', 'cmr10.ttf', 'DejaVuSansMono-Bold.ttf')]
except Exception:
    pass
for pat in ('/usr/share/fonts/**/*.ttf', '/Library/Fonts/*.ttf', '/Library/Fonts/*.ttc'):
    paths += sorted(glob.glob(pat, recursive=True))[:40]


def faces():
    seen = set()
    for p in paths:
        if not os.path.exists(p) or p in seen:
            continue
        seen.add(p)
        for idx in range(0, 6):
            try:
                f = ImageFont.truetype(p, 64, index=idx)
            except Exception:
                break
            yield '%s#%d' % (os.path.basename(p), idx), p, idx


def render(path, idx, ch, size):
    f = ImageFont.truetype(path, size, index=idx)
    im = Image.new('L', (size * 2, size * 2), 0)
    ImageDraw.Draw(im).text((size // 2, size // 4), ch, font=f, fill=255)
    return im


def shape(im):
    """crop to the ink, shrink to W x H. Returns (pixels 0..15, width/height of the ink) or None."""
    a = np.asarray(im, dtype=np.float32) / 255.0
    ys, xs = np.where(a > 0.5)
    if len(xs) < 4:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    # same rule as the C code: the pixel area average over the ink box
    crop = Image.fromarray((a[y0:y1, x0:x1] * 255).astype(np.uint8))
    small = np.asarray(crop.resize((W, H), Image.BOX), dtype=np.float32) / 255.0
    peak = small.max()
    if peak <= 0:
        return None
    small = small / peak
    return np.clip(np.round(small * 15), 0, 15).astype(np.uint8), (x1 - x0) / (y1 - y0)


def variants(path, idx, ch):
    out = []
    big = render(path, idx, ch, 96)
    out.append(big)
    out.append(big.filter(ImageFilter.MaxFilter(5)))      # bolder
    out.append(big.filter(ImageFilter.MinFilter(3)))      # lighter
    for s in (14, 22):
        out.append(render(path, idx, ch, s))               # small, as in a picture of a big Sudoku
    return out


def main():
    holdout = '--holdout' in sys.argv
    fonts = []
    for name, p, idx in faces():
        ok = True
        shapes = []
        for d in range(10):
            try:
                vs = [shape(v) for v in variants(p, idx, str(d))]
            except Exception:      # some faces cannot be drawn
                ok = False
                break
            if any(v is None for v in vs):
                ok = False
                break
            shapes.append(vs)
        if not ok:
            continue
        # skip fonts whose digits are not digits (symbols, other scripts): a 1 must be narrower than a 0
        if not (shapes[1][0][1] < shapes[0][0][1] * 0.95 and shapes[1][0][1] < 0.6):
            continue
        fonts.append((name, shapes))
    fonts.sort(key=lambda f: f[0])
    print('usable font faces:', len(fonts), file=sys.stderr)
    keep = [f for i, f in enumerate(fonts) if not (holdout and i % 4 == 0)]
    if holdout:
        print('held out:', ', '.join(f[0] for i, f in enumerate(fonts) if i % 4 == 0), file=sys.stderr)
    # drop near-duplicate shapes of the same digit, to keep the header small
    tpl = []
    for d in range(10):
        got = []
        for name, shapes in keep:
            for pix, asp in shapes[d]:
                v = pix.astype(np.float32) / 15.0
                if all(abs(asp - a2) > 0.06 or float(((v - w) ** 2).sum()) > 2.2 for w, a2, _ in got):
                    got.append((v, asp, pix))
        tpl += [(d, asp, pix) for _, asp, pix in got]
        print('digit', d, 'templates', len(got), file=sys.stderr)
    out = 'digit_templates.h'
    with open(out, 'w') as f:
        f.write('/* digit_templates.h - made by make_digit_templates.py, do not edit by hand.\n'
                ' * %d shapes of the digits 0-9 from %d fonts, each %dx%d, one hex digit per pixel (0 = paper, f = ink).\n'
                ' * The first number is the digit, the second the width/height of the ink x 100. */\n' % (len(tpl), len(keep), W, H))
        f.write('#define TPL_W %d\n#define TPL_H %d\n#define TPL_COUNT %d\n' % (W, H, len(tpl)))
        f.write('static const struct { char digit; short aspect; char pix[TPL_W * TPL_H + 1]; } TPL[TPL_COUNT] = {\n')
        for d, asp, pix in tpl:
            f.write('{%d,%d,"%s"},\n' % (d, int(round(asp * 100)), ''.join('%x' % v for v in pix.flatten())))
        f.write('};\n')
    print('wrote', out, len(tpl), 'templates', file=sys.stderr)


main()
