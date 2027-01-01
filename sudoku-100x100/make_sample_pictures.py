#!/usr/bin/env python3
"""make_sample_pictures.py - draws the sample puzzles in samples/sudoku_N.txt as pictures
(samples/sudoku_N.png). The Sudoku programs only read pictures; the .txt files are kept
as the answer key to check that the picture is read correctly (see check_reading.sh).
Usage: python3 make_sample_pictures.py [font.ttf]     Needs Pillow."""
import glob, sys
from PIL import Image, ImageDraw, ImageFont
FONTS = [sys.argv[1]] if len(sys.argv) > 1 else [
    '/System/Library/Fonts/Supplemental/Arial.ttf', '/Library/Fonts/Arial.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 'DejaVuSans.ttf']

def font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    raise SystemExit('no font found: pass a .ttf file as argument')

for txt in sorted(glob.glob('samples/sudoku_*.txt')):
    g = [list(map(int, l.split())) for l in open(txt) if l.strip()]
    n = len(g); b = int(round(n ** .5))
    cell = 60 if n <= 16 else 36 if n <= 49 else 30
    side = n * cell + 4
    img = Image.new('RGB', (side, side), 'white'); d = ImageDraw.Draw(img)
    f = font(int(cell * (.55 if n <= 9 else .5)))
    for i in range(n + 1):
        w = 3 if i % b == 0 else 1; p = 1 + i * cell
        d.rectangle([p, 0, p + w - 1, side], fill='black'); d.rectangle([0, p, side, p + w - 1], fill='black')
    for r in range(n):
        for c in range(n):
            if g[r][c]:
                t = str(g[r][c]); bb = d.textbbox((0, 0), t, font=f)
                d.text((2 + c * cell + (cell - bb[2] + bb[0]) / 2 - bb[0], 2 + r * cell + (cell - bb[3] + bb[1]) / 2 - bb[1]), t, font=f, fill='black')
    img.save(txt[:-4] + '.png'); print(txt[:-4] + '.png', side, 'px')
