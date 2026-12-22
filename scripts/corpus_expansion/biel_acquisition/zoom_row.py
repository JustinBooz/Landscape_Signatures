"""Zoom helper for the Bing usability rating (2026-10-01): save row N (1-6) of a rating sheet at 2x (four views of 640 px side by side)
so a rater can read seams, tiles and blur. Usage: zoom_row.py <sheet.jpg> <row> <out.jpg>"""
import sys
from PIL import Image
S, LAB = 320, 24
sheet, row, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
im = Image.open(sheet); y0 = (row - 1) * (S + LAB) + LAB
im.crop((0, y0, 4 * S, y0 + S)).resize((8 * S, 2 * S), Image.LANCZOS).save(out, quality=92); print(out)
