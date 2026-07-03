"""
eif5a_qr.py
-----------
Generate a QR code (PNG and/or SVG) from a URL or text.

Depends only on reportlab + Pillow, both already used elsewhere in this
toolkit. reportlab's bundled QR encoder produces the module matrix; Pillow
renders a crisp PNG (SVG is written directly from the same matrix so the two
always match).

Standalone:
    python eif5a_qr.py "https://github.com/you/eif5a" -o slides_qr.png
    python eif5a_qr.py "https://doi.org/10.xxxx" -o qr.png --box 16 --svg

Importable:
    from eif5a_qr import make_qr
    make_qr("https://...", out="qr.png", box=12, border=4, svg=True)
"""

from __future__ import annotations
import argparse
import os

from reportlab.graphics.barcode import qrencoder

_EC = {
    "L": qrencoder.QRErrorCorrectLevel.L,
    "M": qrencoder.QRErrorCorrectLevel.M,
    "Q": qrencoder.QRErrorCorrectLevel.Q,
    "H": qrencoder.QRErrorCorrectLevel.H,
}


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def qr_matrix(data, error="M"):
    """Return the QR code as a list of lists of bool (True == dark module)."""
    if error.upper() not in _EC:
        raise ValueError(f"error must be one of {list(_EC)} (got {error!r})")
    qr = qrencoder.QRCode(None, _EC[error.upper()])  # None -> auto version
    qr.addData(str(data))
    qr.make()
    n = qr.getModuleCount()
    return [[bool(qr.isDark(r, c)) for c in range(n)] for r in range(n)]


def _write_svg(matrix, out, box, border, dark, light):
    n = len(matrix)
    size = (n + 2 * border) * box
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" '
        f'height="{size}" viewBox="0 0 {size} {size}" '
        f'shape-rendering="crispEdges">',
        f'<rect width="{size}" height="{size}" fill="{light}"/>',
    ]
    for r in range(n):
        for c in range(n):
            if matrix[r][c]:
                x, y = (c + border) * box, (r + border) * box
                parts.append(
                    f'<rect x="{x}" y="{y}" width="{box}" height="{box}" '
                    f'fill="{dark}"/>'
                )
    parts.append("</svg>")
    with open(out, "w") as fh:
        fh.write("\n".join(parts))
    return out


def make_qr(data, out="qr.png", box=12, border=4,
            dark="#000000", light="#ffffff", error="M", svg=False):
    """Write a QR image for `data`. Returns the list of file paths written.

    box    : pixel size of one module
    border : quiet-zone width in modules (4 is the spec minimum; keep >= 4)
    error  : error-correction level L/M/Q/H (H tolerates the most damage)
    svg    : also write a vector .svg next to the PNG
    """
    from PIL import Image, ImageDraw

    matrix = qr_matrix(data, error=error)
    n = len(matrix)
    px = (n + 2 * border) * box
    img = Image.new("RGB", (px, px), _hex_to_rgb(light))
    draw = ImageDraw.Draw(img)
    dark_rgb = _hex_to_rgb(dark)
    for r in range(n):
        for c in range(n):
            if matrix[r][c]:
                x0, y0 = (c + border) * box, (r + border) * box
                draw.rectangle([x0, y0, x0 + box - 1, y0 + box - 1], fill=dark_rgb)

    out = os.path.abspath(out)
    parent = os.path.dirname(out)
    if parent:
        os.makedirs(parent, exist_ok=True)
    img.save(out)
    written = [out]

    if svg:
        svg_path = os.path.splitext(out)[0] + ".svg"
        _write_svg(matrix, svg_path, box, border, dark, light)
        written.append(svg_path)

    return written


def _build_arg_parser():
    p = argparse.ArgumentParser(description="Generate a QR code PNG/SVG.")
    p.add_argument("data", help="URL or text to encode")
    p.add_argument("-o", "--out", default="qr.png", help="output PNG path")
    p.add_argument("--box", type=int, default=12, help="module size in px")
    p.add_argument("--border", type=int, default=4, help="quiet-zone modules")
    p.add_argument("--ec", default="M", choices=list(_EC),
                   help="error-correction level")
    p.add_argument("--dark", default="#000000", help="dark module hex color")
    p.add_argument("--light", default="#ffffff", help="background hex color")
    p.add_argument("--svg", action="store_true", help="also write vector SVG")
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    written = make_qr(
        args.data, out=args.out, box=args.box, border=args.border,
        dark=args.dark, light=args.light, error=args.ec, svg=args.svg,
    )
    print("Wrote:", *written)


if __name__ == "__main__":
    main()
