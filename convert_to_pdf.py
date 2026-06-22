"""Convert WRITEUP.md -> WRITEUP.pdf (pure-Python, embeds charts).

Microsoft Store Python sandboxes %TEMP%, which breaks xhtml2pdf @font-face TTF
loading. So we use the built-in PDF fonts and transliterate the few non-ASCII
math/typographic symbols to ASCII, which renders reliably and completely.
"""
import os
base = os.path.dirname(os.path.abspath(__file__))
os.environ["TMP"] = base          # writable temp (Store-Python sandbox workaround)
os.environ["TEMP"] = base

import markdown
from xhtml2pdf import pisa

# transliterate symbols the built-in fonts can't draw
REPL = {
    0x2212: "-", 0x2013: "-", 0x2014: " - ", 0x00d7: "x", 0x00f7: "/", 0x2248: "~",
    0x2265: ">=", 0x2264: "<=", 0x221a: "sqrt", 0x2192: "->", 0x2190: "<-",
    0x00b7: "*", 0x03c3: "vol", 0x03c1: "corr", 0x03a3: "sum", 0x03bc: "u",
    0x221e: "inf", 0x2260: "!=", 0x2713: "[y]", 0x2717: "[n]", 0x2208: " in ",
    0x2018: "'", 0x2019: "'", 0x201c: '"', 0x201d: '"', 0x2026: "...", 0x2261: "=",
    0x00b1: "+/-", 0x2011: "-",
}

md_text = open(os.path.join(base, "WRITEUP.md"), encoding="utf-8").read()
md_text = md_text.translate(REPL).encode("ascii", "ignore").decode()  # catch-all safety
body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])

css = """
@page { size: a4; margin: 1.7cm; }
body { font-family: Helvetica; font-size: 9.5pt; color: #222; line-height: 1.35; }
h1 { font-size: 19pt; color: #16385a; margin-bottom: 2px; }
h2 { font-size: 13pt; color: #16385a; border-bottom: 1px solid #ccd; padding-bottom: 3px; margin-top: 16px; }
h3 { font-size: 11pt; color: #2a2a2a; margin-top: 10px; }
table { border-collapse: collapse; width: 100%; margin: 7px 0; }
th, td { border: 1px solid #b0b8c0; padding: 3px 6px; font-size: 8.6pt; }
th { background-color: #eaf0f6; }
pre { font-family: Courier; font-size: 8pt; background-color: #f4f5f7; border: 1px solid #e0e0e0; padding: 6px 8px; }
code { font-family: Courier; font-size: 8.6pt; }
img { width: 16.5cm; margin: 6px 0; }
hr { border: none; border-top: 1px solid #ccd; margin: 10px 0; }
"""
html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"


def link_callback(uri, rel):
    u = uri[7:] if uri.startswith("file://") else uri
    p = u if os.path.isabs(u) else os.path.join(base, u)
    return p if os.path.exists(p) else uri


out = os.path.join(base, "WRITEUP.pdf")
with open(out, "wb") as f:
    status = pisa.CreatePDF(html, dest=f, link_callback=link_callback, encoding="utf-8")
print("ERROR" if status.err else f"OK -> {out}  ({os.path.getsize(out)/1024:.0f} KB)")
