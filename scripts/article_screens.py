# ruff: noqa: E501  (HTML template lines)
"""Render the article's terminal-style screenshots and architecture diagram with headless Chrome.
Screenshot text comes from real output saved in docs/article/screens_src/.

Usage: python scripts/article_screens.py
"""

import html
import subprocess
from pathlib import Path

ART = Path(__file__).resolve().parents[1] / "docs" / "article"
OUT, SRC = ART / "images", ART / "screens_src"
CHROME = "google-chrome"

TERM_CSS = """body{margin:0;background:#fcfcfb;font-family:'DejaVu Sans Mono',monospace}
.win{margin:18px;border-radius:9px;background:#1a1a19;box-shadow:0 4px 18px rgba(0,0,0,.25)}
.bar{height:30px;background:#2c2c2a;border-radius:9px 9px 0 0;display:flex;align-items:center;
padding-left:12px;gap:8px;color:#c3c2b7;font-size:12px}
.dot{width:12px;height:12px;border-radius:50%}
pre{margin:0;padding:16px 18px;color:#f0efec;font-size:13px;line-height:1.45;white-space:pre-wrap}
.p{color:#6da7ec}.ok{color:#52c79a}.w{color:#eda100}"""


def shot(name, doc, width, height):
    f = OUT / f".{name}.html"
    f.write_text(doc)
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-sandbox", "--hide-scrollbars",
                    f"--window-size={width},{height}", f"--screenshot={OUT / (name + '.png')}", f.as_uri()],
                   check=True, capture_output=True, timeout=120)
    f.unlink()
    trim(OUT / (name + ".png"))


def trim(png, pad=12):
    """Cut the empty page background below and right of the content."""
    from PIL import Image, ImageChops

    im = Image.open(png).convert("RGB")
    bg = Image.new("RGB", im.size, im.getpixel((im.width - 1, im.height - 1)))
    box = ImageChops.difference(im, bg).getbbox()
    if box:
        im.crop((0, 0, min(im.width, box[2] + pad), min(im.height, box[3] + pad))).save(png)


def term(name, title, text, width, height, highlight=(), warn=()):
    body = html.escape(text)
    body = "\n".join(f'<span class="p">{ln}</span>' if ln.startswith("$ ") or ln.startswith("  &gt; ") else ln
                     for ln in body.split("\n"))
    for h in highlight:
        body = body.replace(h, f'<span class="ok">{h}</span>')
    for h in warn:
        body = body.replace(h, f'<span class="w">{h}</span>')
    doc = (f"<html><head><meta charset='utf-8'><style>{TERM_CSS}</style></head><body>"
           "<div class='win'><div class='bar'><span class='dot' style='background:#e34948'></span>"
           "<span class='dot' style='background:#eda100'></span><span class='dot' style='background:#1baf7a'></span>"
           f"&nbsp;&nbsp;{html.escape(title)}</div><pre>{body}</pre></div></body></html>")
    shot(name, doc, width, height)


term("shot_status", "mini-aide2: run status after the pipeline finished", (SRC / "status.txt").read_text(),
     1250, 520, highlight=("c008:1.298", "c009:1.366", "c011:1.295"))
term("shot_outer_review", "runs/seed2/candidates/c003/outer_log.json  (outer agent, condensed)",
     (SRC / "outer_review.txt").read_text(), 1250, 900, warn=("My plan:",))

ARCH = """<html><head><meta charset='utf-8'><style>
body{margin:0;background:#fcfcfb;font-family:'DejaVu Sans',sans-serif;color:#0b0b0b}
.wrap{display:flex;gap:22px;padding:26px;align-items:stretch}
.col{flex:1;border:2px solid #c3c2b7;border-radius:10px;padding:14px 16px;background:#fff}
h3{margin:0 0 8px 0;font-size:16px} p{margin:5px 0;font-size:13px;line-height:1.35;color:#2c2c2a}
.o h3{color:#2a78d6}.g h3{color:#eb6834}.i h3{color:#118a5e}
.tag{display:inline-block;font-size:11px;background:#f0efec;border-radius:4px;padding:1px 6px;margin:2px 0}
.arrow{align-self:center;font-size:13px;color:#52514e;text-align:center;width:118px}
.big{font-size:26px;color:#52514e}
.foot{padding:0 26px 18px 26px;font-size:12.5px;color:#52514e}
</style></head><body><div class='wrap'>
<div class='col o'><h3>Outer loop</h3><p>Opus 4.7 via Databricks Model Serving. Trusted side.</p>
<p>Reads a table of every candidate and its grade, the incumbent's source, run summaries and traces (up to 10 review steps), then proposes a rewrite of the incumbent's code.</p>
<p>Keeps a rewrite only if its grade beats the incumbent's (eq. 4). Journals every step to Git.</p>
<p><span class='tag'>16 candidates per seed</span> <span class='tag'>3 seeds</span></p></div>
<div class='arrow'><div class='big'>&rarr;</div>candidate agent<br>code<br><br><div class='big'>&larr;</div>private grade g(a)</div>
<div class='col g'><h3>Grader</h3><p>Trusted side. No LLM decisions.</p>
<p>Runs the candidate on 3 selection tasks, 2 runs each, with a $0.20 budget per run enforced by a model proxy. Scores each final solution on hidden data in a fresh sandbox and averages the normalized scores.</p>
<p><span class='tag'>budget proxy</span> <span class='tag'>private scoring</span> <span class='tag'>ledger</span></p></div>
<div class='arrow'><div class='big'>&rarr;</div>task + public<br>evaluator<br><br><div class='big'>&larr;</div>one chosen<br>solution</div>
<div class='col i'><h3>Inner agent</h3><p>AIDE-style tree search on Gemini 3 Flash, in a bubblewrap sandbox: no network, no credentials, no private data.</p>
<p>Drafts, debugs and improves solutions against the public score, then picks one to return. Search policy, memory and final choice are all editable code.</p>
<p><span class='tag'>AIDE0: 197 lines</span> <span class='tag'>sandbox</span></p></div>
</div><div class='foot'>One step of Algorithm 1. The outer loop edits the inner agent; the grader measures it with signals the inner agent never sees.</div></body></html>"""
shot("fig_architecture", ARCH, 1300, 470)
print("rendered")
