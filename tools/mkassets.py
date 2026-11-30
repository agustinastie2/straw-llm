#!/usr/bin/env python3
"""Regenerate the README + web page images in assets/ and docs/assets/ (stdlib only):  python3 tools/mkassets.py

The numbers in the charts are the measured / `--check` values quoted in the README; edit them here when
they change. Every SVG carries its own dark background so it reads the same on light and dark pages.
"""
import math, os

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUTS = [os.path.join(ROOT, "assets"), os.path.join(ROOT, "docs", "assets")]  # README + web page
for _d in OUTS:
    os.makedirs(_d, exist_ok=True)

BG, CARD, LINE = "#0f172a", "#1e293b", "#334155"
TXT, MUTED = "#f1f5f9", "#94a3b8"
TEAL, INDIGO, AMBER, ROSE, SKY = "#2dd4bf", "#818cf8", "#fbbf24", "#fb7185", "#38bdf8"
SANS = "ui-rounded, 'SF Pro Rounded', 'Segoe UI', system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, 'DejaVu Sans Mono', monospace"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class Svg:
    def __init__(self, w, h, title):
        self.w, self.h, self.parts = w, h, []
        self.defs = []
        self.title = title

    def add(self, s):
        self.parts.append(s)

    def rect(self, x, y, w, h, fill=CARD, stroke=None, rx=10, sw=1.5, extra=""):
        st = f' stroke="{stroke}" stroke-width="{sw}"' if stroke else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}"{st} {extra}/>')

    def text(self, x, y, s, size=16, fill=TXT, weight=400, anchor="start", family=SANS, extra=""):
        self.add(f'<text x="{x}" y="{y}" font-family="{family}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}" {extra}>{esc(s)}</text>')

    def arrow(self, d, color=MUTED, sw=3, dash=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" stroke-linecap="round"{da} marker-end="url(#ah-{color[1:]})"/>')
        m = f'<marker id="ah-{color[1:]}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{color}"/></marker>'
        if m not in self.defs:
            self.defs.append(m)

    def save(self, name):
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img" aria-label="{esc(self.title)}">'
            f"<title>{esc(self.title)}</title><defs>{''.join(self.defs)}</defs>"
            + "".join(self.parts)
            + "</svg>\n"
        )
        for d in OUTS:
            with open(os.path.join(d, name), "w") as f:
                f.write(svg)
        print("wrote", name)


# ------------------------------------------------------------------ logo
def logo():
    s = Svg(760, 230, "straw logo")
    s.defs.append(
        f'<linearGradient id="liq" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{TEAL}" stop-opacity=".95"/><stop offset="1" stop-color="{INDIGO}" stop-opacity=".95"/></linearGradient>'
        f'<linearGradient id="bgg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0f172a"/><stop offset="1" stop-color="#172554"/></linearGradient>'
        f'<pattern id="stripes" width="22" height="22" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="11" height="22" fill="{ROSE}"/><rect x="11" width="11" height="22" fill="#fff"/></pattern>'
        '<clipPath id="glass"><path d="M62 92 L158 92 L142 196 Q140 206 130 206 L90 206 Q80 206 78 196 Z"/></clipPath>'
    )
    s.rect(0, 0, 760, 230, fill="url(#bgg)", rx=28)
    # straw (behind the front of the glass so it looks submerged)
    s.add(f'<path d="M104 176 L104 58 Q104 28 134 28 L172 28" fill="none" stroke="#0b1220" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>')
    s.add('<path d="M104 176 L104 58 Q104 28 134 28 L172 28" fill="none" stroke="url(#stripes)" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>')
    # glass body + liquid
    s.add('<path d="M62 92 L158 92 L142 196 Q140 206 130 206 L90 206 Q80 206 78 196 Z" fill="#ffffff" fill-opacity=".07" stroke="#cbd5e1" stroke-width="3" stroke-linejoin="round"/>')
    s.add('<g clip-path="url(#glass)"><rect x="50" y="118" width="120" height="100" fill="url(#liq)" fill-opacity=".78"/>')
    for i, (x, y) in enumerate([(86, 140), (112, 152), (96, 170), (126, 138), (80, 186), (118, 184), (136, 166)]):
        s.add(f'<rect x="{x}" y="{y}" width="7" height="7" rx="1.5" fill="#fff" fill-opacity="{.85 if i % 2 else .5}"/>')
    s.add("</g>")
    s.add(f'<path d="M62 92 L158 92" stroke="#e2e8f0" stroke-width="3" stroke-linecap="round"/>')
    s.add('<path d="M72 104 L84 190" stroke="#fff" stroke-opacity=".35" stroke-width="5" stroke-linecap="round"/>')
    # wordmark
    s.text(228, 138, "straw", size=104, weight=800, family=SANS, extra='letter-spacing="-2"')
    s.text(232, 176, "run huge LLMs through a tiny pipe", size=24, fill=MUTED, weight=500)
    s.rect(232, 192, 8, 8, fill=TEAL, rx=2)
    s.text(248, 200, "network-offloaded  ·  CPU-only  ·  safe Rust", size=15, fill=TEAL, weight=600)
    s.save("logo.svg")


# ------------------------------------------------------------------ pipeline
def pipeline():
    s = Svg(980, 470, "How straw streams a model: HTTP range requests feed a weight pipe, one layer at a time")
    s.rect(0, 0, 980, 470, fill=BG, rx=22)
    s.text(36, 50, "One layer at a time", size=26, weight=800)
    s.text(36, 76, "weights flow in, are used by the whole block of tokens, and are dropped", size=15, fill=MUTED)

    # internet box
    s.rect(30, 140, 200, 170, fill=CARD, stroke=LINE)
    for i in range(3):
        s.rect(58, 160 + i * 30, 144, 22, fill="#0f172a", stroke=LINE, rx=6, sw=1)
        s.add(f'<circle cx="72" cy="{171 + i * 30}" r="4" fill="{[TEAL, AMBER, ROSE][i]}"/>')
        s.rect(86, 168 + i * 30, 90 - 12 * i, 6, fill=LINE, rx=3, sw=0)
    s.text(130, 266, "Hugging Face", size=17, weight=700, anchor="middle")
    s.text(130, 287, "or any HTTP server", size=14, fill=MUTED, anchor="middle")
    s.arrow("M232 225 L318 225", color=TEAL)
    s.text(275, 205, "Range", size=14, fill=TEAL, weight=700, anchor="middle")
    s.text(275, 248, "× --conns", size=13, fill=TEAL, anchor="middle")

    # weight pipe
    s.rect(320, 120, 210, 210, fill=CARD, stroke=TEAL, sw=2)
    s.text(425, 150, "Weight pipe", size=18, weight=700, anchor="middle")
    s.text(425, 170, "prefetch, bounded by --mem", size=13, fill=MUTED, anchor="middle")
    for i in range(5):
        s.rect(338 + i * 36, 196, 28, 36, fill=[INDIGO, SKY, TEAL, SKY, INDIGO][i], rx=6, sw=0, extra=f'fill-opacity="{1 - i * 0.12:.2f}"')
    s.text(425, 258, "row-chunks of one tensor", size=13, fill=MUTED, anchor="middle")
    s.text(425, 280, "in flight; the rest of the", size=13, fill=MUTED, anchor="middle")
    s.text(425, 298, "model is still on the server", size=13, fill=MUTED, anchor="middle")
    s.arrow("M532 225 L618 225", color=TEAL)

    # compute
    s.rect(620, 120, 220, 210, fill=CARD, stroke=INDIGO, sw=2)
    s.text(730, 152, "Layer ℓ", size=22, weight=800, anchor="middle")
    s.text(730, 176, "attention · MoE · norms", size=14, fill=MUTED, anchor="middle")
    s.rect(644, 192, 172, 34, fill="#0f172a", stroke=LINE, rx=8, sw=1)
    s.text(730, 214, "tokens × weights", size=14, anchor="middle", family=MONO)
    s.text(730, 252, "Q8_0 · Q4_0 · MXFP4", size=13, fill=INDIGO, anchor="middle", weight=600)
    s.text(730, 272, "Q2_K · Q6_K · IQ4_NL · BF16", size=13, fill=INDIGO, anchor="middle", weight=600)
    s.text(730, 300, "safe Rust, all cores", size=13, fill=MUTED, anchor="middle")

    # output
    s.arrow("M842 225 L898 225", color=AMBER)
    s.rect(900, 170, 56, 110, fill=CARD, stroke=AMBER, sw=2)
    s.text(928, 215, "next", size=14, anchor="middle", weight=700)
    s.text(928, 234, "token", size=14, anchor="middle", weight=700)

    # loop: hidden state -> next layer
    s.arrow("M830 118 C830 62, 630 62, 630 114", color=SKY)
    s.text(730, 66, "hidden state (a few MB) → layer ℓ+1", size=14, fill=SKY, weight=700, anchor="middle")

    # expert pipe
    s.rect(320, 372, 210, 68, fill=CARD, stroke=ROSE, sw=2)
    s.text(425, 400, "Expert pipe", size=17, weight=700, anchor="middle")
    s.text(425, 421, "only the experts the router picked", size=12.5, fill=MUTED, anchor="middle")
    s.arrow("M532 410 C590 410, 600 350, 650 334", color=ROSE)
    s.text(588, 366, "16 of 896", size=13, fill=ROSE, weight=700, anchor="middle", extra='transform="rotate(-18 588 366)"')

    # state
    s.rect(620, 372, 220, 68, fill=CARD, stroke=LINE, sw=1.5, extra='stroke-dasharray="6 5"')
    s.text(730, 400, "KV cache · KDA state", size=16, weight=700, anchor="middle")
    s.text(730, 421, "RAM, or files with --state", size=13, fill=MUTED, anchor="middle")
    s.arrow("M730 370 L730 334", color=MUTED, dash="5 5")

    s.text(36, 384, "Nothing here needs the model", size=14, fill=MUTED)
    s.text(36, 403, "on local disk.", size=14, fill=MUTED)
    s.text(36, 428, "--cache only makes the", size=14, fill=TEAL, weight=600)
    s.text(36, 447, "second sip faster.", size=14, fill=TEAL, weight=600)
    s.save("pipeline.svg")


# ------------------------------------------------------------------ per-token chart
def per_token():
    rows = [
        ("Gemma 4 E2B", 3.35, 1.41),
        ("Gemma 4 26B A4B", 14.4, 2.38),
        ("DeepSeek V4.1 Flash", 334.8, 11.71),
        ("Kimi K3.1 Pro", 1510.0, 87.0),
    ]
    s = Svg(980, 390, "Share of each model read per decoded token")
    s.rect(0, 0, 980, 390, fill=BG, rx=22)
    s.text(36, 50, "A decoded token reads a slice of the model", size=26, weight=800)
    s.text(36, 76, "bar = the whole GGUF; coloured part = bytes fetched for one decoded token (from `straw --check`)", size=15, fill=MUTED)

    def fmt(g):
        return f"{g / 1000:.1f} TB" if g >= 1000 else f"{g:.1f} GB" if g < 100 else f"{g:.0f} GB"

    x0, bw = 290, 640
    for i, (name, total, tok) in enumerate(rows):
        y = 112 + i * 62
        s.text(36, y + 20, name, size=18, weight=700)
        s.text(36, y + 40, f"model {fmt(total)}", size=13, fill=MUTED)
        s.rect(x0, y, bw, 44, fill=CARD, stroke=LINE, rx=10, sw=1)
        frac = tok / total
        w = max(10, bw * frac)
        col = [TEAL, TEAL, INDIGO, ROSE][i]
        s.rect(x0, y, w, 44, fill=col, rx=10, sw=0)
        label = f"{fmt(tok)} per token  ({frac * 100:.1f}%)"
        if w > 330:
            s.text(x0 + 14, y + 28, label, size=16, fill="#0b1220", weight=800)
        else:
            s.text(x0 + w + 12, y + 28, label, size=16, fill=TXT, weight=700)
    s.text(36, 370, "MoE models only touch the experts a token routes to, which is what makes streaming them practical.", size=14, fill=MUTED)
    s.save("per-token.svg")


# ------------------------------------------------------------------ RAM chart (log scale)
def ram():
    rows = [
        ("Gemma 4 26B A4B", 14.4e9, 51e6, "--mem 8M"),
        ("DeepSeek V4.1 Flash", 334.8e9, 603e6, "real run, 512M budget"),
        ("Kimi K3.1 Pro", 1.51e12, 983e6, "real run, 512M budget"),
    ]
    s = Svg(980, 410, "Model size versus RAM actually used, log scale")
    s.rect(0, 0, 980, 410, fill=BG, rx=22)
    s.text(36, 50, "Model size vs. RAM actually used", size=26, weight=800)
    s.text(36, 76, "log scale — peak resident memory measured on a 16 GB machine", size=15, fill=MUTED)
    lo, hi, x0, w = math.log10(1e7), math.log10(3e12), 250, 690

    def px(b):
        return x0 + (math.log10(b) - lo) / (hi - lo) * w

    for tick, lab in [(1e7, "10 MB"), (1e8, "100 MB"), (1e9, "1 GB"), (1e10, "10 GB"), (1e11, "100 GB"), (1e12, "1 TB")]:
        x = px(tick)
        s.add(f'<line x1="{x:.1f}" y1="104" x2="{x:.1f}" y2="340" stroke="{LINE}" stroke-width="1" stroke-dasharray="3 5"/>')
        s.text(x, 362, lab, size=13, fill=MUTED, anchor="middle")

    def fmt(b):
        return f"{b / 1e12:.1f} TB" if b >= 1e12 else f"{b / 1e9:.1f} GB" if b >= 1e9 else f"{b / 1e6:.0f} MB"

    for i, (name, size, rss, note) in enumerate(rows):
        y = 116 + i * 74
        s.text(36, y + 22, name, size=17, weight=700)
        s.text(36, y + 42, note, size=12.5, fill=MUTED)
        s.rect(x0, y, px(size) - x0, 26, fill=INDIGO, rx=6, sw=0)
        s.text(px(size) - 8, y + 18, fmt(size), size=14, fill="#0b1220", weight=800, anchor="end")
        s.rect(x0, y + 32, max(px(rss) - x0, 6), 26, fill=TEAL, rx=6, sw=0)
        s.text(px(rss) + 10, y + 51, f"{fmt(rss)} RAM", size=14, fill=TXT, weight=700)
    s.rect(36, 386, 14, 10, fill=INDIGO, rx=2, sw=0)
    s.text(58, 396, "model on the server", size=12.5, fill=MUTED)
    s.rect(200, 386, 14, 10, fill=TEAL, rx=2, sw=0)
    s.text(222, 396, "peak RSS", size=12.5, fill=MUTED)
    s.save("ram.svg")


# ------------------------------------------------------------------ terminal "screenshot" (a real run)
def terminal():
    s = Svg(980, 330, "Terminal: straw answering from the 1.5 TB Kimi K3.1 Pro")
    s.rect(0, 0, 980, 330, fill="#0b1220", stroke=LINE, rx=16, sw=2)
    s.rect(0, 0, 980, 44, fill="#111b30", rx=16, sw=0)
    s.rect(0, 28, 980, 16, fill="#111b30", rx=0, sw=0)
    for i, c in enumerate([ROSE, AMBER, TEAL]):
        s.add(f'<circle cx="{28 + i * 24}" cy="22" r="7" fill="{c}"/>')
    s.text(490, 28, "straw — a real run, 1.5 TB model, no cache, no disk", size=14, fill=MUTED, anchor="middle", weight=600)
    y = 78
    s.text(28, y, "$", size=15, fill=TEAL, family=MONO, weight=700)
    s.text(50, y, "straw https://huggingface.co/DevQuasar/moonshotai.Kimi-K3.1-Pro-GGUF/…/MXFP4_MOE-00001-of-00033.gguf \\", size=15, family=MONO)
    s.text(50, y + 24, "      --raw -p \"The capital of France is\" -n 2 --conns 16 --mem 512M", size=15, family=MONO)
    s.text(28, y + 62, " Paris.", size=20, fill=AMBER, family=MONO, weight=800)
    s.text(28, y + 96, "[straw] prompt 5 tok in 1009.2s | 2 new in 425.9s | fetched 248387 MB", size=13.5, fill=MUTED, family=MONO)
    s.text(28, y + 118, "        experts fetched 7180 | peak RSS 983 MB | mem 512 MB", size=13.5, fill=MUTED, family=MONO)
    for i, (k, v, c) in enumerate([("model", "1.5 TB", INDIGO), ("RAM", "983 MB", TEAL), ("disk written", "0 bytes", AMBER)]):
        x = 28 + i * 300
        s.rect(x, 232, 270, 64, fill=CARD, stroke=c, sw=2, rx=14)
        s.text(x + 18, 258, k, size=13, fill=MUTED, weight=600)
        s.text(x + 18, 286, v, size=26, fill=c, weight=800)
    s.save("terminal.svg")


if __name__ == "__main__":
    logo()
    pipeline()
    per_token()
    ram()
    terminal()
