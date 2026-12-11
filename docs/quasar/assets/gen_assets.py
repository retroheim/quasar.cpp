#!/usr/bin/env python3
"""Generate the README illustrations (benchmark chart, tier ladder, divider) in dark and light.

Every bar is placed from the data with one scale per panel; values come from
docs/quasar/LOCAL-SERVING.md and the merge benchmarks (RX 9070 XT, Vulkan, Ternary Bonsai 2).
Run from the repo root: python3 docs/quasar/assets/gen_assets.py
"""
import math
import os

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "'JetBrains Mono','Fira Code','SFMono-Regular',Menlo,Consolas,monospace"

THEMES = {
    "dark": dict(bg="#181825", panel="#1e1e2e", text="#cdd6f4", text2="#a6adc8", muted="#7f849c",
                 grid="#313244", base="#5f86d6", quasar="#cc6f30",
                 tiers=["#89b4fa", "#74a8f0", "#5f86d6", "#4a6fb5"], link="#585b70"),
    "light": dict(bg="#eff1f5", panel="#e6e9ef", text="#4c4f69", text2="#5c5f77", muted="#7c7f93",
                  grid="#ccd0da", base="#5a7fd0", quasar="#c9601d",
                  tiers=["#1e66f5", "#3d75de", "#5a7fd0", "#7b93c9"], link="#9ca0b0"),
}


def bar(x0, y, w, h, color, r=4):
    """Horizontal bar anchored at x0 (square), rounded data-end on the right."""
    if w <= r:
        return f'<rect x="{x0:.1f}" y="{y:.1f}" width="{max(w, 1):.1f}" height="{h}" fill="{color}"/>'
    x1 = x0 + w
    return (f'<path d="M{x0:.1f},{y:.1f} H{x1 - r:.1f} Q{x1:.1f},{y:.1f} {x1:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x1:.1f},{y + h:.1f} {x1 - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{color}"/>')


def bench(t):
    c = THEMES[t]
    W, H = 1280, 500
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="Benchmarks on an RX 9070 XT with Ternary Bonsai 2: prefill 440 to 965 tokens per second for the 27B PTQ1_0, '
         f'1064 to 1139 for PQ2_0; codegen decode on the 9B from 91 to 154 tokens per second; time to first token on reused context from 2.8 to 0.31 seconds">',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["bg"]}"/>',
         f'<g font-family="{FONT}">',
         f'<text x="40" y="46" font-size="20" font-weight="700" fill="{c["text"]}">Ternary Bonsai 2 on one RX 9070 XT (Vulkan)</text>',
         f'<text x="40" y="72" font-size="13" fill="{c["muted"]}">measured · higher is better except time to first token · KLD vs stock ≈ 0</text>']
    # legend
    lx = W - 420
    s += [f'<rect x="{lx}" y="36" width="14" height="14" rx="3" fill="{c["base"]}"/>',
          f'<text x="{lx + 22}" y="48" font-size="13" fill="{c["text2"]}">baseline</text>',
          f'<rect x="{lx + 120}" y="36" width="14" height="14" rx="3" fill="{c["quasar"]}"/>',
          f'<text x="{lx + 142}" y="48" font-size="13" fill="{c["text2"]}">quasar.cpp</text>']

    panels = [
        ("Prefill · 27B · tokens/s", 1200, [("PTQ1_0", 440, 965, "stock PrismML → quasar", "2.2×"),
                                            ("PQ2_0", 1064, 1139, "stock PrismML → quasar", "1.07×")], "{:,.0f}"),
        ("Codegen decode · 9B · tokens/s", 180, [("9B", 91, 154, "plain → MTP + n-gram", "1.7×")], "{:,.0f}"),
        ("First token · reused 8.4k ctx · s", 3.0, [("8.4k", 2.8, 0.31, "cold → prompt cache", "9×")], "{:.2f}"),
    ]
    pw, gap, top = 380, 30, 110
    for i, (title, vmax, rows, fmt) in enumerate(panels):
        px = 40 + i * (pw + gap)
        s.append(f'<rect x="{px}" y="{top}" width="{pw}" height="{H - top - 30}" rx="10" fill="{c["panel"]}"/>')
        s.append(f'<text x="{px + 20}" y="{top + 32}" font-size="14" font-weight="700" fill="{c["text"]}">{title}</text>')
        ax0, axw = px + 92, pw - 92 - 64
        # recessive grid: 0 and max
        for frac in (0, 0.5, 1):
            gx = ax0 + axw * frac
            s.append(f'<line x1="{gx:.1f}" y1="{top + 52}" x2="{gx:.1f}" y2="{H - 62}" stroke="{c["grid"]}" stroke-width="1"/>')
            s.append(f'<text x="{gx:.1f}" y="{H - 44}" font-size="11" fill="{c["muted"]}" text-anchor="middle">{fmt.format(vmax * frac)}</text>')
        rh, rgap = 26, 2
        for j, (label, b, q, note, gain) in enumerate(rows):
            ry = top + 64 + j * 116
            s.append(f'<text x="{px + 20}" y="{ry + rh + 6}" font-size="13" fill="{c["text2"]}">{label}</text>')
            for k, (v, col) in enumerate(((b, c["base"]), (q, c["quasar"]))):
                y = ry + k * (rh + rgap)
                w = axw * v / vmax
                s.append(bar(ax0, y, w, rh, col))
                s.append(f'<text x="{ax0 + w + 8:.1f}" y="{y + rh - 8}" font-size="12" fill="{c["text"]}">{fmt.format(v)}</text>')
            s.append(f'<text x="{ax0}" y="{ry + 2 * rh + rgap + 22}" font-size="11" fill="{c["muted"]}">{note}</text>')
            s.append(f'<text x="{px + pw - 20}" y="{ry + 2 * rh + rgap + 22}" font-size="15" font-weight="700" '
                     f'fill="{c["text"]}" text-anchor="end">{gain}</text>')
    s += ['</g>', '</svg>']
    return "\n".join(s)


def tiers(t):
    c = THEMES[t]
    W, H = 1280, 400
    rows = [  # name, device, capacity, GB/s, note
        ("T0", "VRAM · 2× RTX 3090 + A4000", "64 GB", 936, "hot experts, computed in place"),
        ("T1", "pinned DDR4 · shared by all GPUs", "~100 GB", 50, "warm experts · CPU miss path · zero-copy reads"),
        ("T2", "Intel Optane blob cache", "~110 GB", 2.0, "cool experts · ~10 µs random reads"),
        ("T3", "NVMe · GGUF read directly", "4 TB", 5.0, "everything else · io_uring · O_DIRECT"),
    ]
    lo, hi = math.log10(1), math.log10(1000)
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
         f'aria-label="Expert tiers on the multi-GPU host: VRAM 64 GB at about 936 GB per second, pinned RAM about 100 GB at 50, Optane about 110 GB at 2, NVMe 4 TB at 5">',
         f'<rect width="{W}" height="{H}" rx="12" fill="{c["bg"]}"/>',
         f'<g font-family="{FONT}">',
         f'<text x="40" y="46" font-size="20" font-weight="700" fill="{c["text"]}">Example rig: where an expert lives on a 3-GPU server</text>',
         f'<text x="40" y="72" font-size="13" fill="{c["muted"]}">read bandwidth per tier, log scale · nominal figures, measured at startup by the cost model</text>']
    bx, bw = 560, 520
    for k in (1, 10, 100, 1000):
        gx = bx + bw * (math.log10(k) - lo) / (hi - lo)
        s.append(f'<line x1="{gx:.1f}" y1="96" x2="{gx:.1f}" y2="{H - 40}" stroke="{c["grid"]}" stroke-width="1"/>')
        s.append(f'<text x="{gx:.1f}" y="{H - 20}" font-size="11" fill="{c["muted"]}" text-anchor="middle">{k} GB/s</text>')
    for i, (tier, dev, cap, bwv, note) in enumerate(rows):
        y = 104 + i * 66
        col = c["tiers"][i]
        s.append(f'<rect x="40" y="{y}" width="56" height="44" rx="8" fill="{col}"/>')
        s.append(f'<text x="68" y="{y + 28}" font-size="16" font-weight="700" fill="{c["bg"]}" text-anchor="middle">{tier}</text>')
        s.append(f'<text x="112" y="{y + 19}" font-size="14" font-weight="700" fill="{c["text"]}">{dev}</text>')
        s.append(f'<text x="112" y="{y + 38}" font-size="12" fill="{c["muted"]}">{note}</text>')
        s.append(f'<text x="{bx - 16}" y="{y + 28}" font-size="14" fill="{c["text2"]}" text-anchor="end">{cap}</text>')
        w = bw * (math.log10(bwv) - lo) / (hi - lo)
        s.append(bar(bx, y + 12, w, 20, col))
        s.append(f'<text x="{bx + w + 8:.1f}" y="{y + 27}" font-size="12" fill="{c["text"]}">~{bwv:g} GB/s</text>')
        if i < len(rows) - 1:
            s.append(f'<line x1="68" y1="{y + 46}" x2="68" y2="{y + 64}" stroke="{c["link"]}" stroke-width="2" stroke-dasharray="3 3"/>')
    s += ['</g>', '</svg>']
    return "\n".join(s)


def divider(t):
    c = THEMES[t]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 24" width="1280" height="24" role="presentation">'
            f'<defs><linearGradient id="g" x1="0" x2="1"><stop offset="0" stop-color="{c["base"]}" stop-opacity="0"/>'
            f'<stop offset="0.5" stop-color="{c["quasar"]}"/><stop offset="1" stop-color="{c["base"]}" stop-opacity="0"/></linearGradient></defs>'
            f'<rect x="0" y="11" width="1280" height="2" fill="url(#g)"/>'
            f'<circle cx="640" cy="12" r="5" fill="{c["quasar"]}"/><circle cx="640" cy="12" r="2" fill="{c["bg"]}"/></svg>')


for t in THEMES:
    sfx = "-dark" if t == "dark" else ""
    for name, fn in (("bench", bench), ("tiers", tiers), ("divider", divider)):
        with open(os.path.join(OUT, f"{name}{sfx}.svg"), "w") as f:
            f.write(fn(t) + "\n")
print("ok")
