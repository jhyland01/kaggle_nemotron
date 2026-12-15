#!/usr/bin/env python3
"""Generate standalone Keynote/Raschka-style SVG architecture diagrams for Kaggle Nemotron 3.

Pure Python standard library (zero external dependencies). Outputs:
  - docs/diagrams/nemotron_lora_architecture.svg
  - docs/diagrams/training_ssd_pipeline.svg

Run:
  python3 docs/generate_diagrams.py
"""

from __future__ import annotations

import html
import math
import pathlib
from typing import Iterable, List, Optional, Sequence, Tuple


FONT_STACK = "Inter, -apple-system, BlinkMacSystemFont, 'Helvetica Neue', Arial, sans-serif"

# Restrained Keynote-inspired pastel palette: (fill, stroke, text_color)
PALETTE = {
    "io":        ("#E8F1FD", "#3B82F6", "#0F172A"),  # Soft sky blue (inputs / outputs)
    "norm":      ("#FEF3C7", "#D97706", "#78350F"),  # Thin warm amber (RMSNorm)
    "attn":      ("#D9F5EE", "#0D9488", "#0F172A"),  # Soft teal (attention / verifiers / vLLM)
    "ffn":       ("#E8EAFC", "#4F46E5", "#0F172A"),  # Soft indigo (MoE FFN / SFT)
    "accent":    ("#F1E8FF", "#7C3AED", "#2E1065"),  # Soft lavender (LoRA targets / SSD)
    "highlight": ("#FFEDD5", "#EA580C", "#431407"),  # Soft peach (GRPO / gating / packaging)
    "green":     ("#DCFCE7", "#16A34A", "#14532D"),  # Soft mint (active / positive)
    "rose":      ("#FFE4E6", "#E11D48", "#881337"),  # Soft rose (frozen / excluded)
    "slate":     ("#EEF2F6", "#475569", "#0F172A"),  # Neutral slate (embeddings / utilities)
    "container": ("#F8FAFC", "#CBD5E1", "#475569"),  # Outer block container
    "white":     ("#FFFFFF", "#CBD5E1", "#0F172A"),  # Clean white card
}

ARROW_MARKERS = {
    "arrow":       "#334155",
    "arrowTeal":   "#0D9488",
    "arrowPurple": "#7C3AED",
    "arrowOrange": "#EA580C",
    "arrowBlue":   "#3B82F6",
    "arrowGreen":  "#16A34A",
    "arrowRose":   "#E11D48",
}


class SVGCanvas:
    """Minimal pure-Python vector canvas for Keynote/Raschka-style diagrams."""

    def __init__(self, width: int, height: int, bg_rx: int = 16):
        self.width = int(width)
        self.height = int(height)
        self.bg_rx = int(bg_rx)
        self.elements: List[str] = []

    def add(self, snippet: str) -> None:
        self.elements.append(snippet)

    def header(
        self,
        title: str,
        subtitle: Optional[str] = None,
        x: float = 32,
        y: float = 34,
    ) -> None:
        self.text(x, y, title, size=17.5, weight=700, color="#0F172A", anchor="start")
        if subtitle:
            self.text(x, y + 22, subtitle, size=11.5, weight=500, color="#64748B", anchor="start")

    def text(
        self,
        x: float,
        y: float,
        content: str,
        size: float = 13,
        weight: int = 600,
        color: str = "#0F172A",
        anchor: str = "middle",
    ) -> None:
        self.add(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'dominant-baseline="central" font-family="{FONT_STACK}" '
            f'font-size="{size}" font-weight="{weight}" fill="{color}">'
            f'{html.escape(content)}</text>'
        )

    def box(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        label: str,
        style: str = "slate",
        sublabel: Optional[str] = None,
        rx: float = 8,
        font_size: float = 12.2,
        stroke_width: float = 1.5,
        dashed: bool = False,
        shadow: bool = True,
    ) -> Tuple[float, float, float, float]:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        filt = ' filter="url(#softShadow)"' if shadow else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{stroke_width}"{dash}{filt}/>'
        )
        cx = x + w / 2.0
        if sublabel:
            self.text(cx, y + h * 0.36, label, size=font_size, weight=600, color=fg)
            self.text(cx, y + h * 0.71, sublabel, size=font_size - 2.2, weight=500, color="#64748B")
        else:
            self.text(cx, y + h / 2.0, label, size=font_size, weight=600, color=fg)
        return (x, y, w, h)

    def multiline_card(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        lines: Sequence[str],
        style: str = "slate",
        rx: float = 8,
        dashed: bool = False,
    ) -> None:
        fill, stroke, fg = PALETTE[style]
        dash = ' stroke-dasharray="5,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash} filter="url(#softShadow)"/>'
        )
        self.text(x + 14, y + 19, title, size=11.5, weight=700, color=fg, anchor="start")
        for idx, line in enumerate(lines):
            self.text(x + 14, y + 40 + idx * 17, line, size=10.3, weight=500, color="#475569", anchor="start")

    def norm_bar(
        self,
        x: float,
        y: float,
        w: float,
        label: str = "RMSNorm",
        h: float = 24,
        style: str = "norm",
    ) -> Tuple[float, float, float, float]:
        return self.box(
            x, y, w, h, label, style=style, rx=5.5, font_size=11.0, stroke_width=1.3, shadow=False
        )

    def container(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        title: Optional[str] = None,
        badge: Optional[str] = None,
        fill: str = "#F8FAFC",
        stroke: str = "#CBD5E1",
        rx: float = 12,
        dashed: bool = False,
        title_color: str = "#475569",
    ) -> Tuple[float, float, float, float]:
        dash = ' stroke-dasharray="6,4"' if dashed else ""
        self.add(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="1.4"{dash}/>'
        )
        if title:
            self.text(x + 12, y + 16, title, size=11, weight=700, color=title_color, anchor="start")
        if badge:
            bw = max(36, len(badge) * 6.8 + 16)
            bx = x + w - bw - 10
            by = y + 6
            self.add(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="20" '
                f'rx="10" fill="#FFFFFF" stroke="{stroke}" stroke-width="1.2"/>'
            )
            self.text(bx + bw / 2.0, by + 10, badge, size=10.2, weight=700, color=title_color)
        return (x, y, w, h)

    def plus_node(self, cx: float, cy: float, r: float = 10.0) -> None:
        arm = r * 0.45
        self.add(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" '
            f'fill="#FFFFFF" stroke="#334155" stroke-width="1.6"/>'
        )
        self.add(
            f'<line x1="{cx - arm:.1f}" y1="{cy:.1f}" x2="{cx + arm:.1f}" y2="{cy:.1f}" '
            f'stroke="#334155" stroke-width="1.7" stroke-linecap="round"/>'
        )
        self.add(
            f'<line x1="{cx:.1f}" y1="{cy - arm:.1f}" x2="{cx:.1f}" y2="{cy + arm:.1f}" '
            f'stroke="#334155" stroke-width="1.7" stroke-linecap="round"/>'
        )

    def arrow(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"{dash}{m_attr}/>'
        )

    def path(
        self,
        d: str,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        dash = ' stroke-dasharray="4,3"' if dashed else ""
        m_attr = f' marker-end="url(#{marker})"' if marker else ""
        self.add(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{m_attr}/>'
        )

    def elbow(
        self,
        points: Sequence[Tuple[float, float]],
        radius: float = 8.0,
        color: str = "#334155",
        width: float = 1.6,
        dashed: bool = False,
        marker: Optional[str] = "arrow",
    ) -> None:
        if len(points) < 2:
            return
        if len(points) == 2:
            self.arrow(points[0][0], points[0][1], points[1][0], points[1][1], color=color, width=width, dashed=dashed, marker=marker)
            return

        cmds = [f"M {points[0][0]:.1f} {points[0][1]:.1f}"]
        for i in range(1, len(points) - 1):
            p0 = points[i - 1]
            p1 = points[i]
            p2 = points[i + 1]
            v1 = (p1[0] - p0[0], p1[1] - p0[1])
            v2 = (p2[0] - p1[0], p2[1] - p1[1])
            len1 = math.hypot(*v1)
            len2 = math.hypot(*v2)
            r = min(radius, len1 * 0.45, len2 * 0.45)
            if r < 0.5 or len1 < 1e-6 or len2 < 1e-6:
                cmds.append(f"L {p1[0]:.1f} {p1[1]:.1f}")
                continue
            sx = p1[0] - (v1[0] / len1) * r
            sy = p1[1] - (v1[1] / len1) * r
            ex = p1[0] + (v2[0] / len2) * r
            ey = p1[1] + (v2[1] / len2) * r
            cmds.append(f"L {sx:.1f} {sy:.1f} Q {p1[0]:.1f} {p1[1]:.1f} {ex:.1f} {ey:.1f}")
        cmds.append(f"L {points[-1][0]:.1f} {points[-1][1]:.1f}")
        self.path(" ".join(cmds), color=color, width=width, dashed=dashed, marker=marker)

    def residual_skip(
        self,
        x_trunk: float,
        y_start: float,
        y_plus: float,
        x_rail: float,
        r_plus: float = 10.0,
        radius: float = 7.5,
        color: str = "#334155",
    ) -> None:
        x_end = (x_trunk + r_plus + 3.0) if x_rail > x_trunk else (x_trunk - r_plus - 3.0)
        self.elbow(
            [(x_trunk, y_start), (x_rail, y_start), (x_rail, y_plus), (x_end, y_plus)],
            radius=radius,
            color=color,
            width=1.55,
            marker="arrow",
        )

    def pill_label(
        self,
        cx: float,
        cy: float,
        label: str,
        color: str = "#475569",
        bg: str = "#FFFFFF",
        stroke: str = "#E2E8F0",
    ) -> None:
        w = max(36, len(label) * 6.2 + 16)
        h = 19
        self.add(
            f'<rect x="{cx - w / 2:.1f}" y="{cy - h / 2:.1f}" width="{w:.1f}" height="{h}" '
            f'rx="9.5" fill="{bg}" stroke="{stroke}" stroke-width="1.0"/>'
        )
        self.text(cx, cy, label, size=10.2, weight=600, color=color)

    def legend(
        self,
        items: Iterable[Tuple[str, str]],
        y: float,
        x: float = 32,
        gap: float = 34,
    ) -> None:
        lx = x
        for st, lbl in items:
            fill, stroke, _ = PALETTE[st]
            self.add(
                f'<rect x="{lx:.1f}" y="{y - 6:.1f}" width="12" height="12" '
                f'rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1.3"/>'
            )
            self.text(lx + 18, y, lbl, size=10.5, weight=500, color="#64748B", anchor="start")
            lx += max(len(lbl) * 6.0, 56) + gap

    def render(self) -> str:
        markers = []
        for mid, col in ARROW_MARKERS.items():
            markers.append(
                f'    <marker id="{mid}" viewBox="0 0 10 10" refX="8.5" refY="5" '
                f'markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">\n'
                f'      <path d="M 0 1.2 L 9 5 L 0 8.8 z" fill="{col}"/>\n'
                f'    </marker>'
            )
        defs = (
            '  <defs>\n'
            '    <filter id="softShadow" x="-8%" y="-8%" width="116%" height="122%">\n'
            '      <feDropShadow dx="0" dy="1.5" stdDeviation="2.0" flood-color="#0F172A" flood-opacity="0.06"/>\n'
            '    </filter>\n'
            + "\n".join(markers)
            + '\n  </defs>'
        )
        bg = (
            f'  <rect x="1" y="1" width="{self.width - 2}" height="{self.height - 2}" '
            f'rx="{self.bg_rx}" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.5"/>'
        )
        body = "\n  ".join(self.elements)
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f'{defs}\n{bg}\n  {body}\n</svg>\n'
        )


def build_nemotron_lora_architecture() -> str:
    """Hybrid Mamba-2 / GQA Self-Attention MoE + Architecture-Informed LoRA Targeting."""
    W, H = 1140, 766
    c = SVGCanvas(W, H)

    c.header(
        "Nemotron 3 Nano 30B-A3B — Architecture-Informed LoRA Targeting",
        "Hybrid Mamba-2 / GQA MoE (31.6B Total · 3.2B Active)  ·  12 Quantisation-Sensitive Layers + Shared Experts + lm_head",
    )

    # Column headings (y=90, top elements start at y=114 -> 24px gap)
    c.text(182, 90, "1. 52-Layer Hybrid Backbone", size=12.5, weight=700, color="#334155")
    c.text(552, 90, "2. Sensitive Layer Pair (12 / 52)", size=12.5, weight=700, color="#334155")
    c.text(934, 90, "3. Granular MoE & LoRA Policy", size=12.5, weight=700, color="#334155")

    # ==========================================================================
    # COLUMN 1: 52-LAYER HYBRID BACKBONE (Bottom -> Top, cx = 182)
    # ==========================================================================
    cx1 = 182
    w1 = 224
    x1 = cx1 - w1 / 2  # 70..294

    # Bottom input embeddings (untied, excluded)
    c.box(x1, 650, w1, 50, "Token Embeddings", style="slate", sublabel="Untied · Frozen / Excluded", dashed=True)
    c.arrow(cx1, 650, cx1, 616)

    # 52-Layer Hybrid Stack container (y=232..612)
    c.container(42, 232, 280, 380, title="Hybrid Stack", badge="52 Layers")

    # 40 robust Mamba layers (bottom inside stack)
    c.box(x1, 540, w1, 50, "Mamba-2 SSM (Robust)", style="rose", sublabel="40 Layers · Excluded (Low ROI)", dashed=True)
    c.arrow(cx1, 540, cx1, 514)

    # Highlighted Sensitive Pair sub-container (× 6)
    c.container(
        58, 344, 248, 166,
        title="Sensitive Pair",
        badge="× 6",
        fill="#FAF5FF",
        stroke="#7C3AED",
        title_color="#6D28D9",
    )
    c.box(x1, 444, w1, 48, "Pre-Attn Mamba-2", style="accent", sublabel="6 Layers · LoRA Target")
    c.arrow(cx1, 444, cx1, 428, color="#7C3AED", marker="arrowPurple")
    c.box(x1, 378, w1, 46, "GQA Self-Attention", style="accent", sublabel="6 Layers · LoRA Target")

    # MoE FFN above Sensitive Pair inside Hybrid Stack
    c.arrow(cx1, 344, cx1, 326)
    c.box(x1, 272, w1, 50, "Granular MoE FFN", style="ffn", sublabel="128 Routed + 2 Shared")

    # Top output head (Final RMSNorm -> lm_head)
    c.arrow(cx1, 232, cx1, 206)
    c.norm_bar(x1, 178, w1, "Final RMSNorm")
    c.arrow(cx1, 178, cx1, 164)
    c.box(x1, 114, w1, 46, "lm_head + Logits", style="accent", sublabel="Untied · LoRA Target (r=32)")

    # ==========================================================================
    # COLUMN 2: INSIDE EACH SENSITIVE LAYER PAIR (Bottom -> Top, cx = 524)
    # ==========================================================================
    c.container(
        386, 114, 336, 586,
        title="Quantisation-Sensitive Layers",
        badge="× 6 pairs",
        fill="#FAF5FF",
        stroke="#A855F7",
        title_color="#6D28D9",
    )

    cx2 = 524
    w2 = 238
    x2 = cx2 - w2 / 2  # 405..643
    rail2 = 684        # 41px right of box, 38px left of container edge (722)

    # Bottom entry trunk into Sub-block 1
    c.arrow(cx2, 682, cx2, 646)

    # Sub-block 1: Pre-Attention Mamba-2 (BF16 Sensitive)
    c.norm_bar(x2, 618, w2, "RMSNorm")
    c.arrow(cx2, 618, cx2, 604)
    c.box(x2, 546, w2, 54, "Pre-Attn Mamba-2", style="accent", sublabel="State 128 · Conv1D · LoRA in/out")
    c.arrow(cx2, 546, cx2, 528)
    c.plus_node(cx2, 514, r=10.0)
    c.residual_skip(x_trunk=cx2, y_start=664, y_plus=514, x_rail=rail2)

    # Sub-block 2: GQA Self-Attention (BF16 Sensitive)
    c.arrow(cx2, 504, cx2, 478)
    c.norm_bar(x2, 450, w2, "RMSNorm")
    c.arrow(cx2, 450, cx2, 436)
    c.box(x2, 378, w2, 54, "GQA Self-Attention", style="accent", sublabel="32 Q / 2 KV · d=2688 · LoRA qkvo")
    c.arrow(cx2, 378, cx2, 360)
    c.plus_node(cx2, 346, r=10.0)
    c.residual_skip(x_trunk=cx2, y_start=490, y_plus=346, x_rail=rail2)

    # Sub-block 3: Granular MoE Feed-Forward
    c.arrow(cx2, 336, cx2, 310)
    c.norm_bar(x2, 282, w2, "RMSNorm")
    c.arrow(cx2, 282, cx2, 268)
    c.box(x2, 210, w2, 54, "Granular MoE FFN", style="ffn", sublabel="Squared ReLU · 2 Shared + 6/128")
    c.arrow(cx2, 210, cx2, 192)
    c.plus_node(cx2, 178, r=10.0)
    c.residual_skip(x_trunk=cx2, y_start=322, y_plus=178, x_rail=rail2)

    # Clean zoom connector from Col 1 Sensitive Pair -> Col 2 container
    c.elbow([(306, 427), (383, 427)], color="#7C3AED", width=1.6, dashed=True, marker="arrowPurple")

    # ==========================================================================
    # COLUMN 3: GRANULAR MoE ROUTING + LORA TARGETING POLICY (x = 762..1108)
    # ==========================================================================
    # Top container: Inside Granular MoE Block (y=114..446)
    c.container(762, 114, 346, 332, title="Inside Granular MoE Block", badge="d_exp = 1856")

    # Clean connector from Col 2 right border (at MoE height y=237) -> Col 3 left border
    c.elbow([(722, 237), (759, 237)], color="#4F46E5", width=1.6, dashed=True, marker="arrow")

    # Hidden state input bar
    c.box(786, 150, 298, 34, "Token Hidden State", style="slate", font_size=11.8)

    # Left branch: 2 Shared Experts (always active, LoRA target)
    c.elbow([(855, 184), (855, 214)], color="#7C3AED", marker="arrowPurple")
    c.box(784, 218, 142, 58, "2 Shared Experts", style="accent", sublabel="Always Active · LoRA", font_size=11.8)

    # Right branch: Frozen Sigmoid Router -> 128 Routable Experts (Top-6)
    c.elbow([(1015, 184), (1015, 206)], color="#E11D48", marker="arrowRose")
    c.box(944, 210, 142, 44, "Sigmoid Router", style="rose", sublabel="Frozen (RL-Safe)", font_size=11.5, dashed=True)
    c.arrow(1015, 254, 1015, 272, color="#E11D48", marker="arrowRose")
    c.box(944, 276, 142, 54, "128 Routed Experts", style="rose", sublabel="Top-6 Active · Skipped", font_size=11.5, dashed=True)

    # Converge both branches cleanly into + node -> MoE Output (pill drawn ON TOP of continuous rail!)
    c.plus_node(935, 366, r=10.0)
    c.elbow([(855, 276), (855, 366), (922, 366)], radius=7.0, color="#7C3AED", marker="arrowPurple")
    c.pill_label(855, 316, "Dense Gradients", color="#6D28D9", bg="#F5F3FF", stroke="#DDD6FE")
    c.elbow([(1015, 330), (1015, 366), (948, 366)], radius=7.0, color="#475569", marker="arrow")
    c.arrow(935, 376, 935, 394)
    c.box(835, 398, 200, 34, "Summed MoE Output", style="ffn", font_size=11.8)

    # Bottom container: LoRA Targeting Summary Policy (y=466..700)
    c.container(762, 466, 346, 234, title="LoRA Adapter Budget", badge="r=32 · α=32 · d=0")

    c.multiline_card(
        782, 502, 306, 86,
        title="Targeted — High-ROI LoRA Modules",
        lines=[
            "• 6 GQA Self-Attention layers (q/k/v/o_proj)",
            "• 6 Pre-Attn Mamba-2 layers (in/out_proj)",
            "• 2 Shared Experts/layer + untied lm_head",
        ],
        style="accent",
    )
    c.multiline_card(
        782, 600, 306, 84,
        title="Excluded — Frozen / Sparse Weights",
        lines=[
            "• 40 quantisation-robust Mamba-2 layers",
            "• 128 routable experts (sparse 6/128 traffic)",
            "• Sigmoid MLP router & embed_tokens",
        ],
        style="rose",
        dashed=True,
    )

    # Bottom Legend (y=736, >= 34px below lowest boxes, 30px above canvas bottom)
    c.legend(
        [
            ("accent", "LoRA-Targeted Module"),
            ("norm", "RMSNorm"),
            ("ffn", "MoE Feed-Forward"),
            ("rose", "Excluded / Frozen"),
            ("slate", "Frozen Projection"),
        ],
        y=736,
        x=32,
        gap=36,
    )

    return c.render()


def build_training_ssd_pipeline() -> str:
    """End-to-End Fine-Tuning (SFT vs GRPO vs Iterative SSD) & Greedy vLLM Eval Pipeline."""
    W, H = 1140, 574
    c = SVGCanvas(W, H)

    c.header(
        "Fine-Tuning Paradigms & Simple Self-Distillation Pipeline",
        "Comparing Deterministic-CoT SFT, Verifier GRPO (DAPO), and Iterative Self-Distillation for Greedy vLLM Evaluation",
    )

    # Column headings
    c.text(122, 86, "1. Dataset & Solvers", size=12.2, weight=700, color="#334155")
    c.text(544, 86, "2. LoRA Training Strategies (Nemotron 3 Nano 30B-A3B · r = 32)", size=12.2, weight=700, color="#334155")
    c.text(994, 86, "3. Packaging & Greedy Eval", size=12.2, weight=700, color="#334155")

    # ==========================================================================
    # COLUMN 1: DATASET & DETERMINISTIC SOLVERS (x = 32..212)
    # ==========================================================================
    c.container(32, 106, 180, 404, title="Competition Data", badge="~9.5k")

    # Ordered Top -> Bottom to align cleanly with Tracks A, B, C (zero crossings!)
    c.box(46, 144, 152, 60, "Code Solvers", style="attn", sublabel="Deterministic CoT (4/6)")
    c.box(46, 268, 152, 62, "train.csv Puzzles", style="io", sublabel="6 Logical Categories")
    c.box(46, 394, 152, 60, "Prompt Stream", style="slate", sublabel="User Prompt + \\boxed{}")

    # Vertical connections inside Col 1
    c.arrow(122, 268, 122, 208, color="#0D9488", marker="arrowTeal")
    c.arrow(122, 330, 122, 390, color="#475569", marker="arrow")

    # ==========================================================================
    # COLUMN 2: THREE PARALLEL TRAINING TRACKS (x = 246..842)
    # ==========================================================================
    # --- Track A: SFT (y = 106..218) ---
    c.container(246, 106, 596, 112, title="Track A — Supervised Fine-Tuning (SFTTrainer)", badge="Warm-Start")
    c.box(264, 146, 166, 56, "Solver CoT Traces", style="attn", sublabel="Rule-Verified Targets", font_size=11.8)
    c.arrow(430, 174, 462, 174)
    c.box(466, 146, 172, 56, "Packed SFT (CE)", style="ffn", sublabel="BF16 · Cosine LR · r=32", font_size=11.8)
    c.arrow(638, 174, 670, 174)
    c.box(674, 146, 150, 56, "Format Grounding", style="ffn", sublabel="Reliable \\boxed{} Output", font_size=11.8)

    # --- Track B: GRPO / DAPO (y = 232..344) ---
    c.container(246, 232, 596, 112, title="Track B — Verifier RL (GRPOTrainer · DAPO)", badge="Slow on 30B")
    c.box(264, 272, 166, 56, "On-Policy Rollouts", style="slate", sublabel="N=4 · T=0.7 · 2048 tok", font_size=11.8)
    c.arrow(430, 300, 462, 300)
    c.box(466, 272, 172, 56, "Verifier Rewards", style="attn", sublabel="Cosine Acc + Format + Len", font_size=11.6)
    c.arrow(638, 300, 670, 300)
    c.box(674, 272, 150, 56, "Group Policy Step", style="highlight", sublabel="β=0 · Sparse 4/6 Signal", font_size=11.8)

    # --- Track C: Simple Self-Distillation (y = 358..510, Highlighted Lavender) ---
    c.container(
        246, 358, 596, 152,
        title="Track C — Simple Self-Distillation (SSDTrainer)",
        badge="Iterative Bootstrap",
        fill="#FAF5FF",
        stroke="#7C3AED",
        title_color="#6D28D9",
    )
    c.box(264, 394, 166, 56, "Self-Generation", style="accent", sublabel="T_train=1.0 · Current Policy", font_size=11.8)
    c.arrow(430, 422, 462, 422, color="#7C3AED", marker="arrowPurple")
    c.box(466, 394, 172, 56, "Filter & Compress", style="highlight", sublabel="Drop Stubs · Lock Sharpening", font_size=11.5)
    c.arrow(638, 422, 670, 422, color="#7C3AED", marker="arrowPurple")
    c.box(674, 394, 150, 56, "Self-Distill CE", style="accent", sublabel="AdamW-8bit · No Teacher", font_size=11.8)

    # Iterative self-distillation loop along bottom of Track C container (y=482, generous 18px bottom margin)
    c.elbow(
        [(749, 450), (749, 482), (347, 482), (347, 453)],
        radius=8.0,
        color="#7C3AED",
        width=1.55,
        dashed=True,
        marker="arrowPurple",
    )
    c.pill_label(548, 482, "Iterative Resume Loop (submission.zip)", color="#6D28D9", bg="#F5F3FF", stroke="#DDD6FE")

    # Clean horizontal arrows Col 1 -> Col 2 (ZERO crossings!)
    c.arrow(198, 174, 261, 174, color="#0D9488", marker="arrowTeal")
    c.arrow(198, 299, 261, 299, color="#334155", marker="arrow")
    c.arrow(198, 422, 261, 422, color="#7C3AED", marker="arrowPurple")

    # ==========================================================================
    # COLUMN 3: ADAPTER PACKAGING & GREEDY vLLM EVAL (x = 882..1108, Top -> Bottom)
    # ==========================================================================
    c.container(882, 106, 226, 404, title="Packaging & Eval", badge="Kaggle Eval")

    vx = 995
    vw = 198
    vx0 = vx - vw / 2  # 896..1094

    c.box(vx0, 144, vw, 58, "Key Normalisation", style="highlight", sublabel="lm_head → backbone.lm_head", font_size=11.8)
    c.arrow(vx, 202, vx, 228)
    c.box(vx0, 232, vw, 56, "submission.zip", style="slate", sublabel="LoRA Adapter (r ≤ 32)", font_size=11.8)
    c.arrow(vx, 288, vx, 314)
    c.box(vx0, 318, vw, 62, "vLLM Greedy Decode", style="attn", sublabel="T=0.0 · 7680 / 8192 tok", font_size=11.8)
    c.arrow(vx, 380, vx, 406, color="#0D9488", marker="arrowTeal")
    c.box(vx0, 410, vw, 62, "\\boxed{} Scoring", style="io", sublabel="Exact / Numeric Tolerance", font_size=11.8)

    # Clean unified collector spine merging Tracks A, B, C -> Key Normalisation (x = 862)
    c.elbow([(824, 174), (862, 174)], color="#475569", marker=None)
    c.elbow([(824, 300), (862, 300), (862, 174)], radius=7.0, color="#475569", marker=None)
    c.elbow([(824, 422), (862, 422), (862, 300)], radius=7.0, color="#475569", marker=None)
    c.arrow(862, 174, 893, 174, color="#334155", marker="arrow")

    # Legend (y=542)
    c.legend(
        [
            ("io", "Dataset / Final Metric"),
            ("attn", "Solvers / Verifiers / vLLM"),
            ("ffn", "Supervised Fine-Tuning"),
            ("highlight", "GRPO / Filtering / Packaging"),
            ("accent", "Simple Self-Distillation"),
            ("slate", "Prompts / Adapter Zip"),
        ],
        y=542,
        x=32,
        gap=32,
    )

    return c.render()


def main() -> None:
    out_dir = pathlib.Path(__file__).resolve().parent / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)

    p1 = out_dir / "nemotron_lora_architecture.svg"
    p1.write_text(build_nemotron_lora_architecture(), encoding="utf-8")
    print(f"Wrote {p1}")

    p2 = out_dir / "training_ssd_pipeline.svg"
    p2.write_text(build_training_ssd_pipeline(), encoding="utf-8")
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
