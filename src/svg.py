"""SVG primitives from the manuscript figure builder."""
import html


COLORS = {
    "baseline": "#D55E00",
    "winner": "#0072B2",
    "sae": "#009E73",
    "ink": "#20252B",
    "muted": "#68717A",
    "grid": "#DCE1E5",
    "panel": "#F7F8FA",
    "white": "#FFFFFF",
}


class SVG:
    def __init__(self, width: int, height: int, title: str, description: str):
        self.width = width
        self.height = height
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img">',
            f"<title>{html.escape(title)}</title>",
            f"<desc>{html.escape(description)}</desc>",
            "<style>text{font-family:Inter,Arial,sans-serif;fill:#20252B}"
            ".title{font-size:22px;font-weight:700}.subtitle{font-size:13px;fill:#68717A}"
            ".paneltitle{font-size:15px;font-weight:700}.axis{font-size:11px;fill:#68717A}"
            ".label{font-size:12px}.value{font-size:11px;font-weight:700}</style>",
            f'<rect width="{width}" height="{height}" fill="{COLORS["white"]}"/>',
        ]

    def add(self, value: str):
        self.parts.append(value)

    def text(self, x, y, value, cls="label", anchor="start", fill=None, weight=None):
        attrs = [f'x="{x}"', f'y="{y}"', f'class="{cls}"', f'text-anchor="{anchor}"']
        if fill:
            attrs.append(f'fill="{fill}" style="fill:{fill}"')
        if weight:
            attrs.append(f'font-weight="{weight}"')
        self.add(f'<text {" ".join(attrs)}>{html.escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, stroke=COLORS["ink"], width=1, dash=None, opacity=1):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{stroke}" '
            f'stroke-width="{width}" opacity="{opacity}"{dash_attr}/>'
        )

    def rect(self, x, y, w, h, fill, rx=0, stroke="none", width=1, opacity=1):
        self.add(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{width}" opacity="{opacity}"/>'
        )

    def circle(self, x, y, r, fill, stroke="none", width=1, opacity=1):
        self.add(
            f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" opacity="{opacity}"/>'
        )

    def polyline(self, points, stroke, width=2.5, fill="none"):
        coords = " ".join(f"{x},{y}" for x, y in points)
        self.add(
            f'<polyline points="{coords}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round"/>'
        )
