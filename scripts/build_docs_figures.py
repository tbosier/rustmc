#!/usr/bin/env python3
"""Draw the figures of the documentation site from real rustmc output.

    python scripts/build_docs_figures.py            # draw all of them again
    python scripts/build_docs_figures.py --check    # fail if one no longer matches

Every figure is an SVG file in docs/assets/figures, once for the light and once for the
dark theme. The script needs NumPy and rustmc, and no plotting library. `--check` allows
coordinates to differ by a pixel or two, because seeded draws differ between processors
in the last digits.
"""
from __future__ import annotations

import argparse
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import rustmc as rmc

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets" / "figures"
TOLERANCE = 2.5  # pixels

# The same values as in docs/assets/site.css. The nested blues follow the depth tints of
# a nautical chart: the more likely the water, the deeper the blue.
THEMES = {
    "day": dict(paper="#ffffff", ink="#1b2a33", soft="#4d5f69", grid="#e3ebef",
                outer="#d3e6ef", inner="#9cc7db", middle="#0b5877"),
    "night": dict(paper="#0f1d26", ink="#d9e4e9", soft="#a0b3bd", grid="#20343f",
                  outer="#1c3f52", inner="#2f6985", middle="#a8d8ec"),
}
FONT = "'Libre Franklin','Helvetica Neue',Helvetica,Arial,sans-serif"
LEVELS = [0.05, 0.25, 0.5, 0.75, 0.95]


class Plot:
    """One set of axes inside a figure, placed by its pixel box."""

    def __init__(self, box, xlim, ylim):
        self.left, self.top, self.right, self.bottom = box
        self.xlim, self.ylim = xlim, ylim
        self.items: list[str] = []

    def x(self, value):
        low, high = self.xlim
        return self.left + (np.asarray(value, float) - low) / (high - low) * (self.right - self.left)

    def y(self, value):
        low, high = self.ylim
        return self.bottom - (np.asarray(value, float) - low) / (high - low) * (self.bottom - self.top)

    def path(self, x, y):
        points = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(self.x(x), self.y(y)))
        return "M" + points

    def band(self, x, low, high, fill):
        back = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(self.x(x)[::-1], self.y(low)[::-1]))
        self.items.append(f'<path d="{self.path(x, high)} {back}Z" fill="{{{fill}}}"/>')

    def line(self, x, y, color, width=2.0, dash=""):
        extra = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{self.path(x, y)}" fill="none" stroke="{{{color}}}" '
                          f'stroke-width="{width}" stroke-linejoin="round"{extra}/>')

    def dots(self, x, y, color="ink", radius=3.0):
        for a, b in zip(np.atleast_1d(self.x(x)), np.atleast_1d(self.y(y))):
            self.items.append(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="{radius}" fill="{{{color}}}" '
                              'stroke="{paper}" stroke-width="1"/>')

    def fan(self, x, draws):
        """The 90% and 50% ranges and the median of `draws`, shaped (draw, x)."""
        q = np.quantile(draws, LEVELS, axis=0)
        self.band(x, q[0], q[4], "outer")
        self.band(x, q[1], q[3], "inner")
        for edge in (q[0], q[4]):
            self.line(x, edge, "middle", 0.75)
        self.line(x, q[2], "middle", 2.0)
        return q

    def text(self, px, py, words, color="soft", size=13, anchor="start", weight=400):
        self.items.append(f'<text x="{px:.1f}" y="{py:.1f}" fill="{{{color}}}" font-size="{size}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{words}</text>')

    def axes(self, xticks, yticks, size=13):
        """Ticks are (value, label) pairs. Lines go under everything drawn so far."""
        under = []
        for value, label in yticks:
            h = float(self.y(value))
            under.append(f'<path d="M{self.left:.1f},{h:.1f} {self.right:.1f},{h:.1f}" stroke="{{grid}}"/>')
            self.text(self.left - 8, h + size * 0.35, label, size=size, anchor="end")
        for value, label in xticks:
            self.text(float(self.x(value)), self.bottom + size + 7, label, size=size, anchor="middle")
        self.items[:0] = under


def svg(width, height, plots, title):
    body = "\n".join(item for plot in plots for item in plot.items)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" font-family="{FONT}" role="img">\n'
            f"<title>{title}</title>\n"
            f'<rect width="{width}" height="{height}" fill="{{paper}}"/>\n{body}\n</svg>\n')


def key(plot, px, py, size=13):
    """What the blues mean, drawn once in each figure that uses them."""
    for fill, words, step in (("outer", "90% range", 100), ("inner", "50% range", 100), ("middle", "median", 0)):
        height = 3 if fill == "middle" else 12
        plot.items.append(f'<rect x="{px:.1f}" y="{py - 5 - height / 2:.1f}" width="20" height="{height}" fill="{{{fill}}}"/>')
        plot.text(px + 26, py, words, size=size)
        px += step


# --- Retail sales -------------------------------------------------------------------
class Retail:
    """The example's own data and model, so figure and page cannot disagree."""

    def __init__(self):
        source = (ROOT / "examples" / "retail_sales.py").read_text(encoding="utf-8")
        setup = source.split("# ## Two years ahead")[0].rsplit("# %% [markdown]", 1)[0]
        scope = {"__file__": str(ROOT / "examples" / "retail_sales.py"), "__name__": "figures"}
        with redirect_stdout(StringIO()):
            exec(compile(setup, "retail_sales.py", "exec"), scope)  # noqa: S102 - our own file
        self.month, self.sales = scope["month"], scope["sales"]
        self.ahead, self.forecast = scope["AHEAD"], scope["forecast"]

    def draw(self, plot, back, history, labels=False):
        end = len(self.sales) - self.ahead - 12 * back
        paths, _ = self.forecast(end)
        future = np.arange(end, end + self.ahead)
        plot.fan(future, paths / 1000)
        plot.line(np.arange(end - history, end), self.sales[end - history : end] / 1000, "ink", 1.5)
        plot.dots(future, self.sales[future] / 1000, radius=3.4 if labels else 2.2)
        return end


def retail_forecast(retail, width=760, history=48):
    """The front page figure. A phone gets a narrower one with less history."""
    small = width < 500
    n, height = len(retail.sales), 330 if small else 372
    plot = Plot((40, 66 if small else 62, width - 12, height - 34), (n - 24 - history, n - 0.5), (4, 9.2))
    end = retail.draw(plot, 0, history, labels=not small)
    years = [(i, retail.month[i][:4]) for i in range(end - history, n) if retail.month[i].endswith("-01")]
    plot.axes(years, [(v, f"${v}B") for v in range(4, 10)])
    edge = float(plot.x(end - 0.5))
    plot.items.append(f'<path d="M{edge:.1f},{plot.top} {edge:.1f},{plot.bottom}" stroke="{{soft}}" stroke-dasharray="2 4"/>')
    plot.text(edge - 8, plot.top - 8, "History", "ink", 13, "end", 600)
    plot.text(edge + 8, plot.top - 8, "Forecast" if small else "Forecast, and what happened (dots)", "ink", 13, "start", 600)
    key(plot, 40, 24)
    return svg(width, height, [plot], "US beer, wine and liquor store sales by month, with a forecast of 24 months")


def retail_dates(retail):
    plots = []
    for k, back in enumerate((9, 7, 5, 4, 2, 0)):
        left, top = 40 + (k % 2) * 366, 74 + (k // 2) * 204
        end = len(retail.sales) - retail.ahead - 12 * back
        plot = Plot((left, top, left + 314, top + 136), (end - 24, end + 23.5), (2.5, 9.2))
        retail.draw(plot, back, 24)
        ticks = [(i, retail.month[i][:4]) for i in range(end - 24, end + 24) if retail.month[i].endswith("-01")]
        plot.axes(ticks, [(v, f"${v}B") for v in (4, 6, 8)])
        plot.text(left, top - 10, f"Made in October {retail.month[end - 1][:4]}", "ink", 13, weight=600)
        plots.append(plot)
    key(plots[0], 40, 24)
    return svg(732, 658, plots, "The same forecast made in October of six years")


# --- Guides -------------------------------------------------------------------------
def calibration():
    """The fit of the getting started page, with the range for a new reading."""
    rng = np.random.default_rng(42)
    x = np.linspace(-2, 2, 100)
    y = 0.3 + 1.2 * x + rng.normal(0, 0.2, len(x))
    model = rmc.ModelBuilder()
    offset = model.normal_prior("offset", 0.0, 1.0)
    gain = model.normal_prior("gain", 1.0, 0.5)
    noise = model.half_normal_prior("noise", 0.5)
    model.normal_likelihood("reading", offset + gain * "x", noise, "y")
    fit = model.compile().sample({"x": x, "y": y}, chains=4, warmup=1000, draws=1000,
                                 seed=42, show_progress=False)
    grid = np.linspace(-2.4, 2.4, 25)
    draws = fit.predict({"x": grid}, seed=43)["reading"].reshape(-1, len(grid))
    plot = Plot((44, 44, 700, 330), (-2.4, 2.4), (-3.2, 3.8))
    plot.fan(grid, draws)
    plot.dots(x, y, radius=2.6)
    plot.axes([(v, f"{v:g}".replace("-", "\u2212")) for v in (-2, -1, 0, 1, 2)],
              [(v, f"{v:g}".replace("-", "\u2212")) for v in (-3, -2, -1, 0, 1, 2, 3)])
    key(plot, 44, 24)
    return svg(720, 366, [plot], "One hundred readings and the range for a new reading")


def runoff():
    """The fit of the runoff guide, from the code on that page."""
    page = (ROOT / "docs" / "runoff.md").read_text(encoding="utf-8")
    scope: dict = {}
    with redirect_stdout(StringIO()):
        exec(compile(re.search(r"```python\n(.*?)```", page, re.S)[1], "runoff.md", "exec"), scope)  # noqa: S102
    counts, fit = scope["counts"], scope["fit"]
    ultimate = np.asarray(fit.ultimate_samples).reshape(-1, len(counts))
    seen = np.nansum(counts, axis=1)
    names = ["Origin 0, closed", "Origin 1, tail open", "Origin 2", "Origin 3", "Origin 4, not started"]
    plot = Plot((160, 56, 700, 266), (0, 65), (len(counts) - 0.5, -0.5))
    for row, name in enumerate(names):
        middle = float(plot.y(row))
        right = float(plot.x(seen[row]))
        plot.items.append(f'<rect x="{plot.left}" y="{middle - 7:.1f}" width="{right - plot.left:.1f}" height="14" fill="{{inner}}"/>')
        low, median, high = np.quantile(ultimate[:, row], [0.05, 0.5, 0.95])
        plot.line([low, high], [row, row], "middle", 2.0)
        plot.dots([median], [row], "middle", 5.0)
        plot.text(plot.left - 10, middle + 5, name, "ink", anchor="end")
    plot.axes([(v, str(v)) for v in range(0, 70, 10)], [])
    plot.items.append(f'<rect x="{plot.left}" y="13" width="20" height="12" fill="{{inner}}"/>')
    plot.text(plot.left + 26, 24, "events paid so far")
    plot.items.append(f'<path d="M{plot.left + 172},19 {plot.left + 202},19" stroke="{{middle}}" stroke-width="2"/>'
                      f'<circle cx="{plot.left + 187}" cy="19" r="5" fill="{{middle}}"/>')
    plot.text(plot.left + 210, 24, "estimated total: median and 90% range")
    return svg(720, 300, [plot], "Events paid so far and the estimated total for five cohorts")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed files")
    check = parser.parse_args().check
    retail = Retail()
    figures = {
        "retail-forecast": lambda: retail_forecast(retail),
        "retail-forecast-phone": lambda: retail_forecast(retail, width=440, history=24),
        "retail-dates": lambda: retail_dates(retail),
        "calibration": calibration,
        "runoff": runoff,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    stale = []
    for name, draw in figures.items():
        template = draw()
        for theme, colors in THEMES.items():
            drawn = template
            for token, value in colors.items():
                drawn = drawn.replace("{" + token + "}", value)
            path = OUT / f"{name}-{theme}.svg"
            if not check:
                path.write_text(drawn, encoding="utf-8")
                print(f"wrote {path.relative_to(ROOT)}")
            elif not path.exists() or not same(path.read_text(encoding="utf-8"), drawn):
                stale.append(path.relative_to(ROOT))
    expected = {f"{name}-{theme}.svg" for name in figures for theme in THEMES}
    stale += [p.relative_to(ROOT) for p in sorted(OUT.glob("*.svg")) if p.name not in expected and check]
    for path in stale:
        print(f"{path} does not match what the code draws now", file=sys.stderr)
    if check and not stale:
        print(f"{len(expected)} figures match")
    return bool(stale)


NUMBER = re.compile(r"-?\d+\.\d+")


def same(old: str, new: str) -> bool:
    """Equal text, with coordinates (the numbers that have a decimal point) nearly equal."""
    if NUMBER.sub("#", old) != NUMBER.sub("#", new):
        return False
    a, b = (np.array([float(v) for v in NUMBER.findall(t)]) for t in (old, new))
    return bool(np.all(np.abs(a - b) <= TOLERANCE))


if __name__ == "__main__":
    sys.exit(main())
