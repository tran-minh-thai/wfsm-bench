"""A line series differs in colour, line style AND marker; a filled area in pattern AND colour.

The rule (the author, 2026-11-20 and 2026-12-13) keeps a figure readable in greyscale and for a
reader who cannot separate the hues. The builder enforces it on the laid-out artists in
``_refuse_indistinct_series``; these tests show the check can fail, one injected breach at a
time, and that each injection really made the breach it names (the message must name the
channel), so a check that never fires cannot pass as a check that passes.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import matplotlib
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._refuse_indistinct_series


GOOD = [("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#009E73", "^", (0, (5, 2.5, 1, 2.5, 1, 2.5)))]


def _panel(series=GOOD, fills=(), bare=()):
    fig, ax = plt.subplots()
    for index, (colour, marker, dash) in enumerate(series):
        ax.plot([1, 2, 3], [index, index + 1, index], color=colour, marker=marker, linestyle=dash)
    for kwargs in fills:
        ax.fill_between([1, 2, 3], [0, 1, 0], [2, 3, 2], **kwargs)
    for colour, dash in bare:
        ax.axhline(0.5, color=colour, linestyle=dash)
    return fig


FILL = dict(facecolor="#F6D5BB", hatch="////", edgecolor="none")


def test_a_correct_panel_passes(check):
    fig = _panel(fills=[FILL], bare=[("#777777", ":")])
    check(fig)
    plt.close(fig)


@pytest.mark.parametrize("breach,expected", [
    ("colour", "colour"), ("dash", "line style"), ("marker", "marker")])
def test_two_series_sharing_one_channel_are_refused(check, breach, expected):
    series = list(GOOD)
    colour, marker, dash = series[1]
    first = series[0]
    series[1] = (first[0] if breach == "colour" else colour,
                 first[1] if breach == "marker" else marker,
                 first[2] if breach == "dash" else dash)
    fig = _panel(series)
    with pytest.raises(SystemExit) as caught:
        check(fig)
    plt.close(fig)
    assert f"share their {expected}" in str(caught.value), str(caught.value)


def test_two_different_custom_dashes_are_not_confused(check):
    """matplotlib reports every custom dash as '--'; the check must read the pattern instead."""
    series = [("#0072B2", "o", (0, (6, 2))), ("#D55E00", "s", (0, (5, 2.5, 1, 2.5, 1, 2.5)))]
    fig = _panel(series)
    check(fig)
    plt.close(fig)


def test_the_same_custom_dash_twice_is_refused(check):
    series = [("#0072B2", "o", (0, (6, 2))), ("#D55E00", "s", (0, (6, 2)))]
    fig = _panel(series)
    with pytest.raises(SystemExit) as caught:
        check(fig)
    plt.close(fig)
    assert "share their line style" in str(caught.value)


@pytest.mark.parametrize("fill,expected", [
    (dict(facecolor="#F6D5BB", edgecolor="none"), "no hatch pattern"),
    (dict(facecolor="#F6D5BB", hatch="////", edgecolor="none", alpha=0.3), "translucent"),
])
def test_a_bare_or_translucent_area_is_refused(check, fill, expected):
    fig = _panel(fills=[fill])
    with pytest.raises(SystemExit) as caught:
        check(fig)
    plt.close(fig)
    assert expected in str(caught.value), str(caught.value)


def test_two_areas_with_one_pattern_and_colour_are_refused(check):
    fig = _panel(fills=[FILL, FILL])
    with pytest.raises(SystemExit) as caught:
        check(fig)
    plt.close(fig)
    assert "share pattern and colour" in str(caught.value)


def test_a_reference_line_that_looks_like_a_series_is_refused(check):
    fig = _panel(bare=[(GOOD[0][0], "-")])
    with pytest.raises(SystemExit) as caught:
        check(fig)
    plt.close(fig)
    assert "reference line" in str(caught.value)


def test_the_old_dhfr_dash_would_not_have_been_confused_with_bzr(check):
    """Both are dash-dot families; the patterns differ, and the check reads patterns."""
    series = [("#2CA02C", "^", "-."), ("#8C564B", "v", (0, (5, 2.5, 1, 2.5, 1, 2.5)))]
    fig = _panel(series)
    check(fig)
    plt.close(fig)
