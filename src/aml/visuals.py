"""Offline evidence charts shared by reports and the investigation workspace."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import re
from textwrap import fill

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

from .insights import display_name

THEMES = {
    "light": dict(bg="#ffffff", text="#162f3c", muted="#425b67", grid="#dbe3e6",
                  bar="#176986", stripe="#f0f5f6"),
    "dark": dict(bg="#0f1c29", text="#f1f6f8", muted="#bacbd4", grid="#354756",
                 bar="#66c9e3", stripe="#192b3b"),
}
SOURCE = {"bank": "Bank", "cdr": "Call records", "social": "Social"}


@dataclass
class ChartTable:
    title: str
    note: str
    columns: tuple
    rows: list


def _frame(rows, theme, width=9):
    colors = THEMES.get(theme, THEMES["dark"])
    fig, ax = plt.subplots(figsize=(width, max(2.1, 1.7 + .40 * rows)),
                           dpi=150, layout="constrained")
    fig.patch.set_facecolor(colors["bg"])
    ax.set_facecolor(colors["bg"])
    return fig, ax, colors


def _heading(fig, title, note, colors):
    fig.suptitle(fill(title, 74), ha="left", x=.02, size=15, weight="bold",
                 color=colors["text"], parse_math=False)
    fig.supxlabel(fill(note, 103), ha="left", x=.02, size=9, color=colors["muted"],
                  parse_math=False)


def _save(fig, out_dir, name):
    path = Path(out_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)
    return path


def _empty(ax, colors):
    ax.axis("off")
    ax.text(.02, .5, "No matching records", transform=ax.transAxes, color=colors["muted"])


def _person(result, eid):
    name = display_name(result, eid)
    return f"{name} ({eid})" if name != eid else str(eid)


def _bars(data, out_dir, name, theme, score=False):
    labels = [fill(str(row[0]), 39) for row in data.rows]
    fig, ax, colors = _frame(sum(label.count("\n") + 1 for label in labels), theme)
    _heading(fig, data.title, data.note, colors)
    if data.rows:
        values = [row[1] for row in data.rows]
        bars = ax.barh(range(len(values)), values, height=.55, color=colors["bar"])
        ax.set_yticks(range(len(values)), labels)
        for label in ax.get_yticklabels():
            label.set_parse_math(False)
        ax.invert_yaxis()
        maximum = 1 if score else max(max(values), 1)
        ax.set_xlim(0, maximum * 1.14)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=not score))
        if score:
            ax.set_xticks([0, .25, .5, .75, 1])
        ax.bar_label(bars, labels=[f"{v:.3f}" if score else f"{v:,}" for v in values],
                     padding=4, color=colors["text"], size=9)
        ax.tick_params(colors=colors["text"], length=0, pad=5, labelsize=9)
        ax.grid(axis="x", color=colors["grid"])
        ax.set_axisbelow(True)
        ax.set_xlabel(data.columns[1], color=colors["muted"])
        ax.spines[:].set_visible(False)
    else:
        _empty(ax, colors)
    return _save(fig, out_dir, name)


def _table(data, out_dir, name, theme, widths):
    wrapped = [["\n".join(fill(line, 35) for line in str(row[0]).splitlines())] + [f"{v:,}" if isinstance(v, int) else str(v)
                                           for v in row[1:]] for row in data.rows]
    # Give each row space for its longest label, including wrapped names.
    heights = [max(1.6, row[0].count("\n") + 1.1) for row in wrapped]
    fig, ax, colors = _frame(.68 * sum(heights) + 1, theme)
    _heading(fig, data.title, data.note, colors)
    ax.axis("off")
    if wrapped:
        table = ax.table(cellText=wrapped, colLabels=data.columns, colWidths=widths,
                         cellLoc="right", colLoc="right", bbox=[.01, 0, .98, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (row, col), cell in table.get_celld().items():
            cell.set_height(1.8 if row == 0 else heights[row-1])
            cell.set_linewidth(0)
            cell.set_facecolor(colors["stripe"] if row % 2 == 0 else colors["bg"])
            text = cell.get_text()
            text.set_color(colors["text"])
            text.set_parse_math(False)
            if row == 0:
                text.set_weight("bold")
            if col == 0:
                text.set_ha("left")
            cell.PAD = .04
    else:
        _empty(ax, colors)
    return _save(fig, out_dir, name)


def render_person_attention(result, out_dir, name="people.png", theme="dark"):
    ranked = [(_person(result, r["entity_id"]), r["score"])
              for r in result.rankings[:10] if r["score"] > 0]
    data = ChartTable("Who ranks highest for review?",
                      f"Showing {len(ranked)} people with positive scores. Higher scores indicate higher review priority.",
                      ("Person", "Combined model score (0–1)"), ranked)
    return _bars(data, out_dir, name, theme, score=True)


def render_sources(result, out_dir, name="sources.png", theme="dark"):
    sources = sorted(result.per_source or [], key=lambda s: (-s.n_rows, str(s.file)))
    rows = [(Path(s.file).name, SOURCE.get(s.source, s.source), int(s.n_rows), int(s.n_entities))
            for s in sources[:10]]
    data = ChartTable("Which files contributed the most records?",
                      f"Showing {len(rows)} of {len(sources)} files by record count. Each file shows its input rows and distinct resolved actors. Files can overlap.",
                      ("File", "Source", "Records", "Entities"), rows)
    return _table(data, out_dir, name, theme, [.48, .20, .16, .16])


def render_model_scores(result, out_dir, name="models.png", theme="dark"):
    rows = [(model.replace("_", " ").capitalize(), f"{max(scores.values()):.3f}" if scores else "—",
             sum(v > .6 for v in scores.values()), len(scores))
            for model, scores in sorted((result.model_scores or {}).items())]
    data = ChartTable("Which detectors raised signals?",
                      "The peak is the highest score in this case. The last two columns count entities.",
                      ("Detector", "Peak score", "Above 0.60", "Scored"), rows)
    return _table(data, out_dir, name, theme, [.43, .19, .19, .19])


def activity_data(df):
    if df is None or df.empty or "timestamp" not in df:
        return pd.DataFrame(), "day", 0 if df is None else len(df)
    times = pd.to_datetime(df["timestamp"], errors="coerce", utc=True, format="mixed")
    sources = df.get("source", pd.Series("Unspecified", index=df.index)).fillna("Unspecified")
    dated = pd.DataFrame({"date": times, "source": sources}).dropna(subset=["date"])
    if dated.empty:
        return pd.DataFrame(), "day", len(df)
    span = (times.max().normalize() - times.min().normalize()).days
    period, unit = ("D", "day") if span <= 42 else ("W-SUN", "week")
    if span > 210:
        period, unit = ("M", "month") if span < 2192 else ("Y", "year")
    bins = dated["date"].dt.tz_localize(None).dt.to_period(period)
    counts = dated.groupby([bins, "source"]).size().unstack(fill_value=0)
    counts = counts.reindex(pd.period_range(counts.index.min(), counts.index.max(),
                                            freq=period), fill_value=0)
    return counts, unit, len(df) - len(dated)


def _activity(df, title, out_dir, name, theme):
    counts, unit, missing = activity_data(df)
    colors = THEMES.get(theme, THEMES["dark"])
    fig, axes = plt.subplots(max(1, len(counts.columns)), 1, sharex=True, sharey=True,
                             figsize=(9, 1.7 + 1.1 * max(1, len(counts.columns))),
                             layout="constrained", dpi=150, squeeze=False)
    fig.patch.set_facecolor(colors["bg"])
    axes = axes[:, 0]
    note = f"{missing:,} records lack a usable date."
    if not counts.empty:
        note = f"{counts.values.sum():,} dated records. Each panel uses the same scale. " + note
    _heading(fig, title, note, colors)
    if counts.empty:
        _empty(axes[0], colors)
    else:
        for ax, source in zip(axes, counts.columns):
            ax.set_facecolor(colors["bg"])
            ax.bar(range(len(counts)), counts[source], color=colors["bar"], width=.8)
            label = SOURCE.get(str(source), str(source))
            ax.set_title(f"{label} · {counts[source].sum():,} records", loc="left",
                         color=colors["text"], size=10, parse_math=False)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
            ax.tick_params(colors=colors["muted"], length=0, labelsize=9)
            ax.spines[:].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=colors["grid"])
        ticks = sorted({round(i * (len(counts) - 1) / 4) for i in range(5)})
        axes[-1].set_xticks(ticks, [counts.index[i].start_time.strftime("%d %b %Y") for i in ticks])
        axes[-1].set_xlabel(f"Records per {unit} · period starting (UTC)", color=colors["muted"])
    return _save(fig, out_dir, name)


def render_timeline(result, out_dir, name="timeline.png", theme="dark"):
    return _activity(result.unified, "When were records observed?", out_dir, name, theme)


def render_entity_timeline(result, out_dir, entity_id, name=None, theme="dark"):
    df = result.unified
    if df is not None and not df.empty:
        df = df[df["entity_id"].astype(str) == str(entity_id)]
    return _activity(df, f"Recorded activity for {_person(result, entity_id)}", out_dir,
                     name or f"entity_{entity_id}.png", theme)


def _labels(series):
    return series.astype("string").str.strip().replace("", pd.NA)


def relationship_data(result, top_k=12, tol_minutes=25):
    people = [r["entity_id"] for r in result.rankings[:top_k] if r["score"] > 0]
    df = result.unified
    cols = ["entity_id", "counterparty_id", "source", "timestamp", "location"]
    events = pd.DataFrame(columns=cols) if df is None else df.reindex(columns=cols).copy()
    for field in ("entity_id", "counterparty_id", "location"):
        events[field] = _labels(events[field])
    actors = events[events.entity_id.isin(people)]
    sites = actors.groupby("entity_id").location.agg(lambda x: set(x.dropna())).to_dict()
    external = actors[~actors.counterparty_id.isin(people)]
    contacts = external.groupby("entity_id").counterparty_id.agg(lambda x: set(x.dropna())).to_dict()
    direct = actors[actors.counterparty_id.isin(people)].copy()
    direct["time"] = pd.to_datetime(direct.timestamp, errors="coerce", format="mixed", utc=True)
    pairs = direct.groupby(["entity_id", "counterparty_id"]).size().to_dict()
    matched = {}
    window = pd.Timedelta(minutes=tol_minutes)
    for pair, group in direct.dropna(subset=["time"]).groupby(["entity_id", "counterparty_id"]):
        messages = group.loc[group.source.isin(["cdr", "social"]), "time"].sort_values()
        payments = group.loc[group.source.eq("bank"), "time"].sort_values()
        if len(messages) and len(payments):
            # Each bank row counts once when its latest preceding contact is in the window.
            left = payments.to_frame("payment")
            right = messages.to_frame("contact")
            nearest = pd.merge_asof(left, right, left_on="payment", right_on="contact",
                                    tolerance=window, direction="backward")
            matched[pair] = int(nearest.contact.notna().sum())
    rows = []
    for a, b in combinations(people, 2):
        direct_count = pairs.get((a, b), 0) + pairs.get((b, a), 0)
        timed = matched.get((a, b), 0) + matched.get((b, a), 0)
        shared_sites = len(sites.get(a, set()) & sites.get(b, set()))
        shared_contacts = len(contacts.get(a, set()) & contacts.get(b, set()))
        if direct_count or shared_sites or shared_contacts:
            rows.append((f"{_person(result, a)}\n{_person(result, b)}", direct_count,
                         timed, shared_sites, shared_contacts))
    rows.sort(key=lambda r: (-r[1], -r[2], -r[3], -r[4], r[0]))
    return ChartTable("What connects the people under review?",
                      f"Showing {min(10, len(rows))} of {len(rows)} linked pairs among {len(people)} ranked entities. "
                      f"A follow-up is a bank record within {tol_minutes} min after a call or post with the same actor and counterparty. "
                      "Shared sites and other parties count distinct labels.",
                      ("Entity pair", "Direct\nrecords", "Follow-up\nbank rows", "Shared\nsites", "Shared other\nparties"), rows[:10])


def render_correlation_graph(result, out_dir, top_k=12, name="network.png", theme="dark",
                             tol_minutes=25):
    data = relationship_data(result, top_k, tol_minutes)
    return _table(data, out_dir, name, theme, [.47, .12, .14, .11, .16])


def render_ego_graph(result, out_dir, top_k=3, name="network.png", theme="dark"):
    return render_correlation_graph(result, out_dir, max(8, top_k), name, theme)


def _locations(result):
    df = result.unified
    if df is None or "location" not in df:
        return pd.Series(dtype="string")
    return _labels(df.location)


def location_data(result):
    labels = _locations(result)
    counts = labels.dropna().value_counts()
    rows = sorted(counts.items(), key=lambda x: (-x[1], x[0]))
    total = 0 if result.unified is None else len(result.unified)
    return ChartTable("Which locations appear most often?",
                      f"Showing {min(10, len(rows))} of {len(rows):,} recorded labels. "
                      f"{total - int(counts.sum()):,} of {total:,} records have no location label.",
                      ("Location as recorded", "Records"), rows[:10])


def render_location_map(result, out_dir, name="map.png", theme="dark"):
    return _bars(location_data(result), out_dir, name, theme)


_COORDINATES = re.compile(r"([+-]?\d{1,3}(?:\.\d+)?)\s*[,;/ ]\s*([+-]?\d{1,3}(?:\.\d+)?)")


def location_points(result, top_n=200):
    """Map only coordinate pairs explicitly present in the input location field."""
    labels = _locations(result)
    if not labels.notna().any():
        return []
    flagged = {r["entity_id"] for r in result.rankings[:8] if r["score"] > 0}
    points = []
    for label, group in result.unified.groupby(labels):
        match = _COORDINATES.fullmatch(label)
        if not match:
            continue
        lat, lon = map(float, match.groups())
        if abs(lat) <= 90 and abs(lon) <= 180:
            points.append(dict(label=label, lat=lat, lon=lon, count=len(group),
                               synthetic=False, flagged=bool(group.entity_id.isin(flagged).any()),
                               sources=sorted(set(group.source.dropna()))))
    return sorted(points, key=lambda p: (-p["count"], p["label"]))[:top_n]
