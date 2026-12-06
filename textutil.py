"""Small text helpers shared across modules."""
from __future__ import annotations

import re
from datetime import date

STOPWORDS = set("""a an the and or but if then else for of in on at to from by with without within into over under
about as is are was were be been being this that these those it its we our you your they their he she i me my us
will would can could should may might must shall do does did done have has had having not no nor so than too very
also such other any all each both more most some per via etc using use used work working works ability able
strong good great excellent plus including include includes etc eg ie new well high highly based across
role position candidate candidates team teams company job opportunity looking join experience experienced years year
knowledge understanding familiarity responsible responsibilities requirements required preferred qualification
qualifications skills skill must nice have willing seeking hiring apply who what which where when how while
""".split())

GENERIC_KEYWORDS = set("""about role responsibilities requirements qualifications preferred ability strong good
excellent candidate team members motivated analytical join company opportunity growth environment benefits salary
location remote hybrid office full time part time degree bachelor master education relevant related field
equivalent minimum least plus bonus nice looking responsible support business decisions""".split())

ACTION_VERBS = set("""developed built created designed implemented led managed analyzed analysed automated
optimized optimised improved increased reduced delivered launched deployed engineered architected collaborated
integrated maintained streamlined produced conducted performed established generated drove executed coordinated
trained mentored resolved migrated refactored tested wrote presented achieved won secured scraped recommended
supported worked helped assisted applied used utilised utilized researched evaluated monitored configured fixed
managed handled organised organized spearheaded owned initiated enhanced extracted cleaned visualized visualised
published contributed participated""".split())

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

_SUFFIXES = ("ations", "ation", "ingly", "ments", "ment", "ings", "ing", "ies", "ied", "ers", "er",
             "ed", "es", "ly", "s")


def stem(word: str) -> str:
    w = word.lower()
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    if w.endswith("y") and len(w) > 3:
        w = w[:-1] + "i"
    return w


def tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9+#.\-/]*[A-Za-z0-9+#]|[A-Za-z]", text)


def stem_string(text: str) -> str:
    """Normalised stemmed form used for keyword presence checks."""
    return " " + " ".join(stem(t) for t in re.findall(r"[A-Za-z0-9+#]+", text)) + " "


def phrase_in(phrase: str, stemmed_text: str) -> bool:
    p = " ".join(stem(t) for t in re.findall(r"[A-Za-z0-9+#]+", phrase))
    return bool(p) and f" {p} " in stemmed_text


def words(text: str) -> int:
    return len(re.findall(r"\S+", text))


_DATE = (r"(?:(?P<{p}m>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s+)?"
         r"(?P<{p}y>(?:19|20)\d{{2}})")
RANGE_RE = re.compile(
    _DATE.format(p="s") + r"\s*(?:-|–|—|to)\s*(?:(?P<now>present|current|today|now|ongoing)|" +
    _DATE.format(p="e") + r")", re.I)


def date_ranges(text: str, today: date | None = None) -> list[tuple[int, int]]:
    """Return month-index intervals (year*12+month) for every date range in text.

    Missing months default to July on both ends so a year-only range like "2020 - 2023"
    counts as 3 years (not 4); a one-year range such as "2023 - 2023" counts as 6 months.
    """
    today = today or date.today()
    out = []
    for m in RANGE_RE.finditer(text):
        sy = int(m.group("sy"))
        sm = MONTHS.get(m.group("sm")[:3].lower(), 7) if m.group("sm") else 7
        if m.group("now"):
            ey, em = today.year, today.month
        else:
            ey = int(m.group("ey"))
            em = MONTHS.get(m.group("em")[:3].lower(), 7) if m.group("em") else 7
        s, e = sy * 12 + sm, ey * 12 + em
        if e == s and not m.group("sm") and not m.group("em"):
            e += 6
        elif m.group("em") or m.group("now"):
            e += 1  # "Jun 2025 - Jul 2025" spans both months
        if e > s and ey <= today.year + 1:
            out.append((s, e))
    return out


def years_from_ranges(ranges: list[tuple[int, int]]) -> float:
    if not ranges:
        return 0.0
    ranges = sorted(ranges)
    merged = [list(ranges[0])]
    for s, e in ranges[1:]:
        if s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    months = sum(max(e - s, 1) for s, e in merged)
    return round(months / 12, 1)
