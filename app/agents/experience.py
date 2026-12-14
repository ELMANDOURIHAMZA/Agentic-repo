"""Calcul déterministe et explicable de l'expérience professionnelle.

Le LLM recopie la période telle qu'écrite dans le CV (``period_text``, vérifiée contre le
texte du CV par l'Agent 2). Ce module la convertit en mois, sans jamais inventer de date :

* « 03/2019 – 06/2022 », « Mars 2019 – Juin 2022 », « March 2019 - June 2022 »,
  « 2019-03 → 2022-06 » : précision au mois, bornes incluses ;
* « 2019 – 2022 » : précision à l'année ; hypothèse prudente = durée minimale certaine
  (décembre de l'année de début → janvier de l'année de fin) ;
* « 2019 – Présent », « Depuis mars 2020 », « 2020 – Aujourd'hui » : poste en cours,
  borné à la date de référence de l'analyse (reproductible) ;
* une date isolée sans fin, ou un texte sans date : période non vérifiable.

Les périodes datées sont fusionnées (aucun mois compté deux fois). Les durées
explicitement déclarées sans période (« 48 mois ») sont signalées comme non
vérifiables : leur chevauchement éventuel ne pouvant pas être contrôlé, seule une borne
inférieure certaine est retenue (total = max(mois datés fusionnés, plus longue durée
non datée)), afin de ne jamais compter deux fois une même période.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date

from app.schemas.agent_outputs import ExperienceOut, ExtractedProfileOut

_MONTHS = {
    # français
    "janvier": 1,
    "janv": 1,
    "fevrier": 2,
    "fevr": 2,
    "fev": 2,
    "mars": 3,
    "avril": 4,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "juil": 7,
    "aout": 8,
    "septembre": 9,
    "sept": 9,
    "octobre": 10,
    "novembre": 11,
    "decembre": 12,
    # anglais
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
    # arabe (Maroc et Moyen-Orient)
    "يناير": 1,
    "فبراير": 2,
    "مارس": 3,
    "ابريل": 4,
    "أبريل": 4,
    "ماي": 5,
    "مايو": 5,
    "يونيو": 6,
    "يونيه": 6,
    "يوليوز": 7,
    "يوليو": 7,
    "غشت": 8,
    "اغسطس": 8,
    "أغسطس": 8,
    "شتنبر": 9,
    "سبتمبر": 9,
    "اكتوبر": 10,
    "أكتوبر": 10,
    "نونبر": 11,
    "نوفمبر": 11,
    "دجنبر": 12,
    "ديسمبر": 12,
}
_PRESENT = (
    r"pr[ée]sent|aujourd['’ ]?hui|[àa]\s+ce\s+jour|actuel(?:lement)?|en\s+cours|"
    r"current(?:ly)?|now|today|ongoing|to\s+date|حتى\s+الآن|الآن|حاليا"
)
_SINCE = re.compile(r"(?i)\b(?:depuis|since|from|d[èe]s)\b|منذ")
_MONTH_NAMES = "|".join(sorted((re.escape(k) for k in _MONTHS), key=len, reverse=True))
_DATE = re.compile(
    rf"(?P<present>(?<!\w)(?:{_PRESENT})(?!\w))"
    r"|(?P<iso>(?P<iy>(?:19|20)\d{2})[-/.](?P<im>0?[1-9]|1[0-2])(?:[-/.](?:[0-2]?\d|3[01]))?)(?!\d)"
    r"|(?P<dmy>(?:[0-2]?\d|3[01])[/.-](?P<dm>0?[1-9]|1[0-2])[/.-](?P<dy>(?:19|20)\d{2}))"
    r"|(?P<my>(?<!\d)(?P<mm>0?[1-9]|1[0-2])[/.-](?P<my_y>(?:19|20)\d{2}))"
    rf"|(?P<named>(?<!\w)(?P<mname>{_MONTH_NAMES})\.?\s*(?P<ny>(?:19|20)\d{{2}}))"
    r"|(?P<year>(?<!\d)(?:19|20)\d{2}(?!\d))",
    re.IGNORECASE,
)


def _fold(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


@dataclass(frozen=True)
class Period:
    start: int  # index de mois absolu (année * 12 + mois - 1), inclus
    end: int  # inclus
    precision: str  # « mois » ou « année »
    ongoing: bool

    @property
    def months(self) -> int:
        return self.end - self.start + 1


def _month_index(year: int, month: int) -> int:
    return year * 12 + month - 1


def _label(index: int) -> str:
    return f"{index % 12 + 1:02d}/{index // 12}"


def parse_period(text: str | None, as_of: date) -> Period | None:
    """Convertit une période textuelle en intervalle de mois, ou None si non vérifiable."""
    if not text or not text.strip():
        return None
    folded = _fold(text)
    points: list[tuple[str, int | None, int | None]] = []  # (kind, year, month)
    for match in _DATE.finditer(folded):
        if match.group("present"):
            points.append(("present", None, None))
        elif match.group("iso"):
            points.append(("month", int(match.group("iy")), int(match.group("im"))))
        elif match.group("dmy"):
            points.append(("month", int(match.group("dy")), int(match.group("dm"))))
        elif match.group("my"):
            points.append(("month", int(match.group("my_y")), int(match.group("mm"))))
        elif match.group("named"):
            month = _MONTHS.get(match.group("mname").casefold().rstrip("."))
            if month:
                points.append(("month", int(match.group("ny")), month))
        elif match.group("year"):
            points.append(("year", int(match.group("year")), None))
    dated = [p for p in points if p[0] != "present"]
    if not dated:
        return None
    first = dated[0]
    ongoing = any(p[0] == "present" for p in points[1:]) or (
        len(dated) == 1 and bool(_SINCE.search(folded))
    )
    as_of_index = _month_index(as_of.year, as_of.month)
    precision = "mois" if first[0] == "month" else "année"
    # Début : mois exact, ou décembre de l'année (hypothèse minimale certaine).
    start = _month_index(first[1], first[2] if first[0] == "month" else 12)
    if ongoing:
        end = as_of_index
    elif len(dated) >= 2:
        last = dated[1]
        if last[0] == "year":
            precision = "année"
            end = _month_index(last[1], 1)
        else:
            end = _month_index(last[1], last[2])
        if first[0] == "year" and last[0] == "year" and first[1] == last[1]:
            start = end = _month_index(first[1], 1)  # même année : 1 mois certain
    else:
        return None  # date isolée sans fin : durée inconnue
    end = min(end, as_of_index)
    if start > as_of_index or end < start:
        return None
    return Period(start=start, end=end, precision=precision, ongoing=ongoing)


@dataclass
class ExperienceSummary:
    months: int
    dated_months: int
    undated_months: int
    lines: list[str] = field(default_factory=list)
    has_unverified_period: bool = False
    year_precision: bool = False

    @property
    def years(self) -> float:
        return self.months / 12


def _period_from_dates(experience: ExperienceOut, as_of: date) -> Period | None:
    start = experience.start_date
    end = as_of if experience.is_current else experience.end_date
    if start is None or end is None or start > as_of:
        return None
    end = min(end, as_of)
    if end < start:
        return None
    return Period(
        _month_index(start.year, start.month),
        _month_index(end.year, end.month),
        "mois",
        experience.is_current,
    )


def summarize_experience(profile: ExtractedProfileOut, as_of: date) -> ExperienceSummary:
    """Total d'expérience reproductible (même profil + même date de référence = même total)."""
    periods: list[Period] = []
    undated: list[int] = []
    lines: list[str] = []
    unverified = year_precision = False
    for experience in profile.experiences:
        title = f"{experience.position} — {experience.employer}"
        period = parse_period(experience.period_text, as_of) or _period_from_dates(
            experience, as_of
        )
        if period is not None:
            periods.append(period)
            year_precision |= period.precision == "année"
            end_label = "en cours" if period.ongoing else _label(period.end)
            lines.append(
                f"{title} : {_label(period.start)} → {end_label} "
                f"({period.months} mois, précision {period.precision})"
            )
        elif experience.duration_months is not None:
            unverified = True
            undated.append(experience.duration_months)
            lines.append(
                f"{title} : durée déclarée {experience.duration_months} mois "
                "(période non datée, non vérifiable)"
            )
        else:
            unverified = True
            lines.append(f"{title} : période inconnue, non comptée")
    # Fusion des intervalles chevauchants ou contigus.
    merged: list[list[int]] = []
    for period in sorted(periods, key=lambda p: p.start):
        if merged and period.start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], period.end)
        else:
            merged.append([period.start, period.end])
    dated = sum(end - start + 1 for start, end in merged)
    longest_undated = max(undated, default=0)
    return ExperienceSummary(
        months=max(dated, longest_undated),
        dated_months=dated,
        undated_months=longest_undated,
        lines=lines,
        has_unverified_period=unverified,
        year_precision=year_precision,
    )


def period_appears_in(period_text: str, source_text: str) -> bool:
    """Vrai si la période citée par le LLM figure dans le CV (espaces et tirets ignorés)."""

    def compact(value: str) -> str:
        return re.sub(r"[\s\-–—/.,:→>]+", "", _fold(value))

    needle = compact(period_text)
    return bool(needle) and needle in compact(source_text)
