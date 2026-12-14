"""Aides d'affichage partagées par l'espace admin, le classement et l'export PDF."""

from typing import Any

CRITERION_LABELS = {
    "required_skills": "Compétences obligatoires (et certifications)",
    "experience": "Expérience",
    "degree": "Diplôme / formation",
    "preferred_skills": "Compétences souhaitées",
    "languages": "Langues",
    "documents": "Cohérence des documents",
}

SEVERITY_LABELS = {"low": "faible", "medium": "moyenne", "high": "élevée"}

# En dessous de ce niveau de conformité, un humain doit relire le dossier.
REVIEW_COMPLIANCE_THRESHOLD = 70.0


def criterion_label(name: str) -> str:
    return CRITERION_LABELS.get(name, name)


def severity_label(value: str) -> str:
    return SEVERITY_LABELS.get(value, value)


def format_score(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{float(value):.1f}"


def review_reasons(verification: dict[str, Any] | None) -> list[str]:
    """Raisons pour lesquelles une revue humaine est obligatoire (liste vide sinon).

    Le score reste inchangé (pondération de la fiche) : cette règle empêche seulement
    qu'un dossier à incohérence grave soit retenu sur la seule foi de son rang.
    """
    if not verification:
        return []
    reasons: list[str] = []
    compliance = verification.get("compliance_level")
    if isinstance(compliance, int | float) and compliance < REVIEW_COMPLIANCE_THRESHOLD:
        reasons.append(f"Conformité documentaire faible ({float(compliance):.0f}/100).")
    inconsistencies = verification.get("inconsistencies", [])
    if any(isinstance(item, dict) and item.get("kind") == "unreadable" for item in inconsistencies):
        reasons.append("Lecture documentaire incertaine : vérification manuelle requise.")
    if any(
        isinstance(item, dict) and item.get("kind") == "missing_document"
        for item in inconsistencies
    ):
        reasons.append("Justificatif manquant : vérification manuelle requise.")
    high = [
        item
        for item in inconsistencies
        if isinstance(item, dict) and item.get("severity") == "high"
    ]
    if high:
        fields = ", ".join(sorted({str(item.get("field", "?")) for item in high}))
        reasons.append(f"Incohérence de gravité élevée entre les documents ({fields}).")
    return reasons


def all_review_reasons(
    verification: dict[str, Any] | None, breakdown: dict[str, Any] | None
) -> list[str]:
    """Raisons documentaires + raisons issues du matching (plafond, non vérifiable)."""
    matching = (breakdown or {}).get("review_reasons") or []
    return list(dict.fromkeys([*review_reasons(verification), *map(str, matching)]))
