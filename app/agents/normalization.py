"""Normalisation partagée des compétences, langues et textes multilingues (FR/EN/AR).

Ces fonctions sont déterministes : elles servent à vérifier les sorties des LLM
(pertinence d'une preuve, compétence inventée dans un rapport, exigence absente
de l'offre) sans dépendre du modèle.
"""

import re
import unicodedata

_ALIASES = {
    "js": "JavaScript",
    "javascript": "JavaScript",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
}

# Variantes acceptées comme preuve d'une même compétence ou langue (clé et valeurs normalisées).
_SYNONYMS: dict[str, set[str]] = {
    "postgresql": {"postgresql", "postgres", "psql"},
    "javascript": {"javascript", "js", "ecmascript"},
    "typescript": {"typescript", "ts"},
    "power bi": {"power bi", "powerbi"},
    "machine learning": {"machine learning", "apprentissage automatique", "ml"},
    "deep learning": {"deep learning", "apprentissage profond"},
    "intelligence artificielle": {"intelligence artificielle", "artificial intelligence", "ia"},
    "kubernetes": {"kubernetes", "k8s"},
    "ci cd": {"ci cd", "ci", "integration continue", "continuous integration"},
    "excel": {"excel", "microsoft excel", "ms excel"},
    "word": {"word", "microsoft word", "ms word"},
    "francais": {"francais", "french", "الفرنسية", "langue francaise"},
    "anglais": {"anglais", "english", "الانجليزية", "الانكليزية", "langue anglaise"},
    "arabe": {"arabe", "arabic", "العربيه", "العربية", "langue arabe"},
    "espagnol": {"espagnol", "spanish", "الاسبانية"},
    "allemand": {"allemand", "german", "الالمانية"},
    "amazigh": {"amazigh", "tamazight", "berbere"},
}

# Termes génériques satisfaits par une forme plus spécifique (relation asymétrique :
# « PostgreSQL » prouve « SQL », mais « MySQL » ne prouve pas « PostgreSQL »).
_GENERALIZATIONS: dict[str, set[str]] = {
    "sql": {
        "postgresql",
        "postgres",
        "mysql",
        "sql server",
        "oracle",
        "sqlite",
        "t sql",
        "mariadb",
    },
    "bases de donnees": {"sql", "postgresql", "mysql", "mongodb", "oracle", "sqlite"},
    "cloud": {"aws", "azure", "gcp", "google cloud"},
}

# Lexique (non exhaustif) de compétences techniques : sert à repérer, dans un texte
# rédigé par le LLM, une compétence citée qui n'existe pas dans le profil extrait.
TECH_TERMS = {
    "python",
    "java",
    "javascript",
    "typescript",
    "c++",
    "c#",
    "php",
    "ruby",
    "golang",
    "rust",
    "kotlin",
    "swift",
    "scala",
    "matlab",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "redis",
    "elasticsearch",
    "oracle",
    "sqlite",
    "cassandra",
    "docker",
    "kubernetes",
    "terraform",
    "ansible",
    "jenkins",
    "gitlab",
    "github",
    "git",
    "aws",
    "azure",
    "gcp",
    "linux",
    "fastapi",
    "django",
    "flask",
    "spring",
    "spring boot",
    "react",
    "angular",
    "vue",
    "vue.js",
    "node.js",
    "nodejs",
    "express",
    "graphql",
    "kafka",
    "rabbitmq",
    "spark",
    "hadoop",
    "airflow",
    "pandas",
    "numpy",
    "scikit-learn",
    "tensorflow",
    "pytorch",
    "keras",
    "power bi",
    "tableau",
    "excel",
    "langchain",
    "langgraph",
    "selenium",
    "celery",
    "nginx",
    "html",
    "css",
    "sass",
    "figma",
    "jira",
    "sap",
    "salesforce",
    "hibernate",
    ".net",
    "asp.net",
    "laravel",
    "symfony",
    "flutter",
    "android",
    "ios",
    "devops",
    "mlops",
    "microservices",
    "rest",
    "soap",
}

_ARABIC_FOLD = str.maketrans(
    {"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه", "ـ": None}
)


def fold(value: str) -> str:
    """Minuscules, sans accents ni ponctuation superflue ; l'arabe est conservé et unifié."""
    decomposed = unicodedata.normalize("NFKD", value)
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    plain = plain.translate(_ARABIC_FOLD).casefold()
    return re.sub(r"\s+", " ", re.sub(r"[^\w+#.]+|_", " ", plain)).strip(" .")


def contains_term(text: str, term: str) -> bool:
    """Vrai si ``term`` apparaît comme mot ou groupe de mots entier dans ``text`` (normalisés)."""
    needle = fold(term)
    if not needle:
        return False
    return re.search(rf"(?<![\w+#]){re.escape(needle)}(?![\w+#])", fold(text)) is not None


def variants(term: str) -> set[str]:
    """Formes acceptées pour un terme : lui-même et ses synonymes connus."""
    key = fold(term)
    found = {key}
    for canonical, values in _SYNONYMS.items():
        if key == canonical or key in values:
            found |= values | {canonical}
    found |= _GENERALIZATIONS.get(key, set())
    return {value for value in found if value}


def mentions(text: str, term: str) -> bool:
    """Vrai si le texte cite le terme ou l'un de ses synonymes connus."""
    return any(contains_term(text, variant) for variant in variants(term))


def normalize_skills(skills: list[str]) -> list[str]:
    """Normalise la casse et les synonymes sans fusionner les autres termes."""
    result: list[str] = []
    seen: set[str] = set()
    for skill in skills:
        cleaned = " ".join(skill.strip().split())
        if not cleaned:
            continue
        canonical = _ALIASES.get(cleaned.casefold(), cleaned)
        key = canonical.casefold()
        if key not in seen:
            seen.add(key)
            result.append(canonical)
    return result
