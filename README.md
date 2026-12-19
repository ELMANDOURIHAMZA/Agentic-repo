# Agentic AI Recruitment Platform

Mini-projet universitaire indépendant « Mini-projet 2 Agentic AI ».

## Présentation

Cette application FastAPI propose un parcours de recrutement : offres
publiques, candidatures avec documents, espace candidat, espace administrateur,
cinq agents spécialisés et un orchestrateur traçable. Le score est une aide à
la décision ; la décision finale reste humaine.

## Fonctionnalités présentes

- authentification candidat/admin, sessions signées, Argon2 et CSRF ;
- création, publication et clôture d'offres par l'administrateur ;
- site public avec recherche d'offres ;
- candidatures avec CV, diplôme et CIN déposés par le candidat, validation de fichiers et
  téléchargement protégé ;
- notifications email SMTP configurables ;
- espace candidat et vue candidat limitée ;
- agents d'exigences, extraction CV, vérification documentaire, matching et
  rapport ;
- orchestrateur avec étapes, statuts, logs, relance et récupération des runs
  abandonnés ;
- espace admin des candidatures avec lancement explicite, polling et rapports ;
- import local de CV depuis une archive dataset, sans copie des données dans Git ;
- modification d'une offre brouillon ou publiée (pas clôturée) ;
- matching : certifications obligatoires évaluées dans la même pondération de 40 % que les compétences obligatoires ; les certifications acquises et manquantes sont affichées séparément ;
- expérience calculée par union des périodes datées, sans additionner deux emplois qui se chevauchent ; les périodes incomplètes restent signalées comme non vérifiables et ne reçoivent pas de dates inventées ;
- parcours de candidature adapté au rôle, destination conservée après connexion/inscription, étape de confirmation accessible avec ou sans JavaScript ;
- confidentialité LLM : CV expurgé localement des identités connues/coordonnées, identité CIN et titulaire du diplôme extraites localement ; le texte CIN n'est jamais transmis au LLM ;
- stockage : fichiers téléversés chiffrés avec Fernet sur disque, déchiffrés uniquement en mémoire pour traitement ou téléchargement autorisé ;
- bonus : classement des candidats par offre (`/admin/jobs/{id}/ranking`),
  tableau de bord statistique (`/admin/dashboard`), export PDF du rapport
  (`/admin/applications/{id}/report.pdf`), traitement par lot, évaluation avec
  vérité terrain, CV en français/anglais/arabe, aucune donnée de genre/âge/photo
  dans le schéma extrait ;
- règle « revue humaine obligatoire » : signalée si la conformité documentaire
  est < 70/100 ou si une incohérence est de gravité élevée ; ce signal ne modifie pas le
  score, mais une contradiction d'identité (CIN ou titulaire du diplôme) plafonne le score
  global à 40/100 (voir [docs/SCORING.md](docs/SCORING.md)) ;
- OCR Tesseract pour images et PDF scannés (`OCR_LANGUAGES=fra+eng+ara`,
  paquets `tesseract-ocr tesseract-ocr-fra tesseract-ocr-ara` ; l'image Docker les installe) ; dans les PDF mixtes, les pages scannées sans couche texte sont aussi OCRisées.

## Architecture

```text
Navigateur -> FastAPI/routes -> services -> SQLAlchemy/PostgreSQL
                                 |
                                 +-> orchestrateur -> agents -> LLM injecté
                                 +-> stockage protégé des documents
                                 +-> SMTP optionnel
```

Le détail des flux se trouve dans [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
et [docs/AGENTS.md](docs/AGENTS.md).

## Prérequis

- Python 3.13 exactement (contrainte de [.python-version](.python-version)) ;
- PostgreSQL 16, local ou via Docker ;
- Docker Desktop si la pile conteneurisée est utilisée.

## Installation locale

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Adapter `.env` avec des valeurs locales. Générer la clé de chiffrement puis
copier sa valeur dans `DOCUMENT_ENCRYPTION_KEY` :

```powershell
.\.venv\Scripts\python.exe -m app.cli generate-encryption-key
```

Conserver cette clé dans un gestionnaire sécurisé et faire une sauvegarde :
sans elle, les documents chiffrés sont irrécupérables. En dehors du développement,
`SECRET_KEY` et `POSTGRES_PASSWORD` doivent être remplacés ; l'application
refuse les valeurs d'exemple.

### Variables de configuration

| Variable | Rôle |
|---|---|
| `DATABASE_URL` | URL SQLAlchemy PostgreSQL |
| `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_PORT` | PostgreSQL Docker |
| `SECRET_KEY` | signature des sessions |
| `APP_ENV` | `development`, `test` ou autre environnement |
| `LLM_PROVIDER` | `groq` (par défaut) ou `gemini` |
| `GROQ_API_KEY`, `LLM_MODEL` | fournisseur Groq ; modèle par défaut `openai/gpt-oss-120b` (hébergé par Groq) |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | fournisseur Gemini ; modèle par défaut `gemini-2.5-flash` |
| `LLM_BASE_URL` | URL personnalisée facultative du fournisseur actif |
| `LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES` | limites d'appel |
| `WORKFLOW_STALE_TIMEOUT_SECONDS` | délai de récupération d'un run abandonné |
| `WORKFLOW_MAX_CONCURRENCY` | nombre maximal de candidatures traitées simultanément (1 à 8, défaut 2) |
| `SESSION_MAX_AGE_SECONDS` | durée de validité d'une session (défaut 8 h) |
| `SEED_PASSWORD` | mot de passe local des comptes fictifs créés par seed-demo (ne pas versionner) |
| `MATCHING_*_WEIGHT` | six pondérations du score, total 100 |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, `SMTP_STARTTLS` | notifications |
| `ADMIN_NOTIFICATION_EMAIL` | destinataire admin |
| `UPLOAD_DIR`, `MAX_UPLOAD_MB` | stockage et taille des fichiers |
| `DOCUMENT_ENCRYPTION_KEY` | clé Fernet locale pour chiffrer les fichiers téléversés (ne jamais versionner ni perdre) |
| `APP_PORT` | port publié par Docker |

`.env.example` ne contient aucun secret réel.

## Lancement local

```powershell
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m app.cli encrypt-existing-documents  # une fois pour convertir les anciens uploads
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Pages principales : `/`, `/login`, `/register`, `/admin/jobs`,
`/admin/applications` et `/candidate`.

Créer un administrateur :

```powershell
$env:ADMIN_EMAIL = "admin@example.test"
$env:ADMIN_PASSWORD = "Choisir-Un-Mot-De-Passe-Local!123"
.\.venv\Scripts\python.exe -m app.cli create-admin
```

## Lancement Docker

Configurer `.env`, puis :

```powershell
docker compose build
docker compose up -d
docker compose ps
curl http://127.0.0.1:8000/health
docker compose down
```

Le conteneur applicatif exécute `alembic upgrade head` avant Uvicorn. Le fichier
`.env` doit contenir `DOCUMENT_ENCRYPTION_KEY` avant le premier téléversement.
Les uploads chiffrés sont conservés dans le volume `recruitment_uploads`. La base
et ce volume ne sont pas supprimés par `docker compose down`.

## Données de démonstration fictives

Après l'installation et l'application des migrations, définir un mot de passe local
fort dans le fichier .env (variable SEED_PASSWORD), puis exécuter :

```powershell
.\.venv\Scripts\python.exe -m app.cli seed-demo
.\.venv\Scripts\python.exe -m app.cli generate-fixtures
```

Avec Docker :

```powershell
docker compose exec app python -m app.cli seed-demo
docker compose exec -e ADMIN_EMAIL=admin@example.test -e ADMIN_PASSWORD="Choisir-Un-Mot-De-Passe-Local!123" app python -m app.cli create-admin
```

Le seed idempotent crée 2 offres, 5 candidats, 5 candidatures en attente et
15 documents fictifs. Il ne lance aucun workflow IA. Les documents générés
sont explicitement fictifs ; ils sont enregistrés dans UPLOAD_DIR pour les
candidatures et dans data/fixtures/ pour les fichiers de démonstration.
Un dossier contient une incohérence volontaire entre l'identité du candidat
et le titulaire du diplôme. Les comptes et mots de passe sont définis localement ;
aucun mot de passe de démonstration n'est publié dans le dépôt.

## Données de livraison académique

La livraison académique n'embarque aucun CV, diplôme ou CIN réel. Les archives
personnelles et les offres externes sont conservées hors du workspace de
livraison. Les commandes d'import et de benchmark de données personnelles ne
font pas partie de l'interface CLI livrée.

## Règle de déclenchement IA

**Aucune analyse IA n'est exécutée sans clic explicite de l'administrateur sur
« Lancer le traitement » ou « Relancer ».** Une candidature confirmée par le
candidat reste `PENDING`. Une configuration LLM invalide est refusée avant le
passage à `PROCESSING`.

## Tests et qualité

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m alembic current
docker compose config
```

Les tests unitaires du transport LLM utilisent un faux serveur HTTP et ne
consomment aucun quota. Les tests marqués `integration` effectuent de vrais
appels au fournisseur actif uniquement lorsque `RUN_REAL_LLM_TESTS=1` et sa clé
(`GROQ_API_KEY` ou `GEMINI_API_KEY`) sont définis. Ils peuvent consommer du quota.
Ne jamais placer la clé dans Git ou dans les logs.

## Structure

```text
app/agents/       cinq agents et prompts
app/api/          routes publiques, candidat et admin
app/models/       modèles SQLAlchemy
app/orchestration workflow et récupération des runs
app/services/     stockage, lecture, emails et client LLM
app/services/llm.py client HTTP LLM réel (Groq ou Gemini)
migrations/       Alembic
scripts/          outils de maintenance non métier
tests/            tests unitaires, intégration et sécurité
docs/             architecture, sécurité, barème et plan de test
```

## Intégration LLM réelle (Groq ou Gemini)

Le projet appelle une API « chat/completions » compatible OpenAI avec sortie JSON. Deux fournisseurs sont pris en charge ; agents, prompts, schémas et contrôles sont identiques pour les deux :

- **Groq** (par défaut) : `LLM_PROVIDER=groq`, `GROQ_API_KEY`, modèle `LLM_MODEL` (par défaut `openai/gpt-oss-120b`, hébergé par Groq : le service OpenAI n'est pas appelé) ;
- **Gemini** : `LLM_PROVIDER=gemini`, `GEMINI_API_KEY`, modèle `GEMINI_MODEL` (par défaut `gemini-2.5-flash`), via le point d'accès compatible OpenAI de Google.

Les clés se placent dans le fichier `.env` local, jamais dans Git.

Les tests d'intégration sont opt-in et appellent directement le fournisseur actif :

```powershell
$env:RUN_REAL_LLM_TESTS="1"
$env:LLM_PROVIDER="groq"   # ou "gemini"
.\.venv\Scripts\python.exe -m pytest -m integration
```

Cette commande consomme le quota du compte du fournisseur. Les tests unitaires ne font
aucun appel réseau. Aucun CV réel n'est inclus dans le workspace de livraison.

## Limites connues

L'OCR dépend des langues Tesseract réellement installées. L'image Docker installe
`eng`, `fra` et `ara`, mais cela ne garantit pas la qualité de reconnaissance
arabe sur chaque scan. Les PDF sont OCRisés jusqu'aux cinq premières pages
scannées ; les périodes d'expérience sans dates complètes ne sont pas évaluées
comme des intervalles vérifiés.
L'ordre des scores peut varier avec un vrai LLM. La limitation de tentatives de connexion est en
mémoire. Les emails ne sont pas relancés automatiquement après un crash. La
recherche accent-insensible est en mémoire. Les preuves du matching doivent
être présentes dans le texte du profil (comparaison insensible à la casse et aux
accents). Aucun appel au LLM n'est effectué par les tests unitaires sans activation explicite des tests d'intégration.
Les langues sont comptées dans les éléments de compétences affichés ; les certifications obligatoires disposent de listes dédiées dans les résultats.
La redaction locale des informations personnelles est heuristique et doit être revue avant tout usage réel ; seules des pièces fictives sont prévues pour la démonstration.
