# Rapport technique : plateforme de recrutement Agentic AI (matching CV ↔ offre)

Mini-projet 2, module Intelligence Artificielle / Agentic AI.
Ce rapport décrit le projet **tel qu'il est implémenté dans ce dépôt**. Chaque affirmation
renvoie à un fichier ou à un test. Les éléments non réalisés ou non vérifiés sont signalés
explicitement dans les sections 14 et 15.

## 1. Analyse des besoins

Les recruteurs reçoivent beaucoup de candidatures et doivent lire les CV, vérifier les
justificatifs et comparer chaque profil aux exigences du poste. La plateforme automatise cette
préparation sans jamais décider à la place du recruteur.

| Acteur | Besoins |
|---|---|
| Administrateur (recruteur) | Gérer les offres, consulter les candidatures, **déclencher** le traitement IA, lire le rapport complet |
| Candidat | Consulter les offres, créer un compte, postuler avec CV, diplôme et CIN, suivre ses candidatures, lire les résultats qui lui sont destinés |
| Visiteur | Consulter et rechercher les offres publiées |
| Système Agentic AI | Exécuter le workflow des cinq agents après déclenchement par l'administrateur |

Exigences non fonctionnelles : sécurité (mots de passe hachés, contrôle d'accès par rôle,
validation des fichiers), protection des données sensibles (CIN, diplômes), traitement
asynchrone, fiabilité (statut d'erreur et relance), explicabilité du score, ergonomie.

## 2. Cahier des charges et traçabilité

| Exigence du cahier des charges | Implémentation | Preuve |
|---|---|---|
| Offres : brouillon, publication, modification, clôture | `app/api/admin_jobs.py` | `tests/test_admin_jobs.py`, `tests/test_robustness.py` |
| Site public : liste, recherche, détail | `app/api/public_jobs.py` | `tests/test_public_jobs.py` |
| Parcours de candidature (compte, profil, 3 documents, confirmation) | `app/api/applications.py`, `app/services/document_storage.py` | `tests/test_applications.py` |
| Statut « En attente de traitement » + 2 emails | `app/services/email_service.py` | `tests/test_email_service.py` |
| **Aucune analyse automatique** | `confirm_application` s'arrête à `PENDING` | `test_complete_application_is_pending_without_workflow` |
| Lancer le traitement (sélection multiple), relancer | `POST /admin/applications/process`, `/{id}/retry` | `tests/test_admin_process_http.py` |
| Cinq agents, sorties JSON validées, orchestrateur, logs | `app/agents/`, `app/orchestration/workflow.py` | `tests/test_workflow_integration.py` |
| Score pondéré et rapport explicable | `app/agents/matching.py`, `app/agents/report.py` | `tests/test_matching_agent.py` |
| Espace candidat : résultats limités | `app/api/candidate.py` | `tests/test_robustness.py`, `tests/test_candidate_space.py` |
| Statuts, erreur, relance | `app/services/application_state.py` | `tests/test_application_state.py`, `tests/test_workflow_integration.py` |
| Jeu de test : 2 offres, 5 candidatures, 1 incohérence | `app/demo_data.py`, `app/seed.py`, `data/fixtures/` | `test_seed_is_idempotent_and_creates_required_dataset` |

## 3. Diagramme de cas d'utilisation

```mermaid
flowchart LR
  V([Visiteur]) --> UC1(Consulter et rechercher les offres)
  C([Candidat]) --> UC1
  C --> UC2(Créer un compte / se connecter)
  C --> UC3(Compléter son profil)
  C --> UC4(Postuler : CV, diplôme, CIN)
  C --> UC5(Suivre ses candidatures et documents)
  C --> UC6(Consulter ses résultats limités)
  A([Administrateur]) --> UC7(Gérer les offres)
  A --> UC8(Consulter les candidatures)
  A --> UC9(Lancer ou relancer le traitement)
  A --> UC10(Consulter rapport complet, incohérences, logs)
  UC9 -. déclenche .-> S([Système Agentic AI])
  S --> UC11(Exécuter les 5 agents)
```

## 4. Diagramme de classes UML

```mermaid
classDiagram
  class User {
    +int id
    +str first_name
    +str last_name
    +str email
    +str password_hash
    +UserRole role
    +str phone
    +int session_version
  }
  class Job {
    +int id
    +str title
    +str description
    +str required_degree
    +int required_experience_years
    +list required_skills
    +list preferred_skills
    +list languages
    +JobStatus status
    +datetime updated_at
  }
  class Application {
    +int id
    +ApplicationStatus status
    +datetime applied_at
    +str error_message
  }
  class Document {
    +int id
    +DocumentType document_type
    +str stored_path
    +str mime_type
    +int size_bytes
  }
  class StructuredRequirements { +int id +json data }
  class ExtractedProfile { +int id +json data }
  class DocumentVerification { +int id +json data }
  class AnalysisResult {
    +float global_score
    +json score_details
    +list matching_skills
    +list missing_skills
    +list matching_certifications
    +list missing_certifications
    +str report
  }
  class WorkflowRun { +WorkflowStatus status +datetime started_at +datetime finished_at }
  class WorkflowStepLog { +str agent +WorkflowStatus status }
  class ApplicationWorkflow { +run(db, application_id) }
  class JobRequirementAgent { +run(JobRequirementInput) StructuredRequirementsOut }
  class CVExtractionAgent { +run(CVExtractionInput) ExtractedProfileOut }
  class DocumentVerificationAgent { +run(DocumentVerificationInput) DocumentVerificationOut }
  class MatchingAgent { +run(MatchingInput) MatchingOut }
  class ReportAgent { +run(ReportInput) ReportOut +candidate_view() CandidateResultView }
  class LLMClient { +generate_structured(prompt, input, schema) }

  User "1" --> "*" Application : dépose
  Job "1" --> "*" Application : reçoit
  Job "1" --> "0..1" StructuredRequirements
  Application "1" *-- "3" Document
  Application "1" --> "0..1" ExtractedProfile
  Application "1" --> "0..1" DocumentVerification
  Application "1" --> "0..1" AnalysisResult
  Application "1" --> "*" WorkflowRun
  WorkflowRun "1" *-- "*" WorkflowStepLog
  ApplicationWorkflow ..> JobRequirementAgent
  ApplicationWorkflow ..> CVExtractionAgent
  ApplicationWorkflow ..> DocumentVerificationAgent
  ApplicationWorkflow ..> MatchingAgent
  ApplicationWorkflow ..> ReportAgent
  JobRequirementAgent ..> LLMClient
  CVExtractionAgent ..> LLMClient
  DocumentVerificationAgent ..> LLMClient
  MatchingAgent ..> LLMClient
  ReportAgent ..> LLMClient
```

## 5. Modèle de données (MCD)

```mermaid
erDiagram
  USER ||--o{ APPLICATION : submits
  JOB ||--o{ APPLICATION : receives
  APPLICATION ||--o{ DOCUMENT : contains
  JOB ||--o| STRUCTURED_REQUIREMENTS : has
  APPLICATION ||--o| EXTRACTED_PROFILE : produces
  APPLICATION ||--o| DOCUMENT_VERIFICATION : produces
  APPLICATION ||--o| ANALYSIS_RESULT : produces
  APPLICATION ||--o{ WORKFLOW_RUN : executes
  WORKFLOW_RUN ||--o{ WORKFLOW_STEP_LOG : records
```

Clés et contraintes : voir `migrations/versions/`. Les sorties d'agents sont en colonnes JSON.
`structured_requirements.job_id` est unique (une ligne par offre). Le schéma est reproductible :
`alembic upgrade head` sur une base vierge, puis `alembic check` ne détecte aucune dérive
(vérifié, section 13).

## 6. Diagramme de séquence du workflow

```mermaid
sequenceDiagram
  actor Cand as Candidat
  actor Adm as Administrateur
  participant API as API FastAPI
  participant DB as PostgreSQL
  participant WF as ApplicationWorkflow
  participant LLM as Fournisseur LLM
  Cand->>API: Confirme la candidature + 3 documents
  API->>DB: Application = PENDING
  API-->>Cand: Email de confirmation
  API-->>Adm: Email de notification
  Note over API,WF: Aucune analyse n'est lancée
  Adm->>API: Sélectionne et clique « Lancer le traitement »
  API->>DB: Application = PROCESSING + WorkflowRun PENDING (même transaction)
  API-->>Adm: 303, retour immédiat (tâche de fond)
  par Agents 1 et 2 en parallèle
    WF->>LLM: Job Requirement Agent
    WF->>LLM: CV Extraction Agent
  end
  WF->>LLM: Document Verification Agent (dépend de 2)
  WF->>LLM: Matching Agent (dépend de 1, 2, 3)
  WF->>LLM: Report Agent (dépend de 1 à 4)
  WF->>DB: Résultats + logs ; Application = COMPLETED
  Note over WF,DB: En cas d'échec : ERROR + message, relance possible
```

## 7. Architecture technique

| Couche | Choix |
|---|---|
| Frontend | Templates Jinja2 rendus côté serveur (responsive) |
| Backend / API | Python 3.13, FastAPI |
| Base de données | PostgreSQL 16, SQLAlchemy 2, Alembic |
| Agents / orchestration | Orchestrateur développé en interne (`app/orchestration/workflow.py`) |
| LLM | Client HTTP Groq exclusif (`app/services/llm.py`), transport injectable pour les tests |
| Documents | pdfplumber, python-docx, OCR Tesseract ; chiffrement Fernet au repos et déchiffrement en mémoire |
| Tâches asynchrones | `BackgroundTasks` FastAPI, concurrence bornée pour les lots |
| Emails | SMTP via aiosmtplib |
| Authentification | Cookie de session signé, Argon2, CSRF |
| Déploiement | Docker / Docker Compose |

Choix du transport injectable : les tests exécutent les vrais agents et le vrai orchestrateur
avec un faux fournisseur, sans réseau et sans clé d'API.

## 8. Architecture des cinq agents

```mermaid
flowchart TB
  J[Offre] --> A1[1. Job Requirement Agent]
  CV[CV] --> A2[2. CV Extraction Agent]
  A2 --> A3[3. Document Verification Agent]
  D[Diplôme + CIN] --> A3
  A1 --> A4[4. Matching Agent]
  A2 --> A4
  A3 --> A4
  A1 --> A5[5. Report Agent]
  A2 --> A5
  A3 --> A5
  A4 --> A5
```

Principes : une responsabilité par agent, un prompt dédié (`app/agents/prompts/`), des
entrées et sorties Pydantic avec `extra="forbid"`, un orchestrateur qui suit l'état, journalise
chaque étape (`WorkflowStepLog`) et gère les erreurs.

## 9. Description des agents

| N° | Agent | Rôle | Particularités vérifiées par des tests |
|---|---|---|---|
| 1 | Job Requirement | Exigences de l'offre → JSON | Le diplôme est facultatif ; le LLM ne peut pas en inventer un (`test_job_requirement_agent.py`) |
| 2 | CV Extraction | CV PDF/DOCX → profil JSON | Texte du CV encadré comme **non fiable** ; aucun champ genre, âge ou photo dans le schéma |
| 3 | Document Verification | Extrait les faits académiques, compare CIN/diplôme/CV | Identités CIN et titulaire extraites localement ; seul le titre, l'établissement et l'année du diplôme sont envoyés au LLM ; comparaison déterministe |
| 4 | Matching | Évalue les critères, calcule le score | **Contrat de critères** : inclut les certifications obligatoires dans les 40 % du critère obligatoire ; preuve validée et score déterministe |
| 5 | Report | Rapport explicable | Reprend exactement les scores calculés ; refuse toute donnée sensible ; rappelle que la décision est humaine |

### Contrat de critères du Matching Agent

L'orchestrateur calcule la liste exacte des identifiants attendus à partir des exigences :
`degree` (si un diplôme est exigé), `required_skill:<x>`,
`required_certification:<x>`, `preferred_skill:<x>`, `language:<x>`. Cette liste est transmise au LLM dans `<criteres_attendus>`. La réponse est
rejetée si un identifiant manque, est inconnu ou en double. Une seule nouvelle tentative est
faite, avec le message d'erreur. Au-delà, l'agent échoue et la candidature passe en
`ERROR` : **un critère absent n'est plus jamais compté silencieusement comme un échec**.
Les critères d'expérience et de cohérence documentaire sont calculés par du code.

## 10. Prompts et schémas JSON

Les prompts complets sont dans [`annexes/PROMPTS.md`](annexes/PROMPTS.md) et les schémas JSON
des entrées et sorties dans [`annexes/SCHEMAS.md`](annexes/SCHEMAS.md). Ces deux fichiers sont
**générés depuis le code** par `scripts/generate_docs_annexes.py` pour ne pas diverger.

## 11. Méthode de calcul du score et justification des pondérations

Détail dans [`SCORING.md`](SCORING.md). Pondérations par défaut (celles du cahier des charges,
configurables par variables d'environnement, somme contrôlée à 100) :

| Critère | Poids | Justification |
|---|---:|---|
| Compétences et certifications obligatoires | 40 % | Condition d'éligibilité principale du poste |
| Expérience | 20 % | Mesurable et peu ambiguë (`min(années / exigées, 1)`) |
| Diplôme / formation | 15 % | Souvent substituable par l'expérience |
| Compétences souhaitées | 10 % | Atout, jamais bloquant |
| Langues | 5 % | Rarement discriminant |
| Cohérence des documents | 10 % | Signal de fiabilité du dossier, complété par une « revue humaine obligatoire » |

Un critère sans exigence (par exemple offre sans diplôme) est exclu et son poids est redistribué
proportionnellement. Pour une même entrée, le score est identique à chaque exécution
(`test_score_is_deterministic_and_reproducible`).

**Adaptation : plafonds liés aux justificatifs.** Avec un poids de 10 % seulement, la
cohérence documentaire ne suffit pas à pénaliser un dossier dont un justificatif contredit
l'identité du candidat. Deux règles déterministes complètent donc la pondération
(détail dans [`SCORING.md`](SCORING.md#plafonds-liés-aux-justificatifs-adaptation-de-la-pondération)) :

| Règle | Condition | Effet |
|---|---|---|
| Plafond global | Incohérence de gravité élevée sur l'identité CIN ou le titulaire du diplôme | Score global ≤ 40/100 |
| Diplôme non prouvé | Titulaire du diplôme contredit | Critère diplôme = 0 |
| Doute sur le diplôme | Intitulé, année ou titulaire partiellement contradictoires | Critère diplôme ≤ 50/100 |

*Justification :* quand l'identité est contredite, les compétences déclarées dans le CV ne
sont plus vérifiées. Le plafond garde le dossier sous la moyenne sans l'exclure, car une
erreur d'OCR ou un nom d'usage restent possibles, et la décision finale appartient au
recruteur. Le score avant plafond est conservé et affiché dans le rapport et le PDF.
Sur le jeu de démonstration, le dossier avec un diplôme au nom d'un tiers obtient
74/100 avant plafond et **40/100** après.

## 12. Sécurité et protection des données

Voir [`SECURITY.md`](SECURITY.md). Points vérifiés par des tests : isolation entre candidats,
rapport complet réservé à l'administrateur, CSRF stable entre onglets mais toujours exigé,
révocation de session à la déconnexion, cookies `HttpOnly`, `Secure` hors développement,
expiration de session, redaction locale avant appels Groq, absence de contenu CIN envoyé au LLM, chiffrement Fernet des pièces au repos et déchiffrement en mémoire.
Le jeu de démonstration est entièrement fictif (numéros `ZZ00000x`, mention « SPÉCIMEN FICTIF »). La redaction CV/diplôme reste heuristique et ne constitue pas une garantie d'anonymisation.

## 13. Tests réellement exécutés

> Mise à jour du 02/12/2026 : les résultats et limites des sections 13 à 15 ci-dessous
> correspondent à la validation précédente. La section 16 présente l'état du 02/12/2026.
> **La section 17 (validation du 19/12/2026) et la section 18 (captures d'écran) sont les
> plus récentes et prévalent en cas de divergence.**

Exécution du 29/11/2026 dans GitHub Actions (Ubuntu, Python 3.13, PostgreSQL 16), sur le commit `6b73ae2303d6a13abc30c0004a6c1d00a134c52f` :

| Vérification | Résultat |
|---|---|
| `pytest` (suite complète) | **162 réussis, 2 ignorés, 0 échec** sur le commit final de la PR #3 |
| Ignorés | `tests/test_real_llm_integration.py` et `tests/test_real_http_workflow.py` : appels à un vrai fournisseur facturables, opt-in (`RUN_REAL_LLM_TESTS=1`). **Ils ne comptent donc pas comme preuve.** |
| `ruff check .` et `ruff format --check .` | Sans erreur |
| `pip check` | Aucune dépendance cassée |
| Migrations Alembic | Testées dans la suite et tête Alembic vérifiée avec succès dans GitHub Actions |
| `python -m app.cli seed-demo` exécuté deux fois | 1re exécution : 6 utilisateurs, 2 offres, 5 candidatures, 15 documents ; 2e : 0 création |
| `docker build` | Image applicative construite avec succès dans GitHub Actions ; `docker compose up` non exécuté de bout en bout (section 14) |

Répartition (nombre de tests par fichier) : voir `pytest --collect-only -q`. Les tests couvrent aussi la redaction locale avant Groq, le chiffrement/déchiffrement Fernet, le nettoyage du cache benchmark et le scoring des certifications. Les fichiers ajoutés
pour la remise en conformité : `test_matching_agent.py` (17), `test_job_requirement_agent.py` (3),
`test_document_verification_agent.py` (10), `test_cv_extraction_and_report_agents.py` (10),
`test_workflow_integration.py` (17, dont parallélisme des agents 1 et 2, dépendances, erreur de
chaque agent, JSON invalide, timeout, relance, double exécution, récupération des orphelins, lot
parallèle borné), `test_robustness.py` (8), `test_admin_process_http.py` (6 : déclenchement et relance via HTTP, rôle, CSRF, LLM mal configuré sans statut bloqué).

## 14. Limites et éléments non vérifiés

- **Partiellement vérifié : Docker Compose.** L'image Docker est construite avec succès dans CI.
  Le lancement complet de la pile via `docker compose up`, son healthcheck HTTP et les volumes
  réels n'ont pas été exécutés dans cette validation. À faire localement : `docker compose up --build`,
  puis `curl http://localhost:8000/health`.
- **Non vérifié : vrai LLM.** Toute la suite utilise un transport simulé. La qualité réelle
  d'extraction et d'évaluation d'un modèle n'est pas mesurée. Lancer `RUN_REAL_LLM_TESTS=1`
  avec une clé pour l'obtenir.
- **Non vérifié : SMTP réel.** Les emails sont testés avec un serveur SMTP local de test.
- **Non vérifié : interface dans un navigateur.**
- Le traitement en arrière-plan n'est pas durable : un redémarrage interrompt les runs en cours.
  Ils sont ensuite récupérés en `ERROR` (relançables) quand l'administrateur ouvre la liste.
- Le simulateur de test lit des CV au format du jeu de démonstration : il valide la mécanique,
  pas la capacité d'un modèle à comprendre des CV libres.
- `app/services/benchmark.py` est un module d'évaluation locale (bonus). Un test protège
  désormais le cache contre la persistance du texte brut et de l'identité extraite ; la qualité
  des extractions sur un corpus annoté réel n'a pas encore été évaluée.
- Limitation de tentatives de connexion en mémoire (un seul processus).

## 15. Perspectives

File de tâches durable (Celery + Redis), reprise automatique des emails, évaluation sur un
corpus annoté avec un modèle réel, tests de navigateur automatisés (Playwright), export PDF
enrichi, tableau de bord par offre.

Pistes d'amélioration du matching : ne retenir comme nom du CV qu'une ligne
d'en-tête plausible (sinon identité « non vérifiable » plutôt que « contredite ») ; pondérer
l'expérience par sa pertinence pour le poste ; considérer la langue de rédaction du CV comme
une preuve partielle de maîtrise de cette langue.

## 16. Mise à jour finale (02/12/2026)

Les contrôles suivants ont été exécutés sur le worktree final :

| Vérification | Résultat |
|---|---|
| Suite pytest complète | **175 réussis, 2 ignorés, 0 échec** ; deux avertissements de dépréciation tiers |
| Ruff | `ruff check .` et `ruff format --check .` réussis ; 98 fichiers formatés |
| Dépendances | `pip check` : aucune dépendance cassée |
| Pylance | Aucun diagnostic de type ou de syntaxe sur les fichiers applicatifs modifiés ; avertissements informatifs de symboles ou fixtures inutilisés |
| Alembic | Tête `20261129_0007` ; `alembic check` ne détecte aucune opération en attente |
| Docker Compose | Image reconstruite ; PostgreSQL et app sains ; `/health` retourne `{"status":"ok"}` |
| Persistance | Après redémarrage séparé de PostgreSQL et de l'app : 8 utilisateurs, 2 offres, 7 candidatures, 21 documents et 21 fichiers ; empreintes SHA-256 inchangées |

Un échantillon OCR arabe synthétique exécuté dans le conteneur a permis de lire les libellés
arabes et `Amina`, mais Tesseract a lu `Benali` comme `Benall` et a partiellement mal lu la
ligne CIN. Une différence d'un seul token proche est donc désormais classée comme lecture OCR
incertaine, de faible gravité, avec revue manuelle obligatoire ; elle n'est pas présentée comme
une preuve de fraude. Cette règle n'est pas une calibration générale de la qualité OCR.

Aucune migration n'a été ajoutée : les données de période restent dans les champs JSON et les
anciens profils demeurent acceptés. La validation précédente décrit 11 appels Groq sur données
fictives ; aucun nouvel appel fournisseur n'a été effectué pendant cette complétion. Aucun
courriel externe n'a été envoyé. Les volumes du projet Docker isolé ont été conservés après
l'arrêt de la pile.

## 17. Validation du 19/12/2026 (pile Docker, LLM réel)

Cette validation lève les réserves de la section 14 sur Docker, le vrai LLM, le SMTP et le
navigateur.

| Vérification | Résultat |
|---|---|
| Suite pytest complète | **232 réussis, 4 ignorés** (tests opt-in vers un vrai LLM), 0 échec |
| Ruff, `pip check`, migrations | Sans erreur ; 8 migrations appliquées sur base vide |
| `docker compose up --build` | PostgreSQL 16 et application (Python 3.13, Tesseract `fra/eng/ara`) démarrés ; `/health` = `ok` |
| Scénario de bout en bout par HTTP (3 espaces) | **36/36** vérifications réussies |
| LLM réel (Gemini `gemini-2.5-flash`) | 8 candidatures analysées par les 5 agents, 0 erreur ; rapports rédigés par le LLM (aucun repli déterministe) |
| Agents 1 et 2 en parallèle | Même heure de départ à la milliseconde dans `workflow_step_logs` |
| Emails (SMTP de test local) | Confirmation au candidat et notification à l'administrateur reçues pour chaque candidature |
| OCR | CIN en PNG et diplôme en PDF image (sans couche texte) lus ; pièces jugées conformes |
| Incohérence volontaire | Titulaire du diplôme différent : détectée (gravité élevée), score 74 plafonné à 40, revue humaine |
| Erreur puis relance | Clé LLM invalide : statut « Erreur de traitement », relance par l'administrateur, puis « Analyse terminée » ; 6 transitions historisées |
| Chiffrement au repos | Fichiers du volume Docker préfixés `AGENTIC-DOC-ENC1` (Fernet) |
| Navigateur (Edge, Playwright) | 15 pages des 3 espaces, ordinateur et mobile, **aucune erreur JavaScript** (section 18) |

Corrections apportées lors de cette validation : libellé « Langues manquantes » de la page
de détail administrateur (il affichait les langues présentes), documentation des plafonds du
score (section 11 et `SCORING.md`). Toutes les vérifications utilisent les données fictives
de démonstration, conformément aux §9 et §14 de la fiche.

Limites observées avec le LLM réel :

- **Variabilité :** le même CV soumis deux fois à la même offre a obtenu 79 puis 90 malgré une
  température nulle (diplôme omis une fois par l'Agent 2 ; « SQL » jugé absent puis partiel par
  l'Agent 4). Le score reste une aide à la décision.
- **Robustesse de l'extraction :** un CV qui commence par un intitulé de poste plutôt que par
  un nom peut être lu comme une identité contredite ; l'expérience est comptée sans tenir
  compte du domaine ; une langue n'est pas déduite de la langue de rédaction du CV. Ce sont
  des pistes d'amélioration (section 15).

## 18. Captures d'écran

Captures réalisées le 19/12/2026 sur la pile Docker, avec les données fictives de
démonstration (`seed-demo`) et les analyses réelles de la section 17.

### Site public

**Accueil : offres publiées et recherche (§3.2)**

![Accueil : offres publiées et recherche (§3.2)](captures/01_public_accueil.png)

**Détail d'une offre et bouton « Postuler » (§3.2)**

![Détail d'une offre et bouton « Postuler » (§3.2)](captures/02_public_detail_offre.png)

**Connexion / création de compte (§3.2, étape 1)**

![Connexion / création de compte (§3.2, étape 1)](captures/03_connexion.png)

**Accueil sur mobile (§9, interfaces responsives)**

![Accueil sur mobile (§9, interfaces responsives)](captures/04_public_mobile.png)

### Espace administrateur

**Gestion des offres : brouillon, publication, clôture (§3.1)**

![Gestion des offres : brouillon, publication, clôture (§3.1)](captures/10_admin_offres.png)

**Candidatures, sélection multiple et « Lancer le traitement » (§3.1)**

![Candidatures, sélection multiple et « Lancer le traitement » (§3.1)](captures/11_admin_candidatures.png)

**Résultat détaillé du dossier avec incohérence volontaire : score plafonné, revue humaine, rapport, journal des agents (§3.1, §5)**

![Résultat détaillé du dossier avec incohérence volontaire : score plafonné, revue humaine, rapport, journal des agents (§3.1, §5)](captures/12_admin_detail_incoherence.png)

**Résultat détaillé d'un dossier cohérent (§3.1)**

![Résultat détaillé d'un dossier cohérent (§3.1)](captures/13_admin_detail_amina.png)

**Bonus : classement des candidats par score (§13)**

![Bonus : classement des candidats par score (§13)](captures/14_admin_classement.png)

**Bonus : tableau de bord statistique (§13)**

![Bonus : tableau de bord statistique (§13)](captures/15_admin_dashboard.png)

### Espace candidat

**Accueil de l'espace candidat (§3.3)**

![Accueil de l'espace candidat (§3.3)](captures/20_candidat_accueil.png)

**Candidatures et statuts (§3.3, §4)**

![Candidatures et statuts (§3.3, §4)](captures/21_candidat_candidatures.png)

**Documents déposés pour une candidature (§3.3)**

![Documents déposés pour une candidature (§3.3)](captures/22_candidat_detail.png)

**Résultats destinés au candidat, sans rapport détaillé ni incohérences (§3.3)**

![Résultats destinés au candidat, sans rapport détaillé ni incohérences (§3.3)](captures/23_candidat_resultat.png)

**Consultation et modification du profil (§3.3)**

![Consultation et modification du profil (§3.3)](captures/24_candidat_profil.png)
