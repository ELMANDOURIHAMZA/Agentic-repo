# Calcul du score

Les poids par défaut sont : compétences et certifications obligatoires 40 %,
expérience 20 %, diplôme 15 %, compétences souhaitées 10 %, langues 5 %,
cohérence documentaire 10 %. La configuration vérifie que la somme vaut 100.

Pour les critères sémantiques, `match = 1`, `partiel = 0,5`, `absent = 0`.
Le score d'une catégorie est la moyenne des critères évalués. Le critère
« compétences et certifications obligatoires » calcule une moyenne commune
des compétences obligatoires et des certifications requises : une certification
obligatoire absente diminue donc le même compartiment de 40 %. Les certifications
correspondantes et manquantes sont conservées et affichées séparément.

L'expérience vaut `min(mois candidat / (12 × années exigées), 1)`. Les périodes
complètes sont calculées au mois civil inclusif et réunies par union : un même
mois couvert par deux expériences n'est compté qu'une fois. Une expérience en
cours est prolongée jusqu'à la date d'évaluation. Les dates de fin futures sont
plafonnées à cette date.

Les profils historiques contenant uniquement `duration_months` restent lisibles.
Lorsque les dates sont incomplètes ou absentes, la durée totale est signalée
comme non vérifiable ; au plus la plus longue durée explicitement déclarée est
retenue comme borne prudente, jamais la somme de périodes dont le chevauchement
est inconnu. L'extracteur ne complète pas une année ou un mois par une date
inventée. La conformité documentaire est ramenée sur 100 puis convertie en
ratio. Le score final est borné à 0–100 et arrondi à une décimale.

Une catégorie sans exigence est exclue du dénominateur puis son poids est
redistribué proportionnellement entre les catégories ayant une exigence. Elle
ne vaut donc ni zéro ni 100 par défaut.

Le diplôme est facultatif : lorsque l'offre ne précise aucun diplôme requis,
l'Agent 1 conserve le champ `required_degree` vide et le Matching Agent exclut
le critère `degree` du calcul. Son poids est alors redistribué entre les
critères actifs ; l'absence d'un diplôme exigé ne pénalise donc pas le candidat.

Le score ne décide jamais d'une embauche ou d'un rejet.

## Plafonds liés aux justificatifs (adaptation de la pondération)

Avec la pondération indicative seule, la cohérence documentaire ne pèse que 10 % :
un candidat dont le diplôme appartient à une autre personne obtiendrait encore un
score élevé grâce aux compétences qu'il déclare dans son CV. Le projet ajoute donc
deux plafonds déterministes (constantes de `app/agents/matching.py`), appliqués
après le calcul pondéré.

| Plafond | Condition | Effet |
|---|---|---|
| `IDENTITY_CONTRADICTION_CAP = 40` | Incohérence de gravité **élevée** de type `identity` (CIN ↔ CV) ou `diploma_holder` (titulaire du diplôme ↔ candidat) | **Score global** ramené à 40/100 au maximum |
| Diplôme non retenu | Titulaire du diplôme contredit (gravité élevée) | Critère **diplôme** = 0 : le diplôme déclaré n'est pas prouvé |
| `DEGREE_DOUBT_CAP = 50` | Incohérence de gravité moyenne ou élevée sur l'intitulé, l'année ou un titulaire partiellement concordant | Critère **diplôme** ramené à 50/100 au maximum |

**Pourquoi :** quand un justificatif contredit l'identité du candidat, rien de ce
que le CV déclare n'est vérifié, et un score élevé tromperait le recruteur. Le
plafond de 40 maintient le dossier sous la moyenne sans le mettre à zéro, car une
contradiction peut aussi venir d'une erreur d'OCR ou d'un nom d'usage. La
décision reste humaine.

**Traçabilité :** le résultat conserve le score avant plafond (`uncapped_score`)
et le plafond appliqué (`score_cap`) dans `analysis_results.skill_breakdown`.
Le rapport rédigé et l'export PDF affichent « Score plafonné à 40/100 (avant
plafond : …) ».

Exemple du jeu de démonstration (dossier « Karim A. », diplôme au nom d'un
tiers) : compétences obligatoires 40 + expérience 20 + diplôme 0 + souhaitées 5
+ langues 5 + documents 4 = **74**, plafonné à **40**.

Les incohérences de gravité faible ou moyenne (information absente, année
divergente…) ne déclenchent pas le plafond global. Elles réduisent seulement le
critère « cohérence des documents » selon le barème ci-dessous.

## Revue humaine obligatoire

Le poids de 10 % de la cohérence documentaire peut laisser un score élevé à un
dossier incohérent. En plus des plafonds ci-dessus, l'interface signale
« Revue humaine obligatoire » quand la conformité est inférieure à 70/100 ou
qu'une incohérence est de gravité élevée (détail admin, classement, tableau de
bord, PDF). Ce signal ne modifie pas le score à lui seul.

## Contrat de critères du Matching Agent

Le LLM n'évalue que les critères sémantiques. Leur liste exacte est calculée par
`expected_criteria_ids` : `degree` (si un diplôme est exigé),
`required_skill:<x>`, `required_certification:<x>`,
`preferred_skill:<x>`, `language:<x>`. Elle est transmise dans
`<criteres_attendus>`. Une réponse avec un critère manquant, inconnu ou en double
est rejetée (une nouvelle tentative, puis erreur de l'agent) : un critère absent
n'est jamais compté comme un échec. Une preuve qui ne figure pas textuellement dans le profil ramène le verdict à
« absent ». Une justification peut paraphraser, mais une preuve ne le peut pas :
le LLM doit fournir un extrait exact séparément.

## Barème de conformité documentaire

Les champs d'identité CIN et diplôme sont extraits localement à partir du texte
OCR / texte des pièces. Seuls les faits académiques non identifiants du diplôme
(intitulé, établissement, année) sont transmis au LLM ; le texte de la CIN n'est
jamais transmis à Groq. Les comparaisons nominatives sont déterministes.

Départ à 100 :

| Anomalie | Pénalité |
|---|---|
| Document illisible ou vide | −50 par document |
| Information absente ou non lisible (jamais une fraude) | −10 |
| Prénom ou nom CIN ↔ CV, titulaire du diplôme ↔ candidat : correspondance partielle | −30 |
| Idem, sans correspondance | −50 |
| Intitulé du diplôme ↔ CV : partiel / aucun mot en commun | −10 / −20 |
| Année du diplôme divergente (< 5 ans / ≥ 5 ans) | −20 / −35 |

Le niveau est borné à 0 et utilisé tel quel par le matching. Chaque anomalie porte
un type (`identity`, `diploma_holder`, `diploma_title`, `year`, `institution`,
`missing`, `unreadable`) et une explication.
