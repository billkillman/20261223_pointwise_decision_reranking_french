# Un score pointwise oui/non d'un petit LLM sans fine-tuning rivalise-t-il avec un cross-encodeur multilingue pour reranker en français ?

> **En bref.** Un petit LLM utilisé en oui/non reste nettement derrière le cross-encodeur multilingue en français, tout en battant BM25. Le résultat vaut pour ce modèle et ce prompt, avec un premier étage qui limite fortement les scores. nDCG@10 : 17,9 [13,7 ; 22,1] pour LLM oui/non pointwise, contre 29,4 [23,6 ; 35,1] pour Cross-encodeur (bge-reranker-v2-m3) (150 exemples de test, échelle complète).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Dans un moteur de recherche en français, un petit modèle de langage généraliste peut-il remettre les bons passages en tête aussi bien qu'un modèle spécialisé dans cette tâche ? Le petit modèle de langage (Qwen3) n'écrit pas de réponse : on lui demande seulement si un passage répond à la question, et la probabilité qu'il réponde « oui » sert de note. On compare cette méthode, sur les mêmes candidats, à un cross-encodeur multilingue dédié et à la seule recherche par mots-clés (BM25). Si le modèle de langage reste à moins de 2 points du cross-encodeur et gagne au moins 5 points sur BM25, il devient une option crédible derrière un service de LLM existant ; sinon, le cross-encodeur reste le choix par défaut.

**Hypothèse testée.** Le score pointwise oui/non de Qwen3-1.7B en zero-shot reste à moins de 2 points de nDCG@10 du cross-encodeur BAAI/bge-reranker-v2-m3 sur 150 requêtes françaises, et gagne au moins 5 points sur BM25 seul.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | Cross-encodeur multilingue bge-reranker-v2-m3 | Décision typée pointwise par petit LLM |
| **Principe** | Cross-encodeur dédié qui note chaque couple requête-passage ; BM25 seul sert de plancher. | Le LLM reçoit la requête et un passage, la réponse est restreinte à {oui, non} et la probabilité de oui, tirée des logits, sert de score. |
| **Mise en œuvre** | sentence-transformers CrossEncoder, BAAI/bge-reranker-v2-m3, passages tronqués à 256 tokens ; candidats par BM25 maison (CountVectorizer scikit-learn). | transformers AutoModelForCausalLM, Qwen/Qwen3-1.7B en bfloat16/float16, gabarit de chat en français sans réflexion, softmax des logits des tokens « yes » et « no » au dernier pas, passages tronqués à 256 tokens, aucun fine-tuning. |
| **Modèles** | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | [`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>mteb/MIRACLRetrievalHardNegatives"] --> S["Même découpage<br/>150 exemples de test"]
    S --> R["Référence<br/>Cross-encodeur multilingue bge-reranker-v2-m3"]
    S --> N["Nouvelle approche<br/>Décision typée pointwise par petit LLM"]
    R --> M["Mêmes métriques<br/>nDCG@10, MRR@10, Rappel@30 des candidats, Gain apparié de nDCG@10 sur…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`mteb/MIRACLRetrievalHardNegatives`](https://huggingface.co/datasets/mteb/MIRACLRetrievalHardNegatives) (configuration `fr-queries`), évaluation sur le découpage `dev` (150 exemples). Recherche française avec jugements humains et passages difficiles ; protocole de reranking classique en nDCG@10.
- **Écarts avec des données réelles** : Wikipédia, requêtes naturelles non bruitées, 343 requêtes (150 utilisées), pas de domaine financier ni de requêtes de raisonnement.
- **Déroulé** : Le jeu public est MIRACL en français, version avec négatifs difficiles (mteb/MIRACLRetrievalHardNegatives, split dev), chargé en trois volets : requêtes, corpus et jugements. On garde les 150 premières requêtes qui ont au moins un passage pertinent jugé. BM25 (minuscules, sans accents, k1 = 1,2, b = 0,75) ramène ensuite les 30 meilleurs candidats de tout le corpus. Les passages sont coupés à 256 jetons, une seule fois, et le même texte est donné aux deux rerankers. Trois systèmes classent les mêmes candidats : BM25 seul, le cross-encodeur bge-reranker-v2-m3 et Qwen3-1.7B en oui/non zero-shot (probabilité de « yes » tirée des logits). On calcule par requête nDCG@10 (métrique principale), MRR@10 et rappel@30, avec des intervalles de bootstrap à 95 % et des écarts appariés. Le temps pour 1 000 paires est aussi mesuré, et le verdict suit des règles fixées d'avance (éligibilité, seuils de −2 et de +5 points).
- **Deux échelles, un seul code** : l'échelle réduite (100 exemples, CPU, 4 min) valide la mécanique ; l'échelle complète (GPU T4 (Google Colab), 10 min) donne les résultats.

![À gauche, longueur des passages pertinents](figures/public_overview.png)

*À gauche, longueur des passages pertinents (vert) et des autres : des courbes proches signifient que la longueur ne trahit pas la pertinence. À droite, nombre de passages pertinents jugés par requête.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| nDCG@10 ★ | Qualité du classement des 10 premiers passages, qui compte davantage les passages pertinents placés en tête (0 à 100). | plus haut |
| MRR@10 | Inverse du rang du premier passage pertinent dans les 10 premiers : 100 s'il est en tête, 0 s'il n'y figure pas. | plus haut |
| Rappel@30 des candidats | Part des passages pertinents présents parmi les candidats BM25 ; identique pour les trois systèmes, c'est le plafond atteignable. | plus haut |
| Gain apparié de nDCG@10 sur BM25 | Moyenne, requête par requête, du nDCG@10 du reranker moins celui de BM25 seul (vaut None pour BM25). | plus haut |
| Temps pour 1 000 paires | Temps de calcul pour noter 1 000 couples requête-passage, en secondes (vaut None pour BM25 seul). | plus bas |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | nDCG@10 ★ ↑ | MRR@10 ↑ | Rappel@30 des candidats ↑ | Gain apparié de nDCG@10 sur BM25 ↑ | Temps pour 1 000 paires ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|
| BM25 seul (plancher) (référence) | 11,8 [8,59 ; 15,5] | 12,9 [8,9 ; 17,5] | 30,6 [25,2 ; 37] | — | — | 6,97 |
| Cross-encodeur (bge-reranker-v2-m3) (référence) | **29,4 [23,6 ; 35,1]** | **39,6 [32 ; 46,8]** | 30,6 [25,2 ; 37] | 17,6 [13,2 ; 21,9] | 43,3 | 1,43e+03 |
| LLM oui/non pointwise (nouvelle approche) | 17,9 [13,7 ; 22,1] | 20,4 [15,2 ; 25,7] | 30,6 [25,2 ; 37] | 6,13 [2,17 ; 9,88] | 55,6 | 1,68e+03 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 150 exemples de test.*

![À gauche, nDCG@10 par requête](figures/per_query_and_length.png)

*À gauche, nDCG@10 par requête : les points au-dessus de la diagonale sont les requêtes où le LLM oui/non fait mieux que le cross-encodeur. À droite, nDCG@10 moyen des trois systèmes selon la longueur de la requête.*

![Distribution des scores des candidats pertinents](figures/score_separation.png)

*Distribution des scores des candidats pertinents (couleur pleine) et non pertinents (gris), pour chaque reranker. Moins les deux histogrammes se recouvrent, mieux le reranker distingue les bons passages.*

**Lecture** (confiance elevee). À l'échelle complète (150 requêtes françaises, 30 candidats BM25, GPU T4), le cross-encodeur bge-reranker-v2-m3 obtient 29,4 de nDCG@10 contre 17,9 pour Qwen3-1.7B en oui/non et 11,8 pour BM25 seul. L'écart apparié LLM − cross-encodeur est de −11,4 points, intervalle [−15,2 ; −8,1] : l'hypothèse d'un écart inférieur à 2 points est clairement rejetée. Le gain du LLM sur BM25 (+6,1, intervalle [2,2 ; 9,9]) est positif mais n'atteint pas le seuil de 5 points de façon concluante. Les résultats de la source (en anglais, modèle de décision hébergé) ne sont pas comparables ; le cross-encodeur reste le choix par défaut pour le français, et rien ne dit que cela vaille pour d'autres modèles de décision.

## Ce qu'il faut retenir

**Réserves**

- Les niveaux absolus de nDCG@10 sont bas parce que le premier étage rate environ 70 % des passages pertinents. Le classement des systèmes est solide, mais le gain exact du LLM sur BM25 est imprécis.
- Ce résultat ne dit rien sur la qualité de Jev ni d'un modèle de décision plus grand. Il montre seulement qu'un LLM de 1,7 Md de paramètres, utilisé tel quel en oui/non, est nettement moins bon qu'un cross-encodeur en français.

**Limites**

- Les données sont des pages Wikipédia avec des requêtes naturelles propres : elles ne représentent ni les requêtes courtes et bruitées réelles ni le vocabulaire des services financiers.
- Avec 150 requêtes, l'intervalle de confiance de l'écart apparié peut rester plus large que le seuil de 2 points, et le verdict sera alors « non concluant ».
- Couper les passages à 256 jetons peut retirer la phrase qui contient la réponse ; la part de passages coupés est affichée, mais pas corrigée.
- Le gabarit de consigne et les jetons yes/no n'ont pas été réglés : un autre gabarit pourrait changer le résultat du LLM.
- Les jugements MIRACL sont incomplets : un passage pertinent non jugé compte comme non pertinent, ce qui peut pénaliser l'un ou l'autre reranker.

**Pistes d'amélioration**

- Les temps (autour de 43 s contre 56 s pour 1 000 paires) sont du même ordre de grandeur ; il ne faut pas en tirer un avantage de vitesse net pour l'une des approches.
- Seuls les chiffres de l'échelle complète comptent ; ceux de l'échelle réduite servent à vérifier que le code tourne.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés ; GPU T4 (Google Colab), 10 min). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `query` | string | Requête utilisateur réelle, anonymisée |
| `passage_id` | string | Identifiant du passage ou document candidat |
| `passage_text` | string | Texte du passage |
| `relevance` | int | Jugement de pertinence (0 ou 1, ou gradué) |

Volume conseillé : 300 à 500 requêtes avec au moins un passage pertinent jugé, corpus de 10 000 passages ou plus.

**Conditions pour que la comparaison soit concluante**

- Au moins 300 requêtes avec jugements pour détecter 1 point de nDCG@10.
- Jugements par des experts métier, double annotation sur 15 % des requêtes.
- Inclure des requêtes courtes et bruitées réelles, pas seulement reformulées.
- Corpus d'au moins 10 000 passages avec versions à jour des documents.
- Découpage des requêtes par période, sans chevauchement avec un éventuel réglage.
- Anonymiser les requêtes et retirer les documents confidentiels hors périmètre.

**Constituer l'extraction.** Extraire les requêtes de la base de connaissances ou du moteur de recherche interne avec le passage consulté ou validé, ajouter des passages candidats issus du premier étage, faire juger un échantillon par des experts, puis fixer les requêtes de test.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `LLMAAS_BASE_URL, LLMAAS_MODEL` | service LLM interne à la convention OpenAI (URL en `/v1`, nom du modèle) |
| `LLMAAS_API_KEY ou LLMAAS_API_KEY_FILE` | clé du service, par variable ou par fichier de secret monté |
| `<SERVICE>_HEADERS` | (facultatif) en-têtes HTTP exigés par la passerelle, objet JSON |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : nDCG@10, taux de requêtes dont la réponse utile figure dans le top 3, latence par requête.

**Garde-fous.** Service interne de LLM seulement, aucune donnée client hors périmètre ; vérifier que les logprobs sont exposés par le service. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle complète) : métriques, intervalles, latences, versions et machine |
| `results/results_reduced_scale.json` | résultats de l'échelle réduite (validation de la mécanique, CPU) |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [JevRerank: Typed Decision Models as Reranking Agents in Information Retrieval](https://arxiv.org/abs/2612.33328)
- [Looking Is Not Using: Training-Free LLM Reranking via OV-Circuit Attribution](https://arxiv.org/abs/2612.34997)
- [You probably want to train your own decision model](https://www.gradiated.com/library/train-your-own-decision-model/)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [mteb/AlloprofReranking](https://huggingface.co/datasets/mteb/AlloprofReranking) | Hugging Face, libre | 2 316 requêtes avec listes préfabriquées de 12 candidats. | Licence NC, tâche trop facile. |
| [vidore/vidore_v3_finance_fr](https://huggingface.co/datasets/vidore/vidore_v3_finance_fr) | Hugging Face, libre | 1 920 questions financières françaises. | Pages longues et tableaux, hors budget CPU. |
| [mteb/BrightRetrieval](https://huggingface.co/datasets/mteb/BrightRetrieval) | Hugging Face, libre | Requêtes de raisonnement, anglais. | Anglais seulement, hors question du français. |
| [lyon-nlp/mteb-fr-retrieval-syntec-s2p](https://huggingface.co/datasets/lyon-nlp/mteb-fr-retrieval-syntec-s2p) | Hugging Face, libre | Questions sur un texte réglementaire. | Corpus minuscule, licence absente. |
| [mteb/BSARDRetrieval](https://huggingface.co/datasets/mteb/BSARDRetrieval) | Hugging Face, libre | 222 questions juridiques belges. | Licence NC, peu de requêtes. |

**Licences**

- Jeu de données `mteb/MIRACLRetrievalHardNegatives` : cc-by-sa-4.0
- `BAAI/bge-reranker-v2-m3` : apache-2.0
- `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` : apache-2.0
- `Qwen/Qwen3-1.7B` : apache-2.0
- `Qwen/Qwen3-0.6B` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **BM25** | Méthode classique de recherche par mots-clés, qui note un passage selon les mots de la requête qu'il contient et la rareté de ces mots. |
| **Reranker** | Second étage d'un moteur de recherche : il réordonne une courte liste de candidats pour placer les plus utiles en tête. |
| **Cross-encodeur** | Modèle qui lit la requête et le passage ensemble et rend directement une note de pertinence ; il est entraîné pour cette seule tâche. |
| **Logits** | Scores bruts qu'un modèle de langage attribue à chaque mot possible avant de les convertir en probabilités. |
| **Logprobs** | Logarithmes des probabilités des mots proposés par un service de LLM, utilisés ici pour lire la probabilité de « oui ». |
| **nDCG@10** | Mesure de la qualité d'un classement qui récompense davantage un bon passage placé en tête qu'un bon passage plus bas dans la liste. |
| **Bootstrap** | On retire des requêtes au hasard, avec remise, des centaines de fois, pour voir à quel point un chiffre dépend de l'échantillon. |
| **Contrôle positif** | Petit test sur des cas évidents qui vérifie que le système fonctionne avant de faire confiance à ses résultats. |
| **Zero-shot** | Utilisation d'un modèle tel quel, sans l'entraîner sur la tâche évaluée. |
