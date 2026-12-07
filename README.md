# Puls-Events — Chatbot intelligent de recherche d’événements

## 1. Présentation du projet

**Puls-Events** est un chatbot intelligent permettant de rechercher des événements culturels, festifs et associatifs à partir de questions formulées en langage naturel.

Le projet repose sur une architecture **RAG (Retrieval-Augmented Generation)**. Cette approche combine un moteur de recherche documentaire et un modèle de langage afin de produire des réponses contextualisées à partir d'une base de données d'événements.

Les événements sont collectés depuis l'API OpenAgenda, puis nettoyés, transformés en documents et indexés dans une base vectorielle FAISS.

L'utilisateur peut ensuite interroger le chatbot pour trouver des événements selon différents critères, notamment :

- La ville ou la commune.
- La période ou la date.
- Le thème de l'événement.
- La possibilité d'inclure les événements passés.

L'objectif est de fournir des réponses pertinentes et fondées sur les informations disponibles dans la base documentaire, tout en limitant les informations inventées par le modèle de langage.

## 2. Fonctionnalités principales

Le projet comprend les fonctionnalités suivantes :

- **Collecte des événements** : récupération des événements depuis l'API OpenAgenda.
- **Filtrage géographique et temporel** : sélection des événements selon les critères définis.
- **Nettoyage des données** : normalisation et préparation des informations collectées.
- **Transformation documentaire** : conversion des événements en documents exploitables par le système RAG.
- **Découpage des documents** : création de segments de texte (*chunks*) pour faciliter la recherche.
- **Indexation vectorielle** : création d'un index FAISS à partir des embeddings.
- **Recherche sémantique** : récupération des documents les plus pertinents pour une question.
- **Filtrage des résultats** : prise en compte de la ville, des dates et des thèmes.
- **Génération de réponses** : utilisation d'un modèle NVIDIA Nemotron.
- **API REST** : exposition du chatbot à travers FastAPI.
- **Conteneurisation** : possibilité de déployer l'application avec Docker.
- **Évaluation** : tests unitaires, évaluation de la pertinence des résultats et métriques Ragas.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| OpenAgenda API | Collecte des événements |
| Pandas | Manipulation et nettoyage des données |
| LangChain | Gestion des documents et intégration du modèle |
| Sentence Transformers | Génération des embeddings |
| FAISS | Recherche vectorielle |
| NVIDIA NIM | Accès au modèle de langage |
| Nemotron 3.5 Lightning 30B A3B | Génération des réponses et évaluation |
| FastAPI | Création de l'API REST |
| Pytest | Tests unitaires |
| Ragas | Évaluation du système RAG |
| Docker | Conteneurisation de l'application |

## 4. Architecture du projet

### 4.1. Vue d'ensemble

L'architecture repose sur une chaîne de traitement en plusieurs étapes :

1. Collecte des événements depuis OpenAgenda.
2. Nettoyage et structuration des données.
3. Transformation des événements en documents.
4. Découpage des documents en segments.
5. Génération des embeddings.
6. Indexation des vecteurs dans FAISS.
7. Recherche des documents pertinents à partir de la question.
8. Construction du contexte et génération de la réponse avec NVIDIA.
9. Retour de la réponse à l'utilisateur.

### 4.2. Schéma d'architecture

Le schéma d'architecture du projet est disponible dans le dossier `docs`.

![Schéma d'architecture du projet](docs/diagramme-dec.png)

### 4.3. Pipeline de traitement des données

Le pipeline de traitement est organisé autour de trois scripts principaux.

**Étape 1 — Collecte des événements**

Le script `scripts/fetch_events.py` interroge l'API OpenAgenda afin de récupérer les événements disponibles.

Les données brutes sont enregistrées dans :

`data/events_raw.json`

**Étape 2 — Nettoyage des données**

Le script `scripts/preprocess_events.py` prépare les données collectées.

Il permet notamment de nettoyer et de structurer les informations afin de faciliter leur exploitation par le chatbot.

Le fichier produit est :

`data/events_clean.csv`

**Étape 3 — Construction de la base vectorielle**

Le script `scripts/build_vectorstore.py` transforme les événements nettoyés en documents, découpe les contenus en segments, puis génère les embeddings.

Les embeddings sont calculés avec le modèle :

`sentence-transformers/all-MiniLM-L6-v2`

Les vecteurs sont ensuite indexés dans FAISS afin de permettre une recherche sémantique.

L'index vectoriel est sauvegardé localement pour être réutilisé par le chatbot.

À la dernière construction documentée, la base contient :

- 46 événements.
- 182 segments documentaires (*chunks*).

### 4.4. Fonctionnement du chatbot RAG

Le chatbot est principalement géré par le script `scripts/rag_chatbot.py`.

Lorsqu'un utilisateur pose une question, le système suit les étapes suivantes :

1. **Réception de la question** : la question est transmise au chatbot.
2. **Recherche documentaire** : le système recherche les documents pertinents dans FAISS. Une recherche par ville peut être utilisée lorsqu'une ville est détectée.
3. **Filtrage** : les documents sont filtrés selon les critères de date, de thème et les options demandées.
4. **Déduplication** : les événements en double sont supprimés.
5. **Construction du contexte** : les documents retenus sont utilisés pour construire le contexte transmis au modèle.
6. **Génération** : le modèle NVIDIA Nemotron produit une réponse à partir de la question et du contexte.
7. **Retour de la réponse** : le résultat est renvoyé à l'utilisateur.

Lorsque aucun document pertinent n'est disponible, le système peut fournir un message de repli généré directement par Python, sans solliciter le modèle de langage.

Cette distinction permet de différencier les réponses réellement générées par le LLM des réponses de repli.

## 5. Choix techniques

### 5.1. Modèle de langage et fournisseur NVIDIA

Le projet utilise NVIDIA NIM pour accéder au modèle de langage via LangChain.

La connexion est réalisée avec la classe `ChatNVIDIA`.

La clé API NVIDIA est stockée dans une variable d'environnement et ne doit pas être publiée dans le dépôt Git.

### 5.2. Modèle de génération

Le modèle utilisé pour la génération des réponses est :

`nvidia/nemotron-3.5-lightning-30b-a3b`

Les principaux paramètres configurés sont :

- Température : `0`
- Nombre maximal de tokens de complétion : `8192`
- Timeout de requête : `90` secondes

Une température de 0 permet de privilégier des réponses plus stables et cohérentes.

Le prompt demande au modèle de répondre en français, de s'appuyer sur le contexte fourni et de ne pas inventer d'informations absentes des documents.

### 5.3. Modèle d'embeddings

Le modèle utilisé pour transformer les textes en vecteurs est :

`sentence-transformers/all-MiniLM-L6-v2`

Il permet de représenter les événements sous forme de vecteurs numériques afin de réaliser une recherche sémantique.

### 5.4. Base vectorielle FAISS

FAISS est utilisé pour stocker les embeddings et retrouver rapidement les documents les plus proches d'une question.

La base vectorielle est conservée localement afin d'éviter de recalculer les embeddings à chaque démarrage du chatbot.

### 5.5. Découpage documentaire

Les documents sont découpés en segments afin de faciliter la recherche et la transmission du contexte au modèle.

La configuration documentée du découpage est :

- Taille des segments : 600 caractères.
- Chevauchement : 100 caractères.

La dernière base documentée contient 46 événements répartis en 182 segments.

### 5.6. API et déploiement

FastAPI permet d'exposer le chatbot sous la forme d'une API REST.

Docker permet de conteneuriser l'application et de faciliter son déploiement.

Le modèle NVIDIA est accessible à distance via l'API : il n'est pas exécuté directement dans le conteneur.

## 6. Structure du projet

```text
projet7events/
│
├── data/
│   ├── events_raw.json
│   ├── events_clean.csv
│   └── ...
│
├── docs/
│   └── diagramme-dec.png
│
├── scripts/
│   ├── fetch_events.py
│   ├── preprocess_events.py
│   ├── build_vectorstore.py
│   ├── rag_chatbot.py
│   ├── evaluate_chatbot.py
│   └── evaluate_ragas.py
│
├── tests/
│   ├── test_fetch_events.py
│   ├── test_build_vectorstore.py
│   ├── jeu_test_annote.csv
│   ├── resultats_evaluation.csv
│   ├── resultats_ragas.csv
│   └── precision_evenementielle.csv
│
├── vectorstore/
│   └── ...
│
├── .env
├── .env.example
├── .gitignore
├── Dockerfile
├── requirements.txt
└── README.md
```

*Remarque : cette arborescence présente les principaux fichiers du projet. Les fichiers de données et les fichiers générés peuvent varier selon les exécutions.*

## 7. Installation

### 7.1. Prérequis

Avant de commencer, il faut disposer de :

- Python 3.10 ou version compatible avec les dépendances du projet.
- Git.
- Une clé API NVIDIA.
- Une connexion Internet pour accéder à OpenAgenda et NVIDIA.
- Docker et Docker Compose, uniquement pour le déploiement conteneurisé.

### 7.2. Récupération du projet

```powershell
git clone https://github.com/mansour-ndoye/projet7events.git
cd projet7events
```

### 7.3. Création de l'environnement virtuel

Sous Windows PowerShell :

```powershell
python -m venv .venv
```

Activation de l'environnement :

```powershell
.\.venv\Scripts\Activate.ps1
```

### 7.4. Installation des dépendances

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 8. Configuration des variables d'environnement

Le projet nécessite des clés d'accès pour les services externes.

Créer un fichier `.env` à la racine du projet en s'appuyant sur `.env.example`.

Exemple :

```env
NVIDIA_API_KEY=votre_cle_api_nvidia
OPENAGENDA_API_KEY=votre_cle_api_openagenda
```

Les noms des variables doivent correspondre à ceux utilisés dans le code du projet.

**Important :** le fichier `.env` contient des informations confidentielles. Il ne doit jamais être publié sur GitHub.

## 9. Exécution du pipeline de données

Les scripts doivent être exécutés dans l'ordre suivant.

### 9.1. Collecte des événements

```powershell
python -m scripts.fetch_events
```

Cette commande récupère les événements depuis OpenAgenda et génère le fichier de données brutes.

### 9.2. Nettoyage des données

```powershell
python -m scripts.preprocess_events
```

Cette étape nettoie et prépare les événements pour leur utilisation dans le système RAG.

### 9.3. Construction de la base vectorielle

```powershell
python -m scripts.build_vectorstore
```

Cette commande génère les documents, les segments et les embeddings, puis construit et sauvegarde l'index FAISS.

## 10. Lancement du chatbot

Après avoir construit la base vectorielle et configuré les variables d'environnement, le chatbot peut être lancé à partir de son script.

```powershell
python -m scripts.rag_chatbot
```

Le chatbot permet de poser des questions en langage naturel sur les événements présents dans la base.

Exemples de questions :

- Quels événements sont prévus à Tours ?
- Quels événements culturels sont organisés à Amboise ?
- Que peut-on faire à Chinon ce week-end ?
- Quels événements sont prévus à Loches ?
- Peux-tu inclure les événements passés ?

Les réponses sont construites à partir des documents récupérés dans la base vectorielle.

## 11. API FastAPI

Le projet expose également le chatbot à travers une API REST avec FastAPI.

L'endpoint principal est :

`/ask`

Il permet de transmettre une question au chatbot et de récupérer une réponse.

Pour lancer l'API, utiliser la commande correspondant au module FastAPI du projet. Par exemple, si l'application est déclarée dans `main.py` :

```powershell
uvicorn api:app --reload
```

La documentation interactive de l'API est alors accessible à l'adresse :

`http://127.0.0.1:8000/docs`

*Le module et l'objet ASGI doivent correspondre au nom réellement utilisé dans le projet.*

## 12. Tests et évaluation

L'évaluation du projet repose sur trois niveaux complémentaires :

- Les tests unitaires avec Pytest.
- L'évaluation des réponses du chatbot avec des métriques définies pour le projet.
- L'évaluation du système RAG avec Ragas.

### 12.1. Tests unitaires avec Pytest

Les tests unitaires permettent de vérifier le fonctionnement des différentes parties du projet.

Les fichiers de tests couvrent notamment :

- La collecte des événements depuis OpenAgenda, à partir de réponses simulées.
- Le filtrage des événements selon les dates et les départements.
- La gestion de la pagination.
- La gestion des erreurs réseau.
- La création des documents.
- Le découpage des documents en segments.
- La construction et la sauvegarde de la base vectorielle.

**Résultat de l'exécution complète :**

| Indicateur | Résultat |
|---|---:|
| Tests exécutés | 30 |
| Tests réussis | 30 |
| Tests échoués | 0 |
| Avertissements | 1 |

Commande exécutée :

```powershell
python -m pytest tests/ -v
```

<badge color="success">30 tests réussis</badge>

Un avertissement de dépréciation concerne l'évolution de certaines intégrations LangChain vers des packages séparés. Il ne bloque pas l'exécution des tests.

**Limite de l'interprétation :** le test de construction du vectorstore utilise des mocks pour FAISS et les embeddings. Il vérifie le déroulement du code et les appels attendus, mais ne constitue pas un test d'intégration validant la création d'un véritable index FAISS.

### 12.2. Protocole d'évaluation Ragas

Une évaluation du système RAG a été réalisée à partir d'un jeu de 20 questions annotées, disponible dans :

`tests/jeu_test_annote.csv`

Le script utilisé est :

`scripts/evaluate_ragas.py`

Pour chaque question, le protocole consiste à :

1. Récupérer les documents pertinents dans la base vectorielle.
2. Actualiser les contextes utilisés pour l'évaluation.
3. Générer une réponse avec le chatbot lorsque des documents sont disponibles.
4. Utiliser une réponse de repli Python lorsque le système ne récupère aucun document.
5. Évaluer les réponses et les contextes avec Ragas.

Le modèle utilisé comme juge est :

`nvidia/nemotron-3.5-lightning-30b-a3b`

Les métriques évaluées sont :

- **Faithfulness** : mesure dans quelle mesure la réponse est fidèle aux informations contenues dans le contexte.
- **Answer Relevancy** : mesure la pertinence de la réponse par rapport à la question.
- **Context Precision** : mesure la pertinence des contextes récupérés.
- **Context Recall** : mesure la capacité des contextes récupérés à couvrir les informations attendues.

Le protocole utilise au maximum 10 contextes, avec une limite générale de 1 200 caractères par contexte.

**Cas particulier :** pour le calcul de Faithfulness du test T10, seuls les trois premiers contextes sont utilisés, avec une limite de 500 caractères chacun.

Les résultats sont enregistrés dans :

`tests/resultats_ragas.csv`

### 12.3. Résultats de l'évaluation Ragas

L'exécution complète a porté sur les 20 questions du jeu de test.

Les résultats moyens obtenus sont les suivants :

| Métrique | Nombre de scores calculés | Moyenne |
|---|---:|---:|
| Faithfulness | 15/20 | 0,738 |
| Answer Relevancy | 20/20 | 0,318 |
| Context Precision | 15/20 | 0,595 |
| Context Recall | 15/20 | 0,939 |

Les métriques dépendant des contextes n'ont pas pu être calculées pour cinq questions : T09, T11, T13, T19 et T20, car aucun contexte documentaire n'a été récupéré.

En revanche, Answer Relevancy a été calculée pour les 20 questions. Les cinq questions sans contexte obtiennent un score de 0.

Aucune erreur d'évaluation n'a été relevée dans les colonnes d'erreur du fichier de résultats.

### 12.4. Analyse des résultats Ragas

**Faithfulness : 0,738**

Le score indique que les réponses générées sont globalement cohérentes avec les informations contenues dans les contextes récupérés. Il reste toutefois possible d'améliorer la fidélité des réponses, notamment en renforçant la sélection des documents et la construction du contexte.

**Answer Relevancy : 0,318**

Ce résultat montre une pertinence encore perfectible des réponses par rapport aux questions. Certaines réponses peuvent contenir des informations utiles sans répondre suffisamment directement à la demande formulée.

Ce point constitue un axe d'amélioration important pour le prompt et la génération.

**Context Precision : 0,595**

La précision des contextes récupérés est intermédiaire. Certains documents pertinents sont accompagnés de documents moins utiles, ce qui peut réduire la précision globale.

**Context Recall : 0,939**

Le rappel des contextes est élevé. Le système récupère donc une grande partie des informations attendues dans les questions pour lesquelles cette métrique est calculable.

**Limite de l'évaluation**

Les scores Ragas dépendent du modèle utilisé comme juge et de la formulation des réponses de référence. Ils doivent donc être interprétés comme des indicateurs d'évaluation et non comme une mesure absolue de la qualité du chatbot.

Les cinq questions sans contexte constituent également un cas particulier : elles ne permettent pas de calculer les métriques dépendant des contextes.

### 12.5. Évaluation complémentaire de la récupération documentaire

Une évaluation complémentaire a été mise en place dans le script :

`scripts/evaluate_chatbot.py`

Elle compare les identifiants des événements attendus avec les identifiants des événements récupérés.

Cette méthode permet de calculer :

- La précision : proportion d'événements récupérés qui sont pertinents.
- Le rappel : proportion d'événements attendus qui ont été retrouvés.
- Le F1-score : moyenne harmonique de la précision et du rappel.

Ces métriques sont calculées à partir des identifiants d'événements du jeu de test. Elles constituent des métriques complémentaires définies pour le projet et ne doivent pas être confondues avec les métriques Ragas.

Sur les 20 questions évaluées :

| Type de résultat | Nombre |
|---|---:|
| Réponses générées par NVIDIA | 15 |
| Réponses de repli Python | 5 |
| Erreurs | 0 |

Les cinq réponses de repli correspondent aux questions pour lesquelles aucun document n'a été récupéré.

Le F1-score moyen obtenu sur les **15 réponses générées par NVIDIA** est :

<badge color="success">F1 moyen : 0,960</badge>

Ce score est calculé uniquement sur les 15 réponses LLM pour lesquelles la métrique est disponible. Il ne représente donc pas une moyenne sur les 20 questions.

Les résultats individuels sont enregistrés dans :

`tests/resultats_evaluation.csv`

### 12.6. Analyse détaillée des tests T01 à T05

Une analyse complémentaire a été réalisée sur les cinq premières questions du jeu de test.

| Test | Ville | Événements attendus | Événements pertinents récupérés | Précision événementielle | Rappel |
|---|---|---:|---:|---:|---:|
| T01 | Tours | 7 | 7 | 0,778 | 1,000 |
| T02 | Chinon | 3 | 3 | 0,750 | 1,000 |
| T03 | Amboise | 2 | 2 | 1,000 | 1,000 |
| T04 | Joué-lès-Tours | 4 | 4 | 1,000 | 1,000 |
| T05 | Loches | 4 | 4 | 1,000 | 1,000 |

Les cinq tests présentent un rappel événementiel de 1,000 : tous les événements attendus ont été retrouvés.

Les différences de précision sur T01 et T02 s'expliquent par la présence de quelques événements supplémentaires dans les résultats récupérés.

Pour T03 et T05, la précision événementielle est de 1,000 alors que la métrique Context Precision de Ragas est de 0,000.

Cette différence s'explique par le fait que les deux évaluations ne mesurent pas exactement la même chose :

- L'évaluation événementielle compare directement les identifiants des événements attendus et récupérés.
- Ragas évalue la pertinence des contextes par rapport à la réponse de référence, à l'aide d'un modèle juge.

Les deux méthodes sont donc complémentaires.

### 12.7. Évaluation de l'inclusion des événements passés

Le test T12 vérifie le comportement du chatbot lorsque l'utilisateur demande à inclure les événements passés.

Le résultat obtenu est :

| Métrique | Résultat |
|---|---:|
| Précision événementielle | 1,000 |
| Rappel événementiel | 1,000 |
| F1-score | 1,000 |

Ce résultat montre que le système retrouve correctement les événements attendus pour ce scénario de test.

### 12.8. Fichiers liés à l'évaluation

Les principaux fichiers utilisés sont :

| Fichier | Rôle |
|---|---|
| `tests/jeu_test_annote.csv` | Jeu de questions et réponses de référence |
| `scripts/evaluate_chatbot.py` | Évaluation complémentaire des réponses et de la récupération |
| `tests/resultats_evaluation.csv` | Résultats de l'évaluation du chatbot |
| `scripts/evaluate_ragas.py` | Évaluation avec Ragas |
| `tests/resultats_ragas.csv` | Résultats des métriques Ragas |
| `tests/precision_evenementielle.csv` | Analyse complémentaire de la précision et du rappel événementiels |

## 13. D?ploiement avec Docker

Le projet dispose d'un `Dockerfile` permettant de construire une image Docker contenant l'application FastAPI et le syst?me RAG.

Le mod?le NVIDIA reste accessible ? distance via l'API NVIDIA. Il n'est pas ex?cut? dans le conteneur.

### 13.1. Construction de l'image

? la racine du projet, ex?cuter :

```powershell
docker build -t puls-events .
```

### 13.2. D?marrage du conteneur

Si le fichier `.env` contient la cl? API NVIDIA n?cessaire, lancer :

```powershell
docker run --env-file .env -p 8000:8000 puls-events
```

L'API est accessible ? l'adresse `http://127.0.0.1:8000`.

La documentation interactive est disponible ? l'adresse `http://127.0.0.1:8000/docs`.

### 13.3. Arr?t du conteneur

Pour arr?ter le conteneur, utiliser `Ctrl + C` dans le terminal o? il est ex?cut?.

**Remarque :** le projet contient un `Dockerfile`, mais pas de fichier `docker-compose.yml`. Le d?ploiement document? ici utilise donc directement les commandes Docker.

## 14. Sources et ressources

- [OpenAgenda](https://openagenda.com/) — source des événements.
- [NVIDIA NIM](https://build.nvidia.com/) — accès au modèle de langage.
- [LangChain](https://www.langchain.com/) — intégration des composants du système RAG.
- [Sentence Transformers](https://www.sbert.net/) — génération des embeddings.
- [FAISS](https://github.com/facebookresearch/faiss) — recherche vectorielle.
- [FastAPI](https://fastapi.tiangolo.com/) — création de l'API REST.
- [Pytest](https://docs.pytest.org/) — tests unitaires.
- [Ragas](https://docs.ragas.io/) — évaluation des systèmes RAG.
- [Docker](https://www.docker.com/) — conteneurisation.

## 15. Perspectives d'amélioration

Plusieurs améliorations peuvent être envisagées pour renforcer le projet :

- Améliorer le classement des documents récupérés afin d'augmenter la Context Precision.
- Optimiser le prompt pour obtenir des réponses plus directement adaptées aux questions.
- Améliorer la pertinence des réponses pour les questions sans résultat documentaire.
- Enrichir le jeu de test avec davantage de scénarios et de villes.
- Ajouter des tests d'intégration avec une véritable base FAISS.
- Comparer plusieurs modèles d'embeddings et de génération.
- Mettre en place une réindexation automatique lorsque de nouveaux événements sont collectés.
- Améliorer la gestion des erreurs de l'API et des services externes.
- Ajouter une interface utilisateur pour faciliter l'utilisation du chatbot.
- Mettre en place un suivi régulier des performances du système RAG.

## 16. Auteur

Projet réalisé dans le cadre du projet Puls-Events.

**Auteur :** Mansour Ndoye

**Objectif :** développer un chatbot intelligent capable de rechercher et de présenter des événements à partir de données structurées, en s'appuyant sur une architecture RAG.

