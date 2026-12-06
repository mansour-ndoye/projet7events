# Puls-Events — Chatbot intelligent de recommandation d'événements culturels

## 1. Présentation du projet

Puls-Events est un chatbot intelligent permettant de rechercher des événements culturels en Indre-et-Loire à partir de questions formulées en langage naturel.

L'objectif est de faciliter la découverte d'événements en fonction de plusieurs critères : ville, date, période et thématique.

Le projet repose sur une architecture RAG (*Retrieval-Augmented Generation*), qui combine la recherche sémantique dans une base documentaire et la génération de réponses par un modèle de langage.

Le système s'appuie sur plusieurs composants :

- L'API OpenAgenda pour la collecte des événements.
- Python et Pandas pour le traitement des données.
- Sentence Transformers pour la création des embeddings.
- FAISS pour le stockage et la recherche vectorielle.
- LangChain pour l'orchestration du processus RAG.
- NVIDIA Nemotron pour la génération des réponses.
- FastAPI pour exposer le chatbot sous forme d'API REST.
- Docker pour la conteneurisation de l'application.

## 2. Fonctionnalités principales

Puls-Events propose les fonctionnalités suivantes :

- Recherche d'événements par ville.
- Recherche par thématique : musique, spectacles, expositions, emploi, formation, patrimoine, visites et jeune public.
- Filtrage par date et période.
- Recherche sémantique à partir de questions en langage naturel.
- Suppression des événements en double.
- Gestion des événements passés et futurs selon les critères de recherche.
- Génération de réponses en français avec NVIDIA Nemotron.
- Exposition des fonctionnalités du chatbot via une API REST FastAPI.
- Évaluation du système à partir d'un jeu de 20 questions annotées.
- Évaluation RAG à l'aide des métriques Ragas.

## 3. Technologies utilisées

| Composant | Technologie | Rôle |
|---|---|---|
| Langage | Python | Développement de l'application |
| Source de données | OpenAgenda API | Collecte des événements |
| Traitement des données | Pandas | Nettoyage et structuration |
| Embeddings | Sentence Transformers | Vectorisation des textes |
| Modèle d'embeddings | all-MiniLM-L6-v2 | Représentation sémantique |
| Base vectorielle | FAISS | Stockage et recherche des vecteurs |
| Orchestration RAG | LangChain | Gestion du pipeline RAG |
| Modèle de langage | NVIDIA Nemotron | Génération des réponses |
| API | FastAPI | Exposition du chatbot |
| Tests | Pytest | Tests automatisés |
| Évaluation RAG | Ragas | Évaluation du système RAG |
| Conteneurisation | Docker | Déploiement de l'application |

## 4. Architecture technique

### 4.1. Présentation générale

L'architecture de Puls-Events repose sur deux phases complémentaires :

- La préparation des données : collecte, nettoyage, transformation et indexation des événements.
- Le traitement des questions : recherche des événements pertinents et génération d'une réponse contextualisée.

Le processus de préparation est réalisé avant l'utilisation du chatbot. Les événements sont transformés en vecteurs numériques et stockés dans FAISS.

Lorsqu'un utilisateur pose une question, le chatbot recherche les informations pertinentes dans cet index. Il construit ensuite un contexte transmis au modèle NVIDIA Nemotron afin de générer une réponse adaptée.

### 4.2. Diagramme UML de composants

Le diagramme suivant représente les composants principaux du système et leurs interactions. Il distingue la préparation des données, l'application déployée dans Docker et le service NVIDIA distant.

![Architecture UML de Puls-Events](docs/architecture.png)

**Remarque sur le déploiement :** le conteneur Docker héberge l'API FastAPI et les composants du chatbot. L'index FAISS est accessible au moyen d'un volume persistant. Le modèle NVIDIA Nemotron est hébergé sur une infrastructure distante et sollicité via une API. Il ne s'exécute donc pas à l'intérieur du conteneur Docker.

### 4.3. Fonctionnement du pipeline de données

**Étape 1 — Collecte des événements**

Le script `fetch_events.py` interroge l'API OpenAgenda afin de récupérer les événements du département d'Indre-et-Loire.

Les données brutes sont enregistrées dans `data/events_raw.json`.

**Étape 2 — Prétraitement**

Le script `preprocess_events.py` nettoie et structure les données collectées.

Il prépare un fichier CSV exploitable par les étapes suivantes : `data/events_clean.csv`.

**Étape 3 — Transformation en documents**

Le script `build_vectorstore.py` transforme les événements nettoyés en documents exploitables par le système RAG.

Les documents sont ensuite découpés en segments textuels appelés chunks.

**Étape 4 — Création des embeddings**

Sentence Transformers utilise le modèle `all-MiniLM-L6-v2` pour transformer les textes en vecteurs numériques.

Ces représentations permettent de rechercher des événements selon leur proximité sémantique.

**Étape 5 — Indexation dans FAISS**

Les vecteurs et les métadonnées associées sont enregistrés dans l'index FAISS.

Lors de la dernière indexation, le jeu de données contenait 46 événements et a produit 182 chunks.

### 4.4. Fonctionnement du chatbot RAG

Lorsqu'un utilisateur pose une question, les opérations suivantes sont réalisées :

1. FastAPI reçoit la question via l'endpoint `/ask`.
2. Le module `rag_chatbot.py` prend en charge la requête.
3. Le système recherche les documents les plus pertinents dans FAISS.
4. Les résultats sont filtrés selon les critères de recherche.
5. Les événements en double sont supprimés.
6. Le chatbot construit un prompt à partir de la question et des documents récupérés.
7. Le prompt est transmis au modèle NVIDIA Nemotron.
8. Le modèle génère une réponse en langage naturel.
9. La réponse est renvoyée à l'utilisateur par l'intermédiaire de FastAPI.

## 5. Justification des choix techniques

### 5.1. NVIDIA comme fournisseur du modèle de langage

Le projet utilise NVIDIA comme fournisseur d'accès au modèle de langage, grâce à l'intégration ChatNVIDIA de LangChain.

Ce choix permet :

- D'utiliser un modèle de langage distant sans devoir l'héberger localement.
- De limiter les contraintes matérielles liées à l'exécution d'un grand modèle.
- De séparer la recherche documentaire locale de la génération des réponses.
- De faciliter l'intégration du modèle dans le pipeline RAG.

L'accès au service est réalisé avec une clé API NVIDIA stockée dans le fichier `.env`.

### 5.2. Choix du modèle NVIDIA Nemotron

Le modèle utilisé est :

`nvidia/nemotron-3-ultra-550b-a55b`

Il est appelé via ChatNVIDIA et intervient lors de la génération des réponses.

Le modèle reçoit la question de l'utilisateur ainsi que le contexte constitué à partir des événements retrouvés dans FAISS.

Les paramètres de génération utilisés sont :

| Paramètre | Valeur |
|---|---|
| Modèle | nvidia/nemotron-3-ultra-550b-a55b |
| Température | 0 |
| Nombre maximal de tokens | 2 000 |

La température à 0 permet de limiter la variabilité des réponses. La limite de 2 000 tokens permet de disposer d'une longueur de génération suffisante pour formuler des réponses contextualisées.

Ce choix permet de produire des réponses à partir des informations événementielles disponibles.

### 5.3. Choix du modèle d'embeddings

Le modèle `sentence-transformers/all-MiniLM-L6-v2` est utilisé pour transformer les textes des événements en vecteurs numériques.

Il a été retenu pour son compromis entre rapidité de calcul, taille du modèle et capacité de représentation sémantique.

Les embeddings permettent de rapprocher des formulations différentes qui expriment une intention similaire. La recherche ne dépend donc pas uniquement de la présence exacte des mêmes mots dans la question et dans les descriptions des événements.

### 5.4. Choix de FAISS

FAISS est utilisé pour stocker les embeddings et effectuer des recherches de similarité vectorielle.

Il permet de retrouver les documents les plus proches de la question de l'utilisateur sans dépendre d'une base vectorielle distante.

Cette solution est adaptée au volume actuel du projet et permet de conserver localement l'index utilisé par le chatbot.

### 5.5. Justification de la taille des chunks

Le découpage des documents est réalisé avec les paramètres suivants :

| Paramètre | Valeur |
|---|---|
| Taille maximale d'un chunk | 600 caractères |
| Chevauchement (overlap) | 100 caractères |
| Événements indexés lors de la dernière construction | 46 |
| Chunks obtenus | 182 |

La taille de 600 caractères permet de conserver des informations suffisamment riches dans chaque segment, tout en facilitant la recherche ciblée.

Le chevauchement de 100 caractères permet de conserver une partie du contexte entre deux segments successifs. Il limite ainsi le risque de perdre une information située à la frontière entre deux chunks.

Ces paramètres constituent un choix initial adapté au jeu de données actuel. Une comparaison expérimentale avec d'autres tailles permettrait de vérifier leur influence sur la pertinence des résultats.

### 5.6. Choix de FastAPI et Docker

FastAPI permet d'exposer le chatbot sous la forme d'une API REST et de rendre ses fonctionnalités accessibles à d'autres applications.

Docker permet de regrouper l'application et ses dépendances dans un environnement reproductible.

Le conteneur utilise l'index FAISS disponible dans un volume persistant et communique avec le service NVIDIA distant pour la génération des réponses.

## 6. Structure du projet

```text
projet7events/
├── data/
│   ├── events_raw.json
│   ├── events_raw_backup.json
│   └── events_clean.csv
├── docs/
│   └── architecture.png
├── scripts/
│   ├── fetch_events.py
│   ├── preprocess_events.py
│   ├── build_vectorstore.py
│   ├── create_evaluation_dataset.py
│   ├── search_vectorstore.py
│   ├── rag_chatbot.py
│   ├── evaluate_chatbot.py
│   └── evaluate_ragas.py
├── tests/
│   ├── jeu_test_annote.csv
│   ├── resultats_evaluation.csv
│   ├── resultats_ragas.csv
│   ├── test_api.py
│   ├── test_build_vectorstore.py
│   ├── test_environment.py
│   ├── test_fetch_events.py
│   ├── test_preprocess_events.py
│   └── test_rag_chatbot.py
├── vectorstore/
│   └── events_faiss/
├── api.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md
```

Les fichiers `.env`, l'environnement virtuel et les données de l'index FAISS ne sont pas versionnés dans Git.

## 7. Installation

### 7.1. Prérequis

- Python 3.11
- Git
- Docker (pour le déploiement conteneurisé)
- Une clé API NVIDIA valide

### 7.2. Récupération du projet

Cloner le dépôt Git :

```bash
git clone https://github.com/mansour-ndoye/projet7events.git
cd projet7events
```

### 7.3. Création de l'environnement virtuel

```bash
python -m venv .venv
```

Activer l'environnement sous Windows PowerShell :

```powershell
.venv\Scripts\Activate.ps1
```

### 7.4. Installation des dépendances

```bash
pip install -r requirements.txt
```

## 8. Configuration

Créer un fichier `.env` à la racine du projet.

Y ajouter la clé API NVIDIA :

```env
NVIDIA_API_KEY=VOTRE_CLE_API_NVIDIA
```

Remplacer `VOTRE_CLE_API_NVIDIA` par une clé personnelle valide.

Le fichier `.env` contient des informations sensibles. Il ne doit jamais être publié dans le dépôt Git. Il est exclu du versionnement grâce au fichier `.gitignore`.

## 9. Exécution du pipeline de données

Les étapes de préparation des données sont exécutées depuis la racine du projet.

**Collecter les événements :**

```bash
python -m scripts.fetch_events
```

**Nettoyer les données :**

```bash
python -m scripts.preprocess_events
```

**Construire l'index vectoriel FAISS :**

```bash
python -m scripts.build_vectorstore
```

Ces opérations permettent de récupérer les événements, de les nettoyer, de générer leurs embeddings et de construire l'index utilisé par le chatbot.

## 10. Lancer le chatbot

Depuis la racine du projet, exécuter :

```bash
python -m scripts.rag_chatbot
```

Exemple de question :

> Quels événements musicaux sont prévus à Tours ?

Le chatbot recherche les événements correspondants dans FAISS, applique les filtres nécessaires et utilise NVIDIA Nemotron pour générer une réponse en langage naturel.

## 11. Lancer l'API FastAPI

Démarrer le serveur :

```bash
python -m uvicorn api:app --reload
```

L'API est accessible à l'adresse :

`http://127.0.0.1:8000`

La documentation interactive est disponible à l'adresse :

`http://127.0.0.1:8000/docs`

L'API expose notamment un endpoint `/ask` permettant d'interroger le chatbot.

## 12. Tests et évaluation

### 12.1. Tests unitaires

Les tests automatisés sont réalisés avec Pytest.

Commande d'exécution :

```bash
python -m pytest -v
```

Dernière exécution vérifiée :

| Indicateur | Résultat |
|---|---:|
| Tests exécutés | 30 |
| Tests réussis | 30 |
| Tests échoués | 0 |
| Avertissements | 1 |

Les tests couvrent notamment :

- Les endpoints de l'API FastAPI.
- La collecte OpenAgenda, notamment la pagination, les filtres et les erreurs réseau.
- Le nettoyage et le prétraitement des données.
- La création des documents et des chunks.
- La construction et la sauvegarde de l'index FAISS.
- Le fonctionnement du chatbot RAG.
- Certains éléments de configuration de l'environnement.

L'avertissement lié à une dépendance n'a pas empêché la réussite des tests.

### 12.2. Protocole d'évaluation Ragas

Une évaluation du système RAG a été réalisée sur un jeu de 20 questions représentatives des recherches géographiques, thématiques et temporelles.

Quatre métriques Ragas ont été utilisées :

| Métrique | Objectif |
|---|---|
| Faithfulness | Mesurer dans quelle mesure la réponse est fidèle au contexte récupéré |
| Answer Relevancy | Mesurer la pertinence de la réponse par rapport à la question |
| Context Precision | Évaluer la pertinence du contexte récupéré |
| Context Recall | Évaluer si le contexte récupéré contient les informations nécessaires à la réponse |

Le modèle NVIDIA Nemotron est utilisé à la fois pour générer les réponses du chatbot et comme LLM juge dans l'évaluation Ragas. Cette configuration peut introduire un biais d'auto-évaluation.

Pour limiter la longueur des entrées envoyées au modèle juge, l'évaluation Ragas utilise au maximum les cinq premiers documents récupérés, avec un contenu tronqué à 1 500 caractères par document.

Cette limite concerne uniquement le protocole d'évaluation et ne modifie pas le contexte utilisé par le chatbot en fonctionnement normal.

### 12.3. Résultats de l'évaluation Ragas

Les résultats ci-dessous correspondent à la dernière exécution complète du jeu de 20 questions. Les moyennes sont calculées uniquement sur les scores disponibles dans le fichier `tests/resultats_ragas.csv`.

| Métrique | Nombre de scores disponibles | Moyenne |
|---|---:|---:|
| Faithfulness | 14 / 20 | 0,374 |
| Answer Relevancy | 20 / 20 | 0,303 |
| Context Precision | 14 / 20 | 0,274 |
| Context Recall | 14 / 20 | 0,205 |

Ces résultats montrent que le système dispose encore d'une marge de progression, notamment concernant la pertinence des réponses et la qualité du contexte récupéré.

La Faithfulness, avec une moyenne de 0,374, indique que les réponses doivent être davantage ancrées dans les informations fournies par les documents retrouvés.

L'Answer Relevancy, avec une moyenne de 0,303, montre que les réponses peuvent encore être mieux adaptées aux questions formulées par les utilisateurs.

Les scores de Context Precision et Context Recall soulignent également des difficultés dans la sélection et la couverture des informations pertinentes.

### 12.4. Analyse des résultats et limites

Plusieurs éléments doivent être pris en compte pour interpréter ces résultats.

**Absence de contexte pour certaines questions**

Six questions ne disposent d'aucun contexte exploitable pour les métriques Faithfulness, Context Precision et Context Recall. Ces métriques n'ont donc pas pu être calculées pour ces questions.

Cette situation peut s'expliquer par la couverture limitée du jeu de données : certains événements ou certaines thématiques recherchées ne sont pas présents dans les données collectées.

**Couverture documentaire limitée**

Après nettoyage et filtrage, la base contient 46 événements futurs lors de la dernière actualisation.

Cette quantité limite la diversité des résultats disponibles et peut expliquer l'absence de réponses pour certaines recherches géographiques ou thématiques.

**Variabilité du modèle juge**

L'évaluation repose sur un LLM juge accessible via l'API NVIDIA. Les scores peuvent varier d'une exécution à l'autre. Des erreurs ponctuelles ou des délais d'attente liés aux appels API peuvent également affecter certaines évaluations.

**Interprétation des métriques**

Un score faible de Context Precision ne signifie pas systématiquement que tous les documents récupérés sont incorrects. Il est nécessaire de vérifier les références attendues et les contextes effectivement transmis au modèle juge.

Les métriques Ragas évaluent des aspects différents du système. Elles doivent donc être interprétées conjointement et non isolément.

**Gestion des recherches hors sujet**

Le test T20, portant sur une recherche volontairement sans rapport avec les événements disponibles (« fusées intergalactiques à Tours »), ne retourne aucun événement.

Ce résultat constitue un cas positif : le chatbot évite de proposer automatiquement tous les événements d'une ville lorsqu'une requête est hors sujet.

### 12.5. Évaluation complémentaire de la récupération

Le script `evaluate_chatbot.py` calcule la précision, le rappel et le score F1 à partir du recouvrement entre les UID attendus et les UID récupérés.

Sur les 15 questions pour lesquelles le score F1 était calculable, la moyenne du score F1 obtenue était de 0,860.

Cette valeur évalue le recouvrement des événements retrouvés avec les événements attendus ; elle ne mesure pas directement la qualité rédactionnelle ou la fidélité sémantique des réponses.

Le test T12, consacré aux expositions, a été exécuté avec l'option d'inclusion des événements passés afin d'évaluer la recherche thématique indépendamment du filtrage temporel appliqué en fonctionnement normal.

Pour ce test, la précision, le rappel et le F1 étaient chacun égaux à 1,00. Ce résultat porte uniquement sur ce cas de test.

### 12.6. Fichiers d'évaluation

Le chatbot est évalué à partir d'un jeu de 20 questions annotées, enregistré dans `tests/jeu_test_annote.csv`.

Deux scripts permettent de produire des évaluations complémentaires :

- `python -m scripts.evaluate_chatbot` : évaluation de la récupération des événements à l'aide de la précision, du rappel et du score F1, ainsi que d'un indicateur heuristique de fidélité.
- `python -m scripts.evaluate_ragas` : évaluation du système RAG avec les métriques Ragas.

Les résultats sont enregistrés respectivement dans :

- `tests/resultats_evaluation.csv`
- `tests/resultats_ragas.csv`

### 12.7. Perspectives d'amélioration de l'évaluation

Les résultats actuels constituent une première mesure des performances du système sur le jeu de test disponible.

Plusieurs améliorations peuvent être envisagées :

- Enrichir régulièrement la base documentaire avec de nouveaux événements.
- Améliorer le rappel des recherches thématiques.
- Enrichir le jeu de questions annotées pour couvrir davantage de situations.
- Vérifier les références attendues et les contextes récupérés pour les questions présentant des scores faibles.
- Comparer plusieurs configurations de recherche et de découpage des documents.
- Automatiser les évaluations Ragas et suivre l'évolution des scores dans le temps.
- Tester plusieurs modèles d'embeddings et différentes configurations de génération.

Les scores présentés correspondent à une exécution précise du protocole d'évaluation et ne doivent pas être interprétés comme une mesure universelle ou définitive de la qualité du chatbot.

## 13. Déploiement avec Docker

### 13.1. Construction de l'image

Depuis la racine du projet :

```bash
docker build -t puls-events .
```

### 13.2. Lancement du conteneur

Sous Windows PowerShell :

```powershell
docker run --env-file .env -p 8000:8000 -v "${PWD}/vectorstore:/app/vectorstore" puls-events
```

Le conteneur utilise :

- Le fichier `.env` pour accéder à la clé API NVIDIA.
- Le port 8000 pour exposer l'API FastAPI.
- Un volume persistant pour accéder à l'index FAISS.

L'API est ensuite accessible à l'adresse :

`http://localhost:8000/docs`

Le conteneur doit disposer d'un accès réseau au service NVIDIA distant.

## 14. Sources des données

Les événements culturels sont collectés à partir de l'API OpenAgenda.

Le périmètre actuel concerne le département d'Indre-et-Loire.

Les données sont actualisées en exécutant le script de collecte :

```bash
python -m scripts.fetch_events
```

Les données collectées sont ensuite nettoyées et indexées avant d'être utilisées par le chatbot.

## 15. Améliorations possibles

Plusieurs évolutions peuvent être envisagées :

- Étendre la couverture géographique à d'autres départements.
- Améliorer le rappel des recherches thématiques.
- Enrichir et automatiser l'évaluation du système avec Ragas.
- Comparer plusieurs modèles d'embeddings.
- Comparer différentes tailles de chunks et de chevauchement.
- Ajouter une interface utilisateur dédiée.
- Améliorer la gestion des erreurs et des limites de l'API NVIDIA.
- Enrichir le jeu de questions annotées pour couvrir davantage de situations.

## 16. Auteur

Projet réalisé dans le cadre du parcours Data Scientist — Projet 7.

**Puls-Events : un assistant intelligent pour découvrir les événements culturels en Indre-et-Loire.**