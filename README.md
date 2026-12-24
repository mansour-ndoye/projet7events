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

Le schéma d'architecture du projet est :

```text
OpenAgenda API
Source des événements culturels
        ↓
Collecte et préparation
Récupération, filtrage et nettoyage des événements
        ↓
Découpage et vectorisation
Chunks et embeddings avec Sentence Transformers
        ↓
Base vectorielle FAISS
Stockage et recherche sémantique
        ↓
Question de l'utilisateur
API REST FastAPI — endpoint /ask
        ↓
Recherche des documents pertinents
Récupération du contexte depuis FAISS
        ↓
Génération de la réponse par le LLM
```
Évaluation indépendante avec Ragas

Jeu de 20 questions annotées, réponses générées, modèle juge et quatre métriques : Faithfulness, Answer Relevancy, Context Precision et Context Recall.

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
Au départ, nous avions envisagé d'utiliser Mistral pour la génération des réponses. Cependant, afin de maîtriser les coûts liés à l'utilisation de l'API, nous avons retenu NVIDIA NIM et ses modèles Nemotron pour notre système RAG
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
│   ├── resultats_ragas_16-12-2026.csv
│   └── resultats_ragas_18-12-2026.csv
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

Le chatbot utilise l'API NVIDIA pour générer les réponses à partir des événements récupérés.

Créer un fichier .env à la racine du projet et y renseigner la clé API NVIDIA :

NVIDIA_API_KEY=votre_cle_api_nvidia

La collecte des événements utilise l'API publique OpenDataSoft associée aux données OpenAgenda. Aucune clé API OpenAgenda n'est nécessaire dans le script actuel.

Important : le fichier .env contient des informations confidentielles. Il ne doit jamais être publié sur GitHub. Il est exclu du dépôt grâce au fichier .gitignore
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

Le projet expose le chatbot à travers une API REST développée avec FastAPI. Elle permet à une application externe ou à un utilisateur d'envoyer une question et de recevoir une réponse générée à partir du système RAG.

11.1. Lancement de l'API

Depuis la racine du projet, exécuter :

uvicorn api:app --host 0.0.0.0 --port 8000

L'API est alors accessible localement à l'adresse :

http://localhost:8000

La documentation interactive est disponible à l'adresse :

http://localhost:8000/docs

11.2. Vérification du fonctionnement

Pour vérifier que l'API fonctionne, exécuter :

curl http://localhost:8000/

11.3. Exemple d'appel à l'API avec curl

L'endpoint principal est POST /ask. Il reçoit une question au format JSON.

Exemple de requête :

curl -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"Quels événements sont proposés à Tours ?"}'

11.4. Exemple d'appel avec Python

import requests

url = "http://localhost:8000/ask"

response = requests.post(
    url,
    json={"question": "Quels événements sont proposés à Tours ?"}
)

response.raise_for_status()
print(response.json())

11.5. Format de la réponse

L'API renvoie un objet JSON contenant :

question : la question envoyée ;

answer : la réponse générée par le chatbot ;

sources : les événements utilisés comme sources, avec leurs informations disponibles (titre, ville, date et adresse).

Ces exemples permettent à un utilisateur tiers de comprendre comment interroger le chatbot depuis un terminal ou une application Python.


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

tests/jeu_test_annote.csv

Le script utilisé est :

scripts/evaluate_ragas.py

Pour chaque question, le protocole consiste à :

1. Récupérer les documents pertinents dans la base vectorielle.

2. Actualiser les contextes utilisés pour l'évaluation.

3. Générer une réponse avec le chatbot lorsque des documents sont disponibles.

4. Utiliser une réponse de repli Python lorsque le système ne récupère aucun document.

5. Évaluer les réponses et les contextes avec Ragas.

Le modèle utilisé comme juge est :

nvidia/nemotron-3-ultra-550b-a55b

Les métriques évaluées sont :

**Faithfulness :** mesure dans quelle mesure la réponse est fidèle aux informations contenues dans le contexte.

**Answer Relevancy :** mesure la pertinence de la réponse par rapport à la question.

**Context Precision :** mesure la pertinence des contextes récupérés.

**Context Recall :** mesure la capacité des contextes récupérés à couvrir les informations attendues.

Le protocole utilise au maximum 10 contextes, avec une limite générale de 1 200 caractères par contexte.

Les résultats sont enregistrés dans :

tests/resultats_ragas_16-12-2026.csv

### 12.3. Résultats de l'évaluation Ragas

Une nouvelle exécution complète du protocole Ragas a été réalisée le 16 décembre 2026 sur les 20 questions du jeu de test.

| Métrique Ragas | Scores calculés | Moyenne |
|---|---:|---:|
| Faithfulness | 11/20 | 0,8978 |
| Answer Relevancy | 20/20 | 0,2406 |
| Context Precision | 10/20 | 0,5644|
| Context Recall | 10/20 | 0,8600 |

Les moyennes sont calculées uniquement sur les questions pour lesquelles les données nécessaires sont disponibles. Une métrique non calculée est laissée vide dans le fichier de résultats et ne doit pas être interprétée comme un score nul.

Les quatre colonnes d'erreur du fichier de résultats ne contiennent aucune erreur pour cette exécution.

Fichier de résultats : `tests/resultats_ragas_16-12-2026.csv`

### Les résultats antérieurs ont été conservés dans des fichiers de sauvegarde.


Résultats de l'évaluation après amélioration du prompt

Une nouvelle évaluation a été réalisée sur les 20 questions du jeu de test annoté, après amélioration du prompt de génération.

Métrique Ragas       Score moyen        Nombre de questions évaluées

Faithfulness          0,8978            11/20

Answer Relevancy        0,2406			20/20

Context Precision	0,5644			10/20

Context Recall        0,8600			10/20

### 12.4. Analyse des résultats Ragas

**Faithfulness : 0,8978**

Les réponses évaluées sont globalement fidèles aux informations présentes dans les contextes récupérés. Ce résultat doit être nuancé : la métrique n'a été calculée que pour 12 questions sur 20 et dépend du modèle utilisé comme juge.

**Answer Relevancy : 0,2406**

Il s'agit du principal axe d'amélioration. Les réponses ne sont pas toujours suffisamment pertinentes ou directement adaptées aux questions. Le prompt, la sélection des événements et la formulation des réponses pourront être améliorés.

**Context Precision : 0,5644**

La pertinence des documents récupérés reste perfectible. Certains documents transmis au modèle peuvent être moins utiles pour répondre précisément à la question.

Ce score doit être interprété avec prudence. Pour T18, plusieurs documents correspondent collectivement aux événements attendus, mais la comparaison de chaque contexte avec une référence regroupant plusieurs événements peut pénaliser la métrique.

**Context Recall : 0,8600**

Les contextes récupérés couvrent une part importante des informations attendues pour les questions disposant de références exploitables. Certains événements attendus restent toutefois absents des résultats.

**Limites de l'évaluation**

Les scores Ragas dépendent notamment du modèle utilisé comme juge, de la formulation des réponses et de la qualité des références annotées. Ils constituent des indicateurs et non une mesure absolue de la qualité du chatbot.

Les métriques dépendant des contextes ne sont calculées que lorsque les contextes et les références nécessaires sont disponibles. Les moyennes ne portent donc pas systématiquement sur les 20 questions.

### 12.5. Diagnostic complémentaire de la récupération documentaire

Une évaluation complémentaire du chatbot a été réalisée à l'aide du script `scripts/evaluate_chatbot.py`.

Ce diagnostic distingue les réponses générées par le modèle NVIDIA, les réponses de repli Python lorsque aucun document n'est récupéré, les réponses vides du modèle et les erreurs d'exécution.

Cette classification permet de comprendre les situations dans lesquelles le chatbot ne produit pas de réponse générée par le modèle. Elle constitue un diagnostic de fonctionnement et ne remplace pas les quatre métriques Ragas retenues pour évaluer la qualité du chatbot.

Résultats : `tests/resultats_evaluation.csv`

### 12.6. Analyse des questions sans document récupéré

Lors de l'évaluation classique du 15 décembre 2026, quatre questions sur vingt ont donné lieu à une réponse de repli Python, car aucun document correspondant n'a été récupéré.

Les questions concernées étaient :

- T11 : recherche d'événements liés au patrimoine. Aucun événement correspondant aux critères de recherche n'a été identifié dans le corpus.
- T13 : recherche de visites. Aucun événement correspondant n'a été retrouvé.
- T19 : recherche d'événements liés à l'emploi à Chinon. Aucun événement correspondant n'a été retrouvé.
- T20 : recherche d'une compétition fictive de fusées intergalactiques à Tours. Aucun résultat n'est attendu.

Lors d'une exécution précédente, cinq erreurs de communication avec l'API NVIDIA avaient empêché certaines générations alors que des documents avaient été récupérés. Après vérification de la connectivité réseau et une nouvelle exécution, ces erreurs transitoires ne se sont pas reproduites.

Il convient donc de distinguer l'absence de documents pertinents dans le corpus des erreurs temporaires de communication avec le modèle.

### 12.7. Vérification de l'inclusion des événements passés

Le test T12 vérifie le comportement du chatbot lorsqu'une demande porte sur les expositions et l'inclusion des événements passés.

Ce scénario permet de contrôler que la recherche documentaire tient compte du paramètre d'inclusion des événements passés et que les événements correspondants peuvent être transmis au modèle.

Ce test constitue une vérification fonctionnelle complémentaire.

### 12.8. Fichiers liés à l'évaluation

| Fichier | Rôle |
|---|---|
| `tests/jeu_test_annote.csv` | Jeu de questions et références annotées |
| `scripts/evaluate_chatbot.py` | Diagnostic du fonctionnement du chatbot |
| `tests/resultats_evaluation.csv` | Résultats du diagnostic complémentaire |
| `scripts/evaluate_ragas.py` | Évaluation avec les quatre métriques Ragas |
| `tests/resultats_ragas_16-12-2026.csv` | Résultats de la nouvelle évaluation Ragas |

## 13. Construction de l'image

Le projet peut être exécuté dans un conteneur Docker à partir du Dockerfile fourni à la racine du dépôt.

L'image repose sur Python 3.11 et installe les dépendances définies dans requirements.txt. Elle lance l'API FastAPI avec Uvicorn.
### 13.1. Construction de l'image

Depuis la racine du projet, exécuter :

docker build -t puls-events.

### 13.2. Lancement du conteneur

L'index FAISS est exclu de l'image par le fichier .dockerignore. Il doit donc être monté depuis le répertoire local au démarrage du conteneur.

docker run --rm --name puls-events-api --env-file .env -p 8000:8000 -v "${PWD}/vectorstore:/app/vectorstore" puls-events

Cette commande :

transmet les variables d'environnement définies dans .env ;

rend l'API accessible sur le port 8000 ;

monte le dossier local vectorstore dans le conteneur afin que l'API puisse accéder à l'index FAISS.

### 13.3. Accès à l'API

Une fois le conteneur démarré, la documentation interactive de l'API est accessible à l'adresse :

http://localhost:8000/docs

Le projet utilise un Dockerfile autonome. Le conteneur est lancé directement avec `docker run`, sans Docker Compose.

### 13.4. Vérification du fonctionnement sous Docker

La construction et le lancement du conteneur Docker ont été testés avec succès.

Après le démarrage du conteneur, le système RAG s'est chargé correctement et le serveur Uvicorn a démarré sur le port 8000.

Un test de l'endpoint POST /ask a été réalisé depuis la documentation interactive Swagger (/docs), avec la question :

« Quels événements sont proposés à Tours ? »

L'API a renvoyé une réponse contenant deux événements correspondant à la recherche, accompagnés de leurs dates, adresses, descriptions et sources documentaires.

Ce test valide le fonctionnement de l'API FastAPI et son intégration avec le système RAG dans l'environnement Docker.

Résultat : test fonctionnel réussi.

### 13.5. Consultation des logs

Les logs de l'API s'affichent directement dans le terminal utilisé pour lancer le conteneur.

### 13.6. Arrêt du conteneur

Pour arrêter le conteneur, utiliser `Ctrl+C` dans ce terminal. L'option `--rm` de la commande de lancement supprime automatiquement le conteneur à son arrêt.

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
