Puls-Events — Chatbot intelligent de recommandation d'événements culturels

1. Présentation du projet

Puls-Events est un chatbot intelligent permettant de rechercher des événements culturels en Indre-et-Loire à partir de questions formulées en langage naturel.

L'objectif est de faciliter la découverte d'événements en fonction de plusieurs critères : ville, date, période et thématique.

Le projet repose sur une architecture RAG (Retrieval-Augmented Generation), qui combine la recherche sémantique dans une base documentaire et la génération de réponses par un modèle de langage.

Le système s'appuie sur plusieurs composants :

L'API OpenAgenda pour la collecte des événements.

Python et Pandas pour le traitement des données.

Sentence Transformers pour la création des embeddings.

FAISS pour le stockage et la recherche vectorielle.

LangChain pour l'orchestration du processus RAG.

NVIDIA Nemotron pour la génération des réponses.

FastAPI pour exposer le chatbot sous forme d'API REST.

Docker pour la conteneurisation de l'application.

2. Fonctionnalités principales

Puls-Events propose les fonctionnalités suivantes :

Recherche d'événements par ville.

Recherche par thématique : musique, spectacles, expositions, emploi, formation, patrimoine, visites et jeune public.

Filtrage par date et période.

Recherche sémantique à partir de questions en langage naturel.

Suppression des événements en double.

Gestion des événements passés et futurs selon les critères de recherche.

Génération de réponses en français avec NVIDIA Nemotron.

Exposition des fonctionnalités du chatbot via une API REST FastAPI.

Évaluation du système à partir d'un jeu de 20 questions annotées.

3. Technologies utilisées

Composant

Technologie

Rôle

Langage

Python

Développement de l'application

Source de données

OpenAgenda API

Collecte des événements

Traitement des données

Pandas

Nettoyage et structuration

Embeddings

Sentence Transformers

Vectorisation des textes

Modèle d'embeddings

all-MiniLM-L6-v2

Représentation sémantique

Base vectorielle

FAISS

Stockage et recherche des vecteurs

Orchestration RAG

LangChain

Gestion du pipeline RAG

Modèle de langage

NVIDIA Nemotron

Génération des réponses

API

FastAPI

Exposition du chatbot

Tests

Pytest

Tests automatisés

Conteneurisation

Docker

Déploiement de l'application

4. Architecture technique

4.1. Présentation générale

L'architecture de Puls-Events repose sur deux phases complémentaires :

La préparation des données : collecte, nettoyage, transformation et indexation des événements.

Le traitement des questions : recherche des événements pertinents et génération d'une réponse contextualisée.

Le processus de préparation est réalisé avant l'utilisation du chatbot. Les événements sont transformés en vecteurs numériques et stockés dans FAISS.

Lorsqu'un utilisateur pose une question, le chatbot recherche les informations pertinentes dans cet index. Il construit ensuite un contexte transmis au modèle NVIDIA Nemotron afin de générer une réponse adaptée.

4.2. Diagramme UML de composants

Le diagramme suivant représente les composants principaux du système et leurs interactions. Il distingue la préparation des données, l'application déployée dans Docker et le service NVIDIA distant.

@startuml
title Architecture UML de Puls-Events

left to right direction
skinparam componentStyle rectangle
skinparam packageStyle rectangle

actor "Utilisateur" as User
cloud "API OpenAgenda" as OA

package "1. Préparation des données" {
    component "fetch_events.py\nCollecte des événements" as Fetch
    database "events_raw.json\nDonnées brutes" as Raw
    component "preprocess_events.py\nNettoyage et structuration" as Preprocess
    database "events_clean.csv\nDonnées nettoyées" as CSV
    component "build_vectorstore.py\nCréation des documents et chunks" as Build
    component "Sentence Transformers\nall-MiniLM-L6-v2" as Embeddings
}

database "Index vectoriel FAISS\nVolume persistant" as FAISS

package "2. Conteneur Docker Puls-Events" {
    component "API FastAPI\napi.py" as API
    component "Chatbot RAG\nrag_chatbot.py" as RAG
    component "Recherche sémantique" as Search
    component "Filtrage et déduplication" as Filter
    component "Construction du prompt" as Prompt
}

cloud "3. Service NVIDIA distant" {
    component "Nemotron\nModèle de langage" as LLM
}

OA --> Fetch : Collecte
Fetch --> Raw : Données brutes
Raw --> Preprocess
Preprocess --> CSV : Données nettoyées
CSV --> Build
Build --> Embeddings : Textes à vectoriser
Embeddings --> FAISS : Enregistrement des vecteurs

User --> API : Question
API --> RAG : Transmission
RAG --> Search
Search --> FAISS : Recherche vectorielle
FAISS --> Search : Documents pertinents
Search --> Filter
Filter --> Prompt : Contexte retenu
Prompt --> LLM : Question + contexte
LLM --> RAG : Réponse générée
RAG --> API
API --> User : Réponse finale

@enduml

![Architecture UML de Puls-Events](docs/architecture.png)

Remarque sur le déploiement : le conteneur Docker héberge l'API FastAPI et les composants du chatbot. L'index FAISS est accessible au moyen d'un volume persistant. Le modèle NVIDIA Nemotron est hébergé sur une infrastructure distante et sollicité via une API. Il ne s'exécute donc pas à l'intérieur du conteneur Docker.

4.3. Fonctionnement du pipeline de données

Étape 1 — Collecte des événements

Le script fetch_events.py interroge l'API OpenAgenda afin de récupérer les événements du département d'Indre-et-Loire.

Les données brutes sont enregistrées dans data/events_raw.json.

Étape 2 — Prétraitement

Le script preprocess_events.py nettoie et structure les données collectées.

Il prépare un fichier CSV exploitable par les étapes suivantes : data/events_clean.csv.

Étape 3 — Transformation en documents

Le script build_vectorstore.py transforme les événements nettoyés en documents exploitables par le système RAG.

Les documents sont ensuite découpés en segments textuels appelés chunks.

Étape 4 — Création des embeddings

Sentence Transformers utilise le modèle all-MiniLM-L6-v2 pour transformer les textes en vecteurs numériques.

Ces représentations permettent de rechercher des événements selon leur proximité sémantique.

Étape 5 — Indexation dans FAISS

Les vecteurs et les métadonnées associées sont enregistrés dans l'index FAISS.

Lors de la dernière indexation, le jeu de données contenait 46 événements et a produit 182 chunks.

4.4. Fonctionnement du chatbot RAG

Lorsqu'un utilisateur pose une question, les opérations suivantes sont réalisées :

FastAPI reçoit la question via l'endpoint /ask.

Le module rag_chatbot.py prend en charge la requête.

Le système recherche les documents les plus pertinents dans FAISS.

Les résultats sont filtrés selon les critères de recherche.

Les événements en double sont supprimés.

Le chatbot construit un prompt à partir de la question et des documents récupérés.

Le prompt est transmis au modèle NVIDIA Nemotron.

Le modèle génère une réponse en langage naturel.

La réponse est renvoyée à l'utilisateur par l'intermédiaire de FastAPI.

5. Justification des choix techniques

5.1. NVIDIA comme fournisseur du modèle de langage

Le projet utilise NVIDIA comme fournisseur d'accès au modèle de langage, grâce à l'intégration ChatNVIDIA de LangChain.

Ce choix permet :

D'utiliser un modèle de langage distant sans devoir l'héberger localement.

De limiter les contraintes matérielles liées à l'exécution d'un grand modèle.

De séparer la recherche documentaire locale de la génération des réponses.

De faciliter l'intégration du modèle dans le pipeline RAG.

L'accès au service est réalisé avec une clé API NVIDIA stockée dans le fichier .env.

5.2. Choix du modèle NVIDIA Nemotron

Le modèle utilisé est :

nvidia/nemotron-3-ultra-550b-a55b

Il est appelé via ChatNVIDIA et intervient lors de la génération des réponses.

Le modèle reçoit la question de l'utilisateur ainsi que le contexte constitué à partir des événements retrouvés dans FAISS.

Les paramètres de génération utilisés sont :

Paramètre

Valeur

Modèle

nvidia/nemotron-3-ultra-550b-a55b

Température

0

Nombre maximal de tokens

400

La température à 0 permet de limiter la variabilité des réponses. La limite de 400 tokens permet de maîtriser leur longueur.

Ce choix permet de produire des réponses contextualisées à partir des informations événementielles disponibles.

5.3. Choix du modèle d'embeddings

Le modèle sentence-transformers/all-MiniLM-L6-v2 est utilisé pour transformer les textes des événements en vecteurs numériques.

Il a été retenu pour son compromis entre rapidité de calcul, taille du modèle et capacité de représentation sémantique.

Les embeddings permettent de rapprocher des formulations différentes qui expriment une intention similaire. La recherche ne dépend donc pas uniquement de la présence exacte des mêmes mots dans la question et dans les descriptions des événements.

5.4. Choix de FAISS

FAISS est utilisé pour stocker les embeddings et effectuer des recherches de similarité vectorielle.

Il permet de retrouver les documents les plus proches de la question de l'utilisateur sans dépendre d'une base vectorielle distante.

Cette solution est adaptée au volume actuel du projet et permet de conserver localement l'index utilisé par le chatbot.

5.5. Justification de la taille des chunks

Le découpage des documents est réalisé avec les paramètres suivants :

Paramètre

Valeur

Taille maximale d'un chunk

600 caractères

Chevauchement (overlap)

100 caractères

Événements indexés lors de la dernière construction

46

Chunks obtenus

182

La taille de 600 caractères permet de conserver des informations suffisamment riches dans chaque segment, tout en facilitant la recherche ciblée.

Le chevauchement de 100 caractères permet de conserver une partie du contexte entre deux segments successifs. Il limite ainsi le risque de perdre une information située à la frontière entre deux chunks.

Ces paramètres constituent un choix initial adapté au jeu de données actuel. Une comparaison expérimentale avec d'autres tailles permettrait de vérifier leur influence sur la pertinence des résultats.

5.6. Choix de FastAPI et Docker

FastAPI permet d'exposer le chatbot sous la forme d'une API REST et de rendre ses fonctionnalités accessibles à d'autres applications.

Docker permet de regrouper l'application et ses dépendances dans un environnement reproductible.

Le conteneur utilise l'index FAISS disponible dans un volume persistant et communique avec le service NVIDIA distant pour la génération des réponses.

6. Structure du projet

projet7events/
│
├── data/
│   ├── events_raw.json
│   ├── events_raw_backup.json
│   └── events_clean.csv
│
├── scripts/
│   ├── fetch_events.py
│   ├── preprocess_events.py
│   ├── build_vectorstore.py
│   ├── create_evaluation_dataset.py
│   ├── search_vectorstore.py
│   ├── rag_chatbot.py
│   └── evaluate_chatbot.py
│
├── tests/
│   ├── jeu_test_annote.csv
│   ├── resultats_evaluation.csv
│   ├── test_api.py
│   ├── test_build_vectorstore.py
│   ├── test_environment.py
│   ├── test_fetch_events.py
│   ├── test_preprocess_events.py
│   └── test_rag_chatbot.py
│
├── vectorstore/
│   └── events_faiss/
│
├── api.py
├── requirements.txt
├── Dockerfile
├── .dockerignore
├── .gitignore
└── README.md

7. Installation

7.1. Prérequis

Python 3.11

Git

Docker (pour le déploiement conteneurisé)

Une clé API NVIDIA valide

7.2. Récupération du projet

Cloner le dépôt Git :

git clone https://github.com/mansour-ndoye/projet7events.git
cd projet7events

7.3. Création de l'environnement virtuel

python -m venv .venv

Activer l'environnement sous Windows PowerShell :

.venv\Scripts\Activate.ps1

7.4. Installation des dépendances

pip install -r requirements.txt

8. Configuration

Créer un fichier .env à la racine du projet.

Y ajouter la clé API NVIDIA :

NVIDIA_API_KEY=VOTRE_CLE_API_NVIDIA

Remplacer VOTRE_CLE_API_NVIDIA par une clé personnelle valide.

Le fichier .env contient des informations sensibles. Il ne doit jamais être publié dans le dépôt Git. Il est exclu du versionnement grâce au fichier .gitignore.

9. Exécution du pipeline de données

Les étapes de préparation des données sont exécutées depuis la racine du projet.

Collecter les événements :

python -m scripts.fetch_events

Nettoyer les données :

python -m scripts.preprocess_events

Construire l'index vectoriel FAISS :

python -m scripts.build_vectorstore

Ces opérations permettent de récupérer les événements, de les nettoyer, de générer leurs embeddings et de construire l'index utilisé par le chatbot.

10. Lancer le chatbot

Depuis la racine du projet, exécuter :

python -m scripts.rag_chatbot

Exemple de question :

Quels événements musicaux sont prévus à Tours ?

Le chatbot recherche les événements correspondants dans FAISS, applique les filtres nécessaires et utilise NVIDIA Nemotron pour générer une réponse en langage naturel.

11. Lancer l'API FastAPI

Démarrer le serveur :

python -m uvicorn api:app --reload

L'API est accessible à l'adresse :

http://127.0.0.1:8000

La documentation interactive est disponible à l'adresse :

http://127.0.0.1:8000/docs

L'API expose notamment un endpoint /ask permettant d'interroger le chatbot.

12. Tests et évaluation

12.1. Tests unitaires

Les tests automatisés sont réalisés avec Pytest.

Commande d'exécution :

python -m pytest -v

Résultat de la dernière exécution :

Indicateur

Résultat

Tests exécutés

30

Tests réussis

30

Tests échoués

0

Avertissements

2

Les tests couvrent notamment :

Les endpoints de l'API FastAPI.

La collecte OpenAgenda, notamment la pagination, les filtres et les erreurs réseau.

Le nettoyage et le prétraitement des données.

La création des documents et des chunks.

La construction et la sauvegarde de l'index FAISS.

Le fonctionnement du chatbot RAG.

Certains éléments de configuration de l'environnement.

Deux avertissements liés à des dépendances ont été observés. Ils n'ont pas empêché la réussite des tests.

12.2. Évaluation sur un jeu de questions annotées

Le chatbot est également évalué à partir d'un jeu de 20 questions annotées, enregistré dans :

tests/jeu_test_annote.csv

L'évaluation est exécutée avec la commande :

python -m scripts.evaluate_chatbot

Les résultats sont enregistrés dans :

tests/resultats_evaluation.csv

12.3. Indicateurs d'évaluation

L'évaluation actuelle utilise les indicateurs suivants :

Précision (Precision)

Elle mesure la proportion des événements retrouvés qui sont pertinents par rapport aux événements attendus.

Rappel (Recall)

Il mesure la proportion des événements attendus qui ont effectivement été retrouvés.

Score F1

Il représente un compromis entre la précision et le rappel.

Indicateur heuristique de fidélité

Un indicateur simplifié vérifie la présence de titres d'événements connus dans la réponse générée et les compare aux documents récupérés.

Cet indicateur constitue une approximation technique et ne mesure pas complètement la fidélité sémantique de la réponse au contexte fourni.

12.4. Résultats et observations

L'évaluation a été exécutée sur les 20 questions du jeu de test.

Les résultats montrent que plusieurs recherches par ville, par thématique et par période retrouvent correctement les événements attendus. Certaines requêtes présentent toutefois un rappel inférieur à 1, ce qui indique que tous les événements attendus ne sont pas systématiquement retrouvés.

Le test T12, consacré aux expositions, a permis de vérifier la recherche thématique indépendamment du filtre temporel normal du chatbot. L'option d'inclusion des événements passés a été activée spécifiquement pour ce test.

Résultat du test T12 :

Indicateur

Résultat

Précision

1,00

Rappel

1,00

F1

1,00

Indicateur heuristique de fidélité

1,00

Le test T20, portant sur une recherche volontairement sans rapport avec les événements disponibles (« fusées intergalactiques à Tours »), permet de vérifier que le chatbot ne retourne pas automatiquement tous les événements d'une ville lorsqu'une requête est hors sujet.

Les résultats détaillés des 20 questions sont disponibles dans tests/resultats_evaluation.csv.

12.5. Limites de l'évaluation et perspectives

L'évaluation actuelle présente plusieurs limites :

Les métriques précision, rappel et F1 mesurent principalement la qualité de la récupération documentaire.

L'indicateur heuristique de fidélité ne constitue pas une véritable évaluation sémantique des réponses.

Les questions pour lesquelles aucun événement n'est attendu doivent être interprétées séparément. Une absence de résultat ne doit pas être automatiquement assimilée à une performance parfaite.

Une amélioration prévue consiste à intégrer le framework Ragas afin d'évaluer plus précisément le système RAG avec les métriques suivantes :

Métrique Ragas

Objectif

Faithfulness

Mesurer la fidélité de la réponse au contexte récupéré

Answer Relevancy

Mesurer la pertinence de la réponse par rapport à la question

Context Precision

Évaluer la pertinence des documents récupérés

Context Recall

Évaluer la capacité à retrouver les informations nécessaires

Cette intégration permettra de compléter les métriques de récupération actuelles par une évaluation plus approfondie de la qualité des réponses générées.

Important : ces métriques Ragas constituent une amélioration prévue et ne sont pas encore intégrées dans l'évaluation actuelle.

13. Déploiement avec Docker

13.1. Construction de l'image

Depuis la racine du projet :

docker build -t puls-events .

13.2. Lancement du conteneur

Sous Windows PowerShell :

docker run --env-file .env -p 8000:8000 -v "${PWD}/vectorstore:/app/vectorstore" puls-events

Le conteneur utilise :

Le fichier .env pour accéder à la clé API NVIDIA.

Le port 8000 pour exposer l'API FastAPI.

Un volume persistant pour accéder à l'index FAISS.

L'API est ensuite accessible à l'adresse :

http://localhost:8000/docs

Le conteneur doit disposer d'un accès réseau au service NVIDIA distant.

14. Sources des données

Les événements culturels sont collectés à partir de l'API OpenAgenda.

Le périmètre actuel concerne le département d'Indre-et-Loire.

Les données sont actualisées en exécutant le script de collecte :

python -m scripts.fetch_events

Les données collectées sont ensuite nettoyées et indexées avant d'être utilisées par le chatbot.

15. Améliorations possibles

Plusieurs évolutions peuvent être envisagées :

Étendre la couverture géographique à d'autres départements.

Améliorer le rappel des recherches thématiques.

Intégrer une évaluation complète avec Ragas.

Comparer plusieurs modèles d'embeddings.

Comparer différentes tailles de chunks et de chevauchement.

Ajouter une interface utilisateur dédiée.

Améliorer la gestion des erreurs et des limites de l'API NVIDIA.

Enrichir le jeu de questions annotées pour couvrir davantage de situations.

16. Auteur

Projet réalisé dans le cadre du parcours Data Scientist — Projet 7.

Puls-Events : un assistant intelligent pour découvrir les événements culturels en Indre-et-Loire.