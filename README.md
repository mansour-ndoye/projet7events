Puls-Events — Chatbot de recommandation d'événements culturels

1. Présentation du projet

Puls-Events est un chatbot intelligent permettant de rechercher des événements culturels en Indre-et-Loire à partir de questions formulées en langage naturel.

Le projet repose sur une architecture RAG (Retrieval-Augmented Generation) qui combine :

Une collecte de données provenant de l'API OpenAgenda.

Un traitement et un nettoyage des événements.

Une recherche sémantique avec FAISS.

Un modèle de langage NVIDIA pour générer les réponses.

L'objectif est de proposer des événements pertinents en fonction de la ville, de la date et du thème recherchés.

2. Fonctionnalités

Recherche d'événements par ville.

Recherche par thématique : musique, spectacles, expositions, emploi, formation, patrimoine, visites et jeune public.

Filtrage par date et période.

Suppression des événements en double.

Génération de réponses en français avec NVIDIA.

API REST développée avec FastAPI.

Évaluation du système sur un jeu de 20 questions annotées.

3. Technologies utilisées

Composant

Technologie

Langage

Python

Collecte des données

API OpenAgenda

Traitement des données

Pandas

Embeddings

Sentence Transformers

Modèle d'embeddings

all-MiniLM-L6-v2

Base vectorielle

FAISS

Orchestration RAG

LangChain

Modèle de langage

NVIDIA Nemotron 3 Ultra

API

FastAPI

Tests

Pytest

Conteneurisation

Docker

4. Architecture du projet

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

5. Installation

Cloner le dépôt :

git clone https://github.com/mansour-ndoye/projet7events.git
cd projet7events

Créer un environnement virtuel :

python -m venv .venv

Activer l'environnement sous Windows :

.venv\Scripts\Activate.ps1

Installer les dépendances :

pip install -r requirements.txt

6. Configuration

Créer un fichier .env à la racine du projet :

NVIDIA_API_KEY=VOTRE_CLE_API_NVIDIA

Remplacer VOTRE_CLE_API_NVIDIA par une clé personnelle valide.

Ne jamais publier ce fichier ni partager sa clé API. Le fichier .env doit rester exclu du dépôt Git.

7. Exécution du pipeline de données

Collecter les événements :

python -m scripts.fetch_events

Nettoyer les données :

python -m scripts.preprocess_events

Construire l'index vectoriel FAISS :

python -m scripts.build_vectorstore

Ces étapes permettent de récupérer les événements, de les nettoyer et de préparer la base utilisée par le chatbot.

8. Lancer le chatbot

Depuis la racine du projet :

python -m scripts.rag_chatbot

Exemple de question :

Quels événements musicaux sont prévus à Tours ?

Le chatbot recherche les événements correspondants dans FAISS, applique les filtres nécessaires et utilise NVIDIA Nemotron pour générer une réponse en langage naturel.

9. Lancer l'API FastAPI

Démarrer le serveur :

python -m uvicorn api:app --reload

Documentation interactive :

http://127.0.0.1:8000/docs

L'API expose notamment un endpoint /ask permettant d'interroger le chatbot.

10. Tests et évaluation

Lancer les tests automatisés :

python -m pytest -q

Résultat obtenu lors de la dernière exécution :

23 passed, 2 warnings

Le projet comprend également un jeu de 20 questions annotées permettant d'évaluer la pertinence des événements retrouvés.

Lancer l'évaluation :

python -m scripts.evaluate_chatbot

Les résultats sont enregistrés dans :

tests/resultats_evaluation.csv

Les indicateurs utilisés comprennent notamment la précision, le rappel et le score F1. La mesure automatique de fidélité disponible reste un indicateur simplifié et ne constitue pas une évaluation complète de la fidélité des réponses générées.

11. Docker

Construire l'image :

docker build -t puls-events .

Lancer le conteneur depuis PowerShell :

docker run --env-file .env -p 8000:8000 -v "${PWD}/vectorstore:/app/vectorstore" puls-events

L'API est ensuite accessible à l'adresse :

http://localhost:8000/docs

12. Sources des données

Les événements culturels sont collectés à partir de l'API OpenAgenda et filtrés sur le département d'Indre-et-Loire.

Les données sont actualisées en exécutant le script de collecte.

13. Améliorations possibles

Étendre la couverture géographique à d'autres départements.

Améliorer le rappel des recherches thématiques.

Renforcer l'évaluation automatique de la fidélité des réponses.

Ajouter une interface utilisateur dédiée.

Améliorer la gestion des erreurs et des limites de l'API NVIDIA.

14. Auteur

Projet réalisé dans le cadre du parcours Data Scientist — Projet 7.

Puls-Events : un assistant intelligent pour découvrir les événements culturels en Indre-et-Loire.