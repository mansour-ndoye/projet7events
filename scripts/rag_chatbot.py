import re
import unicodedata
from pathlib import Path
from datetime import datetime, date, timedelta
from zoneinfo import ZoneInfo

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from dotenv import load_dotenv

load_dotenv()


VECTORSTORE_DIR = Path("vectorstore/events_faiss")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TIMEZONE = ZoneInfo("Europe/Paris")


def normalize_text(value):
    """Met le texte en minuscules et retire les accents pour faciliter les recherches."""
    text = str(value or "").lower()
    return "".join(
        char for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def get_date_information():
    """Récupère la date actuelle en heure française."""
    now = datetime.now(TIMEZONE)

    jours = [
        "lundi", "mardi", "mercredi", "jeudi",
        "vendredi", "samedi", "dimanche"
    ]
    mois = [
        "janvier", "février", "mars", "avril",
        "mai", "juin", "juillet", "août",
        "septembre", "octobre", "novembre", "décembre"
    ]

    def format_date(value):
        return (
            f"{jours[value.weekday()]} {value.day} "
            f"{mois[value.month - 1]} {value.year}"
        )

    tomorrow = now + timedelta(days=1)

    return (
        f"Aujourd'hui : {format_date(now)} "
        f"(date ISO : {now.strftime('%Y-%m-%d')})\n"
        f"Demain : {format_date(tomorrow)} "
        f"(date ISO : {tomorrow.strftime('%Y-%m-%d')})"
    )


def load_vectorstore():
    """Charge la base vectorielle FAISS."""
    if not VECTORSTORE_DIR.exists():
        raise FileNotFoundError(
            f"Base FAISS introuvable : {VECTORSTORE_DIR}. "
            "Exécute d'abord : python -m scripts.build_vectorstore"
        )

    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    return FAISS.load_local(
        str(VECTORSTORE_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )


def create_llm():
    """Initialise le modèle de langage NVIDIA."""
    llm = ChatNVIDIA(
        model="nvidia/nemotron-3.5-lightning-30b-a3b",
        temperature=0,
        max_completion_tokens=8192
    )

    # Délai d'attente maximal de 90 secondes
    llm._client.timeout = 90

    return llm

def build_context(documents):
    """Construit un contexte structuré contenant tous les événements."""

    context_parts = []

    for index, document in enumerate(documents, start=1):
        metadata = document.metadata

        title = metadata.get("title", "Titre inconnu")
        event_date = metadata.get("date_begin", "Date inconnue")
        city = metadata.get("city", "Ville inconnue")
        address = metadata.get("address", "Adresse inconnue")

        description = (document.page_content or "").strip()[:400]

        context_parts.append(
            f"""ÉVÉNEMENT {index}
Titre : {title}
Date : {event_date}
Ville : {city}
Adresse : {address}
Informations : {description}"""
        )

    return "\n\n".join(context_parts)



def get_next_week_range():
    """Retourne les dates du lundi au dimanche de la semaine prochaine."""
    today = datetime.now(TIMEZONE).date()
    days_until_monday = 7 - today.weekday()

    next_monday = today + timedelta(days=days_until_monday)
    next_sunday = next_monday + timedelta(days=6)

    return next_monday, next_sunday


def parse_event_date(raw_date):
    """Convertit une date d'événement en datetime avec fuseau horaire français."""
    if not raw_date:
        return None

    try:
        parsed = datetime.fromisoformat(str(raw_date).replace("Z", "+00:00"))

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=TIMEZONE)

        return parsed.astimezone(TIMEZONE)
    except (ValueError, TypeError):
        return None


def extract_requested_date(question):
    """Reconnaît quelques formats de date courants dans une question française."""
    text = normalize_text(question)

    # Formats ISO : 2027-08-15
    match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)
    if match:
        year, month, day = map(int, match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            return None

    # Formats français numériques : 15/08/2027 ou 15-08-2027
    match = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", text)

    if match:
        day, month, year = map(int, match.groups())
        try:
            return date(year, month, day)
        except ValueError:
            return None

    # Formats français écrits : 15 août 2027
    months = {
        "janvier": 1, "fevrier": 2, "mars": 3, "avril": 4,
        "mai": 5, "juin": 6, "juillet": 7, "aout": 8,
        "septembre": 9, "octobre": 10, "novembre": 11,
        "decembre": 12
    }

    match = re.search(
        r"\b(\d{1,2})\s+"
        r"(janvier|fevrier|mars|avril|mai|juin|juillet|aout|"
        r"septembre|octobre|novembre|decembre)\s+"
        r"(20\d{2})\b",
        text
    )
    if match:
        day = int(match.group(1))
        month = months[match.group(2)]
        year = int(match.group(3))
        try:
            return date(year, month, day)
        except ValueError:
            return None

    return None

def extract_date_range(query):
    """Extrait une plage de dates en français."""

    text = normalize_text(query.lower())

    months = {
        "janvier": 1,
        "fevrier": 2,
        "mars": 3,
        "avril": 4,
        "mai": 5,
        "juin": 6,
        "juillet": 7,
        "aout": 8,
        "septembre": 9,
        "octobre": 10,
        "novembre": 11,
        "decembre": 12
    }
       # Détection du mois prochain
    if "mois prochain" in text:
        today = datetime.now(TIMEZONE).date()

        if today.month == 12:
            next_month = 1
            next_year = today.year + 1
        else:
            next_month = today.month + 1
            next_year = today.year

        start_date = date(next_year, next_month, 1)

        if next_month == 12:
            end_date = date(next_year, 12, 31)
        else:
            end_date = date(next_year, next_month + 1, 1) - timedelta(days=1)

        return start_date, end_date

    # Détection d'un mois et d'une année :
    # Exemple : "en octobre 2026"
    month_pattern = (
        r"\b(?:en\s+)?("
        + "|".join(months.keys())
        + r")\s+(20\d{2})\b"
    )

    month_match = re.search(month_pattern, text)

    if month_match:
        month_name, year = month_match.groups()
        month_number = months[month_name]

        try:
            start_date = date(int(year), month_number, 1)

            if month_number == 12:
                end_date = date(int(year), 12, 31)
            else:
                end_date = date(int(year), month_number + 1, 1) - timedelta(days=1)

            return start_date, end_date

        except ValueError:
            return None

    # Détection d'une période entre deux dates :
    # Exemple : "entre le 5 et le 10 octobre 2026"
    pattern = (
        r"\bentre le\s+(\d{1,2})(?:er)?"
        r"(?:\s+([a-z]+))?"
        r"\s+et le\s+(\d{1,2})(?:er)?"
        r"\s+([a-z]+)\s+(20\d{2})\b"
    )

    match = re.search(pattern, text)

    if not match:
        return None

    start_day, start_month_name, end_day, end_month_name, year = match.groups()

    end_month = months.get(end_month_name)

    start_month = (
        months.get(start_month_name)
        if start_month_name
        else end_month
    )

    if not start_month or not end_month:
        return None

    try:
        start_date = date(int(year), start_month, int(start_day))
        end_date = date(int(year), end_month, int(end_day))

        if start_date > end_date:
            return None

        return start_date, end_date

    except ValueError:
        return None


def is_exposition(document):
    """Vérifie qu'un événement contient une indication explicite d'exposition."""
    metadata = document.metadata
    title = normalize_text(metadata.get("title", ""))
    content = normalize_text(document.page_content or "")
    text = f"{title} {content}"

    explicit_keywords = [
        "exposition",
        "expositions",
        "expo ",
        "expos ",
        "exposition photographique",
        "exposition artistique",
        "visite libre de l'exposition",
        "visite guidee de l'exposition",
        "exposition temporaire"
    ]

    return any(keyword in text for keyword in explicit_keywords)


def filter_events(question, documents, include_past_events=False):
    """Filtre les événements selon la date, la période et le thème demandés."""

    now = datetime.now(TIMEZONE)
    question_text = normalize_text(question)

    # Détection de la semaine prochaine
    next_week_requested = "semaine prochaine" in question_text
    next_week_range = get_next_week_range() if next_week_requested else None

    # Détection des dates
    requested_range = extract_date_range(question)
    requested_date = (
        None if requested_range else extract_requested_date(question)
    )

    year_match = re.search(r"\b(20\d{2})\b", question_text)
    requested_year = int(year_match.group(1)) if year_match else None

    # Définition des thèmes et de leurs mots-clés
    theme_filters = {
        "musique": {
            "question": [
                "musique", "musical", "musicaux", "musicale",
                "musicales", "concert", "concerts", "recital"
            ],
            "event": [
                "musique", "musical", "concert", "recital",
                "lieder", "chant trad", "musique trad",
                "chanson", "folk"
            ]
        },
        "spectacle": {
            "question": [
                "spectacle", "spectacles", "theatre", "piece",
                "representation", "comedie", "cirque"
            ],
            "event": [
                "spectacle", "theatre", "piece de theatre",
                "representation theatrale", "comedie", "cirque",
                "marionnettes", "danse", "conte",
                "lecture theatralisee", "performance artistique",
                "one-man-show", "one woman show"
            ]
        },
        "exposition": {
            "question": ["exposition", "expositions", "expo", "expos"],
            "event": ["exposition", "expo"]
        },
        "emploi": {
            "question": ["emploi", "travail", "recrutement", "recruter"],
            "event": [
                "emploi", "recrutement", "recruter",
                "offre d emploi", "recherche d emploi"
            ]
        },
        "formation": {
            "question": ["formation", "formations", "se former"],
            "event": [
                "formation", "formations", "apprentissage",
                "formation professionnelle"
            ]
        },
        "patrimoine": {
            "question": ["patrimoine", "historique", "monument"],
            "event": [
                "patrimoine",
                "patrimoine historique",
                "patrimoine culturel",
                "monument historique",
                "site historique",
                "chateau",
                "abbaye",
                "eglise",
                "cathedrale",
                "chapelle",
                "musee",
                "site patrimonial"
            ]
        },
        "visite": {
            "question": ["visite", "visites", "visiter"],
            "event": [
                "visite guidee",
                "visite libre",
                "parcours de visite",
                "visite du chateau",
                "visite du musee",
                "visite du monument",
                "visite du patrimoine",
                "visite touristique",
                "visite culturelle",
                "visite historique"
            ]
        },
        "jeune_public": {
            "question": [
                "jeune enfant", "jeunes enfants", "petite enfance",
                "tout petit", "tout-petit", "famille", "familial"
            ],
            "event": [
                "jeune public", "petite enfance", "enfant",
                "enfants", "tout petit", "famille", "familial"
            ]
        }
    }

    # Identification du thème demandé
    requested_theme = None

    for theme, rules in theme_filters.items():
        if any(term in question_text for term in rules["question"]):
            requested_theme = theme
            break

    filtered = []

    for document in documents:
        metadata = document.metadata

        # Vérification de la date de l'événement
        event_date = parse_event_date(metadata.get("date_begin"))

        if event_date is None:
            continue

        event_day = event_date.date()
        today = now.date()

        # Exclure les événements passés sauf demande explicite
        if not include_past_events and event_day < today:
            continue

        # Filtrage par période
        if requested_range:
            start_date, end_date = requested_range

            if not (start_date <= event_day <= end_date):
                continue

        # Filtrage par date précise
        if requested_date and event_day != requested_date:
            continue

        # Filtrage par année
        if requested_year and event_day.year != requested_year:
            continue

        # Filtrage de la semaine prochaine
        if next_week_requested:
            next_monday, next_sunday = next_week_range

            if not (next_monday <= event_day <= next_sunday):
                continue


        # Préparation du texte à analyser
        title = normalize_text(metadata.get("title", ""))
        category = normalize_text(metadata.get("category", ""))
        keywords = normalize_text(metadata.get("keywords", ""))
        description = normalize_text(metadata.get("description", ""))
        long_description = normalize_text(metadata.get("long_description", ""))
        page_content = normalize_text(document.page_content or "")


        event_text = " ".join([
            title,
            category,
            keywords,
            description,
            long_description,
            page_content
        ])


        # Filtrage selon le thème demandé
        if requested_theme:
            if requested_theme == "exposition":
                if not is_exposition(document):
                    continue

            else:
                event_keywords = theme_filters[requested_theme]["event"]

                if requested_theme == "patrimoine":
                    strong_terms = [
                        "patrimoine",
                        "monument historique",
                        "site historique",
                        "site patrimonial",
                        "patrimoine culturel",
                        "patrimoine historique"
                    ]
                    identity_text = " ".join([title, category, keywords])
                    weak_terms = [
                        "chateau", "abbaye", "eglise",
                        "cathedrale", "chapelle", "musee"
                    ]
                    matches_theme = (
                        any(term in event_text for term in strong_terms)
                        or any(term in identity_text for term in weak_terms)
                    )
                else:
                    matches_theme = any(
                        keyword in event_text for keyword in event_keywords
                    )

                if not matches_theme:
                    continue

        filtered.append(document)

    return filtered


def remove_duplicate_events(documents):
    """Supprime les doublons à partir de l'UID ou du titre, de la date et de la ville."""
    unique_documents = []
    seen = set()

    for document in documents:
        metadata = document.metadata
        uid = metadata.get("uid")

        if uid:
            key = ("uid", str(uid))
        else:
            key = (
                normalize_text(metadata.get("title", "")),
                str(metadata.get("date_begin", "")).strip(),
                normalize_text(metadata.get("city", ""))
            )

        if key not in seen:
            seen.add(key)
            unique_documents.append(document)

    return unique_documents

def search_by_city(question, vectorstore):
    """Récupère uniquement les événements de la ville demandée."""

    if not hasattr(vectorstore, "docstore"):
        return None

    if not hasattr(vectorstore.docstore, "_dict"):
        return None

    question_normalized = normalize_text(question)

    cities = {
        str(doc.metadata.get("city", "")).strip()
        for doc in vectorstore.docstore._dict.values()
        if doc.metadata.get("city")
    }

    matching_city = None

    # Recherche de la ville exacte dans la question
    for city in sorted(cities, key=len, reverse=True):
        city_normalized = normalize_text(city)

        pattern = r"(?<!\w)" + re.escape(city_normalized) + r"(?!\w)"

        if re.search(pattern, question_normalized):
            matching_city = city
            break

    print(f"Ville détectée : {matching_city}")

    if not matching_city:
        return None

    # Récupération uniquement des événements de cette ville
    documents = [
        doc
        for doc in vectorstore.docstore._dict.values()
        if normalize_text(doc.metadata.get("city", "")) == normalize_text(matching_city)
    ]

    print(f"Événements récupérés pour {matching_city} : {len(documents)}")

    return documents

def requests_past_events(question):
    """Détecte si l'utilisateur demande explicitement des événements passés."""

    question_text = normalize_text(question)

    past_indicators = [
        "evenements passes",
        "evenements passés",
        "evenements qui ont eu lieu",
        "evenements ayant eu lieu",
        "evenements qui se sont deroules",
        "evenements qui se sont produits",
        "evenements precedents",
        "evenements de l'annee derniere",
        "evenements de l'an dernier",
        "historique des evenements",
        "quels evenements ont eu lieu",
        "quelles manifestations ont eu lieu"
    ]

    return any(
        indicator in question_text
        for indicator in past_indicators
    )

def ask_chatbot(
    question,
    vectorstore,
    llm,
    include_past_events=False,
    generate_response=True
):
    """Recherche les événements et génère une réponse fiable."""

    question_text = normalize_text(question)
    # Autoriser les événements passés si la demande le précise
    if requests_past_events(question):
        include_past_events = True

    # Détection des critères temporels
    year_requested = bool(re.search(r"\b20\d{2}\b", question_text))

    requested_range = extract_date_range(question)

    requested_date = (
        None if requested_range else extract_requested_date(question)
    )

    next_week_requested = "semaine prochaine" in question_text

    # Détection des recherches thématiques ou temporelles
    broad_filtered_search = (
        year_requested
        or requested_date is not None
        or requested_range is not None
        or next_week_requested
        or "concert" in question_text
        or "exposition" in question_text
        or "expos" in question_text
        or "spectacle" in question_text
        or "theatre" in question_text
    )

    # --------------------------------------------------
    # 1. RECHERCHE DES ÉVÉNEMENTS
    # --------------------------------------------------

    # Recherche géographique prioritaire
    city_documents = search_by_city(question, vectorstore)

    if city_documents is not None:
        print(
            f"Événements récupérés pour la ville : "
            f"{len(city_documents)}"
        )

        documents = city_documents

    else:
        # Recherche vectorielle classique
        index = getattr(vectorstore, "index", None)

        theme_search_terms = [
            "musique", "musical", "concert", "recital",
            "spectacle", "theatre", "comedie", "cirque",
            "exposition", "expo",
            "emploi", "travail", "recrutement",
            "formation", "formations", "se former",
            "patrimoine", "historique", "monument",
            "visite", "visites", "visiter",
            "famille", "familial", "enfant", "enfants"
        ]

        theme_requested = any(
            term in question_text for term in theme_search_terms
        )

        k = (
            index.ntotal
            if index is not None and (
                broad_filtered_search or theme_requested
            )
            else 50
        )

        documents = vectorstore.similarity_search(question, k=k)

    print(f"Avant filtrage : {len(documents)}")

    # --------------------------------------------------
    # 2. FILTRAGE DES ÉVÉNEMENTS
    # --------------------------------------------------
    documents = filter_events(
        question,
        documents,
        include_past_events=include_past_events
    )

    # Vérification de la pertinence du sujet pour les recherches par ville
    if city_documents is not None:
        generic_words = {
            "quels", "quelles", "quel", "quelle", "sont", "est",
            "les", "des", "du", "de", "la", "le", "un", "une",
            "a", "au", "aux", "en", "dans", "pour", "sur",
            "proposes", "propose", "organises", "organise",
            "trouver", "cherche", "chercher",
            "evenement", "evenements", "ville"
        }

        known_themes = {
            "musique", "musical", "musicaux", "musicale",
            "concert", "concerts", "recital", "spectacle",
            "spectacles", "theatre", "piece", "comedie",
            "cirque", "exposition", "expositions", "expo",
            "emploi", "travail", "recrutement", "recruter",
            "formation", "formations", "patrimoine",
            "historique", "monument", "visite", "visites",
            "famille", "familial", "enfant", "enfants"
        }

        import unicodedata

        def fold_accents(value):
            return (
                unicodedata.normalize("NFKD", str(value))
                .encode("ascii", "ignore")
                .decode("ascii")
                .lower()
            )

        question_terms = set(
            re.findall(r"[a-z0-9]+", fold_accents(question_text))
        )

        city_terms = set()
        for document in city_documents:
            city = normalize_text(
                document.metadata.get("city", "")
            )
            city_terms.update(city.split())

        specific_terms = question_terms - generic_words - city_terms

        has_known_theme = any(
            theme in question_terms for theme in known_themes
        )

        if specific_terms and not has_known_theme:
            relevant_documents = []

            for document in documents:
                metadata = document.metadata

                event_text = normalize_text(
                    " ".join([
                        str(metadata.get("title", "")),
                        str(metadata.get("category", "")),
                        str(metadata.get("keywords", "")),
                        str(metadata.get("description", "")),
                        str(metadata.get("long_description", "")),
                        str(document.page_content or "")
                    ])
                )

                event_terms = set(
                    re.findall(r"[a-z0-9]+", fold_accents(event_text))
                )

                if specific_terms.intersection(event_terms):
                    relevant_documents.append(document)

            documents = relevant_documents

    print(f"Après filtrage : {len(documents)}")

    # --------------------------------------------------
    # 3. SUPPRESSION DES DOUBLONS
    # --------------------------------------------------

    documents = remove_duplicate_events(documents)

    print(f"Après suppression des doublons : {len(documents)}")
    # Mode recherche seule pour l'évaluation Ragas
    if not generate_response:
        return "", documents

    # Nombre total avant limitation
    total_events = len(documents)

    print(f"Nombre total d'événements trouvés : {total_events}")

    # --------------------------------------------------
    # 4. GESTION DES RECHERCHES SANS RÉSULTAT
    # --------------------------------------------------

    if not documents:

        if requested_range:
            start, end = requested_range

            message = (
                "Aucun événement n'est prévu entre le "
                f"{start.strftime('%d/%m/%Y')} et le "
                f"{end.strftime('%d/%m/%Y')}."
            )

        elif requested_date:
            date_label = requested_date.strftime("%d/%m/%Y")

            message = (
                "Aucun événement n'est prévu à la date demandée : "
                f"{date_label}."
            )

        elif next_week_requested:
            start, end = get_next_week_range()

            message = (
                "Aucun événement correspondant n'a été trouvé entre "
                f"le {start.strftime('%d/%m/%Y')} et le "
                f"{end.strftime('%d/%m/%Y')}."
            )

        else:
            message = (
                "Je n'ai trouvé aucun événement correspondant "
                "aux critères demandés dans les données disponibles."
            )

        return message, []

    # --------------------------------------------------
    # 5. LIMITATION À 10 ÉVÉNEMENTS
    # --------------------------------------------------


    events = []

    for document in documents[:10]:

        metadata = document.metadata

        title = metadata.get("title", "Événement sans titre")
        date_begin = metadata.get("date_begin", "")
        city = metadata.get("city", "Ville non renseignée")
        address = metadata.get("address", "")

        events.append({
            "title": title,
            "date": date_begin,
            "city": city,
            "address": address
        })

    if not events:
        return (
            "Je n'ai trouvé aucun événement correspondant "
            "aux critères demandés dans les données disponibles."
        ), []

    # --------------------------------------------------
    # 6. CONSTRUCTION DE LA LISTE DES ÉVÉNEMENTS
    # --------------------------------------------------

    # --------------------------------------------------
    # 7. GÉNÉRATION DE LA RÉPONSE
    # --------------------------------------------------

    # Construction du contexte et génération avec le LLM
    # Limitation du contexte transmis au LLM
    context = build_context(documents[:10])

    prompt = f"""
    Tu es un assistant spécialisé dans les événements culturels.

    Date actuelle :
    {get_date_information()}

    Question de l'utilisateur :
    {question}

    Événements disponibles dans la base :
    {context}

    Consignes obligatoires :
    1. Réponds toujours en français.
    2. Réponds directement à la question de l'utilisateur.
    3. Utilise uniquement les informations présentes dans le contexte.
    4. N'invente aucun événement, aucune date, ville, adresse ou information.
    5. Sélectionne uniquement les événements qui correspondent précisément à la demande.
    6. Adapte ta réponse au type de question :
    - Si l'utilisateur demande des événements, présente les événements correspondants.
    - S'il demande une date, donne la date.
    - S'il demande un lieu, donne le lieu.
    - S'il demande un tarif, donne le tarif disponible.
    - S'il demande une description, présente la description disponible.
    7. Si plusieurs événements correspondent, présente-les sous forme de liste.
    8. Ne répète aucun événement.
    9. Ne donne pas d'informations générales sans rapport direct avec la question.
    10. Si une information demandée est absente du contexte, indique-le clairement.
    11. Si aucun événement ne correspond à la question, indique qu'aucun événement correspondant n'a été trouvé.
    12. Privilégie des réponses précises, utiles et concises.
    13. N'ajoute aucune introduction inutile et ne répète pas la question.
"""

    # Vérification de la connexion au LLM
    # Génération de la réponse avec le LLM NVIDIA
    print("Longueur du prompt :", len(prompt), "caractères")
    print("Nombre de documents transmis :", len(documents[:10]))
    response = llm.invoke(prompt)
    answer = response.content.strip() if response.content else ""

    if not answer:
        answer = (
            f"{total_events} événement(s) trouvé(s), "
            "mais le modèle n'a pas généré de réponse."
        )

    return answer, documents

def main():
    print("=== CHATBOT RAG PULS-EVENTS ===")

    print("Chargement de FAISS...")
    vectorstore = load_vectorstore()

    print("Chargement du modèle NVIDIA...")
    llm = create_llm()

    question = input("\nPosez votre question sur les événements : ")

    answer, documents = ask_chatbot(question, vectorstore, llm)

    print("\n=== RÉPONSE DU CHATBOT ===\n")
    print(answer)

    print("\n=== ÉVÉNEMENTS RÉCUPÉRÉS PAR FAISS ===\n")

    if not documents:
        print("Aucun événement récupéré.")
    else:
        for index, document in enumerate(documents, start=1):
            metadata = document.metadata
            print(
                f"{index}. "
                f"{metadata.get('title', 'Titre inconnu')} | "
                f"{metadata.get('city', 'Ville inconnue')} | "
                f"{metadata.get('date_begin', 'Date inconnue')}"
            )


if __name__ == "__main__":
    main()