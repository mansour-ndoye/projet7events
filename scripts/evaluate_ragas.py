
import time
import os
import asyncio
import csv
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from instructor import Mode

from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings

from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
)

from scripts.rag_chatbot import (
    load_vectorstore,
    create_llm,
    ask_chatbot,
)


ROOT = Path(__file__).resolve().parent.parent

TEST_FILE = ROOT / "tests" / "jeu_test_annote.csv"
EVENTS_FILE = ROOT / "data" / "events_clean.csv"
OUTPUT_FILE = ROOT / "tests" / "resultats_ragas.csv"


def split_values(value):
    """Sépare les UID et supprime les doublons."""
    if not value:
        return []

    values = value.replace("|", ";").split(";")

    return list(dict.fromkeys(
        item.strip() for item in values if item.strip()
    ))


def load_events():
    """Charge les événements nettoyés, indexés par UID."""
    with open(EVENTS_FILE, encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        return {
            row["uid"]: row
            for row in reader
            if row.get("uid")
        }


def build_reference(uids, events):
    """Construit une référence à partir des événements attendus."""
    references = []

    for uid in uids:
        event = events.get(uid)

        if event is None:
            continue

        title = event.get("title", "")
        city = event.get("city", "")
        date = event.get("date_begin", "")

        references.append(
            f"Événement : {title} ; "
            f"ville : {city} ; "
            f"date : {date}."
        )

    return "\n".join(references)


async def calculate_metric(metric, **kwargs):
    """Calcule une métrique avec reprise en cas de limitation NVIDIA."""

    delays = [20, 40, 80]

    for attempt in range(4):
        try:
            result = await metric.ascore(**kwargs)

            if result.value is None:
                return "", ""

            return round(float(result.value), 3), ""

        except Exception as error:
            message = str(error).replace("\n", " ")[:500]

            is_rate_limit = (
                "429" in message
                or "Too Many Requests" in message
                or "RateLimitError" in message
            )

            if not is_rate_limit or attempt == 3:
                return "", message

            wait = delays[attempt]

            print(
                f"  Limitation NVIDIA. "
                f"Nouvel essai dans {wait} secondes..."
            )

            await asyncio.sleep(wait)

    return "", "Échec après plusieurs tentatives"


def save_results(results, output_fields):
    """Sauvegarde les résultats immédiatement."""

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=output_fields,
            delimiter=",",
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(results)


def ask_chatbot_with_retry(
    question,
    vectorstore,
    llm,
    include_past_events=False,
    max_attempts=3,
    generate_response=True,
):
    """Relance le chatbot en cas d'erreur temporaire."""

    for attempt in range(1, max_attempts + 1):
        try:
            return ask_chatbot(
                question,
                vectorstore,
                llm,
                include_past_events=include_past_events,
                generate_response=generate_response,
            )

        except Exception as error:
            if attempt == max_attempts:
                raise

            wait_time = 5 * attempt

            print(
                f"  Nouvelle tentative {attempt + 1}/{max_attempts} "
                f"dans {wait_time} secondes : {error}"
            )

            time.sleep(wait_time)


async def reevaluate_t10_faithfulness():

    import pandas as pd

    load_dotenv(ROOT / ".env")

    api_key = os.environ.get("NVIDIA_API_KEY")

    if not api_key:
        raise ValueError("NVIDIA_API_KEY introuvable.")

    df = pd.read_csv(OUTPUT_FILE)

    row_index = df.index[df["test_id"] == "T10"][0]
    row = df.loc[row_index]

    contexts = json.loads(row["ragas_retrieved_contexts"])
    answer = row["actual_answer"]
    question = row["question"]

    print("Réévaluation de Faithfulness pour T10...")
    print("Contextes utilisés :", min(3, len(contexts)))

    nvidia_client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
    )

    evaluator_llm = llm_factory(
        "nvidia/nemotron-3.5-lightning-30b-a3b",
        provider="openai",
        client=nvidia_client,
        mode=Mode.JSON,
        temperature=0.0,
        max_tokens=8192,
    )

    metric = Faithfulness(llm=evaluator_llm)

    reduced_contexts = [
        context[:500] for context in contexts[:3]
    ]

    score, error = await calculate_metric(
        metric,
        user_input=question,
        response=answer,
        retrieved_contexts=reduced_contexts,
    )

    if error:
        print("Échec :", error)
        return

    df.loc[row_index, "faithfulness_score_ragas"] = score
    df.loc[row_index, "faithfulness_score_ragas_error"] = ""

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("Nouveau score Faithfulness T10 :", score)
    print("CSV sauvegardé.")


async def main():

    print("Chargement de FAISS...")
    vectorstore = load_vectorstore()

    print("Initialisation du modèle NVIDIA pour le chatbot...")
    chatbot_llm = create_llm()

    print("Initialisation du modèle NVIDIA comme juge Ragas...")
    load_dotenv(ROOT / ".env")

    api_key = os.environ.get("NVIDIA_API_KEY")

    if not api_key:
        raise ValueError(
            "NVIDIA_API_KEY introuvable. Vérifie le fichier .env."
        )

    nvidia_client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
    )

    evaluator_llm = llm_factory(
        "nvidia/nemotron-3-ultra-550b-a55b",
        provider="openai",
        client=nvidia_client,
        mode=Mode.JSON,
        temperature=0.0,
        max_tokens=8192,
    )

    print("Initialisation des embeddings Ragas...")

    evaluator_embeddings = HuggingFaceEmbeddings(
        model="sentence-transformers/all-MiniLM-L6-v2"
    )

    metrics = {
        "faithfulness_score_ragas": Faithfulness(
            llm=evaluator_llm
        ),
        "answer_relevancy_score": AnswerRelevancy(
            llm=evaluator_llm,
            embeddings=evaluator_embeddings,
        ),
        "context_precision_score": ContextPrecision(
            llm=evaluator_llm
        ),
        "context_recall_score": ContextRecall(
            llm=evaluator_llm
        ),
    }

    events = load_events()

    # Lecture des questions
    with open(
        TEST_FILE,
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)
        original_fields = reader.fieldnames
        test_rows = list(reader)

    score_fields = list(metrics.keys())

    error_fields = [
        f"{name}_error"
        for name in score_fields
    ]

    output_fields = list(dict.fromkeys(
        original_fields
        + score_fields
        + error_fields
        + [
            "ragas_reference",
            "ragas_retrieved_contexts",
        ]
    ))

    # Charger les résultats précédents
    existing_results = {}

    if OUTPUT_FILE.exists():

        print("Chargement des résultats précédents...")

        with open(
            OUTPUT_FILE,
            encoding="utf-8-sig",
            newline=""
        ) as file:

            reader = csv.DictReader(file)

            for previous_row in reader:
                test_id = previous_row.get("test_id")

                if test_id:
                    existing_results[test_id] = previous_row

    # Préparer une seule ligne par question
    # Les anciens résultats ne sont pas réutilisés.
    results = []

    for test_row in test_rows:

        row = dict(test_row)

        # Réinitialiser les réponses et contextes précédents
        row["actual_answer"] = ""
        row["retrieved_event_titles"] = ""
        row["ragas_reference"] = ""
        row["ragas_retrieved_contexts"] = ""

        # Réinitialiser les quatre scores et leurs erreurs
        for metric_name in score_fields:
            row[metric_name] = ""
            row[f"{metric_name}_error"] = ""

        results.append(row)

    save_results(results, output_fields)

    # Boucle principale
    for index, row in enumerate(results, start=1):

        test_id = row["test_id"]
        question = row["question"]

        print(
            f"\n[{index}/{len(results)}] "
            f"{test_id} : {question}"
        )

        expected_uids = split_values(
            row.get("expected_event_uids", "")
        )

        reference = build_reference(
            expected_uids,
            events
        )

        row["ragas_reference"] = reference

        # Identifier les tests à actualiser
        force_refresh_contexts = True

        # Réinitialiser uniquement les deux métriques de contexte
        if force_refresh_contexts:

            row["context_precision_score"] = ""
            row["context_precision_score_error"] = ""

            row["context_recall_score"] = ""
            row["context_recall_score_error"] = ""

        # Récupérer les données précédentes
        stored_contexts = row.get(
            "ragas_retrieved_contexts",
            ""
        )

        answer = row.get("actual_answer", "") or ""

        reuse_previous = bool(
            answer.strip() and stored_contexts.strip()
        ) and not force_refresh_contexts

        if reuse_previous:
            try:
                contexts = json.loads(stored_contexts)

                if not isinstance(contexts, list):
                    raise ValueError("Contextes invalides")

                print("  Réutilisation de la réponse précédente.")

            except (json.JSONDecodeError, TypeError, ValueError):
                reuse_previous = False

        # Nouvelle recherche si nécessaire
        if not reuse_previous:

            try:
                new_answer, documents = ask_chatbot_with_retry(
                    question,
                    vectorstore,
                    chatbot_llm,
                    include_past_events=(test_id == "T12"),
                    generate_response=True,
                )

                # Ne remplacer la réponse que pour les autres tests
                answer = new_answer

            except Exception as error:
                print(f"Erreur chatbot : {error}")
                documents = []
                answer = ""

            # Construction des contextes
            contexts = []
            seen_events = set()

            for doc in documents:

                if not doc.page_content or not doc.page_content.strip():
                    continue

                metadata = doc.metadata or {}

                title = metadata.get("title", "Titre inconnu")
                city = metadata.get("city", "Ville inconnue")
                date_begin = metadata.get(
                    "date_begin",
                    "Date inconnue"
                )

                # Identifier les doublons d'événements
                event_key = (
                    str(title).strip().casefold(),
                    str(city).strip().casefold(),
                    str(date_begin).strip(),
                )

                # Ne pas fusionner les documents sans titre identifiable
                if title and title != "Titre inconnu":
                    if event_key in seen_events:
                        continue

                    seen_events.add(event_key)

                context = (
                    f"Titre : {title}\n"
                    f"Ville : {city}\n"
                    f"Date : {date_begin}\n"
                    f"Description :\n"
                    f"{doc.page_content[:1200]}"
                )

                contexts.append(context)

                if len(contexts) >= 10:
                    break

            retrieved_titles = list(dict.fromkeys(
                doc.metadata.get("title", "")
                for doc in documents
                if doc.metadata.get("title")
            ))

            # Sauvegarder la réponse et les nouveaux contextes
            row["actual_answer"] = answer

            row["retrieved_event_titles"] = " | ".join(
                retrieved_titles
            )

            row["ragas_retrieved_contexts"] = json.dumps(
                contexts,
                ensure_ascii=False
            )

            save_results(results, output_fields)

        # Préparer les quatre métriques
        metric_inputs = {

            "faithfulness_score_ragas": {
                "user_input": question,
                "response": answer,
                "retrieved_contexts": [
                    context[:500] for context in contexts[:3]
                ] if test_id == "T10" else contexts,
            },

            "answer_relevancy_score": {
                "user_input": question,
                "response": answer,
            },

            "context_precision_score": {
                "user_input": question,
                "retrieved_contexts": contexts,
                "reference": reference,
            },

            "context_recall_score": {
                "user_input": question,
                "retrieved_contexts": contexts,
                "reference": reference,
            },
        }

        # Calcul des métriques manquantes
        for metric_name, metric in metrics.items():

            # Conserver les scores déjà calculés
            if row.get(metric_name, "") not in ("", None):

                print(
                    f"  {metric_name} : "
                    f"{row[metric_name]} (déjà calculé)"
                )

                continue

            row[metric_name] = ""
            row[f"{metric_name}_error"] = ""

            # Vérifier les données nécessaires
            if (
                metric_name == "faithfulness_score_ragas"
                and not contexts
            ):
                continue

            if (
                metric_name == "answer_relevancy_score"
                and not answer.strip()
            ):
                continue

            if (
                metric_name in (
                    "context_precision_score",
                    "context_recall_score",
                )
                and (not reference or not contexts)
            ):
                continue

            score, error = await calculate_metric(
                metric,
                **metric_inputs[metric_name],
            )

            row[metric_name] = score
            row[f"{metric_name}_error"] = error

            if error:
                print(
                    f"  {metric_name} : ERREUR - {error}"
                )
            else:
                print(
                    f"  {metric_name} : {score}"
                )

            # Sauvegarder après chaque métrique
            save_results(results, output_fields)

            await asyncio.sleep(3)

        save_results(results, output_fields)

    print("\nÉvaluation terminée.")
    print(f"Résultats enregistrés dans : {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
