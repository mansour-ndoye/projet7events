
import csv
from pathlib import Path

from scripts.rag_chatbot import (
    load_vectorstore,
    create_llm,
    ask_chatbot,
    normalize_text,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT_DIR / "tests" / "jeu_test_annote.csv"
OUTPUT_FILE = ROOT_DIR / "tests" / "resultats_evaluation.csv"


def split_values(value):
    """Transforme une cellule CSV en liste de valeurs."""
    if not value or not value.strip():
        return []

    return [
        item.strip()
        for item in value.replace(";", "|").split("|")
        if item.strip()
    ]


def get_retrieved_documents(documents):
    """Élimine les doublons en conservant un document par UID."""
    unique = {}

    for document in documents:
        uid = str(document.metadata.get("uid", "")).strip()

        if uid and uid not in unique:
            unique[uid] = document

    return list(unique.values())


def calculate_relevance(expected_uids, retrieved_documents):
    """Calcule précision, rappel et F1 à partir des UID."""

    retrieved_uids = {
        str(doc.metadata.get("uid", "")).strip()
        for doc in retrieved_documents
        if doc.metadata.get("uid")
    }

    expected_uids = set(expected_uids)

    # Aucun événement n'est attendu pour cette question.
    if not expected_uids:
        return None, None, None

    relevant = expected_uids.intersection(retrieved_uids)

    precision = (
        len(relevant) / len(retrieved_uids)
        if retrieved_uids else 0.0
    )

    recall = len(relevant) / len(expected_uids)

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return precision, recall, f1


def calculate_faithfulness(answer, retrieved_documents, vectorstore):
    """
    Mesure indicative de cohérence avec les sources :
    vérifie que les titres d'événements mentionnés dans la
    réponse figurent parmi les documents récupérés.

    Renvoie None si aucun titre n'est détecté.
    """

    retrieved_titles = {
        normalize_text(str(doc.metadata.get("title", "")))
        for doc in retrieved_documents
        if doc.metadata.get("title")
    }

    try:
        all_documents = vectorstore.docstore._dict.values()
    except AttributeError:
        return None

    known_titles = {
        normalize_text(str(doc.metadata.get("title", "")))
        for doc in all_documents
        if doc.metadata.get("title")
    }

    normalized_answer = normalize_text(answer)

    mentioned_titles = {
        title
        for title in known_titles
        if title and title in normalized_answer
    }

    # Aucun titre identifiable : mesure impossible.
    if not mentioned_titles:
        return None

    supported_titles = mentioned_titles.intersection(retrieved_titles)

    return len(supported_titles) / len(mentioned_titles)


def main():
    print("Chargement de la base vectorielle...")
    vectorstore = load_vectorstore()

    print("Chargement du modèle de langage...")
    llm = create_llm()

    print("Lecture du jeu de test...")
    with open(INPUT_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
        fieldnames = reader.fieldnames.copy()

    if "answer_source" not in fieldnames:
        fieldnames.append("answer_source")

    if not rows:
        print("Le jeu de test est vide.")
        return

    results = []

    for index, row in enumerate(rows, start=1):
        question = row["question"]

        print(f"\nTest {index}/{len(rows)} : {question}")

        try:
            answer, documents = ask_chatbot(
                question,
                vectorstore,
                llm,
                include_past_events=row.get("test_id") in (
                    "T02",
                    "T05",
                    "T07",
                    "T08",
                    "T12",
                ),
            )

            # Identification précise de l'origine de la réponse.
            if not documents:
                answer_source = "PYTHON_NO_DOCUMENTS"

            elif (
                "mais le modèle n'a pas généré de réponse." in answer
            ):
                answer_source = "NVIDIA_EMPTY_RESPONSE"

            else:
                answer_source = "LLM_NVIDIA"

            # Suppression des doublons avant le calcul des métriques.
            documents = get_retrieved_documents(documents)

            expected_uids = split_values(
                row.get("expected_event_uids", "")
            )

            precision, recall, f1 = calculate_relevance(
                expected_uids,
                documents,
            )

            faithfulness = calculate_faithfulness(
                answer,
                documents,
                vectorstore,
            )

            retrieved_titles = [
                str(doc.metadata.get("title", "Titre inconnu"))
                for doc in documents
            ]

            row["actual_answer"] = answer
            row["answer_source"] = answer_source
            row["retrieved_event_titles"] = " | ".join(retrieved_titles)

            row["relevance_score"] = (
                round(f1, 3) if f1 is not None else ""
            )

            row["faithfulness_score"] = (
                round(faithfulness, 3)
                if faithfulness is not None
                else ""
            )

            if precision is None:
                row["comments"] = (
                    "Précision, rappel et F1 : non calculables "
                    "(aucun événement attendu)"
                )
            else:
                row["comments"] = (
                    f"Précision={precision:.3f} ; "
                    f"Rappel={recall:.3f} ; "
                    f"F1={f1:.3f}"
                )

            if faithfulness is None:
                row["comments"] += (
                    " ; Fidélité non calculable automatiquement"
                )

            print(f"Origine de la réponse : {answer_source}")

            if precision is None:
                print("Précision, rappel et F1 : non calculables")
            else:
                print(f"Précision : {precision:.3f}")
                print(f"Rappel : {recall:.3f}")
                print(f"F1 : {f1:.3f}")

            if faithfulness is not None:
                print(f"Fidélité indicative : {faithfulness:.3f}")
            else:
                print("Fidélité : non calculable automatiquement")

        except Exception as error:
            print(
                f"Erreur sur le test "
                f"{row.get('test_id', index)} : {error}"
            )

            row["answer_source"] = "ERROR"
            row["actual_answer"] = ""
            row["retrieved_event_titles"] = ""
            row["relevance_score"] = ""
            row["faithfulness_score"] = ""
            row["comments"] = f"Erreur : {error}"

        results.append(row)

    # Sauvegarde des résultats sans modifier le jeu de test original.
    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\nÉvaluation terminée.")
    print(f"Résultats enregistrés dans : {OUTPUT_FILE}")

    # Bilan du nombre de réponses par origine.
    print("\n--- Bilan des sources de réponse ---")

    source_counts = {}

    for row in results:
        source = row.get("answer_source", "INCONNU")
        source_counts[source] = source_counts.get(source, 0) + 1

    for source, count in sorted(source_counts.items()):
        print(f"{source} : {count}")

    print(f"Total des questions : {len(results)}")


if __name__ == "__main__":
    main()
