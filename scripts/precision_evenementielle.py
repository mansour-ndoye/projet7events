import csv
import json
import re
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "tests" / "resultats_ragas.csv"
TEST_FILE = ROOT / "tests" / "jeu_test_annote.csv"
EVENTS_FILE = ROOT / "data" / "events_clean.csv"
OUTPUT_FILE = ROOT / "tests" / "precision_evenementielle.csv"

TEST_IDS = {"T01", "T02", "T03", "T04", "T05"}


def normalize(value):
    return re.sub(r"\s+", " ", str(value or "").strip().casefold())


def normalize_date(value):
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return dt.replace(tzinfo=None).isoformat(timespec="minutes")
    except ValueError:
        return str(value).strip()


def extract_context(text):
    fields = {}

    for field in ("Titre", "Ville", "Date"):
        match = re.search(
            rf"^{field}\s*:\s*(.+)$",
            text,
            re.MULTILINE | re.IGNORECASE
        )
        fields[field] = match.group(1).strip() if match else ""

    if not all(fields.values()):
        return None

    return (
        normalize(fields["Titre"]),
        normalize(fields["Ville"]),
        normalize_date(fields["Date"]),
    )


def main():
    # Index des événements sources : titre + ville + date -> UID(s)
    with open(EVENTS_FILE, encoding="utf-8-sig", newline="") as f:
        source_rows = list(csv.DictReader(f))

    source_index = {}

    for event in source_rows:
        key = (
            normalize(event["title"]),
            normalize(event["city"]),
            normalize_date(event["date_begin"]),
        )
        source_index.setdefault(key, []).append(str(event["uid"]).strip())

    # UID attendus par test
    with open(TEST_FILE, encoding="utf-8-sig", newline="") as f:
        test_rows = list(csv.DictReader(f))

    expected_by_test = {
        row["test_id"]: {
            uid.strip()
            for uid in row["expected_event_uids"].split(";")
            if uid.strip()
        }
        for row in test_rows
        if row["test_id"] in TEST_IDS
    }

    # Contextes récupérés
    with open(RESULTS_FILE, encoding="utf-8-sig", newline="") as f:
        result_rows = list(csv.DictReader(f))

    results = []

    for row in result_rows:
        test_id = row["test_id"]

        if test_id not in TEST_IDS:
            continue

        expected_uids = expected_by_test[test_id]
        contexts = json.loads(row["ragas_retrieved_contexts"] or "[]")

        retrieved_uids = []
        unmatched = []
        ambiguous = []

        for context in contexts:
            key = extract_context(context)

            if key is None:
                unmatched.append("Contexte impossible à lire")
                continue

            matching_uids = source_index.get(key, [])

            if len(matching_uids) == 1:
                retrieved_uids.append(matching_uids[0])
            elif len(matching_uids) > 1:
                ambiguous.append((key, matching_uids))
            else:
                unmatched.append(key)

        relevant_count = sum(
            1 for uid in retrieved_uids if uid in expected_uids
        )

        unique_retrieved = set(retrieved_uids)
        found_expected = unique_retrieved & expected_uids

        precision = (
            relevant_count / len(retrieved_uids)
            if retrieved_uids else 0
        )

        recall = (
            len(found_expected) / len(expected_uids)
            if expected_uids else 0
        )

        extras = unique_retrieved - expected_uids
        missing = expected_uids - unique_retrieved

        results.append({
            "test_id": test_id,
            "uid_attendus": len(expected_uids),
            "contextes_lus": len(contexts),
            "contextes_identifies": len(retrieved_uids),
            "contextes_pertinents": relevant_count,
            "uid_attendus_retrouves": len(found_expected),
            "precision_evenementielle": round(precision, 3),
            "rappel_evenementiel": round(recall, 3),
            "uid_hors_attendus": len(extras),
            "uid_manquants": len(missing),
            "contextes_non_identifies": len(unmatched),
            "correspondances_ambigues": len(ambiguous),
        })

        print(f"\n{test_id}")
        print("UID attendus :", sorted(expected_uids))
        print("UID retrouvés :", sorted(unique_retrieved))
        print("UID hors attendus :", sorted(extras))
        print("UID manquants :", sorted(missing))

        if unmatched:
            print("Contextes non identifiés :", unmatched)

        if ambiguous:
            print("Correspondances ambiguës :", ambiguous)

    with open(OUTPUT_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 75)
    print("BILAN DE LA PRECISION EVENEMENTIELLE")
    print("=" * 75)

    for result in results:
        print(
            f"{result['test_id']} : "
            f"Précision {result['precision_evenementielle']:.3f} | "
            f"Rappel {result['rappel_evenementiel']:.3f}"
        )

    print("\nFichier créé :", OUTPUT_FILE)


if __name__ == "__main__":
    main()
