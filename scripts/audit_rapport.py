import csv
import os
from statistics import mean

FILES = {
    "evaluation": "tests/resultats_evaluation.csv",
    "ragas": "tests/resultats_ragas.csv",
    "evenementielle": "tests/precision_evenementielle.csv",
}

def read_csv(path):
    if not os.path.exists(path):
        print(f"\nFICHIER INTROUVABLE : {path}")
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def number(value):
    try:
        return float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None

data = {name: read_csv(path) for name, path in FILES.items()}

print("\n" + "=" * 65)
print("1. EVALUATION CLASSIQUE")
print("=" * 65)

rows = data["evaluation"]
if rows:
    print("Nombre de lignes :", len(rows))
    print("Colonnes :", list(rows[0].keys()))
    for col in rows[0].keys():
        values = [number(r.get(col)) for r in rows]
        values = [v for v in values if v is not None]
        if values and col != "test_id":
            print(f"{col}: {len(values)} scores disponibles, moyenne = {mean(values):.3f}")

print("\n" + "=" * 65)
print("2. EVALUATION RAGAS")
print("=" * 65)

rows = data["ragas"]
if rows:
    print("Nombre de lignes :", len(rows))
    columns = [
        "faithfulness_score_ragas",
        "answer_relevancy_score",
        "context_precision_score",
        "context_recall_score",
    ]
    for col in columns:
        values = [number(r.get(col)) for r in rows]
        values = [v for v in values if v is not None]
        if values:
            print(f"{col}: {len(values)}/{len(rows)} scores, moyenne = {mean(values):.3f}")
        else:
            print(f"{col}: aucun score disponible")

    print("\nScores Ragas pour T01 à T05 :")
    for r in rows:
        if r.get("test_id") in {"T01", "T02", "T03", "T04", "T05"}:
            print(
                r.get("test_id"),
                "| Precision :", r.get("context_precision_score"),
                "| Recall :", r.get("context_recall_score")
            )

print("\n" + "=" * 65)
print("3. PRECISION EVENEMENTIELLE")
print("=" * 65)

rows = data["evenementielle"]
if rows:
    print("Nombre de lignes :", len(rows))
    for r in rows:
        print(
            r.get("test_id"),
            "| attendus :", r.get("uid_attendus"),
            "| contextes lus :", r.get("contextes_lus"),
            "| identifiés :", r.get("contextes_identifies"),
            "| pertinents :", r.get("contextes_pertinents"),
            "| précision :", r.get("precision_evenementielle"),
            "| rappel :", r.get("rappel_evenementiel")
        )

    for col in ["precision_evenementielle", "rappel_evenementiel"]:
        values = [number(r.get(col)) for r in rows]
        values = [v for v in values if v is not None]
        if values:
            print(f"Moyenne {col} : {mean(values):.3f}")

print("\n" + "=" * 65)
print("FIN DE L'AUDIT")
print("=" * 65)
