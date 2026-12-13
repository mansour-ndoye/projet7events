import csv
import os
from statistics import mean

FICHIER_RAGAS = "tests/resultats_ragas.csv"

METRIQUES = {
    "faithfulness_score_ragas": "Faithfulness",
    "answer_relevancy_score": "Answer Relevancy",
    "context_precision_score": "Context Precision",
    "context_recall_score": "Context Recall",
}

def convertir_nombre(value):
    try:
        if value is None or str(value).strip() == "":
            return None
        return float(str(value).replace(",", "."))
    except (ValueError, TypeError):
        return None

print("\n" + "=" * 60)
print("AUDIT DE L'EVALUATION RAGAS")
print("=" * 60)

if not os.path.exists(FICHIER_RAGAS):
    print(f"Fichier introuvable : {FICHIER_RAGAS}")
    raise SystemExit(1)

with open(FICHIER_RAGAS, encoding="utf-8-sig", newline="") as fichier:
    lignes = list(csv.DictReader(fichier))

if not lignes:
    print("Le fichier Ragas ne contient aucun résultat.")
    raise SystemExit(1)

print(f"\nNombre de questions évaluées : {len(lignes)}")

for colonne, nom in METRIQUES.items():
    valeurs = [
        convertir_nombre(ligne.get(colonne))
        for ligne in lignes
    ]
    valeurs = [valeur for valeur in valeurs if valeur is not None]

    if valeurs:
        print(
            f"{nom} : {len(valeurs)}/{len(lignes)} scores calculés, "
            f"moyenne = {mean(valeurs):.3f}"
        )
    else:
        print(f"{nom} : aucun score disponible")

print("\n" + "=" * 60)
print("FIN DE L'AUDIT RAGAS")
print("=" * 60)
