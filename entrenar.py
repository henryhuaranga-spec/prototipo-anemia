"""
Paso 2: entrenar y comparar 3 modelos, y guardar el mejor para la demo.

    python entrenar.py --datos datos/endes_2024_preparado.csv
    python entrenar.py --sintetico      (solo para probar el código)

Genera en resultados/:
  - comparacion_modelos.csv   -> Tabla para el objetivo específico 1
  - importancia_variables.csv -> Tabla para el objetivo específico 2
  - equidad_por_area.csv      -> análisis complementario urbano/rural
  - curvas_roc.png            -> Figura para Resultados
  - modelo.joblib             -> lo usa la demo (app.py)
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from modelo import NOMBRES, VARIABLES, datos_sinteticos

SEMILLA = 42


def especificidad(y, pred):
    return recall_score(y, pred, pos_label=0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--datos")
    p.add_argument("--sintetico", action="store_true")
    args = p.parse_args()
    if args.sintetico:
        print("AVISO: datos simulados. No uses estos números en tu informe.")
        df = datos_sinteticos()
    else:
        df = pd.read_csv(args.datos)

    X, y = df[VARIABLES], df["anemia"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEMILLA)

    modelos = {
        "Regresión logística": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced",
            random_state=SEMILLA, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05, class_weight="balanced",
            random_state=SEMILLA),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
    filas, ajustados = [], {}
    for nombre, m in modelos.items():
        auc_cv = cross_val_score(m, X_tr, y_tr, cv=cv, scoring="roc_auc")
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        filas.append({
            "Modelo": nombre,
            "AUC validación cruzada (media ± DE)": f"{auc_cv.mean():.3f} ± {auc_cv.std():.3f}",
            "AUC prueba": round(roc_auc_score(y_te, prob), 3),
            "Sensibilidad": round(recall_score(y_te, pred), 3),
            "Especificidad": round(especificidad(y_te, pred), 3),
            "F1": round(f1_score(y_te, pred), 3),
        })
        ajustados[nombre] = m

    salida = Path("resultados")
    salida.mkdir(exist_ok=True)
    tabla = pd.DataFrame(filas).sort_values("AUC prueba", ascending=False)
    tabla.to_csv(salida / "comparacion_modelos.csv", index=False)
    print("\nComparación de modelos (conjunto de prueba):")
    print(tabla.to_string(index=False))

    # Curvas ROC
    fig, ax = plt.subplots(figsize=(6, 5))
    for nombre, m in ajustados.items():
        p_te = m.predict_proba(X_te)[:, 1]
        fpr, tpr, _ = roc_curve(y_te, p_te)
        auc_txt = f"{roc_auc_score(y_te, p_te):.2f}".replace(".", ",")
        ax.plot(fpr, tpr, linewidth=2, label=f"{nombre} (AUC = {auc_txt})")
    ax.plot([0, 1], [0, 1], "--", color="grey", linewidth=1, label="Azar (AUC = 0,5)")
    ax.set_title("Curvas ROC en el conjunto de prueba")
    ax.set_xlabel("Tasa de falsos positivos (1 − especificidad)")
    ax.set_ylabel("Tasa de verdaderos positivos (sensibilidad)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(salida / "curvas_roc.png", dpi=200)

    # Mejor modelo: importancia de variables (permutación)
    mejor_nombre = tabla.iloc[0]["Modelo"]
    mejor = ajustados[mejor_nombre]
    imp = permutation_importance(mejor, X_te, y_te, scoring="roc_auc",
                                 n_repeats=10, random_state=SEMILLA)
    importancia = (pd.DataFrame({
        "Variable": [NOMBRES[v] for v in VARIABLES],
        "Caída del AUC al permutar": imp.importances_mean.round(4),
    }).sort_values("Caída del AUC al permutar", ascending=False))
    importancia.to_csv(salida / "importancia_variables.csv", index=False)
    print(f"\nImportancia de variables ({mejor_nombre}):")
    print(importancia.to_string(index=False))

    # Equidad: ¿el modelo detecta igual de bien en zona urbana y rural?
    prob = mejor.predict_proba(X_te)[:, 1]
    pred = (prob >= 0.5).astype(int)
    eq = []
    for codigo, etiqueta in [(1, "Urbana"), (2, "Rural")]:
        mask = (X_te["area"] == codigo).to_numpy()
        eq.append({"Área": etiqueta, "n": int(mask.sum()),
                   "Sensibilidad": round(recall_score(y_te[mask], pred[mask]), 3),
                   "AUC": round(roc_auc_score(y_te[mask], prob[mask]), 3)})
    pd.DataFrame(eq).to_csv(salida / "equidad_por_area.csv", index=False)
    print("\nEquidad por área:")
    print(pd.DataFrame(eq).to_string(index=False))

    # Guardar para la demo
    referencia = {v: float(X_tr[v].median()) for v in VARIABLES}
    joblib.dump({"modelo": mejor, "nombre": mejor_nombre, "referencia": referencia,
                 "auc": float(tabla.iloc[0]["AUC prueba"]),
                 "sintetico": bool(args.sintetico)}, salida / "modelo.joblib")
    (salida / "resumen.json").write_text(json.dumps(
        {"mejor_modelo": mejor_nombre, "n_total": len(df),
         "prevalencia": round(float(y.mean()), 3)}, ensure_ascii=False, indent=2))
    print(f"\nMejor modelo guardado: {mejor_nombre} -> resultados/modelo.joblib")


if __name__ == "__main__":
    main()
