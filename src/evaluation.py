"""
Evalúa el modelo final en test: AUC y rechazos encontrados revisando primero los PRs de más riesgo.
Reproduce las cifras principales de 08_Evaluacion.

Uso, desde la carpeta del proyecto:  python src/evaluation.py
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
NO_FEATURES = ['target', 'repo_id', 'created_at']


def rechazos_capturados(y_true, riesgo, pct):
    """Proporción de los rechazos que caen en el pct % de PRs con más riesgo."""
    ranking = pd.DataFrame({'riesgo': riesgo, 'rechazado': y_true}).sort_values('riesgo', ascending=False)
    top = ranking.head(int(len(ranking) * pct))
    return top['rechazado'].sum() / ranking['rechazado'].sum()


if __name__ == '__main__':
    modelo = joblib.load(RAIZ / 'models/final_model.pkl')
    test = pd.read_parquet(RAIZ / 'data/test/test_features.parquet')
    X_test, y_test = test.drop(columns=NO_FEATURES), test['target'].values

    riesgo = modelo.predict_proba(X_test)[:, 1]
    print(f'PRs de test: {len(X_test)}  ·  tasa de rechazo real: {y_test.mean():.1%}')
    print(f'AUC en test: {roc_auc_score(y_test, riesgo):.3f}')

    for pct in [0.1, 0.2, 0.3]:
        print(f'Revisando el {pct:.0%} con más riesgo se encuentra el '
              f'{rechazos_capturados(y_test, riesgo, pct):.0%} de los rechazos')
