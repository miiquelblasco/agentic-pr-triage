"""
Entrena el modelo final (LightGBM) con todo train y lo guarda en models/final_model.pkl.
Reproduce la configuración elegida en 07_Entrenamiento.

Uso, desde la carpeta del proyecto:  python src/training.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[1]   # carpeta del proyecto, se ejecute desde donde se ejecute

SIZE_COLS = ['n_files', 'n_additions', 'n_deletions', 'body_len', 'repo_stars']           # log + escalar
PCT_COLS = ['pct_test_files', 'pct_added_files', 'pct_renamed_files', 'pct_removed_files']  # escalar
CAT_COLS = ['agent', 'task_type', 'repo_language', 'repo_license']                         # OneHot
NO_FEATURES = ['target', 'repo_id', 'created_at']


def crear_preprocesado():
    """ColumnTransformer de 07: una rama por tipo de columna."""
    size_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, feature_names_out='one-to-one')),
        ('scaler', StandardScaler()),
    ])
    pct_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
    ])
    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='desconocido')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=100, sparse_output=False)),
    ])
    return ColumnTransformer([
        ('size', size_pipeline, SIZE_COLS),
        ('pct', pct_pipeline, PCT_COLS),
        ('cat', cat_pipeline, CAT_COLS),
    ])


def crear_modelo():
    """Pipeline final: preprocesado + LightGBM con los hiperparámetros ganadores del GridSearch."""
    return Pipeline([
        ('prep', crear_preprocesado()),
        ('clf', LGBMClassifier(class_weight='balanced', learning_rate=0.05, max_depth=3,
                               n_estimators=300, random_state=42, verbose=-1)),
    ])


if __name__ == '__main__':
    train = pd.read_parquet(RAIZ / 'data/train/train_features.parquet')
    X_train, y_train = train.drop(columns=NO_FEATURES), train['target']

    modelo = crear_modelo()
    modelo.fit(X_train, y_train)

    joblib.dump(modelo, RAIZ / 'models/final_model.pkl')
    print(f'Modelo entrenado con {len(X_train)} PRs y guardado en models/final_model.pkl')
