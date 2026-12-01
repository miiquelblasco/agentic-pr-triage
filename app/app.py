import sys
import joblib
import pandas as pd
import streamlit as st

sys.path.append('src')
from data_processing import crear_features, obtener_pr


@st.cache_resource   # se carga una sola vez, no en cada clic
def cargar():
    modelo = joblib.load('models/final_model.pkl')
    test = pd.read_parquet('data/test/test_features.parquet')
    riesgos_test = modelo.predict_proba(test.drop(columns=['target', 'repo_id', 'created_at']))[:, 1]
    return modelo, riesgos_test

modelo, riesgos_test = cargar()


def mostrar_riesgo(pr):
    riesgo = modelo.predict_proba(pr)[0, 1]
    percentil = (riesgos_test < riesgo).mean() * 100   # % de PRs de test con menos riesgo
    st.metric('Percentil de riesgo de rechazo', f'{percentil:.0f}')
    st.progress(percentil / 100)
    st.write(f'De los PRs de test en esta zona del ranking, se rechazó el **{tasa}** (media: 28 %).')
    st.caption('Esta medida describe la posición del PullRequest en el ranking de riesgo, comparado con 28.030 PRs de agentes. No es una probabilidad de rechazo.')


st.title('¿Se rechazará este PR?')
agente = st.selectbox('Agente', ['Copilot', 'Claude_Code', 'OpenAI_Codex', 'Devin', 'Cursor', 'Google_Jules'])
tarea = st.selectbox('Tipo de tarea', ['fix', 'feat', 'docs', 'refactor', 'perf', 'chore', 'test', 'other'])

url = st.text_input('URL del PR', 'https://github.com/owner/repo/pull/123')
if st.button('Predecir'):
    datos = obtener_pr(url)
    st.write(datos)   # lo que ha traído de GitHub
    mostrar_riesgo(crear_features(agente, tarea, **datos))
