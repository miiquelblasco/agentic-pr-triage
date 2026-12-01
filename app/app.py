import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
from data_processing import crear_features, obtener_pr

st.set_page_config(page_title="Agentic PR Triage", layout="centered")


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load(RAIZ / "models/final_model.pkl")
    referencia = pd.read_parquet(RAIZ / "data/test/test_features.parquet")
    entradas = referencia.drop(columns=["target", "repo_id", "created_at"])
    return modelo, modelo.predict_proba(entradas)[:, 1], list(entradas.columns)


@st.cache_data(ttl=600, max_entries=128, show_spinner=False)
def consultar_pr(url):
    return obtener_pr(url)


def mostrar_percentil(entrada):
    modelo, referencia, columnas = cargar_modelo()
    puntuacion = modelo.predict_proba(entrada[columnas])[0, 1]
    percentil = (referencia < puntuacion).mean() * 100
    st.metric("Percentil de riesgo de cierre sin integrar", f"{percentil:.0f}")
    st.progress(float(percentil / 100))
    st.write(f"La puntuación supera la de aproximadamente el {percentil:.0f} % de los 28.030 PR de referencia.")
    st.caption("El percentil expresa una posición en la cola. La probabilidad individual de cierre requeriría calibración.")


ejemplo = json.loads((RAIZ / "app/ejemplo.json").read_text(encoding="utf-8"))
st.title("Agentic PR Triage")
st.write("Sitúa una propuesta de cambio en la cola de revisión de 28.030 pull requests de agentes de IA.")
modo = st.radio("Origen de los datos", ["Ejemplo guardado", "Consultar GitHub"], horizontal=True)

if modo == "Ejemplo guardado":
    st.subheader(ejemplo["titulo"])
    st.link_button("Ver PR original", ejemplo["url"])
    st.caption(f"Copilot · Documentación · Datos consultados el {ejemplo['fecha']} (UTC).")
    mostrar_percentil(pd.DataFrame([ejemplo["variables"]]))
    st.caption("Esta demostración usa la instantánea indicada, que puede incluir cambios posteriores a la apertura del PR.")
else:
    with st.form("consulta"):
        url = st.text_input("URL del PR público", ejemplo["url"])
        agente = st.selectbox("Agente", ["Copilot", "Claude_Code", "OpenAI_Codex", "Devin", "Cursor", "Google_Jules"])
        tarea = st.selectbox("Tipo de tarea", ["docs", "fix", "feat", "refactor", "perf", "chore", "test", "other"])
        enviar = st.form_submit_button("Calcular percentil")
    if enviar:
        try:
            with st.spinner("Consultando GitHub…"):
                datos = consultar_pr(url.strip())
        except requests.HTTPError as error:
            codigo = error.response.status_code
            if codigo == 404:
                st.error("No se ha encontrado ese PR público. Comprueba el enlace.")
            elif codigo in (403, 429):
                st.warning("GitHub ha limitado la consulta. Prueba más tarde o abre el ejemplo guardado.")
            else:
                st.error(f"GitHub ha respondido con el código HTTP {codigo}. Prueba más tarde.")
        except requests.RequestException:
            st.error("No se ha podido contactar con GitHub. Puedes utilizar el ejemplo guardado.")
        except ValueError as error:
            st.error(str(error))
        else:
            mostrar_percentil(crear_features(agente, tarea, **datos))
    st.caption("Se consultan los datos actuales del PR y hasta 100 archivos. Las proporciones de archivos renombrados y eliminados se fijan en cero, como en la app original.")
