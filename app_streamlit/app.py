"""Demo Streamlit: riesgo de reingreso en menos de 30 días (modelo final del notebook 03)."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

RAIZ = Path(__file__).resolve().parent.parent          # carpeta del proyecto (contiene models/ y data/)
CLASES = {0: "NO", 1: ">30", 2: "<30"}
TASA_GENERAL = 0.11                                     # % de reingresos <30 días en el dataset

# Variables numéricas que se piden en el formulario
NUMERICAS = {
    "time_in_hospital": "Días de estancia",
    "num_lab_procedures": "Pruebas de laboratorio",
    "num_procedures": "Procedimientos",
    "num_medications": "Nº de medicamentos",
    "number_diagnoses": "Nº de diagnósticos",
    "number_outpatient": "Visitas ambulatorias previas",
    "number_emergency": "Visitas a urgencias previas",
    "number_inpatient": "Ingresos hospitalarios previos",
}
# Variables categóricas (en el modelo son columnas 0/1 que empiezan por este prefijo)
GRUPOS = {
    "diag_1_": "Diagnóstico principal",
    "admission_type_id_": "Tipo de ingreso (código)",
    "admission_source_id_": "Origen del ingreso (código)",
    "discharge_disposition_id_": "Destino al alta (código)",
}
REFERENCIA = "(otra / sin indicar)"


@st.cache_resource
def cargar():
    with open(RAIZ / "models/final_model.pkl", "rb") as f:
        modelo = pickle.load(f)
    with open(RAIZ / "models/columnas.pkl", "rb") as f:
        columnas = pickle.load(f)
    train = pd.read_csv(RAIZ / "data/train/train.csv")[columnas]
    test = pd.read_csv(RAIZ / "data/test/test.csv")[columnas]
    i30 = list(modelo.classes_).index(2)
    # Umbral: probabilidad que deja arriba al 20 % de los pacientes del test (mismo corte que el notebook)
    umbral = np.quantile(modelo.predict_proba(test)[:, i30], 0.80)
    return modelo, columnas, train, i30, umbral


def construir_paciente(train, columnas, valores, categorias):
    """Fila con las 106 variables: lo que no se pregunta toma el valor típico (mediana) de train."""
    fila = train.median().to_dict()
    for col, v in valores.items():
        fila[col] = v
    if "visitas_previas" in columnas:                   # variable creada en el notebook 02
        fila["visitas_previas"] = (valores["number_outpatient"] + valores["number_emergency"]
                                   + valores["number_inpatient"])
    for prefijo, elegida in categorias.items():
        for col in columnas:
            if col.startswith(prefijo):
                fila[col] = int(elegida is not None and col == prefijo + elegida)
    return pd.DataFrame([fila])[columnas]


st.set_page_config(page_title="Riesgo de reingreso", page_icon="🏥", layout="wide")
modelo, columnas, train, i30, umbral = cargar()

st.title("🏥 Riesgo de reingreso en pacientes con diabetes")
st.write("Introduce los datos del paciente al alta. El modelo estima la probabilidad de que vuelva "
         "al hospital **en menos de 30 días** y dice si debe entrar en el seguimiento prioritario.")

col_form, col_res = st.columns([1.1, 1])

with col_form:
    with st.form("paciente"):
        st.subheader("Datos del paciente")
        edad = st.select_slider("Edad (tramo)", options=list(range(5, 100, 10)), value=65,
                                format_func=lambda a: f"{a - 5}-{a + 5} años")
        valores = {"age": edad}
        c1, c2 = st.columns(2)
        for i, (col, etiqueta) in enumerate(NUMERICAS.items()):
            with (c1 if i % 2 == 0 else c2):
                valores[col] = st.number_input(etiqueta, min_value=0, max_value=int(train[col].max()),
                                               value=int(train[col].median()))
        categorias = {}
        for prefijo, etiqueta in GRUPOS.items():
            opciones = sorted(c[len(prefijo):] for c in columnas if c.startswith(prefijo))
            if opciones:
                eleccion = st.selectbox(etiqueta, [REFERENCIA] + opciones)
                categorias[prefijo] = None if eleccion == REFERENCIA else eleccion   # None: todas a 0
        calcular = st.form_submit_button("Calcular riesgo", type="primary")

with col_res:
    st.subheader("Resultado")
    if not calcular:
        st.info("Rellena el formulario y pulsa **Calcular riesgo**.")
    else:
        paciente = construir_paciente(train, columnas, valores, categorias)
        proba = modelo.predict_proba(paciente)[0]
        p30 = proba[i30]

        st.metric("Probabilidad de reingreso en <30 días", f"{p30:.1%}",
                  delta=f"{p30 - TASA_GENERAL:+.1%} frente a la media ({TASA_GENERAL:.0%})",
                  delta_color="inverse")
        if p30 >= umbral:
            st.error("🔴 **Riesgo ALTO**: está entre el 20 % de pacientes con más riesgo. "
                     "Seguimiento prioritario tras el alta.")
        else:
            st.success("🟢 **Riesgo estándar**: fuera del 20 % prioritario. Seguimiento habitual.")
        st.caption(f"Umbral del 20 % de mayor riesgo: {umbral:.1%}.")

        st.write("Probabilidad de cada resultado")
        st.bar_chart(pd.Series({CLASES[c]: p for c, p in zip(modelo.classes_, proba)}))

with st.expander("¿Cómo se interpreta y qué fiabilidad tiene?"):
    st.markdown(
        "- **Marcado** = entre el 20 % de pacientes con más probabilidad de reingreso `<30`. "
        "No significa que vaya a reingresar.\n"
        "- En el test, vigilar a ese 20 % detecta el **35 %** de los reingresos, con una precisión del "
        "**19 %** frente a un 11 % general.\n"
        "- AUC macro 0,65 y AUC de `<30` 0,585 (IC 95 %: 0,50-0,67): el modelo **prioriza**, "
        "no decide caso a caso.\n"
        "- Los valores no indicados se rellenan con el valor típico de los pacientes de entrenamiento. "
        "Herramienta de apoyo, no sustituye el criterio clínico.")
