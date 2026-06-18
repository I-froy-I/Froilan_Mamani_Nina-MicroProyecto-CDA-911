import io
import os
import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

# ===========================================================================
# CONFIGURACIÓN GENERAL DE LA PÁGINA
# ===========================================================================
st.set_page_config(
    page_title="Churn Dashboard | Ciencia de Datos",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Constantes ajustables ---------------------------------------------------
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
LOCAL_FILE = "Telco-Customer-Churn.csv"     # nombre con que se guarda localmente
TEST_SIZE = 0.20                            # 20% para prueba
RANDOM_STATE = 42
N_ESTIMATORS = 300                          # árboles del bosque aleatorio
UMBRAL = 0.50                               # umbral de decisión por defecto


# ===========================================================================
# 1. OBTENCIÓN DE LOS DATOS (SE DESCARGA SOLO Y SE CACHEA)
# ===========================================================================
@st.cache_data(show_spinner="Descargando el dataset desde internet...")
def cargar_datos():
    """Descarga el CSV una sola vez, lo guarda en disco y lo devuelve como DataFrame."""
    # Si ya existe localmente, se usa el archivo guardado (no se vuelve a descargar)
    if os.path.exists(LOCAL_FILE):
        return pd.read_csv(LOCAL_FILE)
    # Si no existe, se descarga automáticamente
    resp = requests.get(DATA_URL, timeout=60)
    resp.raise_for_status()
    with open(LOCAL_FILE, "wb") as f:        # se guarda en la carpeta del proyecto
        f.write(resp.content)
    return pd.read_csv(io.StringIO(resp.text))


# ===========================================================================
# 2. PREPARACIÓN DE LOS DATOS
# ===========================================================================
@st.cache_data(show_spinner="Preparando los datos...")
def preparar_datos(df_raw: pd.DataFrame):
    """Limpieza y transformación según fase 3 de CRISP-DM."""
    df = df_raw.copy()

    # TotalCharges viene como texto con espacios en blanco -> convertir a número
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    # SeniorCitizen viene como 0/1; lo dejamos como número
    # Quitamos el identificador (no aporta a la predicción)
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])

    # Variable objetivo: Churn (Yes=1, No=0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)

    return df


@st.cache_resource(show_spinner="Entrenando el modelo de IA...")
def entrenar_modelo(df: pd.DataFrame):
    """Construye y entrena el modelo Random Forest (fase 5 CRISP-DM)."""
    y = df["Churn"]
    X = df.drop(columns=["Churn"])

    cat_cols = X.select_dtypes(include="object").columns.tolist()
    num_cols = X.select_dtypes(include=np.number).columns.tolist()

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
        ("num", StandardScaler(), num_cols),
    ])

    modelo = Pipeline([
        ("pre", pre),
        ("clf", RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            class_weight="balanced",     # compensa el desbalance (hay menos churn)
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ])

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    modelo.fit(X_tr, y_tr)

    # Probabilidades y predicciones sobre el set de prueba
    proba = modelo.predict_proba(X_te)[:, 1]
    pred = (proba >= UMBRAL).astype(int)

    # Importancia de variables (nombres ya expandidos por el OneHot)
    feat_names = modelo.named_steps["pre"].get_feature_names_out()
    importancias = modelo.named_steps["clf"].feature_importances_
    imp_df = (pd.DataFrame({"variable": feat_names, "importancia": importancias})
              .sort_values("importancia", ascending=False)
              .reset_index(drop=True))

    resultados = {
        "modelo": modelo,
        "X_test": X_te, "y_test": y_te,
        "proba": proba, "pred": pred,
        "cat_cols": cat_cols, "num_cols": num_cols,
        "importancias": imp_df,
        "columnas": X.columns.tolist(),
    }
    return resultados


# ===========================================================================
# CARGA INICIAL
# ===========================================================================
df_raw = cargar_datos()
df = preparar_datos(df_raw)
R = entrenar_modelo(df)


# ===========================================================================
# BARRA LATERAL (INFO DEL PROYECTO + FILTROS)
# ===========================================================================
with st.sidebar:
    st.title("📊 Customer Churn")
    st.caption("Microproyecto de Ciencia de Datos · CRISP-DM")
    st.markdown("---")
    st.subheader("Filtros del análisis")

    contratos = sorted(df_raw["Contract"].unique())
    f_contrato = st.multiselect("Tipo de contrato", contratos, default=contratos)

    internet = sorted(df_raw["InternetService"].unique())
    f_internet = st.multiselect("Servicio de Internet", internet, default=internet)

    f_genero = st.radio("Género", ["Todos", "Male", "Female"], horizontal=True)

    st.markdown("---")
    st.caption("Dataset: IBM Telco Customer Churn (7.043 clientes).")
    st.caption("Modelo: Random Forest (scikit-learn).")

# Aplicar filtros a una copia para el EDA
df_f = df_raw.copy()
df_f = df_f[df_f["Contract"].isin(f_contrato)]
df_f = df_f[df_f["InternetService"].isin(f_internet)]
if f_genero != "Todos":
    df_f = df_f[df_f["gender"] == f_genero]


# ===========================================================================
# ENCABEZADO
# ===========================================================================
st.title("Predicción de Abandono de Clientes (Customer Churn)")
st.markdown(
    "Solución de datos para **describir, explicar y predecir** qué clientes "
    "tienen mayor probabilidad de abandonar el servicio de una empresa de telecomunicaciones."
)

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🏢 Negocio y Datos",
    "🔎 Análisis Exploratorio",
    "🤖 Modelo y Evaluación",
    "🧠 Interpretabilidad",
    "🎯 Predicción Individual",
])


# ---------------------------------------------------------------------------
# TAB 1 - COMPRENSIÓN DEL NEGOCIO Y DE LOS DATOS
# ---------------------------------------------------------------------------
with tab1:
    st.header("Fase 1 y 2 · Comprensión del negocio y de los datos")

    st.markdown(
        "**Problema:** retener clientes cuesta mucho menos que captar nuevos. "
        "El objetivo es identificar con anticipación a los clientes con alto riesgo "
        "de **abandono (churn)** para aplicar acciones de retención."
    )

    total = len(df_raw)
    churn_n = int((df_raw["Churn"] == "Yes").sum())
    tasa = churn_n / total * 100
    tenure_prom = df_raw["tenure"].mean()
    cargo_prom = df_raw["MonthlyCharges"].mean()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes totales", f"{total:,}")
    c2.metric("Clientes que abandonan", f"{churn_n:,}")
    c3.metric("Tasa de abandono", f"{tasa:.1f}%")
    c4.metric("Antigüedad media", f"{tenure_prom:.0f} meses")

    st.markdown("---")
    st.subheader("Vista previa de los datos")
    st.dataframe(df_raw.head(15), use_container_width=True)

    cca, ccb = st.columns(2)
    with cca:
        st.subheader("Descripción de las variables")
        st.markdown(
            "- **tenure**: meses que lleva el cliente.\n"
            "- **Contract**: tipo de contrato (mensual / anual / bianual).\n"
            "- **MonthlyCharges / TotalCharges**: cargos mensuales y totales.\n"
            "- **InternetService, OnlineSecurity, TechSupport...**: servicios contratados.\n"
            "- **Churn** (objetivo): si el cliente abandonó (Yes/No)."
        )
    with ccb:
        st.subheader("Estadísticos numéricos")
        st.dataframe(
            df_raw[["tenure", "MonthlyCharges", "TotalCharges"]]
            .apply(pd.to_numeric, errors="coerce").describe().round(2),
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# TAB 2 - ANÁLISIS EXPLORATORIO (EDA)
# ---------------------------------------------------------------------------
with tab2:
    st.header("Fase 4 · Análisis Exploratorio de Datos (EDA)")
    st.caption(f"Mostrando {len(df_f):,} clientes según los filtros de la barra lateral.")

    c1, c2 = st.columns(2)

    with c1:
        # Distribución del churn
        conteo = df_f["Churn"].value_counts().reset_index()
        conteo.columns = ["Churn", "Cantidad"]
        fig = px.pie(conteo, names="Churn", values="Cantidad",
                     title="Proporción de abandono",
                     color="Churn",
                     color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"})
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Churn por tipo de contrato
        tmp = (df_f.groupby(["Contract", "Churn"]).size()
               .reset_index(name="Cantidad"))
        fig = px.bar(tmp, x="Contract", y="Cantidad", color="Churn",
                     barmode="group", title="Abandono según tipo de contrato",
                     color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"})
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)

    with c3:
        # Distribución de antigüedad por churn
        fig = px.histogram(df_f, x="tenure", color="Churn", nbins=30,
                           barmode="overlay", opacity=0.7,
                           title="Antigüedad (tenure) según abandono",
                           color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"})
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        # Cargos mensuales por churn (boxplot)
        fig = px.box(df_f, x="Churn", y="MonthlyCharges", color="Churn",
                     title="Cargos mensuales según abandono",
                     color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Método de pago vs. abandono")
    tmp = (df_f.groupby(["PaymentMethod", "Churn"]).size()
           .reset_index(name="Cantidad"))
    fig = px.bar(tmp, x="PaymentMethod", y="Cantidad", color="Churn",
                 barmode="group",
                 color_discrete_map={"Yes": "#e74c3c", "No": "#2ecc71"})
    fig.update_layout(xaxis_title="", xaxis_tickangle=-15)
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 3 - MODELO Y EVALUACIÓN
# ---------------------------------------------------------------------------
with tab3:
    st.header("Fase 5 y 6 · Modelo predictivo y evaluación")
    st.markdown(
        "Modelo de **Inteligencia Artificial: Random Forest** "
        f"({N_ESTIMATORS} árboles), entrenado con el {int((1-TEST_SIZE)*100)}% "
        f"de los datos y evaluado con el {int(TEST_SIZE*100)}% restante."
    )

    y_te, proba, pred = R["y_test"], R["proba"], R["pred"]
    acc = accuracy_score(y_te, pred)
    prec = precision_score(y_te, pred)
    rec = recall_score(y_te, pred)
    f1 = f1_score(y_te, pred)
    auc = roc_auc_score(y_te, proba)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc:.1%}")
    m2.metric("Precisión", f"{prec:.1%}")
    m3.metric("Recall", f"{rec:.1%}")
    m4.metric("F1-Score", f"{f1:.1%}")
    m5.metric("AUC-ROC", f"{auc:.3f}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Matriz de confusión")
        cm = confusion_matrix(y_te, pred)
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=["Pred: No", "Pred: Sí"],
            y=["Real: No", "Real: Sí"],
            text=cm, texttemplate="%{text}",
            colorscale="Blues", showscale=False))
        fig.update_layout(height=400)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        st.subheader("Curva ROC")
        fpr, tpr, _ = roc_curve(y_te, proba)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines",
                                 name=f"AUC = {auc:.3f}", line=dict(color="#e74c3c", width=3)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                                 name="Azar", line=dict(dash="dash", color="gray")))
        fig.update_layout(height=400, xaxis_title="Tasa de falsos positivos",
                          yaxis_title="Tasa de verdaderos positivos")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reporte de clasificación")
    rep = classification_report(y_te, pred, output_dict=True,
                                target_names=["No abandona", "Abandona"])
    st.dataframe(pd.DataFrame(rep).transpose().round(3), use_container_width=True)


# ---------------------------------------------------------------------------
# TAB 4 - INTERPRETABILIDAD
# ---------------------------------------------------------------------------
with tab4:
    st.header("Fase 7 · Interpretación y explicabilidad")
    st.markdown(
        "¿Qué variables pesan más cuando el modelo decide si un cliente abandona? "
        "Estas son las **15 variables más influyentes** según la importancia del Random Forest."
    )

    top = R["importancias"].head(15).iloc[::-1]
    # Limpiar prefijos cat__ / num__ para que se lean mejor
    top = top.copy()
    top["variable"] = top["variable"].str.replace("cat__", "", regex=False)
    top["variable"] = top["variable"].str.replace("num__", "", regex=False)

    fig = px.bar(top, x="importancia", y="variable", orientation="h",
                 title="Importancia de variables (Top 15)",
                 color="importancia", color_continuous_scale="Reds")
    fig.update_layout(height=550, coloraxis_showscale=False,
                      xaxis_title="Importancia", yaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "💡 **Lectura típica:** los contratos mensuales, la antigüedad baja (tenure) "
        "y ciertos métodos de pago suelen asociarse a mayor riesgo de abandono. "
        "Estas pistas guían las acciones de retención."
    )


# ---------------------------------------------------------------------------
# TAB 5 - PREDICCIÓN INDIVIDUAL
# ---------------------------------------------------------------------------
with tab5:
    st.header("🎯 Predicción individual de abandono")
    st.markdown("Modifica los datos de un cliente y el modelo estima su **probabilidad de abandono**.")

    base = df_raw.drop(columns=["customerID", "Churn"]).iloc[0].to_dict()

    c1, c2, c3 = st.columns(3)
    with c1:
        base["tenure"] = st.slider("Antigüedad (meses)", 0, 72, 12)
        base["Contract"] = st.selectbox("Tipo de contrato",
                                        sorted(df_raw["Contract"].unique()))
        base["InternetService"] = st.selectbox("Servicio de Internet",
                                               sorted(df_raw["InternetService"].unique()))
    with c2:
        base["MonthlyCharges"] = st.slider("Cargo mensual ($)", 18.0, 120.0, 70.0)
        base["PaymentMethod"] = st.selectbox("Método de pago",
                                             sorted(df_raw["PaymentMethod"].unique()))
        base["TechSupport"] = st.selectbox("Soporte técnico",
                                           sorted(df_raw["TechSupport"].unique()))
    with c3:
        base["OnlineSecurity"] = st.selectbox("Seguridad en línea",
                                              sorted(df_raw["OnlineSecurity"].unique()))
        base["PaperlessBilling"] = st.selectbox("Factura electrónica",
                                                sorted(df_raw["PaperlessBilling"].unique()))
        base["SeniorCitizen"] = st.selectbox("Adulto mayor (1=sí)", [0, 1])

    # TotalCharges aproximado coherente con tenure y cargo mensual
    base["TotalCharges"] = float(base["tenure"]) * float(base["MonthlyCharges"])

    if st.button("🔮 Predecir abandono", type="primary"):
        X_new = pd.DataFrame([base])[R["columnas"]]
        prob = R["modelo"].predict_proba(X_new)[0, 1]

        st.markdown("### Resultado")
        cc1, cc2 = st.columns([1, 2])
        with cc1:
            st.metric("Probabilidad de abandono", f"{prob:.1%}")
        with cc2:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e74c3c" if prob >= 0.5 else "#2ecc71"},
                    "steps": [
                        {"range": [0, 40], "color": "#d5f5e3"},
                        {"range": [40, 70], "color": "#fdebd0"},
                        {"range": [70, 100], "color": "#fadbd8"},
                    ],
                },
            ))
            fig.update_layout(height=250, margin=dict(t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)

        if prob >= 0.7:
            st.error("🔴 Riesgo ALTO de abandono. Se recomienda acción de retención inmediata.")
        elif prob >= 0.4:
            st.warning("🟡 Riesgo MEDIO. Conviene monitorear y ofrecer beneficios.")
        else:
            st.success("🟢 Riesgo BAJO. Cliente estable.")


st.markdown("---")
st.caption("Microproyecto de Ciencia de Datos · Metodología CRISP-DM · "
           "Dataset Telco Customer Churn · Modelo Random Forest.")
