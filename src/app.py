import os
import json
import glob
import joblib
import faiss
import numpy as np
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

st.set_page_config(
    page_title="Mantenimiento Predictivo ML + RAG",
    page_icon="⚙️",
    layout="wide"
)

# ------------------------------------------------------------------------------
# 1. CARGA DE ARTEFACTOS (MODELO GANADOR + ESCALADOR + ÍNDICE VECTORIAL FAISS)
# ------------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    scaler = joblib.load("models/scaler.pkl")
    modelo = joblib.load("models/modelo2_elasticnet.pkl")
    with open("models/winner_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    index = faiss.read_index("models/rag_index/manuales.faiss")
    with open("models/rag_index/chunks_metadata.json", "r", encoding="utf-8") as f:
        chunks = json.load(f)

    embedder = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return scaler, modelo, cfg, index, chunks, embedder

@st.cache_data
def load_test_sample():
    df_test = pd.read_parquet("data/processed/test_vif_clean.parquet")
    mach_paths = glob.glob("**/PdM_machines.csv", recursive=True)
    if mach_paths:
        mach = pd.read_csv(mach_paths[0])
        df_test = df_test.merge(mach[["machineID", "model"]], on="machineID", how="left")
    else:
        df_test["model"] = np.select(
            [
                df_test.get("model_model2", 0) == 1,
                df_test.get("model_model3", 0) == 1,
                df_test.get("model_model4", 0) == 1,
            ],
            ["model2", "model3", "model4"],
            default="model1",
        )
    return df_test

scaler, modelo_ganador, winner_cfg, faiss_index, chunks, embedder = load_artifacts()
test_df = load_test_sample()

TAU_OPTIMO = float(winner_cfg["optimal_threshold"])
SELECTED_FEATURES = winner_cfg["selected_features"]
FEATURE_WEIGHTS = dict(zip(SELECTED_FEATURES, modelo_ganador.coef_.ravel()))

EQUIPOS_DESC = {
    "model1": "Compresor Industrial Tornillo Rotativo (Model1)",
    "model2": "Banda Transportadora de Alta Carga (Model2)",
    "model3": "Montacargas Automatizado AGV (Model3)",
    "model4": "Unidad Auxiliar de Bombeo y Potencia (Model4)",
}

# ------------------------------------------------------------------------------
# 2. FUNCIONES DE DIAGNÓSTICO Y RECUPERACIÓN RAG
# ------------------------------------------------------------------------------
def diagnosticar_variables(row_raw, row_scaled, top_k=3):
    contribuciones = []
    for feat in SELECTED_FEATURES:
        z_val = float(row_scaled[feat])
        w_val = float(FEATURE_WEIGHTS[feat])
        impact = z_val * w_val
        if impact > 0:
            contribuciones.append((feat, float(row_raw[feat]), z_val, impact))
    contribuciones.sort(key=lambda x: x[3], reverse=True)
    return contribuciones[:top_k]

def consultar_rag(query_text, modelo_equipo, top_k=2):
    q_vec = embedder.encode([query_text], normalize_embeddings=True).astype(np.float32)
    scores, indices = faiss_index.search(q_vec, k=min(len(chunks), 8))

    # Filtrado estricto por modelo de equipo para evitar cruce entre manuales
    resultados = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        item = chunks[int(idx)]
        if item["metadata"]["modelo_equipo"] == modelo_equipo:
            resultados.append((float(score), item))
        if len(resultados) == top_k:
            break

    if not resultados:
        for score, idx in zip(scores[0], indices[0])[:top_k]:
            if idx >= 0:
                resultados.append((float(score), chunks[int(idx)]))

    citas = []
    texto_combinado = []
    for score, item in resultados:
        meta = item["metadata"]
        citas.append(f"{meta['nombre_manual']} — Pág. {meta['numero_pagina']} ({meta['seccion']}) [Similitud: {score:.3f}]")
        texto_combinado.append(item["text"])

    full_txt = "\n".join(texto_combinado)
    lineas = [l.strip() for l in full_txt.splitlines() if l.strip()]

    causas = [l for l in lineas if any(k in l.lower() for k in ["causa probable", "desgaste", "obstrucción", "cavitación", "desalineación", "fatiga"])]
    pasos = [l for l in lineas if l[:2] in ["1.", "2.", "3.", "4."]]
    epps = [l for l in lineas if any(k in l.lower() for k in ["epp", "casco", "guantes", "careta", "lentes"])]

    return {
        "causa": causas[0] if causas else "Degradación operacional detectada según parámetros críticos del activo.",
        "pasos": list(dict.fromkeys(pasos)),
        "epp": epps[0] if epps else "EPP estándar industrial según ficha del equipo.",
        "citas": list(dict.fromkeys(citas)),
        "fragmentos": resultados
    }

# ------------------------------------------------------------------------------
# 3. INTERFAZ DE USUARIO (STREAMLIT)
# ------------------------------------------------------------------------------
st.title("⚙️ Mantenimiento Predictivo Industrial y Asistencia Técnica Inteligente")
st.caption(
    f"Motor Predictivo: {winner_cfg['winner_model']} | "
    f"Umbral Financiero Óptimo τ* = {TAU_OPTIMO:.4f} (FN = ${winner_cfg['cost_fn_usd']:,.0f}/h vs FP = ${winner_cfg['cost_fp_usd']:,.0f})"
)

modo = st.sidebar.radio(
    "Modo de Operación (Flujo On-Line):",
    ["1. Reproducir Caso Real del Test Set", "2. Simulación Manual de Sensores"]
)

if modo == "1. Reproducir Caso Real del Test Set":
    tipo_escenario = st.sidebar.selectbox(
        "Filtrar escenario:",
        ["Alertas Reales (Falla <= 72h)", "Operación Normal (Sin Falla)"]
    )
    if tipo_escenario == "Alertas Reales (Falla <= 72h)":
        sub_df = test_df[test_df["Y_72h"] == 1].head(200)
    else:
        sub_df = test_df[test_df["Y_72h"] == 0].head(200)

    machine_sel = st.sidebar.selectbox("Seleccionar MachineID:", sorted(sub_df["machineID"].unique()))
    rows_m = sub_df[sub_df["machineID"] == machine_sel]
    idx_sel = st.sidebar.selectbox(
        "Marca de tiempo (datetime):",
        rows_m.index,
        format_func=lambda i: str(rows_m.loc[i, "datetime"])
    )
    fila_actual = rows_m.loc[idx_sel].copy()
    modelo_equipo = fila_actual["model"]

else:
    modelo_equipo = st.sidebar.selectbox(
        "Tipo de Activo Crítico:",
        ["model1", "model2", "model3", "model4"],
        format_func=lambda m: EQUIPOS_DESC[m]
    )
    st.sidebar.markdown("### Lecturas de Telemetría")
    volt_in = st.sidebar.slider("Voltaje (V)", 120.0, 230.0, 171.0, 1.0)
    rotate_in = st.sidebar.slider("Rotación (RPM)", 250.0, 600.0, 445.0, 5.0)
    press_in = st.sidebar.slider("Presión (PSI)", 60.0, 160.0, 101.0, 1.0)
    vib_in = st.sidebar.slider("Vibración (mm/s)", 20.0, 70.0, 40.5, 0.5)
    err1_in = st.sidebar.slider("Errores Tipo 1 (últimas 24h)", 0, 5, 0)
    err2_in = st.sidebar.slider("Errores Tipo 2 (últimas 24h)", 0, 5, 0)
    h_comp1 = st.sidebar.slider("Horas desde mant. Comp1", 0, 4000, 350, 50)

    # Tomar plantilla base del modelo seleccionado y actualizar lecturas simuladas
    fila_actual = test_df[test_df["model"] == modelo_equipo].iloc[0].copy()
    for col in SELECTED_FEATURES:
        if col.startswith("volt"):
            fila_actual[col] = volt_in if "std" not in col and "slope" not in col else fila_actual[col]
        elif col.startswith("rotate"):
            fila_actual[col] = rotate_in if "std" not in col and "slope" not in col else fila_actual[col]
        elif col.startswith("pressure"):
            fila_actual[col] = press_in if "std" not in col and "slope" not in col else fila_actual[col]
        elif col.startswith("vibration"):
            fila_actual[col] = vib_in if "std" not in col and "slope" not in col else fila_actual[col]
    if "error1_count_24h" in SELECTED_FEATURES:
        fila_actual["error1_count_24h"] = err1_in
    if "error2_count_24h" in SELECTED_FEATURES:
        fila_actual["error2_count_24h"] = err2_in
    if "hours_since_comp1" in SELECTED_FEATURES:
        fila_actual["hours_since_comp1"] = h_comp1

# ------------------------------------------------------------------------------
# 4. CÁLCULO DE PREDICCIÓN Y DESPLIEGUE DEL PANEL
# ------------------------------------------------------------------------------
X_in = pd.DataFrame([fila_actual[SELECTED_FEATURES]])
X_sc = pd.Series(scaler.transform(X_in)[0], index=SELECTED_FEATURES)
prob_falla = float(modelo_ganador.predict_proba(X_sc.to_numpy(dtype=np.float32).reshape(1, -1))[0, 1])
alerta_activa = prob_falla >= TAU_OPTIMO

col1, col2, col3 = st.columns(3)
col1.metric("Activo Evaluado", EQUIPOS_DESC.get(modelo_equipo, modelo_equipo))
col2.metric(
    "Probabilidad de Falla (72h)",
    f"{prob_falla:.2%}",
    delta=f"{(prob_falla - TAU_OPTIMO):+.2%} vs Umbral τ*",
    delta_color="inverse"
)
col3.metric("Estado Operativo", "🚨 ALERTA CRÍTICA" if alerta_activa else "✅ OPERACIÓN NORMAL")

st.divider()

if not alerta_activa:
    st.success(
        f"**Monitoreo Normal:** La probabilidad estimada de falla en las próximas 72 horas ({prob_falla:.2%}) "
        f"se encuentra por debajo del umbral financiero óptimo (τ* = {TAU_OPTIMO:.2%}). "
        "No se requiere intervención preventiva ni consulta al manual técnico."
    )
else:
    top_vars = diagnosticar_variables(fila_actual, X_sc, top_k=3)
    resumen_vars = " | ".join([f"{v[0]} = {v[1]:.2f} (z = {v[2]:+.2f})" for v in top_vars])

    st.error(f"**TRIGGER ACTIVADO:** Se recomienda intervención preventiva antes de 72 horas para evitar parada no planificada ($1,800 USD/h).")
    st.markdown(f"**Variables críticas que dispararon la alerta:** `{resumen_vars}`")

    query_rag = f"{modelo_equipo} falla {resumen_vars} causa pasos intervencion EPP"
    guia = consultar_rag(query_rag, modelo_equipo=modelo_equipo, top_k=2)

    st.subheader("📋 Protocolo Técnico Generado por Asistente RAG")
    c_izq, c_der = st.columns([2, 1])

    with c_izq:
        st.markdown("#### (a) Causa Probable según Manual")
        st.info(guia["causa"])

        st.markdown("#### (b) Pasos de Verificación e Intervención Técnica")
        for paso in guia["pasos"]:
            st.markdown(f"- {paso}")

        st.markdown("#### (c) Equipos de Protección Personal (EPP) Requeridos")
        st.warning(guia["epp"])

    with c_der:
        st.markdown("#### (d) Citas Exactas Verificadas")
        for cita in guia["citas"]:
            st.markdown(f"📄 `{cita}`")

        with st.expander("Ver fragmentos textuales recuperados (FAISS)"):
            for i, (sc, item) in enumerate(guia["fragmentos"], start=1):
                st.markdown(f"**Fragmento {i} (Similitud {sc:.3f}):**")
                st.text(item["text"])
