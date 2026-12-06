import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

st.set_page_config(
    page_title="Monitor de Riesgo Crediticio | Grupo 5",
    page_icon="💳",
    layout="wide",
)

# Estilo visual limpio tipo banca
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.12);
        border: 1px solid rgba(128, 128, 128, 0.28);
        border-radius: 10px;
        padding: 12px 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_credito.joblib")


@st.cache_data
def cargar_datos():
    df = pd.read_csv("datos_prueba.csv")
    with open("resumen_modelo.json", "r", encoding="utf-8") as f:
        resumen = json.load(f)
    return df, resumen


modelo = cargar_modelo()
df_test, resumen = cargar_datos()

# Etiquetas legibles para exploración
mapa_edu = {1: "Posgrado", 2: "Universidad", 3: "Enseñanza media", 4: "Otros"}
df_test["edu_label"] = df_test["education"].map(mapa_edu).fillna("Otros")
df_test["tramo_cupo"] = pd.cut(
    df_test["limit_bal"] / 1000,
    bins=[0, 50, 150, 300, np.inf],
    labels=["≤50k NT$", "50k–150k NT$", "150k–300k NT$", ">300k NT$"],
).astype(str)


def preparar_entrada(df_raw, columnas_modelo):
    """Aplica el mismo preprocesamiento de la Celda 5 del cuaderno."""
    df = df_raw.copy()
    for col_cat in ["sex", "education", "marriage"]:
        df[col_cat] = df[col_cat].astype(int)

    df["education"] = df["education"].replace({0: 4, 5: 4, 6: 4})
    df["marriage"] = df["marriage"].replace({0: 3})

    cols_pay = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
    df["uso_cupo"] = df["bill_amt1"] / df["limit_bal"]
    df["meses_atraso"] = (df[cols_pay] > 0).sum(axis=1)
    df["ratio_pago"] = np.where(
        df["bill_amt1"] > 0,
        np.clip(df["pay_amt1"] / df["bill_amt1"], 0, 2),
        1.0,
    )

    df_dum = pd.get_dummies(
        df, columns=["sex", "education", "marriage"], drop_first=False, dtype=int
    )
    return df_dum.reindex(columns=columnas_modelo, fill_value=0)


# Encabezado principal
st.title("Monitor Predictivo de Incumplimiento de Tarjeta de Crédito")
st.caption(
    "Proyecto CRISP-DM (Grupo 5, semilla = 5) | Usuario objetivo: **Analista de crédito** | "
    "Fuente: UCI Machine Learning Repository — *Default of Credit Card Clients* (DOI: 10.24432/C55S3H)"
)

# Panel lateral con contexto y controles de exploración (Requisito 9.6)
with st.sidebar:
    st.header("Controles de exploración")
    st.caption("Estos filtros actualizan las métricas y gráficos de la pestaña *Exploración de cartera*.")

    umbral = st.slider(
        "1. Umbral de alerta de probabilidad de mora",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Clientes con probabilidad mayor o igual a este valor se marcan para contacto preventivo.",
    )

    tramos_disponibles = ["≤50k NT$", "50k–150k NT$", "150k–300k NT$", ">300k NT$"]
    tramos_sel = st.multiselect(
        "2. Tramos de cupo de crédito",
        options=tramos_disponibles,
        default=tramos_disponibles,
    )

    edu_disponibles = ["Posgrado", "Universidad", "Enseñanza media", "Otros"]
    edu_sel = st.multiselect(
        "3. Nivel educativo",
        options=edu_disponibles,
        default=edu_disponibles,
    )

    st.divider()
    st.markdown("**Contexto de uso**")
    st.write(
        "Apoya al **Analista de crédito** de un banco comercial para priorizar el contacto "
        "preventivo antes de la fecha de vencimiento (recordatorios, facilidades de pago o "
        "freno a aumentos automáticos de cupo)."
    )

tab1, tab2, tab3 = st.tabs(
    ["📊 Resultados del modelo", "🔎 Exploración de cartera", "🧮 Evaluar nuevo cliente"]
)

# ==============================================================================
# PESTAÑA 1: RESULTADOS DEL MODELO (Requisito 9.2)
# ==============================================================================
with tab1:
    st.subheader("Desempeño del modelo elegido sobre prueba reservada (7.193 clientes)")
    st.write(
        "Modelo elegido: **Random Forest** (`max_depth=14`, `min_samples_leaf=10`, "
        "`class_weight='balanced'`), evaluado sobre el 30% reservado de la muestra del 80%."
    )

    m_rf = resumen["metricas_rf"]
    m_base = resumen["metricas_base"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall (Mora)", f"{m_rf['recall']*100:.2f}%", f"{(m_rf['recall']-m_base['recall'])*100:+.2f} pp vs base")
    c2.metric("Precision (Mora)", f"{m_rf['precision']*100:.2f}%", f"{(m_rf['precision']-m_base['precision'])*100:+.2f} pp vs base")
    c3.metric("F1-Score (Mora)", f"{m_rf['f1']*100:.2f}%", f"{(m_rf['f1']-m_base['f1'])*100:+.2f} pp vs base")
    c4.metric("Accuracy global", f"{m_rf['accuracy']*100:.2f}%", f"{(m_rf['accuracy']-m_base['accuracy'])*100:+.2f} pp vs base")

    col_izq, col_der = st.columns(2)

    with col_izq:
        cm = np.array(resumen["matriz_confusion"])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            color_continuous_scale="Blues",
            x=["Pred: Al día (0)", "Pred: Mora (1)"],
            y=["Real: Al día (0)", "Real: Mora (1)"],
            labels=dict(x="Predicción del modelo", y="Estado real", color="Clientes"),
            title="Matriz de confusión — Random Forest (Prueba)",
        )
        fig_cm.update_layout(height=390, margin=dict(t=50, b=30))
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            "Detecta 899 de 1.591 casos reales de mora (Recall 56,51%) y acierta en el 50,56% "
            "de sus alertas (899 de 1.778), reduciendo falsas alarmas frente al árbol base."
        )

    with col_der:
        df_comp = pd.DataFrame(
            {
                "Métrica": ["Recall (Mora)", "Precision (Mora)", "F1 (Mora)", "Accuracy"] * 2,
                "Valor (%)": [
                    m_base["recall"] * 100, m_base["precision"] * 100, m_base["f1"] * 100, m_base["accuracy"] * 100,
                    m_rf["recall"] * 100, m_rf["precision"] * 100, m_rf["f1"] * 100, m_rf["accuracy"] * 100,
                ],
                "Modelo": ["Línea base (Árbol prof. 3)"] * 4 + ["Random Forest elegido"] * 4,
            }
        )
        fig_comp = px.bar(
            df_comp,
            x="Métrica",
            y="Valor (%)",
            color="Modelo",
            barmode="group",
            text_auto=".1f",
            color_discrete_map={
                "Línea base (Árbol prof. 3)": "#94a3b8",
                "Random Forest elegido": "#1d4ed8",
            },
            title="Comparación: Línea base vs. Random Forest (Prueba)",
        )
        fig_comp.update_layout(height=390, yaxis_range=[0, 100], margin=dict(t=50, b=30))
        st.plotly_chart(fig_comp, use_container_width=True)

    # Top 10 variables más importantes
    imp_df = pd.DataFrame(
        list(resumen["top_importancia"].items()), columns=["Variable", "Importancia"]
    ).sort_values("Importancia", ascending=True)
    imp_df["Importancia (%)"] = imp_df["Importancia"] * 100

    fig_imp = px.bar(
        imp_df,
        x="Importancia (%)",
        y="Variable",
        orientation="h",
        text_auto=".2f",
        color="Importancia (%)",
        color_continuous_scale="Blues",
        title="Top 10 variables más influyentes en Random Forest",
    )
    fig_imp.update_layout(height=360, showlegend=False, coloraxis_showscale=False, margin=dict(t=45, b=20))
    st.plotly_chart(fig_imp, use_container_width=True)

    st.info(
        "**Interpretación y limitaciones:** El modelo no alcanzó el umbral inicial optimista de 75% de Recall "
        "(obtuvo 56,51%), pero supera a la línea base en F1 (+2,18 pp) y Precision (+8,20 pp). "
        "**Limitaciones:** datos históricos de Taiwán (2005), ausencia de variables actuales de ingresos o empleo, "
        "y presencia de 879 falsas alarmas y 692 morosos no detectados en prueba."
    )

# ==============================================================================
# PESTAÑA 2: EXPLORACIÓN INTERACTIVA DE CARTERA (Requisito 9.6)
# ==============================================================================
with tab2:
    st.subheader("Exploración interactiva del conjunto de prueba")

    if not tramos_sel or not edu_sel:
        st.warning("Selecciona al menos un tramo de cupo y un nivel educativo en el panel izquierdo.")
    else:
        df_f = df_test[
            df_test["tramo_cupo"].isin(tramos_sel) & df_test["edu_label"].isin(edu_sel)
        ].copy()

        if df_f.empty:
            st.warning("No hay registros que coincidan con la combinación de filtros seleccionada.")
        else:
            pred_umbral = (df_f["prob_mora"] >= umbral).astype(int)
            y_real = df_f["default_real"]

            rec_u = recall_score(y_real, pred_umbral, zero_division=0)
            pre_u = precision_score(y_real, pred_umbral, zero_division=0)
            f1_u = f1_score(y_real, pred_umbral, zero_division=0)
            acc_u = accuracy_score(y_real, pred_umbral)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Clientes filtrados", f"{len(df_f):,}")
            k2.metric("Alertas generadas", f"{int(pred_umbral.sum()):,}", f"{pred_umbral.mean()*100:.1f}% del segmento")
            k3.metric("Recall en segmento", f"{rec_u*100:.1f}%")
            k4.metric("Precision en segmento", f"{pre_u*100:.1f}%", f"F1: {f1_u*100:.1f}% | Acc: {acc_u*100:.1f}%")

            g1, g2 = st.columns(2)
            with g1:
                fig_hist = px.histogram(
                    df_f,
                    x="prob_mora",
                    color=df_f["default_real"].map({0: "Al día (0)", 1: "Mora real (1)"}),
                    nbins=25,
                    barmode="overlay",
                    opacity=0.68,
                    color_discrete_map={"Al día (0)": "#2563eb", "Mora real (1)": "#dc2626"},
                    labels={"prob_mora": "Probabilidad estimada de mora", "color": "Estado real"},
                    title="Distribución de probabilidad estimada vs. umbral de alerta",
                )
                fig_hist.add_vline(
                    x=umbral,
                    line_dash="dash",
                    line_color="#0f172a",
                    annotation_text=f"Umbral {umbral:.2f}",
                )
                fig_hist.update_layout(height=380, yaxis_title="Cantidad de clientes")
                st.plotly_chart(fig_hist, use_container_width=True)

            with g2:
                res_atraso = (
                    df_f.groupby("meses_atraso", as_index=False)
                    .agg(tasa_mora=("default_real", lambda s: s.mean() * 100), clientes=("default_real", "size"))
                )
                fig_atr = px.bar(
                    res_atraso,
                    x="meses_atraso",
                    y="tasa_mora",
                    text=res_atraso["tasa_mora"].map(lambda x: f"{x:.1f}%"),
                    hover_data=["clientes"],
                    color="tasa_mora",
                    color_continuous_scale="YlOrRd",
                    labels={
                        "meses_atraso": "Meses con atraso en últimos 6 meses",
                        "tasa_mora": "Tasa real de mora (%)",
                        "clientes": "Clientes",
                    },
                    title="Tasa real de mora (%) según meses acumulados de atraso",
                )
                fig_atr.update_layout(height=380, yaxis_range=[0, 100], coloraxis_showscale=False)
                st.plotly_chart(fig_atr, use_container_width=True)

            st.success(
                "**Hallazgo clave e implicación para la decisión:** El atraso reciente (`pay_0`, 15,86% de importancia) "
                "y la acumulación de meses atrasados (`meses_atraso`, 12,00%) concentran el riesgo de impago: "
                "los clientes sin atrasos recientes tienen baja morosidad, mientras que al acumular 2 o más meses "
                "de atraso el riesgo se dispara. El **Analista de crédito** puede bajar el umbral (ej. 0,35–0,40) en "
                "tramos de cupo bajo cuando tenga capacidad de contacto para capturar más morosos, o mantenerlo en 0,50 "
                "para concentrarse en casos de mayor certeza."
            )

# ==============================================================================
# PESTAÑA 3: EVALUAR NUEVO CLIENTE — FORMULARIO + CSV (Requisitos 9.3 y 9.4)
# ==============================================================================
with tab3:
    st.subheader("Predicción para nuevos registros")
    st.write(
        "Ingresa un cliente manualmente o carga un archivo CSV. Se aplica el mismo preprocesamiento "
        "y las 3 variables derivadas (`uso_cupo`, `meses_atraso`, `ratio_pago`) del cuaderno."
    )

    modo = st.radio(
        "Modo de ingreso:",
        ["Formulario manual (1 cliente)", "Carga de archivo CSV (1 o más clientes)"],
        horizontal=True,
    )

    if modo == "Formulario manual (1 cliente)":
        with st.form("form_cliente"):
            st.markdown("**1. Perfil y cupo del cliente**")
            f1, f2, f3, f4, f5 = st.columns(5)
            limit_bal = f1.number_input("Cupo (NT$)", value=100000.0, step=10000.0)
            age = f2.number_input("Edad (años)", value=35, step=1)
            sex_txt = f3.selectbox("Sexo", ["1 - Hombre", "2 - Mujer"])
            edu_txt = f4.selectbox(
                "Educación", ["1 - Posgrado", "2 - Universidad", "3 - Enseñanza media", "4 - Otros"], index=1
            )
            mar_txt = f5.selectbox("Estado civil", ["1 - Casado", "2 - Soltero", "3 - Otros"], index=1)

            st.markdown("**2. Estado de pago últimos 6 meses** (`-2/-1/0`: al día; `1` a `8`: meses de atraso)")
            p_cols = st.columns(6)
            pay_0 = p_cols[0].number_input("Mes 1 (pay_0)", value=0, step=1)
            pay_2 = p_cols[1].number_input("Mes 2 (pay_2)", value=0, step=1)
            pay_3 = p_cols[2].number_input("Mes 3 (pay_3)", value=0, step=1)
            pay_4 = p_cols[3].number_input("Mes 4 (pay_4)", value=0, step=1)
            pay_5 = p_cols[4].number_input("Mes 5 (pay_5)", value=0, step=1)
            pay_6 = p_cols[5].number_input("Mes 6 (pay_6)", value=0, step=1)

            st.markdown("**3. Monto facturado y monto pagado (NT$)**")
            b_cols = st.columns(4)
            bill_amt1 = b_cols[0].number_input("Boleta mes 1 (bill_amt1)", value=45000.0, step=5000.0)
            bill_amt2 = b_cols[1].number_input("Boleta mes 2 (bill_amt2)", value=42000.0, step=5000.0)
            pay_amt1 = b_cols[2].number_input("Pago mes 1 (pay_amt1)", value=3000.0, step=1000.0)
            pay_amt2 = b_cols[3].number_input("Pago mes 2 (pay_amt2)", value=3000.0, step=1000.0)

            with st.expander("Montos opcionales de meses 3 a 6 (por defecto iguales al mes 2)"):
                e1, e2, e3, e4 = st.columns(4)
                bill_amt3 = e1.number_input("bill_amt3", value=40000.0, step=5000.0)
                bill_amt4 = e2.number_input("bill_amt4", value=38000.0, step=5000.0)
                bill_amt5 = e3.number_input("bill_amt5", value=35000.0, step=5000.0)
                bill_amt6 = e4.number_input("bill_amt6", value=35000.0, step=5000.0)
                e5, e6, e7, e8 = st.columns(4)
                pay_amt3 = e5.number_input("pay_amt3", value=3000.0, step=1000.0)
                pay_amt4 = e6.number_input("pay_amt4", value=3000.0, step=1000.0)
                pay_amt5 = e7.number_input("pay_amt5", value=3000.0, step=1000.0)
                pay_amt6 = e8.number_input("pay_amt6", value=3000.0, step=1000.0)

            enviar = st.form_submit_button("Predecir riesgo de mora", type="primary")

        if enviar:
            # Validación robusta de entradas (Requisito 9.4)
            errores = []
            if limit_bal <= 0:
                errores.append("El cupo de crédito (`limit_bal`) debe ser mayor a 0 NT$.")
            if age < 18 or age > 100:
                errores.append("La edad (`age`) debe estar entre 18 y 100 años.")
            for nombre_p, val_p in [("pay_0", pay_0), ("pay_2", pay_2), ("pay_3", pay_3), ("pay_4", pay_4), ("pay_5", pay_5), ("pay_6", pay_6)]:
                if val_p < -2 or val_p > 8:
                    errores.append(f"`{nombre_p}` debe estar entre -2 y 8 meses.")
            for nombre_pa, val_pa in [("pay_amt1", pay_amt1), ("pay_amt2", pay_amt2), ("pay_amt3", pay_amt3), ("pay_amt4", pay_amt4), ("pay_amt5", pay_amt5), ("pay_amt6", pay_amt6)]:
                if val_pa < 0:
                    errores.append(f"El monto pagado `{nombre_pa}` no puede ser negativo.")

            if errores:
                st.error(
                    "**No se pudo calcular la predicción por datos inválidos.** Corrige lo siguiente:\n- "
                    + "\n- ".join(errores)
                )
            else:
                fila = pd.DataFrame([{
                    "limit_bal": limit_bal,
                    "sex": int(sex_txt.split(" ")[0]),
                    "education": int(edu_txt.split(" ")[0]),
                    "marriage": int(mar_txt.split(" ")[0]),
                    "age": int(age),
                    "pay_0": int(pay_0), "pay_2": int(pay_2), "pay_3": int(pay_3),
                    "pay_4": int(pay_4), "pay_5": int(pay_5), "pay_6": int(pay_6),
                    "bill_amt1": bill_amt1, "bill_amt2": bill_amt2, "bill_amt3": bill_amt3,
                    "bill_amt4": bill_amt4, "bill_amt5": bill_amt5, "bill_amt6": bill_amt6,
                    "pay_amt1": pay_amt1, "pay_amt2": pay_amt2, "pay_amt3": pay_amt3,
                    "pay_amt4": pay_amt4, "pay_amt5": pay_amt5, "pay_amt6": pay_amt6,
                }])
                X_nuevo = preparar_entrada(fila, resumen["columnas_modelo"])
                prob = float(modelo.predict_proba(X_nuevo)[0, 1])
                clase = 1 if prob >= umbral else 0

                r1, r2, r3 = st.columns(3)
                r1.metric("Probabilidad estimada de mora", f"{prob*100:.1f}%")
                r2.metric("Clasificación (umbral actual)", "Riesgo de mora (1)" if clase == 1 else "Al día (0)")
                r3.metric("Uso de cupo calculado", f"{(bill_amt1/limit_bal)*100:.1f}%")

                if clase == 1:
                    st.error(
                        f"**Alerta preventiva (Probabilidad {prob*100:.1f}% ≥ umbral {umbral*100:.0f}%):** "
                        "Se recomienda contactar al cliente antes del vencimiento para recordar el pago o evaluar facilidades."
                    )
                else:
                    st.success(
                        f"**Riesgo controlado (Probabilidad {prob*100:.1f}% < umbral {umbral*100:.0f}%):** "
                        "No requiere gestión preventiva prioritaria bajo el umbral actual."
                    )

    else:
        cols_req = [
            "limit_bal", "sex", "education", "marriage", "age",
            "pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6",
            "bill_amt1", "bill_amt2", "bill_amt3", "bill_amt4", "bill_amt5", "bill_amt6",
            "pay_amt1", "pay_amt2", "pay_amt3", "pay_amt4", "pay_amt5", "pay_amt6",
        ]
        ejemplo_csv = df_test[cols_req].head(5).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Descargar plantilla CSV de ejemplo (5 clientes)",
            data=ejemplo_csv,
            file_name="plantilla_clientes.csv",
            mime="text/csv",
        )

        archivo = st.file_uploader("Sube un archivo CSV con las 23 columnas del cliente", type=["csv"])
        if archivo is not None:
            try:
                df_up = pd.read_csv(archivo)
            except Exception:
                st.error("No se pudo leer el archivo. Verifica que sea un CSV válido separado por comas.")
                df_up = None

            if df_up is not None:
                faltantes = [c for c in cols_req if c not in df_up.columns]
                if df_up.empty:
                    st.error("El archivo CSV está vacío. Agrega al menos un registro de cliente.")
                elif faltantes:
                    st.error(
                        f"Faltan columnas obligatorias en el CSV: `{', '.join(faltantes)}`. "
                        "Usa la plantilla de ejemplo para respetar los nombres exactos."
                    )
                else:
                    df_chk = df_up[cols_req].apply(pd.to_numeric, errors="coerce")
                    if df_chk.isnull().any().any():
                        cols_nan = df_chk.columns[df_chk.isnull().any()].tolist()
                        st.error(
                            f"Se detectaron valores vacíos o no numéricos en: `{', '.join(cols_nan)}`. "
                            "Completa todos los campos con números válidos y vuelve a cargar el archivo."
                        )
                    elif (df_chk["limit_bal"] <= 0).any() or ((df_chk["age"] < 18) | (df_chk["age"] > 100)).any():
                        st.error(
                            "Hay registros con `limit_bal <= 0` o `age` fuera del rango 18–100. "
                            "Corrige esos valores en el CSV y vuelve a intentarlo."
                        )
                    else:
                        X_up = preparar_entrada(df_chk, resumen["columnas_modelo"])
                        probs = modelo.predict_proba(X_up)[:, 1]
                        res_up = df_chk[["limit_bal", "age", "pay_0", "bill_amt1", "pay_amt1"]].copy()
                        res_up["prob_mora_%"] = (probs * 100).round(2)
                        res_up["prediccion"] = np.where(probs >= umbral, "Riesgo de mora (1)", "Al día (0)")
                        st.success(f"Se evaluaron {len(res_up)} registros correctamente.")
                        st.dataframe(res_up, use_container_width=True)
