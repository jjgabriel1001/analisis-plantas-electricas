from pathlib import Path
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import f_oneway
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Análisis de plantas eléctricas",
    page_icon="⚡",
    layout="wide"
)
sns.set_theme(style="whitegrid")

DATA_PATH = Path(__file__).parent / "global_power_plant_database.csv"

@st.cache_data
def cargar_datos(ruta):
    """Carga y prepara las variables utilizadas en el dashboard."""
    datos = pd.read_csv(ruta)
    columnas_numericas = [
        "commissioning_year", "capacity_mw", "estimated_generation_gwh"
    ]
    for columna in columnas_numericas:
        datos[columna] = pd.to_numeric(datos[columna], errors="coerce")
    return datos

if not DATA_PATH.exists():
    st.error("No se encontró global_power_plant_database.csv. El archivo debe estar en la misma carpeta que app.py.")
    st.stop()

try:
    df = cargar_datos(DATA_PATH)
except Exception as error:
    st.error(f"No fue posible cargar el conjunto de datos: {error}")
    st.stop()

columnas_requeridas = [
    "country", "commissioning_year", "capacity_mw",
    "estimated_generation_gwh", "fuel1"
]
faltantes = [col for col in columnas_requeridas if col not in df.columns]
if faltantes:
    st.error(f"Faltan columnas necesarias en el CSV: {', '.join(faltantes)}")
    st.stop()

st.title("⚡ Análisis y visualización de plantas eléctricas")
st.markdown(
    "Dashboard interactivo del **Global Power Plant Database**. "
    "Permite explorar la distribución geográfica, la capacidad instalada, "
    "la generación estimada y las diferencias entre fuentes de energía."
)

# ---------------------------------------------------------------------
# Filtros: todos los resultados del dashboard se calculan sobre dff.
# ---------------------------------------------------------------------
st.sidebar.header("Filtros de análisis")

paises = sorted(df["country"].dropna().astype(str).unique().tolist())
combustibles = sorted(df["fuel1"].dropna().astype(str).unique().tolist())

seleccion_paises = st.sidebar.multiselect(
    "Países", options=paises, default=[]
)
seleccion_combustibles = st.sidebar.multiselect(
    "Combustibles principales", options=combustibles, default=[]
)

capacidad_min = float(df["capacity_mw"].min())
capacidad_max = float(df["capacity_mw"].max())
rango_capacidad = st.sidebar.slider(
    "Capacidad instalada (MW)",
    min_value=capacidad_min,
    max_value=capacidad_max,
    value=(capacidad_min, capacidad_max),
    step=1.0
)

dff = df.copy()
if seleccion_paises:
    dff = dff[dff["country"].isin(seleccion_paises)]
if seleccion_combustibles:
    dff = dff[dff["fuel1"].isin(seleccion_combustibles)]
dff = dff[dff["capacity_mw"].between(*rango_capacidad)].copy()

st.sidebar.caption(
    f"Registros seleccionados: {len(dff):,} de {len(df):,}"
)
if st.sidebar.button("Restablecer filtros"):
    st.rerun()

if dff.empty:
    st.warning("No hay registros que coincidan con los filtros seleccionados. Amplía los rangos o restablece los filtros.")
    st.stop()

# Indicadores generales, calculados sobre el conjunto filtrado.
st.subheader("Indicadores del conjunto seleccionado")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Plantas", f"{len(dff):,}")
m2.metric("Países", f"{dff['country'].nunique():,}")
m3.metric("Capacidad total", f"{dff['capacity_mw'].sum():,.2f} MW")
m4.metric("Capacidad promedio", f"{dff['capacity_mw'].mean():,.2f} MW")

tab1, tab2, tab3, tab4 = st.tabs([
    "Exploración", "Visualizaciones", "Prueba estadística", "Hallazgos"
])

# ---------------------------------------------------------------------
# Pestaña 1. Exploración y descripción.
# ---------------------------------------------------------------------
with tab1:
    st.header("Exploración de los datos")
    st.write(
        "Esta sección presenta un resumen del subconjunto definido mediante "
        "los filtros. Las cifras y tablas se actualizan al cambiar la selección."
    )
    a, b = st.columns(2)
    with a:
        st.metric("Capacidad mediana", f"{dff['capacity_mw'].median():,.2f} MW")
        st.metric("Desviación estándar", f"{dff['capacity_mw'].std():,.2f} MW")
    with b:
        generacion = dff["estimated_generation_gwh"].sum(min_count=1)
        st.metric(
            "Generación estimada total",
            "Sin datos" if pd.isna(generacion) else f"{generacion:,.2f} GWh"
        )
        st.metric(
            "Año mediano de puesta en servicio",
            "Sin datos" if dff["commissioning_year"].dropna().empty
            else f"{dff['commissioning_year'].median():.0f}"
        )

    st.subheader("Estadísticas descriptivas")
    descriptivos = dff[[
        "capacity_mw", "estimated_generation_gwh", "commissioning_year"
    ]].describe().T
    st.dataframe(descriptivos, use_container_width=True)

    st.subheader("Cantidad de plantas por combustible")
    conteo_combustibles = (
        dff["fuel1"].fillna("Sin información").value_counts()
        .rename_axis("Combustible").reset_index(name="Número de plantas")
    )
    st.dataframe(conteo_combustibles, use_container_width=True)

    with st.expander("Consultar registros filtrados"):
        st.dataframe(dff, use_container_width=True)
        st.download_button(
            "Descargar datos filtrados en CSV",
            data=dff.to_csv(index=False).encode("utf-8"),
            file_name="plantas_electricas_filtradas.csv",
            mime="text/csv"
        )

# ---------------------------------------------------------------------
# Pestaña 2. Gráficos derivados de la Tarea 3.
# ---------------------------------------------------------------------
with tab2:
    st.header("Visualizaciones del análisis")
    st.caption("Los gráficos se recalculan con los filtros activos.")

    st.subheader("1. Cantidad de plantas por país")
    top_paises = dff["country"].value_counts().head(10).index
    barras = dff[dff["country"].isin(top_paises)]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.countplot(data=barras, x="country", order=top_paises, color="#5470C6", ax=ax)
    ax.set_title("Top 10 países por número de plantas")
    ax.set_xlabel("País")
    ax.set_ylabel("Número de plantas")
    ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("La gráfica compara la cantidad de instalaciones registradas en los países con mayor frecuencia dentro de la selección. No representa por sí sola la capacidad de generación de cada país.")

    st.subheader("2. Distribución del año de puesta en servicio")
    anios = dff["commissioning_year"].dropna()
    if not anios.empty:
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.boxplot(y=anios, color="lightblue", ax=ax)
        ax.set_title("Año de puesta en servicio: distribución y posibles valores atípicos")
        ax.set_ylabel("Año")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("El diagrama resume la mediana, la dispersión y los posibles valores atípicos de los años registrados. Los valores extremos deben interpretarse teniendo en cuenta la cobertura histórica de la base.")
    else:
        st.info("No hay años de puesta en servicio disponibles para esta selección.")

    st.subheader("3. Participación de los cinco países principales")
    conteo = dff["country"].value_counts().head(5)
    if not conteo.empty:
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.pie(conteo, labels=conteo.index, autopct="%1.1f%%", startangle=140)
        ax.set_title("Participación de plantas entre los cinco países con más registros")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Los porcentajes se calculan únicamente sobre los cinco países mostrados, no sobre el total mundial.")

    st.subheader("4. Capacidad instalada y generación estimada")
    puntos = dff[["capacity_mw", "estimated_generation_gwh"]].dropna()
    if not puntos.empty:
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.scatterplot(
            data=puntos, x="capacity_mw", y="estimated_generation_gwh",
            alpha=0.6, ax=ax
        )
        ax.set_title("Relación entre capacidad instalada y generación estimada")
        ax.set_xlabel("Capacidad instalada (MW)")
        ax.set_ylabel("Generación estimada (GWh)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("La nube de puntos permite observar la asociación entre capacidad nominal y generación estimada. La dispersión también puede reflejar diferencias tecnológicas y de operación; el gráfico no demuestra causalidad.")

    st.subheader("5. Capacidad instalada por país")
    top_violin = dff["country"].value_counts().head(5).index
    violin = dff[dff["country"].isin(top_violin)].dropna(subset=["capacity_mw"])
    if not violin.empty:
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.violinplot(data=violin, x="country", y="capacity_mw", ax=ax)
        ax.set_title("Distribución de la capacidad instalada en los cinco países principales")
        ax.set_xlabel("País")
        ax.set_ylabel("Capacidad instalada (MW)")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("El ancho de cada violín representa la concentración relativa de observaciones a distintos niveles de capacidad. La comparación se limita a los países con más registros.")

    st.subheader("6. Año de puesta en servicio antes y después de MinMaxScaler")
    if anios.nunique() > 1:
        scaler = MinMaxScaler()
        anios_escalados = scaler.fit_transform(anios.to_frame()).ravel()
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        sns.histplot(anios, bins=25, ax=axes[0])
        axes[0].set_title("Escala original")
        axes[0].set_xlabel("Año")
        axes[0].set_ylabel("Número de plantas")
        sns.histplot(anios_escalados, bins=25, ax=axes[1])
        axes[1].set_title("Escala transformada")
        axes[1].set_xlabel("Valor escalado (0 a 1)")
        axes[1].set_ylabel("Número de plantas")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("MinMaxScaler transforma los valores al intervalo de 0 a 1. La transformación modifica la escala, pero conserva el orden relativo de los años.")
    else:
        st.info("Se requieren al menos dos años distintos para mostrar el escalamiento.")

    st.subheader("7. Evolución de la capacidad instalada por año")
    tendencia = (
        dff.dropna(subset=["commissioning_year", "capacity_mw"])
        .groupby("commissioning_year", as_index=False)["capacity_mw"]
        .sum().sort_values("commissioning_year")
    )
    if not tendencia.empty:
        fig, ax = plt.subplots(figsize=(11, 4))
        sns.lineplot(data=tendencia, x="commissioning_year", y="capacity_mw", marker="o", ax=ax)
        ax.set_title("Suma de capacidad instalada según año de puesta en servicio")
        ax.set_xlabel("Año")
        ax.set_ylabel("Capacidad instalada acumulada por año (MW)")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Cada punto suma la capacidad de las plantas cuyo año de puesta en servicio corresponde al año indicado. No es una serie de capacidad operativa acumulada a través del tiempo.")

    st.subheader("8. Capacidad promedio por país y combustible")
    combinado = dff.dropna(subset=["country", "fuel1", "capacity_mw"]).copy()
    top_countries = combinado["country"].value_counts().head(5).index
    combinado = combinado[combinado["country"].isin(top_countries)]
    top_fuels = combinado["fuel1"].value_counts().head(3).index
    combinado = combinado[combinado["fuel1"].isin(top_fuels)]
    promedio = combinado.groupby(["country", "fuel1"], as_index=False)["capacity_mw"].mean()
    if not promedio.empty:
        fig, ax = plt.subplots(figsize=(11, 5))
        sns.barplot(data=promedio, x="country", y="capacity_mw", hue="fuel1", ax=ax)
        ax.set_title("Capacidad instalada promedio por país y combustible")
        ax.set_xlabel("País")
        ax.set_ylabel("Capacidad promedio (MW)")
        ax.tick_params(axis="x", rotation=35)
        ax.legend(title="Combustible", bbox_to_anchor=(1.02, 1), loc="upper left")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.caption("Compara promedios para los principales países y combustibles de la selección. Las categorías ausentes no tienen registros suficientes en el subconjunto filtrado.")

# ---------------------------------------------------------------------
# Pestaña 3. ANOVA de una vía.
# ---------------------------------------------------------------------
with tab3:
    st.header("Prueba estadística: ANOVA de una vía")
    st.write(
        "Se evalúa si existen diferencias estadísticamente significativas "
        "entre las medias de capacidad instalada (MW) de los grupos definidos "
        "por el combustible principal."
    )
    st.markdown("**Hipótesis nula (H₀):** las medias de capacidad instalada son iguales para todos los combustibles comparados.")
    st.markdown("**Hipótesis alternativa (H₁):** al menos una media de capacidad instalada difiere.")

    datos_anova = dff.dropna(subset=["fuel1", "capacity_mw"]).copy()
    grupos = []
    nombres_grupos = []
    resumen_grupos = []
    for combustible, grupo in datos_anova.groupby("fuel1"):
        valores = grupo["capacity_mw"].dropna()
        if len(valores) >= 2:
            grupos.append(valores.values)
            nombres_grupos.append(combustible)
            resumen_grupos.append({
                "Combustible": combustible,
                "Número de plantas": len(valores),
                "Capacidad promedio (MW)": valores.mean(),
                "Desviación estándar (MW)": valores.std()
            })

    if len(grupos) >= 2:
        tabla_anova = pd.DataFrame(resumen_grupos).sort_values(
            "Capacidad promedio (MW)", ascending=False
        )
        st.dataframe(tabla_anova, use_container_width=True)
        estadistico_f, valor_p = f_oneway(*grupos)
        c1, c2 = st.columns(2)
        c1.metric("Estadístico F", f"{estadistico_f:,.4f}")
        c2.metric("Valor p", f"{valor_p:.4e}")
        alpha = 0.05
        if valor_p < alpha:
            st.success(
                "Decisión: se rechaza H₀ al nivel de significancia del 5 %. "
                "Hay evidencia estadística de que no todas las medias de capacidad "
                "instalada son iguales entre los combustibles incluidos."
            )
        else:
            st.info(
                "Decisión: no se rechaza H₀ al nivel de significancia del 5 %. "
                "La prueba no aporta evidencia suficiente de diferencias entre "
                "las medias de los grupos comparados."
            )
        st.caption(
            "La prueba se recalcula con los registros filtrados. ANOVA supone "
            "independencia de las observaciones, distribución aproximadamente "
            "normal de los residuos dentro de los grupos y homogeneidad de varianzas. "
            "Un resultado significativo indica que existe al menos una diferencia, "
            "pero no identifica por sí solo qué pares de combustibles difieren. "
            "La asociación no implica causalidad."
        )
    else:
        st.warning(
            "No hay al menos dos grupos de combustible con dos o más observaciones "
            "cada uno. Amplía los filtros para ejecutar ANOVA."
        )

# ---------------------------------------------------------------------
# Pestaña 4. Interpretación de hallazgos.
# ---------------------------------------------------------------------
with tab4:
    st.header("Hallazgos e interpretación")
    st.markdown(
        """
        El conjunto de datos permite describir la distribución geográfica y
        tecnológica de las plantas eléctricas incluidas en el Global Power Plant
        Database. La cantidad de registros por país muestra dónde se concentra
        la información disponible en la base; sin embargo, una mayor frecuencia
        de plantas no significa necesariamente una mayor capacidad instalada.
        Por esa razón, el dashboard presenta por separado el número de
        instalaciones y la capacidad expresada en megavatios (MW).

        La comparación entre capacidad instalada y generación estimada (GWh)
        permite observar una asociación general entre ambas variables, aunque
        los puntos no necesariamente siguen una relación uniforme. La generación
        estimada puede variar entre instalaciones con capacidades similares,
        por lo que también intervienen características tecnológicas y
        operacionales que no se explican únicamente con la capacidad nominal.
        Esta visualización es descriptiva y no permite atribuir causas.

        La distribución del año de puesta en servicio resume la antigüedad de
        las instalaciones registradas y ayuda a identificar la dispersión
        temporal de la información. El escalamiento MinMax facilita comparar
        la forma de la distribución en una escala normalizada entre cero y uno,
        pero no agrega información cronológica ni cambia el orden de los años.
        De manera complementaria, la suma de capacidad por año permite reconocer
        los periodos con mayor capacidad instalada correspondiente a plantas
        puestas en servicio en cada año; no debe interpretarse como capacidad
        acumulada disponible en un año específico.

        Finalmente, el ANOVA contrasta las medias de capacidad instalada entre
        combustibles. Su resultado debe leerse junto con el tamaño de cada grupo,
        la dispersión y los supuestos estadísticos. Los filtros permiten examinar
        subconjuntos y comprobar si los patrones descriptivos cambian al
        seleccionar países, combustibles o rangos de capacidad. Las conclusiones
        se limitan a los registros disponibles y a las variables observadas en
        esta base de datos.
        """
    )
    st.info(
        "Para una interpretación válida, conserva visibles los filtros utilizados "
        "y recuerda que los resultados describen los registros seleccionados, "
        "no necesariamente todo el universo de generación eléctrica."
    )

st.divider()
st.caption(
    "Aplicación desarrollada con Python, Pandas, Streamlit, Seaborn, "
    "Matplotlib y Scikit-learn. Fuente: Global Power Plant Database."
)
