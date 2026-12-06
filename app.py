# Aplicación Streamlit - Global Power Plant Database
from pathlib import Path

import pandas as pd
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

st.set_page_config(
    page_title="Análisis de plantas eléctricas",
    page_icon="⚡",
    layout="wide"
)

sns.set_theme(style="whitegrid")

st.title("⚡ Análisis y visualización de plantas eléctricas")
st.markdown(
    "Exploración del **Global Power Plant Database** mediante gráficos "
    "estadísticos y visualizaciones interactivas."
)

# El CSV debe estar en la misma carpeta que este archivo app.py.
DATA_PATH = Path(__file__).parent / "global_power_plant_database.csv"

@st.cache_data
def cargar_datos(ruta):
    return pd.read_csv(ruta)

if not DATA_PATH.exists():
    st.error(
        "No se encontró `global_power_plant_database.csv`. "
        "Agrega el archivo CSV al repositorio de GitHub, en la misma carpeta "
        "que `app.py`."
    )
    st.stop()

try:
    df = cargar_datos(DATA_PATH)
except Exception as error:
    st.error(f"No fue posible cargar el archivo CSV: {error}")
    st.stop()

columnas_requeridas = [
    "country", "commissioning_year", "capacity_mw",
    "estimated_generation_gwh", "fuel1"
]
faltantes = [col for col in columnas_requeridas if col not in df.columns]
if faltantes:
    st.error(f"Faltan columnas necesarias en el CSV: {', '.join(faltantes)}")
    st.stop()

# Conversión de variables numéricas para evitar errores en los gráficos.
for col in ["commissioning_year", "capacity_mw", "estimated_generation_gwh"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Filtros

# Filtros
st.sidebar.header("Filtros")

# 1. Filtro por país
paises = sorted(df["country"].dropna().unique().tolist())
seleccion_paises = st.sidebar.multiselect(
    "Países",
    options=paises,
    default=[]
)

if seleccion_paises:
    datos = df[df["country"].isin(seleccion_paises)].copy()
    st.sidebar.caption(f"Mostrando {len(seleccion_paises)} país(es).")
else:
    datos = df.copy()
    st.sidebar.caption("Mostrando todos los países.")

# 2. Filtro por combustible
combustibles = sorted(datos["fuel1"].dropna().unique().tolist())
seleccion_combustibles = st.sidebar.multiselect(
    "Combustibles principales",
    options=combustibles,
    default=[]
)

if seleccion_combustibles:
    datos = datos[datos["fuel1"].isin(seleccion_combustibles)].copy()

# 3. Filtro numérico por capacidad instalada
st.sidebar.subheader("Capacidad instalada (MW)")

capacidad_min = float(df["capacity_mw"].min())
capacidad_max = float(df["capacity_mw"].max())

rango_capacidad = st.sidebar.slider(
    "Selecciona el rango de capacidad:",
    min_value=capacidad_min,
    max_value=capacidad_max,
    value=(capacidad_min, capacidad_max),
    step=1.0,
    format="%.0f MW"
)

datos = datos[
    datos["capacity_mw"].between(
        rango_capacidad[0],
        rango_capacidad[1]
    )
].copy()

st.sidebar.caption(
    f"Rango seleccionado: {rango_capacidad[0]:,.0f} - "
    f"{rango_capacidad[1]:,.0f} MW"
)

if datos.empty:
    st.warning("No hay registros para los filtros seleccionados.")
    st.stop()

# Indicadores generales

# Indicadores generales
st.subheader("Indicadores de las plantas eléctricas")

c1, c2, c3 = st.columns(3)

media_capacidad = datos["capacity_mw"].mean()
desviacion_capacidad = datos["capacity_mw"].std()
total_registros = len(datos)

c1.metric(
    "Media de capacidad instalada",
    f"{media_capacidad:,.2f} MW"
)

c2.metric(
    "Desviación estándar",
    f"{desviacion_capacidad:,.2f} MW"
)

c3.metric(
    "Cantidad de plantas",
    f"{total_registros:,}"
)


st.divider()

# 1. Diagrama de barras
st.subheader("1. Cantidad de plantas eléctricas por país")
top_paises = datos["country"].value_counts().head(10).index
df_barras = datos[datos["country"].isin(top_paises)]
fig, ax = plt.subplots(figsize=(10, 5))
sns.countplot(data=df_barras, x="country", order=top_paises, color="#5470C6", ax=ax)
ax.set_title("Cantidad de plantas eléctricas por país")
ax.set_xlabel("País")
ax.set_ylabel("Frecuencia de plantas")
ax.tick_params(axis="x", rotation=45)
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption("Permite identificar los países con mayor número de plantas dentro de la selección.")

# 2. Boxplot
st.subheader("2. Distribución del año de puesta en servicio")
serie_anios = datos["commissioning_year"].dropna()
if not serie_anios.empty:
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.boxplot(y=serie_anios, color="lightblue", ax=ax)
    ax.set_title("Distribución y valores atípicos del año de puesta en servicio")
    ax.set_ylabel("Año de puesta en servicio")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("No hay datos disponibles para commissioning_year.")

# 3. Gráfico circular
st.subheader("3. Participación de los principales países")
counts = datos["country"].value_counts().head(5)
if not counts.empty:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=140)
    ax.set_title("Proporción de plantas eléctricas por país (Top 5)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

# 4. Scatter plot
st.subheader("4. Relación entre capacidad instalada y generación estimada")
scatter_data = datos[["capacity_mw", "estimated_generation_gwh"]].dropna()
if not scatter_data.empty:
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        data=scatter_data,
        x="capacity_mw",
        y="estimated_generation_gwh",
        alpha=0.65,
        color="darkblue",
        ax=ax
    )
    ax.set_title("Capacidad instalada vs. generación estimada")
    ax.set_xlabel("Capacidad instalada (MW)")
    ax.set_ylabel("Generación estimada (GWh)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("No hay suficientes datos para construir el gráfico de dispersión.")

# 5. Gráfico de violín
st.subheader("5. Distribución de capacidad instalada por país")
top_paises_violin = datos["country"].value_counts().head(4).index
df_violin = datos[
    datos["country"].isin(top_paises_violin) & datos["capacity_mw"].notna()
]
if not df_violin.empty:
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.violinplot(
        data=df_violin,
        x="country",
        y="capacity_mw",
        color="#9B59B6",
        ax=ax
    )
    ax.set_title("Distribución de capacidad instalada por país")
    ax.set_xlabel("País")
    ax.set_ylabel("Capacidad instalada (MW)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("No hay datos suficientes para el gráfico de violín.")

# 6. Histogramas comparativos
st.subheader("6. Histogramas antes y después del escalamiento")
anios = datos["commissioning_year"].dropna()
if not anios.empty and anios.nunique() > 1:
    scaler = MinMaxScaler()
    anios_escalados = scaler.fit_transform(anios.to_frame()).ravel()

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    sns.histplot(anios, bins=25, kde=True, ax=axes[0])
    axes[0].set_title("Antes del escalamiento")
    axes[0].set_xlabel("Año de entrada en operación")
    axes[0].set_ylabel("Cantidad de plantas")

    sns.histplot(anios_escalados, bins=25, kde=True, ax=axes[1])
    axes[1].set_title("Después del escalamiento")
    axes[1].set_xlabel("Año escalado (0 a 1)")
    axes[1].set_ylabel("Cantidad de plantas")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("Se requieren al menos dos valores distintos de año para aplicar MinMaxScaler.")

# 7. Tendencia temporal
st.subheader("7. Evolución de la capacidad instalada por año")
tendencia = (
    datos.dropna(subset=["commissioning_year", "capacity_mw"])
    .groupby("commissioning_year", as_index=False)["capacity_mw"]
    .sum()
    .sort_values("commissioning_year")
)
if not tendencia.empty:
    fig, ax = plt.subplots(figsize=(11, 4))
    sns.lineplot(
        data=tendencia,
        x="commissioning_year",
        y="capacity_mw",
        marker="o",
        ax=ax
    )
    ax.set_title("Evolución de la capacidad instalada por año")
    ax.set_xlabel("Año de entrada en operación")
    ax.set_ylabel("Capacidad instalada (MW)")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("No hay datos suficientes para la tendencia temporal.")

# 8. Gráfico combinado
st.subheader("8. Capacidad instalada promedio por país y combustible")
df_combinado = datos.dropna(subset=["country", "fuel1", "capacity_mw"]).copy()
top_paises_comb = df_combinado["country"].value_counts().head(5).index
df_combinado = df_combinado[df_combinado["country"].isin(top_paises_comb)]
top_fuels = df_combinado["fuel1"].value_counts().head(3).index
df_combinado = df_combinado[df_combinado["fuel1"].isin(top_fuels)]

datos_combinados = (
    df_combinado.groupby(["country", "fuel1"], as_index=False)["capacity_mw"]
    .mean()
)
if not datos_combinados.empty:
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.barplot(
        data=datos_combinados,
        x="country",
        y="capacity_mw",
        hue="fuel1",
        ax=ax
    )
    ax.set_title("Capacidad instalada promedio por país para los 3 combustibles principales")
    ax.set_xlabel("País")
    ax.set_ylabel("Capacidad instalada promedio (MW)")
    ax.tick_params(axis="x", rotation=45)
    ax.legend(title="Combustible principal", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
else:
    st.info("No hay datos suficientes para el gráfico combinado.")

with st.expander("Consultar datos del conjunto"):
    st.dataframe(datos, use_container_width=True)
    st.download_button(
        "Descargar datos filtrados en CSV",
        data=datos.to_csv(index=False).encode("utf-8"),
        file_name="datos_filtrados_plantas_electricas.csv",
        mime="text/csv"
    )

st.caption("Aplicación desarrollada con Python, Pandas, Seaborn, Matplotlib y Streamlit.")
