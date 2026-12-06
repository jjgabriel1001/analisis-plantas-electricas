# Análisis de plantas eléctricas con Streamlit

## Archivos del repositorio

- `app.py`: aplicación web Streamlit.
- `requirements.txt`: dependencias de Python.
- `global_power_plant_database.csv`: conjunto de datos original (debes agregarlo).

## Ejecución local

1. Instala Python.
2. Abre una terminal en esta carpeta.
3. Instala dependencias:

   ```bash
   pip install -r requirements.txt
   ```

4. Ejecuta:

   ```bash
   streamlit run app.py
   ```

## Publicación en Streamlit Community Cloud

1. Sube estos archivos y el CSV al repositorio de GitHub.
2. Entra a https://share.streamlit.io/ e inicia sesión con GitHub.
3. Selecciona **Create app** y el repositorio correspondiente.
4. Selecciona la rama (normalmente `main`) y el archivo principal `app.py`.
5. Pulsa **Deploy**.

El archivo `global_power_plant_database.csv` debe quedar en la misma carpeta que `app.py`.
