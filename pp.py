import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Definir la ruta donde se guardaron los objetos serializados
# En Streamlit Cloud, estos archivos deben estar disponibles en el entorno
# Por ejemplo, subiéndolos junto con la aplicación o configurando un volumen persistente.
output_dir = '.' # Asumimos que los archivos serializados estarán en la misma raíz que pp.py

# Cargar el modelo, el escalador y el mapeo del nivel de estrés
try:
    voting_regressor = joblib.load(f'{output_dir}/voting_regressor_model.joblib')
    scaler = joblib.load(f'{output_dir}/features_minmax_scaler.joblib')
    stress_level_mapping = joblib.load(f'{output_dir}/stress_level_mapping.joblib')
    st.success("Modelo y preprocesadores cargados con éxito.")
except FileNotFoundError as e:
    st.error(f"Error al cargar un archivo: {e}. Asegúrate de que los archivos serializados (voting_regressor_model.joblib, features_minmax_scaler.joblib, stress_level_mapping.joblib) estén en la misma carpeta que pp.py al desplegar en Streamlit Cloud.")
    st.stop() # Detener la ejecución si no se pueden cargar los archivos

# Título de la aplicación
st.title('Predicción de Calificaciones Académicas')
st.write('Introduce los datos del estudiante para predecir su calificación final.')

# Inputs del usuario con etiquetas aclaradas
gaming_hours = st.slider('Horas de Juego', 0.0, 10.0, 5.0, 0.1)
study_hours = st.slider('Horas de Estudio', 0.0, 10.0, 7.0, 0.1)
sleep_hours = st.slider('Horas de Sueño', 0.0, 10.0, 8.0, 0.1)
attendance = st.slider('Asistencia (%)', 0.0, 100.0, 90.0, 1.0)
stress_level = st.selectbox('Nivel de Estrés', ['Low', 'Medium', 'High'])

# Advertencia para las horas sumadas
total_hours = gaming_hours + study_hours + sleep_hours
if total_hours > 24:
    st.warning(f"Advertencia: La suma de las horas ({total_hours:.1f}h) excede las 24 horas del día. Esto podría afectar la coherencia de la predicción.")

# Botón para hacer la predicción
if st.button('Predecir Calificación'):
    # Crear un DataFrame con los datos de entrada
    input_data = pd.DataFrame({
        'gaming_hours': [gaming_hours],
        'study_hours': [study_hours],
        'sleep_hours': [sleep_hours],
        'attendance': [attendance],
        'stress_level': [stress_level]
    })

    # Preprocesamiento de los datos de entrada
    # 1. Mapeo de stress_level
    input_data['stress_level'] = input_data['stress_level'].map(stress_level_mapping)

    # Verificar que el mapeo se aplicó correctamente
    if input_data['stress_level'].isnull().any():
        st.error("Error: El nivel de estrés no se mapeó correctamente. Asegúrate de que los valores de entrada coincidan con el mapeo.")
    else:
        # 2. Escalar las columnas numéricas
        columns_to_scale = ['gaming_hours', 'study_hours', 'sleep_hours', 'attendance']
        input_data[columns_to_scale] = scaler.transform(input_data[columns_to_scale])

        # Realizar la predicción
        predicted_grade = voting_regressor.predict(input_data)

        # Mostrar el resultado
        st.subheader('Resultado de la Predicción')
        st.write(f"La calificación académica predicha es: **{predicted_grade[0]:.2f}**")
