# Debe direccionar VS Code a la carpeta con los archivos:
# 1.- Archivo
# 2.- Abrir carpeta. Debe dar click en la carpeta que contiene los archivos de interés
#3.- A la izquierda, en el explorador deberá poder visualizar todos los archivos
#------------------------------------------------------------------------------------------------

# CÓDIGO STREAMLIT
# Ir a:   Ver/Terminal
# Crea un ambiente virtual (puedes usar otro nombre en lugar de 'venv'): coloca este código
#   python -m venv venv

#---------------------------------------------------------------------------------------
# Luego de crear el ambiente virtual, lo activas
#   .\venv\Scripts\activate   # En Windows
#---------------------------------------------------------------------------------------

#--------------------------------------------------------------------------------------------
# Cuando vuelva a iniciar sesión, debe volver a activar el ambiente virtual, ya no lo debe crear.
# En este caso debes abrir la carpeta con los archivos del caso.
#---------------------------------------------------------------------------------------------

# Instala la versión específica de scikit-learn
#   pip install scikit-learn==1.2.2
# Instala otras dependencias, incluyendo Streamlit
#  pip install streamlit pandas joblib
#-------------------------------------------------------------------------------------------------
# Desde la segunda vez: hacer:
# Si da error, debes ir a PowerShell de Window y:
#      Get-ExecutionPolicy                           Si es Restricted; ejecuta
#      Set-ExecutionPolicy RemoteSigned              Colocar Sí
# En consola de VSC:  .\venv\Scripts\activate


import streamlit as st
import pandas as pd
from joblib import load
import numpy as np

# ------------------------- LOAD MODEL ------------------------------
clf = load('modelo_rfchurn_tunning.joblib')  # tu modelo nuevo

# ------------------------- VARIABLES ------------------------------
edad = 30
ingreso = 2000.0
habitantes = 4

nivel_educativo_options = ['Primaria', 'Secundaria', 'Tecnico', 'Universitario']
zona_options = ['Urbano', 'Rural']
internet_options = ['Si', 'No']
vivienda_options = ['Casa', 'Departamento', 'Choza']

nivel_educativo = 'Secundaria'
zona = 'Urbano'
internet = 'Si'
vivienda = 'Casa'

error_flag = False

# ------------------------- RESET ------------------------------
def reset_inputs():
    global edad, ingreso, habitantes, nivel_educativo, zona, internet, vivienda, error_flag
    edad = 30
    ingreso = 2000.0
    habitantes = 4
    nivel_educativo = 'Secundaria'
    zona = 'Urbano'
    internet = 'Si'
    vivienda = 'Casa'
    error_flag = False

reset_inputs()

# ------------------------- UI ------------------------------
st.title("Clasificación Socioeconómica (INEI) 🇵🇪")
st.markdown("Predice el nivel socioeconómico de un hogar (Bajo, Medio, Alto)")
st.markdown("---")

# ------------------------- VALIDACIÓN ------------------------------
def validate_inputs():
    global error_flag
    if any(val < 0 for val in [edad, ingreso, habitantes]):
        st.error("No se permiten valores negativos.")
        error_flag = True
    else:
        error_flag = False

# ------------------------- FORM ------------------------------
with st.form("inei_form"):
    col1, col2 = st.columns(2)

    with col1:
        edad = st.number_input("Edad Jefe de Hogar", min_value=0, value=edad)
        ingreso = st.number_input("Ingreso Mensual", min_value=0.0, value=ingreso)
        habitantes = st.number_input("Número de Habitantes", min_value=1, value=habitantes)

    with col2:
        nivel_educativo = st.selectbox("Nivel Educativo", nivel_educativo_options)
        zona = st.selectbox("Zona", zona_options)
        internet = st.selectbox("Acceso a Internet", internet_options)
        vivienda = st.selectbox("Tipo de Vivienda", vivienda_options)

    predict_button = st.form_submit_button("Predecir")

# ------------------------- PREDICCIÓN ------------------------------
if predict_button:

    validate_inputs()
    if error_flag:
        st.stop()

    # DataFrame (CLAVE 🔥)
    df = pd.DataFrame({
        'Edad_Jefe_Hogar': [edad],
        'Ingreso_Mensual': [ingreso],
        'Num_Habitantes': [habitantes],
        'Nivel_Educativo': [nivel_educativo],
        'Zona': [zona],
        'Acceso_Internet': [internet],
        'Tipo_Vivienda': [vivienda]
    })

    st.write("Datos de entrada:")
    st.write(df)

    # Predicción
    probabilities = clf.predict_proba(df)[0]
    classes = clf.classes_

    # Clase predicha
    class_predicted = classes[np.argmax(probabilities)]

    # Estilo según clase
    if class_predicted == "Alto":
        color = "lightgreen"
    elif class_predicted == "Medio":
        color = "khaki"
    else:
        color = "lightcoral"

    # Resultado principal
    st.markdown(
        f"<div style='background-color:{color}; font-size:25px;'>Nivel Socioeconómico: {class_predicted}</div>",
        unsafe_allow_html=True
    )

    # ------------------------- PROBABILIDADES ------------------------------
    probs_df = pd.DataFrame(
        [probabilities],
        columns=[f"Prob_{c}" for c in classes]
    )

    st.write("Probabilidades por clase:")
    st.write(probs_df)

# ------------------------- RESET ------------------------------
if st.button("Resetear"):
    reset_inputs()



# streamlit run app_streamlit.py       en la consola


#pip freeze > requirements.txt
# genera el archivo requirements para el despliegue web.

