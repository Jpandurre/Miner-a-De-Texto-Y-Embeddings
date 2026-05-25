# =============================================================================
# PASO 0 - IMPORTS Y DESCARGA DE RECURSOS NLTK
# =============================================================================
# streamlit  : framework para construir la interfaz web interactiva.
# nltk       : descarga el modelo de tokenizacion en espanol (punkt_tab).
# string     : proporciona string.punctuation para eliminar signos de puntuacion.
# re         : expresiones regulares para limpiar digitos y espacios multiples.
# os         : rutas de archivos independientes del sistema operativo.
# Counter    : cuenta rapidamente la frecuencia de cada token en el corpus.
# numpy      : algebra lineal para el modelo Skip-gram (matrices, productos punto).
# pandas     : construccion de tablas para mostrar en la interfaz.
# plotly     : graficas interactivas de frecuencias y similitud coseno.
# word_tokenize : divide el texto en tokens respetando reglas del espanol.
import streamlit as st
import nltk
import string
import re
import os
from collections import Counter

import numpy as np
import pandas as pd
import plotly.express as px

from nltk.tokenize import word_tokenize

# Descarga silenciosa del tokenizador de NLTK para espanol.
# quiet=True evita que imprima mensajes en la consola cada vez que se recarga la app.
nltk.download("punkt_tab", quiet=True)


# =============================================================================
# PASO 1 - FUNCIONES DE PREPROCESAMIENTO
# =============================================================================

# -----------------------------------------------------------------------------
# 1a. Carga de stopwords
# -----------------------------------------------------------------------------
# Lee el archivo stopwords-es.txt linea por linea y devuelve un conjunto (set)
# de palabras vacias en minusculas. Usar un set permite busquedas en O(1).
# El decorador @st.cache_data guarda el resultado en memoria despues de la
# primera lectura, evitando releer el archivo en cada interaccion del usuario.
@st.cache_data(show_spinner=False)
def cargar_palabras_vacias(ruta):
    """Carga stopwords desde archivo de texto, una palabra por linea."""
    palabras = set()
    with open(ruta, "r", encoding="utf-8") as archivo:
        for linea in archivo:
            palabra = linea.strip().lower()
            if palabra:
                palabras.add(palabra)
    return palabras


# -----------------------------------------------------------------------------
# 1b. Normalizacion del texto y extraccion de tokens limpios
# -----------------------------------------------------------------------------
# El pipeline de normalizacion aplica los siguientes pasos en orden:
#   1. Convertir a minusculas         -> iguala "SpaceX" y "spacex"
#   2. Eliminar puntuacion            -> quita puntos, comas, corchetes, etc.
#   3. Eliminar digitos               -> quita numeros sueltos y referencias [4]
#   4. Colapsar espacios multiples    -> evita tokens vacios
#   5. Tokenizar con NLTK (espanol)   -> separa palabras respetando el idioma
#   6. Filtrar stopwords y tokens     -> descarta palabras sin contenido semantico
#      de un solo caracter
def normalizar_texto(texto, palabras_vacias=None):
    """Normaliza el texto crudo y devuelve la lista de tokens limpios."""
    texto_limpio = texto.lower()
    texto_limpio = texto_limpio.translate(str.maketrans("", "", string.punctuation))
    texto_limpio = re.sub(r"\d+", "", texto_limpio)
    texto_limpio = re.sub(r"\s+", " ", texto_limpio).strip()
    todos_los_tokens = word_tokenize(texto_limpio, language="spanish")
    vacias = palabras_vacias or set()
    tokens_filtrados = [
        token for token in todos_los_tokens
        if token not in vacias and len(token) > 1
    ]
    return tokens_filtrados


# -----------------------------------------------------------------------------
# 1c. Generacion de parejas (palabra_central, palabra_contexto)
# -----------------------------------------------------------------------------
# El modelo Skip-gram aprende a predecir las palabras que rodean a cada
# palabra central. Para eso necesitamos generar todas las parejas de
# entrenamiento usando una ventana deslizante de tamano +/- w.
#
# Ejemplo con ventana=2 y tokens = [a, b, c, d, e]:
#   central=c -> contexto: a, b, d, e
#   Parejas generadas: (c,a), (c,b), (c,d), (c,e)
def generar_parejas(tokens_filtrados, tamanio_ventana=2):
    """Genera todas las parejas (central, contexto) con ventana deslizante."""
    parejas = []
    for posicion, palabra_central in enumerate(tokens_filtrados):
        # inicio_ventana y fin_ventana aseguran no salir de los limites del corpus.
        inicio_ventana = max(0, posicion - tamanio_ventana)
        fin_ventana    = min(len(tokens_filtrados), posicion + tamanio_ventana + 1)
        for j in range(inicio_ventana, fin_ventana):
            if j != posicion:  # excluir la palabra central de su propio contexto
                parejas.append((palabra_central, tokens_filtrados[j]))
    return parejas


# =============================================================================
# PASO 2 - FUNCIONES DEL MODELO SKIP-GRAM (implementadas con NumPy puro)
# =============================================================================

# -----------------------------------------------------------------------------
# 2a. Funcion Softmax
# -----------------------------------------------------------------------------
# Convierte un vector de puntuaciones (logits) en una distribucion de
# probabilidad que suma 1. Se usa en la capa de salida del Skip-gram para
# calcular P(contexto | central).
#
# Formula: softmax(u_j) = exp(u_j) / sum_k exp(u_k)
#
# Se resta el maximo antes de exponenciar (truco de estabilidad numerica)
# para evitar desbordamiento (overflow) cuando los logits son muy grandes.
def softmax(vector_logits):
    """Distribucion softmax numericamente estable sobre un vector de logits."""
    exponenciales = np.exp(vector_logits - np.max(vector_logits))
    return exponenciales / exponenciales.sum()


# -----------------------------------------------------------------------------
# 2b. Similitud coseno entre embeddings
# -----------------------------------------------------------------------------
# Mide que tan similares son dos vectores comparando su direccion en el
# espacio vectorial, sin importar su magnitud.
#
# Formula: cos(a, b) = (a · b) / (||a|| * ||b||)
#
# Implementacion vectorizada:
#   1. Normalizar cada fila de la matriz a longitud 1 (division entre norma).
#   2. El producto matricial entre la matriz normalizada y el vector de consulta
#      normalizado calcula el coseno para TODAS las palabras a la vez.
#
# Resultado: vector de V valores entre -1 y 1.
#   1.0  = vectores identicos (misma direccion)
#   0.0  = vectores ortogonales (sin relacion)
#  -1.0  = vectores opuestos
def calcular_similitudes(pesos_entrada, indice_consulta):
    """Calcula la similitud coseno entre la palabra consultada y todo el vocabulario."""
    # Se suma 1e-10 para evitar division por cero en palabras con norma casi nula.
    normas                = np.linalg.norm(pesos_entrada, axis=1, keepdims=True) + 1e-10
    vectores_normalizados = pesos_entrada / normas
    return vectores_normalizados @ vectores_normalizados[indice_consulta]


# -----------------------------------------------------------------------------
# 2c. Extraccion del contexto de ventana para una palabra
# -----------------------------------------------------------------------------
# Recorre el corpus buscando cada aparicion de la palabra objetivo y extrae
# el fragmento de tokens que la rodea segun el tamano de ventana.
# La palabra objetivo se marca en [MAYUSCULAS] para identificarla visualmente.
# Util para que el usuario vea en que contextos reales aparece cada palabra.
def obtener_contexto_ventana(tokens_filtrados, palabra_objetivo, tamanio_ventana):
    """Devuelve los fragmentos de texto donde aparece la palabra objetivo con su ventana."""
    contextos = []
    for posicion, token in enumerate(tokens_filtrados):
        if token == palabra_objetivo:
            inicio_ventana = max(0, posicion - tamanio_ventana)
            fin_ventana    = min(len(tokens_filtrados), posicion + tamanio_ventana + 1)
            fragmento = [
                f"[{t.upper()}]" if t == palabra_objetivo else t
                for t in tokens_filtrados[inicio_ventana:fin_ventana]
            ]
            contextos.append(" ".join(fragmento))
    return contextos


# =============================================================================
# PASO 3 - CONFIGURACION DE LA INTERFAZ STREAMLIT
# =============================================================================

# set_page_config debe ser la primera llamada a Streamlit en el script.
# layout="wide" aprovecha todo el ancho del navegador.
st.set_page_config(
    page_title="Mineria de Texto - Skip-gram",
    page_icon="M",
    layout="wide",
)

# Estilos CSS personalizados inyectados via HTML:
#   - Botones primarios en verde (#16a34a) para coherencia visual.
#   - Valores de metricas en verde oscuro.
#   - Encabezados h1/h2/h3 en verde muy oscuro (#14532d).
#   - Bordes verdes en los dataframes.
st.markdown(
    """
    <style>
        .stButton > button[kind="primary"] {
            background-color: #16a34a;
            border-color: #16a34a;
            color: white;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #15803d;
            border-color: #15803d;
            color: white;
        }
        [data-testid="stMetricValue"] { color: #166534; }
        h1, h2, h3 { color: #14532d; }
        .stDataFrame { border: 1px solid #bbf7d0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# Encabezado principal centrado con nombre del proyecto y datos del alumno.
st.markdown(
    """
    <h1 style='text-align:center;color:#14532d;'>Mineria de Texto - Skip-gram</h1>
    <p style='text-align:center;color:#64748b;font-size:14px;'>
        Universidad de Colima - FIME - Ingenieria en Computacion Inteligente<br>
        Juan Pablo Pandur Reyes - 6 B - Mineria de Datos
    </p>
    """,
    unsafe_allow_html=True,
)
st.divider()


# =============================================================================
# PASO 4 - ESTADO DE SESION
# =============================================================================
# Streamlit re-ejecuta el script completo en cada interaccion del usuario.
# session_state permite conservar los resultados del entrenamiento entre
# ejecuciones sin tener que volver a entrenar el modelo.
#
# modelo_listo : bandera que indica si ya existe un modelo entrenado.
# pesos_entrada : matriz W  (V x N) — embeddings de entrada.
# pesos_salida  : matriz W' (N x V) — pesos de proyeccion hacia el vocabulario.
# vocabulario   : lista ordenada de palabras unicas del corpus.
# indice_palabra: diccionario palabra -> indice entero.
# palabra_indice: diccionario indice entero -> palabra.
# tokens_filtrados: lista de tokens limpios del corpus.
# parejas       : lista de tuplas (central, contexto) de entrenamiento.
# perdida_final : valor de loss de la ultima epoca de entrenamiento.
if "modelo_listo" not in st.session_state:
    st.session_state.modelo_listo = False
for clave in ("pesos_entrada", "pesos_salida", "vocabulario",
              "indice_palabra", "palabra_indice", "tokens_filtrados", "parejas",
              "perdida_final"):
    if clave not in st.session_state:
        st.session_state[clave] = None


# =============================================================================
# PASO 5 - CARGA DE STOPWORDS Y TEXTO DE ENTRADA
# =============================================================================

# Ruta al archivo de stopwords en espanol. os.path.dirname(__file__) garantiza
# que la ruta sea correcta sin importar desde donde se ejecute la app.
RUTA_STOPWORDS = os.path.join(os.path.dirname(__file__), "stopwords-es.txt")
palabras_vacias = cargar_palabras_vacias(RUTA_STOPWORDS)

st.subheader("Texto de entrada")

# El usuario puede subir su propio corpus en formato .txt.
archivo_subido = st.file_uploader("Cargar archivo (.txt)", type=["txt"])

# Intenta cargar text_1.txt como corpus por defecto (articulo de SpaceX).
# Si no existe el archivo, se usa un texto de ejemplo corto como fallback.
RUTA_TEXTO_DEMO = os.path.join(os.path.dirname(__file__), "text_1.txt")
try:
    with open(RUTA_TEXTO_DEMO, "r", encoding="utf-8") as _f:
        TEXTO_DEMO = _f.read()
except FileNotFoundError:
    TEXTO_DEMO = (
        "SpaceX mantiene un ritmo intenso de lanzamientos destacando la mision Starlink "
        "usando cohetes Falcon el undecimo vuelo de prueba de Starship esta programado "
        "las misiones se enfocan en expandir la red Starlink y probar el megacohete Starship "
        "la nave espacial Orion amerizara en el Oceano Pacifico completando el viaje alrededor de la Luna"
    )

# Prioridad: archivo subido por el usuario > text_1.txt > texto de ejemplo.
if archivo_subido:
    texto_crudo = archivo_subido.read().decode("utf-8", errors="ignore")
    st.success(f"Archivo cargado: **{archivo_subido.name}** ({len(texto_crudo):,} caracteres)")
else:
    texto_crudo = TEXTO_DEMO
    st.info(f"Usando texto por defecto: **text_1.txt** ({len(TEXTO_DEMO):,} caracteres). Puedes cargar tu propio archivo .txt.")


# =============================================================================
# PASO 6 - PARAMETROS DEL MODELO
# =============================================================================
# Todos los hiperparametros se exponen como controles interactivos.
# Ningun cambio en los sliders dispara el entrenamiento automaticamente;
# el usuario debe presionar el boton "Entrenar modelo".
st.divider()
st.subheader("Parametros")

col1, col2, col3, col4 = st.columns(4)
with col1:
    # Cantidad de palabras a cada lado de la palabra central que se consideran
    # contexto. Una ventana mayor genera mas parejas pero aumenta el ruido.
    tamanio_ventana = st.slider("Ventana de contexto (+-w)", 1, 10, 2)
with col2:
    # Numero de dimensiones del espacio vectorial donde se representan las palabras.
    # Mas dimensiones = mas capacidad de representacion, mas tiempo de entrenamiento.
    dimensiones_embedding = st.slider("Dimensiones del embedding (N)", 2, 300, 10)
with col3:
    # Tamano del paso en el gradiente descendente. Valores altos convergen rapido
    # pero pueden ser inestables; valores bajos son mas estables pero mas lentos.
    tasa_aprendizaje = st.select_slider(
        "Learning rate (alpha)",
        options=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1],
        value=0.01,
    )
with col4:
    # Numero de veces que el modelo recorre todas las parejas de entrenamiento.
    # Mas epocas = mejor convergencia, mas tiempo de computo.
    epocas = st.slider("Epocas de entrenamiento", 100, 10000, 500, step=100)

# Descripcion de la arquitectura del modelo con los parametros actuales.
st.caption(
    f"Arquitectura Skip-gram:  Entrada One-Hot (V x 1)  -->  "
    f"Capa oculta embedding (N={dimensiones_embedding})  -->  Salida Softmax (V x 1)"
)

st.divider()


# =============================================================================
# PASO 7 - PREPROCESAMIENTO (se ejecuta siempre, antes del entrenamiento)
# =============================================================================
# El preprocesamiento no requiere entrenar el modelo. Al cargar la app el
# usuario puede ver el vocabulario, los tokens y el grafico de frecuencias
# inmediatamente, sin esperar al entrenamiento.

# Aplicar el pipeline completo de normalizacion al texto crudo.
tokens_filtrados = normalizar_texto(texto_crudo, palabras_vacias)

# Verificar que el corpus tenga suficientes palabras para entrenar.
if len(tokens_filtrados) < 3:
    st.error("El texto tiene muy pocas palabras tras el filtrado. Usa un texto mas largo.")
    st.stop()

# Construir el vocabulario en orden de primera aparicion en el texto.
# dict.fromkeys recorre tokens_filtrados y conserva solo la primera ocurrencia
# de cada palabra, manteniendo el orden original. Equivale a un set ordenado.
vocabulario         = list(dict.fromkeys(tokens_filtrados))
tamanio_vocabulario = len(vocabulario)

# indice_palabra: permite convertir una palabra a su indice numerico (lookup O(1)).
# palabra_indice: permite convertir un indice numerico a su palabra (lookup O(1)).
indice_palabra = {palabra: idx for idx, palabra in enumerate(vocabulario)}
palabra_indice = {idx: palabra for palabra, idx in indice_palabra.items()}

# Generar todas las parejas (central, contexto) con el tamano de ventana actual.
parejas = generar_parejas(tokens_filtrados, tamanio_ventana)


# =============================================================================
# SECCION 1 - VOCABULARIO Y TOKENS
# =============================================================================
# Muestra el resultado del preprocesamiento: lista de tokens limpios,
# vocabulario indexado en orden de aparicion y tabla de parejas de contexto.
st.header("1. Vocabulario y Tokens")
st.write(
    "Palabras unicas extraidas del texto despues de normalizar y eliminar palabras vacias. "
    "El vocabulario se ordena por orden de primera aparicion en el texto original. "
    "Las parejas (centro, contexto) se generan con la ventana de contexto configurada arriba."
)

# Metricas rapidas del corpus procesado.
columna_met1, columna_met2 = st.columns(2)
columna_met1.metric("Total de tokens filtrados", f"{len(tokens_filtrados):,}")
columna_met2.metric("Total de parejas de contexto", f"{len(parejas):,}")

# Visualizacion de los tokens en orden de aparicion en un cuadro con estilo.
st.markdown("**Tokens limpios**")
st.markdown(
    f"<div style='background-color:#dcfce7;border:1px solid #86efac;border-radius:6px;"
    f"padding:12px 16px;font-family:monospace;font-size:13px;color:#14532d;line-height:1.7;'>"
    f"{' '.join(tokens_filtrados)}</div>",
    unsafe_allow_html=True,
)

columna_vocabulario, columna_parejas = st.columns(2)

with columna_vocabulario:
    # Tabla del vocabulario: cada palabra con su indice numerico correspondiente.
    # El indice determina la fila en la matriz de embeddings W.
    st.markdown(f"**Vocabulario -- {tamanio_vocabulario} palabras unicas** *(orden de aparicion en el texto)*")
    tabla_vocabulario = pd.DataFrame({
        "Indice":  range(tamanio_vocabulario),
        "Palabra": vocabulario,
    })
    st.dataframe(tabla_vocabulario, use_container_width=True, height=300)

with columna_parejas:
    # Tabla de parejas: cada fila es un ejemplo de entrenamiento (central, contexto).
    # El total de parejas determina cuanto trabajo realiza el modelo por epoca.
    st.markdown(
        f"**Parejas de contexto (ventana +-{tamanio_ventana}) "
        f"-- {len(parejas):,} parejas**"
    )
    tabla_parejas = pd.DataFrame(parejas, columns=["Palabra Central", "Palabra Contexto"])
    st.dataframe(tabla_parejas, use_container_width=True, height=300)

st.divider()


# =============================================================================
# SECCION 2 - FRECUENCIA DE PALABRAS
# =============================================================================
# Grafica de barras que muestra las palabras mas repetidas en el corpus
# despues del filtrado. Util para identificar los terminos mas relevantes
# del texto antes de entrenar el modelo.
st.header("2. Frecuencia de Palabras")
st.write(
    "Palabras mas repetidas en el corpus despues del filtrado de stopwords. "
    "Se muestran hasta las 20 palabras con mayor frecuencia de aparicion."
)

# Contar ocurrencias de cada token y tomar las top_n mas frecuentes.
frecuencias  = Counter(tokens_filtrados)
top_n        = min(15, len(frecuencias))
top_palabras = frecuencias.most_common(top_n)
palabras_top = [p for p, _ in top_palabras]
conteos_top  = [c for _, c in top_palabras]

# Grafico de barras vertical con gradiente de color segun la frecuencia.
# color_continuous_scale="Blues": barras mas oscuras = mayor frecuencia.
df_freq = pd.DataFrame({"Palabra": palabras_top, "Frecuencia": conteos_top})
fig_freq = px.bar(
    df_freq,
    x="Palabra",
    y="Frecuencia",
    title=f"Top {top_n} palabras mas frecuentes",
    color="Frecuencia",
    color_continuous_scale="Blues",
    text="Frecuencia",
)
fig_freq.update_traces(textposition="outside")
fig_freq.update_layout(height=350, showlegend=False, xaxis_tickangle=-35)
st.plotly_chart(fig_freq, use_container_width=True)

st.divider()


# =============================================================================
# PASO 8 - ENTRENAMIENTO DEL MODELO SKIP-GRAM
# =============================================================================
# Implementacion manual del Skip-gram con NumPy puro.
# El modelo aprende dos matrices de pesos:
#   W  (pesos_entrada) : V x N — embedding de entrada, una fila por palabra.
#   W' (pesos_salida)  : N x V — proyeccion hacia el vocabulario de salida.
# Al finalizar, W contiene los embeddings finales que se usan para medir
# similitud semantica entre palabras.
st.subheader("Entrenamiento del modelo")
boton_entrenar = st.button("Entrenar modelo", type="primary")

if boton_entrenar:
    # Inicializacion de pesos con valores aleatorios uniformes pequenos.
    # La escala 0.5/V evita que los pesos iniciales sean demasiado grandes,
    # lo que podria causar gradientes explosivos al inicio del entrenamiento.
    # Semilla fija (42) para resultados reproducibles.
    np.random.seed(42)
    escala        = 0.5 / tamanio_vocabulario
    pesos_entrada = np.random.uniform(-escala, escala, (tamanio_vocabulario, dimensiones_embedding))
    pesos_salida  = np.random.uniform(-escala, escala, (dimensiones_embedding, tamanio_vocabulario))

    # Pre-convertir las parejas de palabras a arrays de indices numericos.
    # Esto evita hacer el lookup en el diccionario en cada epoca del loop,
    # lo que aceleraria significativamente el entrenamiento.
    arr_central  = np.array([indice_palabra[c]   for c,   _ in parejas])
    arr_contexto = np.array([indice_palabra[ctx] for _, ctx in parejas])
    n_parejas    = len(parejas)

    # Elementos de progreso en pantalla durante el entrenamiento.
    marcador_inicio = st.info("Entrenando modelo Skip-gram...")
    barra_progreso  = st.progress(0)
    texto_estado    = st.empty()

    # ------------------------------------------------------------------
    # LOOP DE ENTRENAMIENTO - implementacion vectorizada con NumPy
    # ------------------------------------------------------------------
    # En lugar de procesar una pareja a la vez (SGD clasico), se procesan
    # TODAS las parejas en paralelo usando operaciones matriciales de NumPy.
    # Esto aprovecha BLAS/MKL internamente, usando todos los nucleos del CPU.
    for epoca in range(epocas):

        # --- FORWARD PASS ---
        # H: extraer el embedding de cada palabra central.
        #    Forma: (n_parejas, N) — una fila por pareja de entrenamiento.
        H = pesos_entrada[arr_central]

        # U: calcular los logits de salida proyectando los embeddings hacia W'.
        #    Forma: (n_parejas, V) — una puntuacion por palabra del vocabulario.
        U = H @ pesos_salida

        # Estabilidad numerica: restar el maximo de cada fila antes de exp().
        # Esto no cambia el resultado del softmax pero evita overflow.
        U -= U.max(axis=1, keepdims=True)

        # P: convertir logits a probabilidades con softmax fila por fila.
        #    P[i, j] = probabilidad de que la palabra j sea contexto de la pareja i.
        exp_U = np.exp(U)
        P     = exp_U / exp_U.sum(axis=1, keepdims=True)

        # --- BACKPROPAGATION ---
        # Gradiente de la funcion de perdida cross-entropy + softmax:
        #   dL/du_j = P(j | central) - 1  si j == indice_contexto
        #   dL/du_j = P(j | central)      en cualquier otro caso
        # Esto se expresa como E = P - y, donde y es el vector one-hot del contexto.
        E = P.copy()
        E[np.arange(n_parejas), arr_contexto] -= 1.0   # restar 1 en la posicion correcta

        # Gradiente para W' (pesos_salida):
        #   dL/dW' = H^T @ E  ->  forma (N, V)
        # Cada columna j de W' se actualiza con el gradiente acumulado de todas las parejas.
        grad_Wp = H.T @ E

        # Gradiente para W (pesos_entrada):
        #   dL/dw_c = E @ W'^T  ->  forma (n_parejas, N)
        # np.add.at acumula correctamente los gradientes cuando la misma palabra
        # central aparece en multiples parejas dentro de la misma epoca.
        grad_W_par = E @ pesos_salida.T
        grad_W     = np.zeros_like(pesos_entrada)
        np.add.at(grad_W, arr_central, grad_W_par)

        # --- ACTUALIZACION DE PESOS (Gradiente Descendente) ---
        # Regla de actualizacion: peso -= alpha * gradiente
        pesos_salida  -= tasa_aprendizaje * grad_Wp
        pesos_entrada -= tasa_aprendizaje * grad_W

        # Calcular la perdida promedio (cross-entropy) de esta epoca.
        # Se usa solo la probabilidad de la palabra de contexto correcta por pareja.
        perdida_promedio = -np.log(P[np.arange(n_parejas), arr_contexto] + 1e-10).mean()

        # Actualizar la barra de progreso cada 10 epocas para no saturar la UI.
        if (epoca + 1) % 10 == 0 or epoca == epocas - 1:
            barra_progreso.progress((epoca + 1) / epocas)
            texto_estado.text(
                f"Epoca {epoca + 1:,} / {epocas:,}  --  Loss: {perdida_promedio:.4f}"
            )

    # Limpiar los indicadores de progreso al finalizar.
    marcador_inicio.empty()
    barra_progreso.empty()
    texto_estado.empty()

    # Guardar todos los resultados en session_state para que persistan
    # entre recargas y esten disponibles en las secciones de abajo.
    st.session_state.pesos_entrada    = pesos_entrada.copy()
    st.session_state.pesos_salida     = pesos_salida.copy()
    st.session_state.vocabulario      = vocabulario
    st.session_state.indice_palabra   = indice_palabra
    st.session_state.palabra_indice   = palabra_indice
    st.session_state.tokens_filtrados = tokens_filtrados
    st.session_state.parejas          = parejas
    st.session_state.perdida_final    = perdida_promedio
    st.session_state.modelo_listo     = True

    st.success(f"Entrenamiento completado: {epocas:,} epocas - {len(parejas):,} parejas.")

# Si aun no se ha entrenado ningun modelo, detener la ejecucion aqui.
# Las secciones de Embeddings y Busqueda Semantica requieren el modelo listo.
if not st.session_state.modelo_listo:
    st.info("Presiona **Entrenar modelo** para generar los embeddings y habilitar la busqueda semantica.")
    st.divider()
    st.caption(
        "Mineria de Texto - Skip-gram - Juan Pablo Pandur Reyes - 6B - FIME - Universidad de Colima"
    )
    st.stop()

# Recuperar los datos del modelo desde session_state para usarlos en las
# secciones siguientes. Esto asegura que se usen los datos del ultimo
# entrenamiento aunque el usuario cambie parametros sin volver a entrenar.
pesos_entrada       = st.session_state.pesos_entrada
vocabulario         = st.session_state.vocabulario
indice_palabra      = st.session_state.indice_palabra
palabra_indice      = st.session_state.palabra_indice
tokens_filtrados    = st.session_state.tokens_filtrados
parejas             = st.session_state.parejas
tamanio_vocabulario = len(vocabulario)

st.divider()


# =============================================================================
# SECCION 3 - MATRIZ DE EMBEDDINGS
# =============================================================================
# Muestra la matriz W (pesos_entrada) resultante del entrenamiento.
# Cada fila de W es el vector de N dimensiones que representa una palabra.
# Palabras con contextos similares en el corpus tendran vectores similares.
st.header("3. Embeddings")
st.write(
    "Vectores de representacion semantica generados por el modelo Skip-gram. "
    "Cada palabra del vocabulario queda representada por un vector de N dimensiones "
    "que captura su relacion con las palabras de contexto (matriz W = pesos_entrada)."
)

# Metricas de la arquitectura del modelo entrenado.
dimensiones_reales = pesos_entrada.shape[1]
columna_dim1, columna_dim2, columna_dim3, columna_dim4 = st.columns(4)
columna_dim1.metric("Tamano del vocabulario (V)", tamanio_vocabulario)
columna_dim2.metric("Dimensiones del embedding (N)", dimensiones_reales)
columna_dim3.metric("Forma de la matriz W", f"{tamanio_vocabulario} x {dimensiones_reales}")
columna_dim4.metric("Loss final", f"{st.session_state.perdida_final:.6f}")

# Tabla interactiva de la matriz W: filas = palabras, columnas = dimensiones.
# Los valores se redondean a 5 decimales para facilitar la lectura.
st.markdown("**Matriz de embeddings W** *(cada fila es el vector numerico de una palabra)*")
nombres_columnas = [f"D{i + 1}" for i in range(dimensiones_reales)]
tabla_embeddings = pd.DataFrame(
    pesos_entrada.round(5),
    columns=nombres_columnas,
    index=vocabulario,
)
tabla_embeddings.index.name = "Palabra"
st.dataframe(tabla_embeddings, use_container_width=True, height=300)

st.divider()


# =============================================================================
# SECCION 4 - BUSQUEDA SEMANTICA POR SIMILITUD COSENO
# =============================================================================
# Permite buscar las palabras mas semanticamente similares a una consulta.
# Solo se compara contra las palabras que co-ocurrieron con la consulta
# dentro de la ventana de contexto (conjunto de entrenamiento real).
# Se muestran unicamente las 6 con mayor similitud positiva.
st.header("4. Busqueda Semantica")
st.write(
    "Selecciona una palabra del vocabulario para encontrar las palabras mas similares "
    "usando similitud coseno entre embeddings. Solo se consideran las palabras que "
    "co-ocurrieron en la ventana de contexto. Se muestran las 6 con mayor similitud."
)

# Selector de la palabra de consulta — muestra todas las palabras del vocabulario.
palabra_consulta = st.selectbox("Palabra de consulta:", vocabulario)

# Construir el conjunto de palabras de co-ocurrencia:
# son todas las palabras que aparecieron dentro de la ventana de la consulta
# (en cualquier direccion: como central o como contexto).
palabras_contexto = set()
for central, contexto in parejas:
    if central == palabra_consulta:
        palabras_contexto.add(contexto)
    elif contexto == palabra_consulta:
        palabras_contexto.add(central)

# Calcular la similitud coseno entre la palabra consultada y todo el vocabulario.
# Luego filtrar para quedarse solo con los indices de las palabras de co-ocurrencia.
indice_consulta  = indice_palabra[palabra_consulta]
similitudes      = calcular_similitudes(pesos_entrada, indice_consulta)
indices_contexto = [indice_palabra[p] for p in palabras_contexto]

# Ordenar las palabras de co-ocurrencia de mayor a menor similitud y tomar top 6.
# Solo se consideran las palabras que el modelo ubico en una direccion similar
# (similitud positiva indica vectores apuntando en la misma direccion).
indices_top = sorted(indices_contexto, key=lambda i: similitudes[i], reverse=True)[:6]

st.markdown(f"### Resultados para **'{palabra_consulta}'**")

if len(indices_contexto) == 0:
    # La palabra existe en el vocabulario pero no genero parejas de contexto.
    st.warning("Esta palabra no tiene contexto registrado en las parejas de entrenamiento.")
elif len(indices_top) == 0:
    # Todas las palabras de co-ocurrencia quedaron con similitud negativa.
    # Indica que el modelo no convergio bien — se recomienda mas epocas o corpus mayor.
    st.info("Todas las palabras de co-ocurrencia tienen similitud negativa o cero. Intenta aumentar las epocas o usar un corpus mas grande.")
else:
    # Construir la tabla de resultados con similitud y fragmento de contexto real.
    filas_resultados = []
    for indice in indices_top:
        palabra_similar = palabra_indice[indice]
        valor_similitud = float(similitudes[indice])
        # Obtener los fragmentos del corpus donde aparece esta palabra similar,
        # marcando la palabra en [MAYUSCULAS] para identificarla facilmente.
        contextos = obtener_contexto_ventana(tokens_filtrados, palabra_similar, tamanio_ventana)
        filas_resultados.append({
            "Palabra similar":                palabra_similar,
            "Similitud coseno":               round(valor_similitud, 5),
            "Contexto en el texto (ventana)": " | ".join(contextos) if contextos else "--",
        })

    tabla_resultados = pd.DataFrame(filas_resultados)

    # Mostrar grafico de barras y tabla de resultados lado a lado.
    col_graf_sim, col_tabla_sim = st.columns([3, 2])

    with col_graf_sim:
        # Grafico de barras horizontal ordenado de menor a mayor similitud
        # (Plotly coloca el primero en la parte inferior, por eso se ordena ascendente).
        # El eje X va de 0 a 1: solo similitudes positivas son relevantes semanticamente.
        fig_sim = px.bar(
            tabla_resultados.sort_values("Similitud coseno"),
            x="Similitud coseno",
            y="Palabra similar",
            orientation="h",
            title=f"Similitud coseno con '{palabra_consulta}' (palabras de co-ocurrencia)",
            color="Similitud coseno",
            color_continuous_scale="Blues",
            range_x=[-1, 1],
            text=tabla_resultados.sort_values("Similitud coseno")["Similitud coseno"].round(4).astype(str),
        )
        fig_sim.update_traces(textposition="outside")
        fig_sim.update_layout(
            height=max(300, len(indices_top) * 45),
            showlegend=False,
            xaxis_range=[0, 1],
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    with col_tabla_sim:
        # Tabla complementaria con similitud exacta y contexto de ventana.
        st.markdown("**Tabla de resultados**")
        st.dataframe(
            tabla_resultados.set_index("Palabra similar"),
            use_container_width=True,
            height=max(300, len(indices_top) * 45),
        )

st.divider()
st.caption(
    "Mineria de Texto - Skip-gram - Juan Pablo Pandur Reyes - 6B - FIME - Universidad de Colima"
)
