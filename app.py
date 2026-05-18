# =============================================================================
# PASO 0 - IMPORTS Y DESCARGA DE RECURSOS NLTK
# =============================================================================
# Bibliotecas estandar de Python para manejo de texto, expresiones regulares y
# rutas de archivos.
import streamlit as st
import nltk
import string
import re
import os

# NumPy para operaciones matriciales del modelo; pandas para mostrar tablas.
import numpy as np
import pandas as pd

# Tokenizador de NLTK que divide el texto en palabras respetando el idioma.
from nltk.tokenize import word_tokenize

# Descarga silenciosa del modelo de tokenizacion en espanol.
nltk.download("punkt_tab", quiet=True)


# =============================================================================
# PASO 1 - FUNCIONES DE PREPROCESAMIENTO
# =============================================================================

# --- 1a. Cargar stopwords desde archivo ---------------------------------------
# Lee el archivo stopwords-es.txt y devuelve un conjunto de palabras vacias.
# El decorador cache_data evita releer el archivo en cada interaccion del usuario.
@st.cache_data(show_spinner=False)
def cargar_palabras_vacias(ruta):
    palabras = set()
    with open(ruta, "r", encoding="utf-8") as archivo:
        for linea in archivo:
            palabra = linea.strip().lower()
            if palabra:
                palabras.add(palabra)
    return palabras


# --- 1b. Normalizar texto y obtener tokens limpios ----------------------------
# Recibe el texto crudo y aplica, en orden:
#   1. Minusculas
#   2. Eliminar puntuacion
#   3. Eliminar digitos
#   4. Colapsar espacios multiples
#   5. Tokenizar con NLTK (espanol)
#   6. Filtrar stopwords y tokens de un solo caracter
# Retorna la lista de tokens listos para entrenar.
def normalizar_texto(texto, palabras_vacias=None):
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


# --- 1c. Generar parejas Skip-gram con ventana deslizante ---------------------
# Para cada token central recorre una ventana de tamanio +/- w y emite una
# pareja (palabra_central, palabra_contexto) por cada vecino encontrado.
# Estas parejas son el conjunto de entrenamiento del modelo.
def generar_parejas(tokens_filtrados, tamanio_ventana=2):
    parejas = []
    for posicion, palabra_central in enumerate(tokens_filtrados):
        inicio_ventana = max(0, posicion - tamanio_ventana)
        fin_ventana    = min(len(tokens_filtrados), posicion + tamanio_ventana + 1)
        for j in range(inicio_ventana, fin_ventana):
            if j != posicion:
                parejas.append((palabra_central, tokens_filtrados[j]))
    return parejas


# =============================================================================
# PASO 2 - FUNCIONES DEL MODELO SKIP-GRAM
# =============================================================================

# --- 2a. Softmax --------------------------------------------------------------
# Convierte los logits de salida de la red en una distribucion de probabilidad.
# Se resta el maximo antes de exponenciar para evitar desbordamiento numerico.
def softmax(vector_logits):
    exponenciales = np.exp(vector_logits - np.max(vector_logits))
    return exponenciales / exponenciales.sum()


# --- 2b. Similitud coseno -----------------------------------------------------
# Calcula que tan parecidos son dos embeddings normalizando cada vector a
# longitud 1 y multiplicando por el vector de consulta.
# Un valor de 1 significa identicos; 0 significa ortogonales.
def calcular_similitudes(pesos_entrada, indice_consulta):
    normas                = np.linalg.norm(pesos_entrada, axis=1, keepdims=True) + 1e-10
    vectores_normalizados = pesos_entrada / normas
    return vectores_normalizados @ vectores_normalizados[indice_consulta]


# --- 2c. Contexto de ventana para una palabra ---------------------------------
# Localiza cada aparicion de la palabra objetivo en el corpus y extrae el
# fragmento de tokens que la rodea, marcando la palabra en [MAYUSCULAS].
def obtener_contexto_ventana(tokens_filtrados, palabra_objetivo, tamanio_ventana):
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
# PASO 3 - CONFIGURACION DE LA INTERFAZ
# =============================================================================

# Titulo de la pestana del navegador y layout de pantalla completa.
st.set_page_config(
    page_title="Mineria de Texto - Skip-gram",
    page_icon="M",
    layout="wide",
)

# Estilos personalizados: color verde en botones, metricas y encabezados.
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

# Encabezado principal con nombre del proyecto y datos del alumno.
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
# session_state permite que los resultados del entrenamiento persistan entre
# interacciones del usuario sin necesidad de volver a ejecutar el modelo.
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

# Leer el archivo de stopwords en espanol una sola vez (cacheado).
RUTA_STOPWORDS = os.path.join(os.path.dirname(__file__), "stopwords-es.txt")
palabras_vacias = cargar_palabras_vacias(RUTA_STOPWORDS)

# El usuario puede subir su propio corpus; si no, se usa un texto de ejemplo.
st.subheader("Texto de entrada")
archivo_subido = st.file_uploader("Cargar archivo (.txt)", type=["txt"])

TEXTO_DEMO = (
    "SpaceX mantiene un ritmo intenso de lanzamientos destacando la mision Starlink "
    "usando cohetes Falcon el undecimo vuelo de prueba de Starship esta programado "
    "las misiones se enfocan en expandir la red Starlink y probar el megacohete Starship "
    "la nave espacial Orion amerizara en el Oceano Pacifico completando el viaje alrededor de la Luna"
)

if archivo_subido:
    texto_crudo = archivo_subido.read().decode("utf-8", errors="ignore")
    st.success(f"Archivo cargado: **{archivo_subido.name}** ({len(texto_crudo):,} caracteres)")
else:
    texto_crudo = TEXTO_DEMO
    st.info("Usando texto de ejemplo. Carga tu propio archivo .txt para analizar otro corpus.")


# =============================================================================
# PASO 6 - PARAMETROS DEL MODELO
# =============================================================================
# Todos los hiperparametros se exponen en columnas para modificarlos antes
# de entrenar. Ningun cambio dispara el entrenamiento automaticamente.
st.divider()
st.subheader("Parametros")

col1, col2, col3, col4 = st.columns(4)
with col1:
    # Cuantas palabras a cada lado de la palabra central se consideran contexto.
    tamanio_ventana = st.slider("Ventana de contexto (+-w)", 1, 10, 2)
with col2:
    # Numero de dimensiones del espacio vectorial de los embeddings.
    dimensiones_embedding = st.slider("Dimensiones del embedding (N)", 2, 300, 10)
with col3:
    # Tamano del paso en cada actualizacion de gradiente descendente.
    tasa_aprendizaje = st.select_slider(
        "Learning rate (alpha)",
        options=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1],
        value=0.01,
    )
with col4:
    # Cuantas veces el modelo recorre todas las parejas de entrenamiento.
    epocas = st.slider("Epocas de entrenamiento", 100, 10000, 500, step=100)

st.caption(
    f"Arquitectura Skip-gram:  Entrada One-Hot (V x 1)  -->  "
    f"Capa oculta embedding (N={dimensiones_embedding})  -->  Salida Softmax (V x 1)"
)


# =============================================================================
# PASO 7 - ENTRENAMIENTO DEL MODELO SKIP-GRAM
# =============================================================================
st.divider()
boton_entrenar = st.button("Entrenar modelo", type="primary")

if boton_entrenar:

    # -- 7a. Preprocesamiento --------------------------------------------------
    # Se aplica la normalizacion completa al texto crudo para obtener los tokens.
    tokens_filtrados = normalizar_texto(texto_crudo, palabras_vacias)

    if len(tokens_filtrados) < 3:
        st.error("El texto tiene muy pocas palabras tras el filtrado. Usa un texto mas largo.")
        st.stop()

    # -- 7b. Construccion del vocabulario y mapas de conversion ----------------
    # vocabulario: lista ordenada de palabras unicas.
    # indice_palabra: diccionario palabra -> numero entero.
    # palabra_indice: diccionario numero entero -> palabra.
    vocabulario         = sorted(set(tokens_filtrados))
    tamanio_vocabulario = len(vocabulario)
    indice_palabra      = {palabra: idx for idx, palabra in enumerate(vocabulario)}
    palabra_indice      = {idx: palabra for palabra, idx in indice_palabra.items()}

    # -- 7c. Generacion de parejas (centro, contexto) --------------------------
    parejas = generar_parejas(tokens_filtrados, tamanio_ventana)

    # -- 7d. Inicializacion de pesos con valores aleatorios pequenos -----------
    # W  (pesos_entrada): matriz V x N, los embeddings finales que nos interesan.
    # W' (pesos_salida) : matriz N x V, capa de proyeccion hacia el vocabulario.
    # Se usa semilla fija (42) para reproducibilidad.
    np.random.seed(42)
    escala        = 0.5 / tamanio_vocabulario
    pesos_entrada = np.random.uniform(-escala, escala, (tamanio_vocabulario, dimensiones_embedding))
    pesos_salida  = np.random.uniform(-escala, escala, (dimensiones_embedding, tamanio_vocabulario))

    # Elementos de progreso en la interfaz.
    marcador_inicio = st.info("Entrenando modelo Skip-gram...")
    barra_progreso  = st.progress(0)
    texto_estado    = st.empty()

    # -- 7e. Bucle de entrenamiento (forward + backprop por cada pareja) -------
    for epoca in range(epocas):
        perdida_acumulada = 0.0

        for palabra_central, palabra_contexto in parejas:
            indice_central  = indice_palabra[palabra_central]
            indice_contexto = indice_palabra[palabra_contexto]

            # FORWARD: embedding -> logits -> probabilidades
            vector_oculto       = pesos_entrada[indice_central]
            puntuaciones_salida = vector_oculto @ pesos_salida
            probabilidades      = softmax(puntuaciones_salida)

            # BACKPROP: gradiente de cross-entropy + softmax = (y_hat - y_real)
            gradiente_error = probabilidades.copy()
            gradiente_error[indice_contexto] -= 1.0

            # Actualizar W' y luego W con gradiente descendente
            gradiente_para_W = pesos_salida @ gradiente_error
            pesos_salida -= tasa_aprendizaje * np.outer(vector_oculto, gradiente_error)
            pesos_entrada[indice_central] -= tasa_aprendizaje * gradiente_para_W

            perdida_acumulada += -np.log(probabilidades[indice_contexto] + 1e-10)

        # Actualizar barra de progreso cada 100 epocas.
        if (epoca + 1) % 100 == 0 or epoca == epocas - 1:
            progreso         = (epoca + 1) / epocas
            perdida_promedio = perdida_acumulada / len(parejas)
            barra_progreso.progress(progreso)
            texto_estado.text(
                f"Epoca {epoca + 1:,} / {epocas:,}  --  Loss: {perdida_promedio:.4f}"
            )

    # Limpiar indicadores de progreso al finalizar.
    marcador_inicio.empty()
    barra_progreso.empty()
    texto_estado.empty()

    # -- 7f. Guardar resultados en session_state para las secciones de abajo --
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
if not st.session_state.modelo_listo:
    st.info("Presiona **Entrenar modelo** para iniciar el entrenamiento.")
    st.stop()

# Recuperar todos los datos desde session_state para usarlos en las secciones.
pesos_entrada       = st.session_state.pesos_entrada
vocabulario         = st.session_state.vocabulario
indice_palabra      = st.session_state.indice_palabra
palabra_indice      = st.session_state.palabra_indice
tokens_filtrados    = st.session_state.tokens_filtrados
parejas             = st.session_state.parejas
tamanio_vocabulario = len(vocabulario)

st.divider()


# =============================================================================
# SECCION 1 - VOCABULARIO Y TOKENS
# =============================================================================
# Muestra el resultado del preprocesamiento: tokens limpios, vocabulario
# indexado y todas las parejas (centro, contexto) generadas.
st.header("1. Vocabulario")
st.write(
    "Palabras unicas extraidas del texto despues de normalizar y eliminar palabras vacias. "
    "Se muestran los tokens limpios, el vocabulario indexado y las parejas "
    "(centro, contexto) generadas por la ventana deslizante."
)

columna_met1, columna_met2 = st.columns(2)
columna_met1.metric("Total de tokens filtrados", f"{len(tokens_filtrados):,}")
columna_met2.metric("Total de parejas de contexto", f"{len(parejas):,}")

# Lista de tokens limpios en orden de aparicion en el corpus.
st.markdown("**Tokens limpios**")
st.markdown(
    f"<div style='background-color:#dcfce7;border:1px solid #86efac;border-radius:6px;"
    f"padding:12px 16px;font-family:monospace;font-size:13px;color:#14532d;line-height:1.7;'>"
    f"{' '.join(tokens_filtrados)}</div>",
    unsafe_allow_html=True,
)

# Vocabulario ordenado con su indice numerico y parejas de entrenamiento.
columna_vocabulario, columna_parejas = st.columns(2)

with columna_vocabulario:
    st.markdown(f"**Vocabulario -- {tamanio_vocabulario} palabras unicas**")
    tabla_vocabulario = pd.DataFrame({
        "Indice":  range(tamanio_vocabulario),
        "Palabra": vocabulario,
    })
    st.dataframe(tabla_vocabulario, use_container_width=True, height=300)

with columna_parejas:
    st.markdown(
        f"**Parejas de contexto (ventana +-{tamanio_ventana}) "
        f"-- {len(parejas):,} parejas**"
    )
    tabla_parejas = pd.DataFrame(parejas, columns=["Palabra Central", "Palabra Contexto"])
    st.dataframe(tabla_parejas, use_container_width=True, height=300)

st.divider()


# =============================================================================
# SECCION 2 - MATRIZ DE EMBEDDINGS
# =============================================================================
# Muestra la matriz W (pesos_entrada) resultante del entrenamiento.
# Cada fila es el vector numerico que representa una palabra del vocabulario.
st.header("2. Embeddings")
st.write(
    "Vectores de representacion semantica generados por el modelo Skip-gram. "
    "Cada palabra del vocabulario queda representada por un vector de N dimensiones "
    "que captura su relacion con las palabras de contexto (matriz W = pesos_entrada)."
)

dimensiones_reales = pesos_entrada.shape[1]
columna_dim1, columna_dim2, columna_dim3, columna_dim4 = st.columns(4)
columna_dim1.metric("Tamano del vocabulario (V)", tamanio_vocabulario)
columna_dim2.metric("Dimensiones del embedding (N)", dimensiones_reales)
columna_dim3.metric("Forma de la matriz W", f"{tamanio_vocabulario} x {dimensiones_reales}")
columna_dim4.metric("Loss final", f"{st.session_state.perdida_final:.6f}")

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
# SECCION 3 - BUSQUEDA SEMANTICA POR SIMILITUD COSENO
# =============================================================================
# Permite seleccionar una palabra y encontrar las N mas similares comparando
# sus embeddings con similitud coseno. Tambien muestra el contexto en el corpus.
st.header("3. Busqueda Semantica")
st.write(
    "Selecciona una palabra del vocabulario para encontrar las palabras mas similares "
    "usando similitud coseno entre embeddings. Para cada resultado se muestra el "
    "fragmento de ventana donde aparece en el texto filtrado."
)

palabra_consulta = st.selectbox("Palabra de consulta:", vocabulario)

# Las palabras realmente relacionadas son las que aparecieron como contexto
# de la palabra consultada en las parejas de entrenamiento (en ambas direcciones).
palabras_contexto = set()
for central, contexto in parejas:
    if central == palabra_consulta:
        palabras_contexto.add(contexto)
    elif contexto == palabra_consulta:
        palabras_contexto.add(central)

# Calcular similitud coseno solo entre la consulta y sus palabras de contexto.
indice_consulta = indice_palabra[palabra_consulta]
similitudes     = calcular_similitudes(pesos_entrada, indice_consulta)

indices_contexto = [indice_palabra[p] for p in palabras_contexto]
indices_top      = sorted(indices_contexto, key=lambda i: similitudes[i], reverse=True)

st.markdown(f"### Resultados para **'{palabra_consulta}'**")

if len(indices_top) == 0:
    st.warning("Esta palabra no tiene contexto registrado en las parejas de entrenamiento.")
else:
    # Mostrar palabras de contexto ordenadas por similitud coseno descendente.
    filas_resultados = []
    for indice in indices_top:
        palabra_similar = palabra_indice[indice]
        valor_similitud = float(similitudes[indice])
        contextos       = obtener_contexto_ventana(tokens_filtrados, palabra_similar, tamanio_ventana)
        filas_resultados.append({
            "Palabra similar":                palabra_similar,
            "Similitud coseno":               round(valor_similitud, 5),
            "Contexto en el texto (ventana)": " | ".join(contextos) if contextos else "--",
        })

    tabla_resultados = pd.DataFrame(filas_resultados)
    st.dataframe(tabla_resultados.set_index("Palabra similar"), use_container_width=True)

st.divider()
st.caption(
    "Mineria de Texto - Skip-gram - Juan Pablo Pandur Reyes - 6B - FIME - Universidad de Colima"
)
