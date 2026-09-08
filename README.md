# 🕸️ YOLO → Mapa de Relaciones entre Objetos

Aplicación de escritorio en **Python (Tkinter)** que usa **YOLOv8** para detectar objetos en imágenes o en tiempo real desde la cámara, calcula las distancias entre ellos y construye un **grafo de relaciones** (usando `networkx`) donde cada objeto detectado es un nodo y las conexiones dependen de un umbral de distancia configurable.

Incluye visualización de imagen con cajas delimitadoras, tabla de datos, matrices de distancia/adyacencia, cálculo de centralidades (grado y autovector) y exportación de resultados a Excel.

---

## ✨ Características principales

- 🎯 **Detección de objetos con YOLOv8** (`ultralytics`), con traducción automática de las etiquetas al español (persona, coche, perro, silla, etc.).
- 📷 **Modo cámara en vivo**: detección y construcción del grafo en tiempo real (~30 FPS) desde la webcam.
- 🖼️ **Carga de imágenes** locales (`.jpg`, `.png`, `.jpeg`, `.bmp`) para analizarlas de forma estática.
- 📐 **Cálculo de distancias** en píxeles entre los centros de los objetos detectados, con matriz de distancias completa.
- 🔗 **Grafo de relaciones**: se conectan dos objetos si su distancia está por debajo de un umbral (configurable en píxeles).
- 📊 **Centralidades del grafo**: grado y centralidad de autovector (eigenvector) para cada nodo/objeto.
- 🗂️ **Interfaz por pestañas**:
  - Visor (imagen + grafo lado a lado)
  - Tabla de datos de detecciones
  - Imagen a pantalla completa
  - Grafo a pantalla completa
- 💾 **Exportación**:
  - Guardar la imagen con las detecciones dibujadas (PNG/JPG).
  - Exportar a Excel (`.xlsx`) la tabla de detecciones, la matriz de adyacencia y la matriz de distancias.
- 🔄 Botón de **reinicio** para limpiar detecciones y empezar de nuevo sin recargar la imagen.
- 📏 Módulo auxiliar (`analizador_distancias.py`) capaz de **extraer mediciones automáticamente** desde texto (formato `XXXpx | Y.Ycm`) y analizar su consistencia para estimar una relación píxel↔centímetro de referencia.

---

## 🗂️ Estructura del proyecto

```
.
├── main.py                    # Punto de entrada de la aplicación
├── interfaz_grafica.py        # Clase principal AplicacionRelaciones (ventana raíz, UI superior/inferior)
├── interfaz_pestanas.py       # Gestión de pestañas: visor, tabla, imagen y grafo a pantalla completa
├── interfaz_camara.py         # Gestión de la cámara en vivo (hilo secundario + cola de actualizaciones UI)
├── detector.py                # Wrapper de YOLO + diccionario de traducción inglés→español
├── constructor_grafo.py       # Cálculo de matriz de distancias, adyacencia, grafo y centralidades
├── analizador_distancias.py   # Extracción y análisis de mediciones px/cm desde texto
├── utils.py                   # Funciones auxiliares (mensajes de estado, exportar, dibujar, etc.)
└── yolov8n.pt                 # Pesos del modelo YOLOv8 nano
```

---

## ⚙️ Requisitos

- Python 3.10+ (probado con 3.12)
- Dependencias:

```bash
pip install ultralytics opencv-python pillow pandas networkx matplotlib openpyxl numpy
```

> `tkinter` normalmente viene incluido con Python, pero en Linux puede requerir instalarlo aparte (`sudo apt install python3-tk`).

---

## ▶️ Uso

1. Clona el repositorio e instala las dependencias.
2. Ejecuta la aplicación:

   ```bash
   python main.py
   ```

3. En la barra superior:
   - Indica la ruta del modelo YOLO (por defecto `yolov8n.pt`) y pulsa **"Cargar modelo"**.
   - Pulsa **"Cargar imagen"** para elegir una imagen local, **o** usa **"🎥 Iniciar cámara"** para el modo en vivo.
   - Ajusta el **umbral (px)** que define cuándo dos objetos se consideran "conectados" en el grafo.
   - Pulsa **"Detectar y construir grafo"** (en modo imagen estática).
4. Explora los resultados en las pestañas: **Visor**, **Datos de Detecciones**, **Imagen Completa** y **Grafo Completo**.
5. Usa **"📸 Guardar imagen"** o **"💾 Exportar a Excel"** para guardar los resultados.
6. Pulsa **"🔄 Reiniciar"** para limpiar las detecciones sin perder la imagen cargada.

---

## 🧠 Cómo funciona (resumen técnico)

1. **Detección** (`detector.py`): YOLOv8 procesa la imagen y devuelve, por cada objeto, su etiqueta (traducida), confianza, caja delimitadora y centro `(cx, cy)`.
2. **Distancias** (`constructor_grafo.py`): se calcula la distancia euclidiana en píxeles entre los centros de todos los pares de objetos, generando la matriz `D`.
3. **Adyacencia**: se construye una matriz binaria `A` marcando como conectados (`1`) los pares cuya distancia sea menor o igual al umbral definido.
4. **Grafo**: `networkx` construye el grafo `G` a partir de `A`, asignando a cada nodo su etiqueta y posición (centro real en la imagen).
5. **Centralidades**: se calculan el grado de cada nodo y, cuando es posible, la centralidad de autovector (con manejo de errores por si el grafo no converge).
6. **Visualización**: `matplotlib` dibuja el grafo respetando las posiciones reales de los objetos en la imagen (eje Y invertido para coincidir con coordenadas de imagen).

---

## 📌 Notas

- El módulo `analizador_distancias.py` es independiente de la GUI: sirve para analizar bloques de texto con mediciones en formato `Xpx | Y.Ycm` y estimar qué tan consistente es la relación píxel/cm entre varias muestras.
- Actualmente la interfaz muestra las distancias **solo en píxeles** (la conversión a centímetros se dejó fuera de la tabla/imagen para simplificar, aunque el motor de análisis de distancias sí la contempla).
- El modo cámara ejecuta la detección en un hilo secundario y usa una cola (`queue.Queue`) para actualizar la interfaz de forma segura desde el hilo principal.

---

## 📄 Licencia

Este proyecto no especifica una licencia. Añade una según corresponda (MIT, GPL, etc.) si planeas distribuirlo.
