import tkinter as tk
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageTk
import networkx as nx
from io import BytesIO

def mostrar_ventana_dataframe(raiz, df, titulo="Tabla"):
    """Muestra un DataFrame en una ventana emergente"""
    ventana = tk.Toplevel(raiz)
    ventana.title(titulo)
    ventana.configure(bg='#2c3e50')
    ventana.geometry("800x600")
    
    texto = tk.Text(ventana, wrap=tk.NONE, width=120, height=24, 
                  bg='#ecf0f1', fg='#2c3e50', font=('Consolas', 9))
    texto.insert(tk.END, df.to_string(index=True))
    texto.config(state=tk.DISABLED)
    texto.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    
    barra_horizontal = tk.Scrollbar(ventana, orient=tk.HORIZONTAL, command=texto.xview)
    barra_horizontal.pack(side=tk.BOTTOM, fill=tk.X)
    barra_vertical = tk.Scrollbar(ventana, orient=tk.VERTICAL, command=texto.yview)
    barra_vertical.pack(side=tk.RIGHT, fill=tk.Y)
    texto.config(xscrollcommand=barra_horizontal.set, yscrollcommand=barra_vertical.set)

def convertir_imagen_tk(imagen_bgr, tamaño=(640, 480)):
    """Convierte una imagen BGR de OpenCV a formato Tkinter"""
    if imagen_bgr is None:
        return None
        
    imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
    imagen_pil = Image.fromarray(imagen_rgb)
    
    if tamaño:
        imagen_pil = imagen_pil.resize(tamaño, Image.Resampling.LANCZOS)
        
    imagen_tk = ImageTk.PhotoImage(imagen_pil)
    return imagen_tk

def crear_grafico_grafo(grafo, forma_imagen):
    """Crea un gráfico del grafo y lo devuelve como imagen Tkinter"""
    if grafo is None or len(grafo) == 0:
        return None
        
    plt.figure(figsize=(6, 5), facecolor='#34495e')
    h, w = forma_imagen[:2]
    posiciones = {}
    
    for i in grafo.nodes():
        if 'centro' in grafo.nodes[i]:
            cx, cy = grafo.nodes[i]['centro']
            posiciones[i] = (cx / w, 1 - (cy / h))
        else:
            posiciones[i] = (np.random.random(), np.random.random())
            
    etiquetas = {i: f"{i}:{grafo.nodes[i].get('etiqueta', 'N/A')}" for i in grafo.nodes()}
    
    nx.draw(grafo, posiciones, with_labels=True, labels=etiquetas, 
            node_color='lightblue', node_size=600, font_size=8,
            edge_color='gray', width=2, alpha=0.7)
    
    buffer = BytesIO()
    plt.tight_layout()
    plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', facecolor='#34495e')
    plt.close()
    buffer.seek(0)
    
    imagen = Image.open(buffer)
    imagen_tk = ImageTk.PhotoImage(imagen.resize((640, 480), Image.Resampling.LANCZOS))
    buffer.close()
    
    return imagen_tk

def redimensionar_imagen(imagen_bgr, ancho_max=800, alto_max=600):
    """Redimensiona una imagen manteniendo la relación de aspecto"""
    if imagen_bgr is None:
        return None
        
    h, w = imagen_bgr.shape[:2]
    
    # Calcular nueva dimensión manteniendo relación de aspecto
    if w > ancho_max or h > alto_max:
        escala_w = ancho_max / w
        escala_h = alto_max / h
        escala = min(escala_w, escala_h)
        
        nueva_w = int(w * escala)
        nueva_h = int(h * escala)
        
        imagen_redimensionada = cv2.resize(imagen_bgr, (nueva_w, nueva_h))
        return imagen_redimensionada
    
    return imagen_bgr

def dibujar_detecciones(imagen_bgr, detecciones):
    """Dibuja las detecciones YOLO en la imagen"""
    if imagen_bgr is None or not detecciones:
        return imagen_bgr
        
    imagen_dibujo = imagen_bgr.copy()
    colores = [
        (0, 255, 0),    # Verde
        (255, 0, 0),    # Azul
        (0, 0, 255),    # Rojo
        (255, 255, 0),  # Cian
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Amarillo
        (128, 0, 128),  # Púrpura
        (255, 165, 0)   # Naranja
    ]
    
    for i, deteccion in enumerate(detecciones):
        x1, y1, x2, y2 = deteccion['caja']
        etiqueta = deteccion['etiqueta']
        cx, cy = deteccion['centro']
        color = colores[i % len(colores)]
        
        # Dibujar rectángulo
        cv2.rectangle(imagen_dibujo, (x1, y1), (x2, y2), color, 2)
        
        # Dibujar etiqueta
        cv2.putText(imagen_dibujo, f"{i}:{etiqueta}", (x1, max(10, y1 - 6)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        
        # Dibujar centro
        cv2.circle(imagen_dibujo, (cx, cy), 4, (0, 0, 255), -1)
    
    return imagen_dibujo

def exportar_dataframe_excel(df, ruta_archivo, nombre_hoja="Datos"):
    """Exporta un DataFrame a archivo Excel"""
    try:
        with pd.ExcelWriter(ruta_archivo, engine='openpyxl') as writer:
            df.to_excel(writer, sheet_name=nombre_hoja, index=False)
        return True
    except Exception as e:
        print(f"Error exportando a Excel: {e}")
        return False

def calcular_metricas_grafo(grafo):
    """Calcula métricas básicas del grafo"""
    if grafo is None or len(grafo) == 0:
        return {}
    
    metricas = {
        'num_nodos': len(grafo.nodes()),
        'num_aristas': len(grafo.edges()),
        'densidad': nx.density(grafo),
        'grados_promedio': sum(dict(grafo.degree()).values()) / len(grafo.nodes())
    }
    
    # Componentes conexas
    componentes = list(nx.connected_components(grafo))
    metricas['num_componentes'] = len(componentes)
    metricas['tamano_componente_mayor'] = len(max(componentes, key=len)) if componentes else 0
    
    return metricas

def crear_tabla_datos(detecciones, analisis_grafo=None):
    """Crea un DataFrame con los datos de detecciones y análisis"""
    filas = []
    
    for i, deteccion in enumerate(detecciones):
        fila = {
            'Nodo': i,
            'Etiqueta': deteccion['etiqueta'],
            'Confianza': round(deteccion['confianza'], 4),
        }
        
        # Agregar métricas del grafo si están disponibles
        if analisis_grafo and 'grados' in analisis_grafo:
            fila['Grado'] = analisis_grafo['grados'].get(i, 0)
            fila['Centralidad'] = round(analisis_grafo['autovectores'].get(i, 0), 6)
        
        filas.append(fila)
    
    return pd.DataFrame(filas)

def mostrar_mensaje_estado(estado_var, mensaje, tipo="info"):
    """Actualiza una variable StringVar con un mensaje de estado"""
    iconos = {
        "info": "⚡",
        "exito": "✅", 
        "error": "❌",
        "advertencia": "⚠️"
    }
    
    icono = iconos.get(tipo, "⚡")
    estado_var.set(f"{icono} {mensaje}")