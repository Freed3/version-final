import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use('Agg')  # Usar backend no interactivo
import matplotlib.pyplot as plt
from io import BytesIO
import os
import math

from utils import mostrar_ventana_dataframe, mostrar_mensaje_estado

class PestanasManager:
    def __init__(self, app):
        self.app = app
        self.cuaderno = None
        self.lienzo_imagen = None
        self.lienzo_grafo = None
        self.arbol = None
        self.figuras_activas = []  # Para manejar figuras de matplotlib

        # ESCALA AUTOMÁTICA APROXIMADA - 1px = 0.1cm (valor aproximado)
        self.escala_px_a_cm = 0.1

        # elementos para pestañas completas
        self.lienzo_imagen_full = None
        self.lienzo_grafo_full = None

    # -----------------------
    # Utilidades de distancia
    # -----------------------
    @staticmethod
    def distancia_px(x1, y1, x2, y2):
        """Calcula distancia euclidiana en píxeles entre dos puntos, redondeada a 2 decimales."""
        dx = (x2 - x1)
        dy = (y2 - y1)
        d = math.sqrt(dx*dx + dy*dy)
        return round(d, 2)

    def px_a_cm(self, distancia_px):
        """Convierte distancia en píxeles a centímetros automáticamente."""
        if distancia_px is not None:
            # Cálculo aproximado - redondeado a 1 decimal
            return round(distancia_px * self.escala_px_a_cm, 1)
        return None

    def _obtener_matriz_distancias(self):
        """
        Devuelve la matriz de distancias (lista de listas) en píxeles.
        """
        if getattr(self.app, 'matriz_distancias', None) is not None:
            return self.app.matriz_distancias

        detecciones = getattr(self.app, 'detecciones', None)
        if not detecciones:
            return None

        n = len(detecciones)
        D = [[0.0]*n for _ in range(n)]
        for i in range(n):
            cx1, cy1 = detecciones[i]['centro']
            for j in range(n):
                cx2, cy2 = detecciones[j]['centro']
                D[i][j] = self.distancia_px(cx1, cy1, cx2, cy2)
        self.app.matriz_distancias = D
        return D

    def _calcular_stats_distancias(self, D):
        """Retorna (min_dist, max_dist) ignorando ceros de la diagonal."""
        if D is None:
            return None, None
        valores = []
        for i, fila in enumerate(D):
            for j, v in enumerate(fila):
                if i == j:
                    continue
                valores.append(v)
        if not valores:
            return None, None
        return round(min(valores), 2), round(max(valores), 2)

    def _dibujar_lineas_distancias(self, imagen, detecciones, matriz_distancias):
        """Dibuja líneas y textos de distancias entre objetos - SOLO PÍXELES"""
        n = len(detecciones)
        if n < 2 or matriz_distancias is None:
            return
        
        # Colores para las líneas (más sutiles)
        colores_lineas = [
            (0, 200, 255),   # Amarillo suave
            (255, 100, 255), # Magenta suave  
            (100, 255, 100), # Verde suave
            (200, 200, 100), # Cian suave
        ]
        
        for i in range(n):
            for j in range(i + 1, n):
                distancia_px = matriz_distancias[i][j]
                
                # Solo dibujar conexiones con distancias razonables
                if distancia_px > 500:
                    continue
                
                centro_i = detecciones[i]['centro']
                centro_j = detecciones[j]['centro']
                
                color_idx = (i + j) % len(colores_lineas)
                color = colores_lineas[color_idx]
                
                # Dibujar línea más delgada
                cv2.line(imagen, centro_i, centro_j, color, 1)
                
                # Punto medio para el texto
                punto_medio = (
                    (centro_i[0] + centro_j[0]) // 2,
                    (centro_i[1] + centro_j[1]) // 2
                )
                
                # SOLO MOSTRAR PÍXELES EN LAS LÍNEAS
                texto_distancia = f"{distancia_px}px"  # Solo píxeles en la imagen
                
                # Fondo para mejor legibilidad
                text_size = cv2.getTextSize(texto_distancia, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0]
                bg_pt1 = (punto_medio[0] - 2, punto_medio[1] - text_size[1] - 2)
                bg_pt2 = (punto_medio[0] + text_size[0] + 2, punto_medio[1] + 2)
                cv2.rectangle(imagen, bg_pt1, bg_pt2, (0, 0, 0), -1)
                
                cv2.putText(imagen, texto_distancia, (punto_medio[0], punto_medio[1]),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)

    def crear_pestanas_principales(self):
        """Crear las pestañas principales de la aplicación"""
        self.cuaderno = self.app.cuaderno

        # Pestaña 1: Visor (Imagen + Grafo)
        self._crear_pestana_visor()
        # Pestaña 2: Tabla de Datos
        self._crear_pestana_tabla()

        # Pestañas pantalla completa
        self._crear_pestana_imagen_completa()
        self._crear_pestana_grafo_completo()

    def _crear_pestana_visor(self):
        """Crear pestaña de visor (solo imagen + grafo)"""
        self.pestana_visor = ttk.Frame(self.cuaderno, style='Personalizado.TFrame')
        self.cuaderno.add(self.pestana_visor, text="🎨 Visor")

        # Panel izquierdo: Imagen
        izquierda = ttk.Frame(self.pestana_visor, style='Personalizado.TFrame')
        izquierda.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(izquierda, text="🖼️ Imagen con detecciones", style='Personalizado.TLabel').pack(anchor=tk.W, pady=(0, 5))
        self.lienzo_imagen = tk.Label(izquierda, bg="black", relief='sunken', bd=2)
        self.lienzo_imagen.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

        # Panel derecho: Grafo
        derecha = ttk.Frame(self.pestana_visor, style='Personalizado.TFrame')
        derecha.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        ttk.Label(derecha, text="🕸️ Grafo de relaciones", style='Personalizado.TLabel').pack(anchor=tk.W, pady=(0, 5))
        self.lienzo_grafo = tk.Label(derecha, bg="white", relief='sunken', bd=2)
        self.lienzo_grafo.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)

    def _crear_pestana_tabla(self):
        """Crear pestaña de tabla de datos organizada"""
        self.pestana_tabla = ttk.Frame(self.cuaderno, style='Personalizado.TFrame')
        self.cuaderno.add(self.pestana_tabla, text="📊 Datos de Detecciones")

        etiqueta = ttk.Label(self.pestana_tabla, text="📋 Información de objetos detectados", style='Personalizado.TLabel')
        etiqueta.pack(anchor=tk.W, padx=6, pady=(6, 0))

        # COLUMNAS: Solo píxeles (eliminé cm)
        columnas = (
            "ID",
            "Objeto", 
            "Confianza",
            "Distancia(px)"  # Solo píxeles
        )

        self.arbol = ttk.Treeview(self.pestana_tabla, columns=columnas, show="headings", height=18)

        configuracion_columnas = {
            "ID": {"width": 60, "anchor": tk.CENTER, "text": "ID 🔢"},
            "Objeto": {"width": 120, "anchor": tk.CENTER, "text": "Objeto 🎯"},
            "Confianza": {"width": 100, "anchor": tk.CENTER, "text": "Confianza 📊"},
            "Distancia(px)": {"width": 120, "anchor": tk.CENTER, "text": "Distancia (px) 📏"}
        }

        for col in columnas:
            config = configuracion_columnas[col]
            self.arbol.heading(col, text=config["text"])
            self.arbol.column(col, width=config["width"], anchor=config["anchor"])

        barra_vertical = ttk.Scrollbar(self.pestana_tabla, orient="vertical", command=self.arbol.yview)
        barra_horizontal = ttk.Scrollbar(self.pestana_tabla, orient="horizontal", command=self.arbol.xview)
        self.arbol.configure(yscrollcommand=barra_vertical.set, xscrollcommand=barra_horizontal.set)

        self.arbol.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        barra_vertical.pack(side=tk.RIGHT, fill=tk.Y)
        barra_horizontal.pack(side=tk.BOTTOM, fill=tk.X)

        marco_info = ttk.Frame(self.pestana_tabla, style='Personalizado.TFrame')
        marco_info.pack(fill=tk.X, padx=6, pady=(0, 6))

        marco_botones = ttk.Frame(marco_info, style='Personalizado.TFrame')
        marco_botones.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(marco_botones, text="🔄 Actualizar tabla", command=self.llenar_tabla, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(marco_botones, text="📐 Ver matriz de distancias", command=self.mostrar_matriz_distancias, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(marco_botones, text="🔗 Ver relaciones", command=self.mostrar_matriz_adyacencia, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)

        self.info_resumen = tk.StringVar(value="ℹ️ Carga una imagen y ejecuta detección para ver datos")
        ttk.Label(marco_info, textvariable=self.info_resumen, style='Personalizado.TLabel').pack(side=tk.RIGHT)

    def _crear_pestana_imagen_completa(self):
        """Pestaña para ver solo la imagen completa"""
        self.pestana_img_full = ttk.Frame(self.cuaderno, style='Personalizado.TFrame')
        self.cuaderno.add(self.pestana_img_full, text="🖼️ Imagen Completa")

        marco_principal = ttk.Frame(self.pestana_img_full, style='Personalizado.TFrame')
        marco_principal.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        self.lienzo_imagen_full = tk.Label(marco_principal, bg="black", relief='sunken', bd=1)
        self.lienzo_imagen_full.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

    def _crear_pestana_grafo_completo(self):
        """Pestaña para visualizar el grafo en pantalla completa"""
        self.pestana_grafo_full = ttk.Frame(self.cuaderno, style='Personalizado.TFrame')
        self.cuaderno.add(self.pestana_grafo_full, text="🕸️ Grafo Completo")

        marco_principal = ttk.Frame(self.pestana_grafo_full, style='Personalizado.TFrame')
        marco_principal.pack(fill=tk.BOTH, expand=True, padx=0, pady=0)

        self.lienzo_grafo_full = tk.Label(marco_principal, bg="white", relief='sunken', bd=1)
        self.lienzo_grafo_full.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)

    def _limpiar_figuras(self):
        """Limpiar figuras de matplotlib para evitar memory leaks"""
        for fig in list(self.figuras_activas):
            try:
                plt.close(fig)
            except:
                pass
        self.figuras_activas.clear()

    def mostrar_imagen_con_cajas(self, dibujar_conexiones=True):
        if self.app.imagen_bgr is None:
            return

        try:
            imagen_dibujada = self.app.imagen_bgr.copy()
            D = self._obtener_matriz_distancias()
            n = len(self.app.detecciones) if getattr(self.app, 'detecciones', None) else 0

            colores = [
                (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
                (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
            ]

            if self.app.detecciones:
                for i, deteccion in enumerate(self.app.detecciones):
                    x1, y1, x2, y2 = deteccion['caja']
                    etiqueta = deteccion['etiqueta']
                    cx, cy = deteccion['centro']
                    confianza = deteccion['confianza']
                    color = colores[i % len(colores)]

                    # Dibujar rectángulo
                    cv2.rectangle(imagen_dibujada, (x1, y1), (x2, y2), color, 2)

                    # INFORMACIÓN ESENCIAL - ID, OBJETO Y CONFIANZA
                    texto_principal = f"{i}:{etiqueta} {confianza:.0%}"
                    
                    # Fondo para mejor legibilidad
                    text_size = cv2.getTextSize(texto_principal, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                    cv2.rectangle(imagen_dibujada, (x1, y1-25), (x1+text_size[0]+5, y1), color, -1)
                    cv2.putText(imagen_dibujada, texto_principal, (x1+2, y1-8),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

                    # Centro
                    cv2.circle(imagen_dibujada, (cx, cy), 4, (0, 0, 255), -1)

                # DIBUJAR LÍNEAS DE DISTANCIAS (SOLO PÍXELES)
                if n >= 2 and D is not None:
                    self._dibujar_lineas_distancias(imagen_dibujada, self.app.detecciones, D)

            self.app.marco_actual_con_dibujo = imagen_dibujada.copy()
            imagen_rgb = cv2.cvtColor(imagen_dibujada, cv2.COLOR_BGR2RGB)
            imagen_pil = Image.fromarray(imagen_rgb)
            imagen_tk = ImageTk.PhotoImage(imagen_pil.resize((640, 480)))
            self.lienzo_imagen.configure(image=imagen_tk)
            self.lienzo_imagen.image = imagen_tk

            self.mostrar_imagen_completa(detectada=True)

        except Exception as e:
            print(f"Error mostrando imagen con cajas: {e}")

    def mostrar_imagen_completa(self, detectada=False):
        """Muestra la imagen completa en la pestaña Imagen Completa"""
        if self.app.imagen_bgr is None or self.lienzo_imagen_full is None:
            return
        try:
            if detectada and getattr(self.app, 'marco_actual_con_dibujo', None) is not None:
                imagen = self.app.marco_actual_con_dibujo.copy()
            else:
                imagen = self.app.imagen_bgr.copy()

            # Obtener dimensiones reales del widget
            self.lienzo_imagen_full.update()
            ancho = self.lienzo_imagen_full.winfo_width()
            alto = self.lienzo_imagen_full.winfo_height()
            
            # Si las dimensiones son muy pequeñas, usar tamaño por defecto
            if ancho < 100 or alto < 100:
                ancho, alto = 800, 600
            
            imagen_rgb = cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)
            imagen_pil = Image.fromarray(imagen_rgb)
            
            # Redimensionar manteniendo relación de aspecto
            img_ancho, img_alto = imagen_pil.size
            relacion = min(ancho/img_ancho, alto/img_alto)
            nuevo_ancho = int(img_ancho * relacion)
            nuevo_alto = int(img_alto * relacion)
            
            imagen_pil = imagen_pil.resize((nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(imagen_pil)
            
            self.lienzo_imagen_full.configure(image=img_tk)
            self.lienzo_imagen_full.image = img_tk
            
        except Exception as e:
            print("Error mostrando imagen completa:", e)

    def dibujar_grafo(self, G):
        """Dibujar grafo - DEBE ejecutarse en el hilo principal"""
        try:
            self._limpiar_figuras()

            if G is None or len(G) == 0:
                self.lienzo_grafo.configure(image=None)
                self.lienzo_grafo.image = None
                if self.lienzo_grafo_full:
                    self.lienzo_grafo_full.configure(image=None)
                    self.lienzo_grafo_full.image = None
                return

            fig = plt.figure(figsize=(6, 5), facecolor='#34495e')
            self.figuras_activas.append(fig)

            ax = fig.add_subplot(111)

            if self.app.imagen_bgr is not None:
                h, w = self.app.imagen_bgr.shape[:2]
                posiciones = {}
                for i in G.nodes():
                    if 'centro' in G.nodes[i]:
                        cx, cy = G.nodes[i]['centro']
                        posiciones[i] = (cx / w, 1 - (cy / h))
                    else:
                        posiciones[i] = (np.random.random(), np.random.random())
            else:
                posiciones = nx.spring_layout(G)

            etiquetas = {i: f"{i}:{G.nodes[i]['etiqueta']}" for i in G.nodes()}

            nx.draw(G, posiciones, with_labels=True, labels=etiquetas,
                    node_color='lightblue', node_size=600, font_size=8,
                    edge_color='gray', width=2, alpha=0.7, ax=ax)

            plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight',
                       facecolor='#34495e', edgecolor='none')
            buffer.seek(0)

            imagen = Image.open(buffer)
            imagen_tk = ImageTk.PhotoImage(imagen.resize((640, 480)))

            self.lienzo_grafo.configure(image=imagen_tk)
            self.lienzo_grafo.image = imagen_tk

            self.dibujar_grafo_completo(G)

            plt.close(fig)
            buffer.close()
            try:
                self.figuras_activas.remove(fig)
            except ValueError:
                pass

        except Exception as e:
            print(f"Error dibujando grafo: {e}")
            self.lienzo_grafo.configure(image=None)
            self.lienzo_grafo.image = None

    def dibujar_grafo_completo(self, G):
        """Dibuja el grafo en la pestaña de grafo completo"""
        try:
            self._limpiar_figuras()

            if G is None or len(G) == 0:
                if self.lienzo_grafo_full:
                    self.lienzo_grafo_full.configure(image=None)
                    self.lienzo_grafo_full.image = None
                return

            # Tamaño más grande para pantalla completa
            fig = plt.figure(figsize=(12, 8), facecolor='#34495e')
            self.figuras_activas.append(fig)
            ax = fig.add_subplot(111)

            if self.app.imagen_bgr is not None:
                h, w = self.app.imagen_bgr.shape[:2]
                posiciones = {}
                for i in G.nodes():
                    if 'centro' in G.nodes[i]:
                        cx, cy = G.nodes[i]['centro']
                        posiciones[i] = (cx / w, 1 - (cy / h))
                    else:
                        posiciones[i] = (np.random.random(), np.random.random())
            else:
                posiciones = nx.spring_layout(G)

            etiquetas = {i: f"{i}:{G.nodes[i].get('etiqueta','N/A')}" for i in G.nodes()}
            
            # Elementos más grandes para pantalla completa
            nx.draw(G, posiciones, with_labels=True, labels=etiquetas,
                    node_color='lightblue', node_size=1200, font_size=12,
                    edge_color='gray', width=3, alpha=0.8, ax=ax)

            plt.subplots_adjust(left=0.03, right=0.97, top=0.97, bottom=0.03)

            buf = BytesIO()
            plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#34495e')
            buf.seek(0)
            img = Image.open(buf)

            # Usar tamaño completo del widget
            self.lienzo_grafo_full.update()
            ancho = self.lienzo_grafo_full.winfo_width()
            alto = self.lienzo_grafo_full.winfo_height()
            
            if ancho < 100 or alto < 100:
                ancho, alto = 800, 600
                
            img = img.resize((ancho, alto), Image.Resampling.LANCZOS)
            img_tk = ImageTk.PhotoImage(img)

            self.lienzo_grafo_full.configure(image=img_tk)
            self.lienzo_grafo_full.image = img_tk

            plt.close(fig)
            buf.close()
            try:
                self.figuras_activas.remove(fig)
            except ValueError:
                pass

        except Exception as e:
            print("Error en dibujar_grafo_completo:", e)
            if self.lienzo_grafo_full:
                self.lienzo_grafo_full.configure(image=None)
                self.lienzo_grafo_full.image = None

    def llenar_tabla(self):
        """Llenar la tabla con datos organizados - SOLO PÍXELES"""
        try:
            for r in self.arbol.get_children():
                self.arbol.delete(r)

            if not self.app.detecciones:
                self.info_resumen.set("ℹ️ No hay detecciones para mostrar")
                return

            D = self._obtener_matriz_distancias()
            min_global, max_global = self._calcular_stats_distancias(D)

            filas_info = []
            for i, d in enumerate(self.app.detecciones):
                # Calculamos la distancia mínima para cada objeto
                dist_min_px = ""
                
                if D is not None and len(D) > 0:
                    fila = D[i]
                    valores = [v for j, v in enumerate(fila) if j != i]
                    if valores:
                        dist_min_px = round(min(valores), 2)

                # Insertamos con confianza y distancia mínima (solo píxeles)
                self.arbol.insert("", "end", values=(
                    i,
                    d['etiqueta'],
                    f"{d['confianza']:.1%}",
                    f"{dist_min_px}" if dist_min_px != "" else "N/A"  # Solo píxeles
                ))

                filas_info.append({
                    'ID_Objeto': i,
                    'Tipo_Objeto': d['etiqueta'],
                    'Confianza': round(d['confianza'], 4),
                    'DistMin_px': (dist_min_px if dist_min_px != "" else None)
                })

            total_objetos = len(self.app.detecciones)
            tipos_objetos = {}
            for d in self.app.detecciones:
                tipo = d['etiqueta']
                tipos_objetos[tipo] = tipos_objetos.get(tipo, 0) + 1

            resumen_tipos = ", ".join([f"{v} {k}" for k, v in tipos_objetos.items()])
            resumen_dist = ""
            if min_global is not None and max_global is not None:
                # MOSTRAR SOLO PÍXELES EN RESUMEN
                resumen_dist = f" | Distancias: {min_global}-{max_global}px"
            
            self.info_resumen.set(f"📊 {total_objetos} objetos: {resumen_tipos}{resumen_dist}")

            self._ultima_tabla_para_excel = pd.DataFrame(filas_info)

        except Exception as e:
            print(f"Error llenando tabla: {e}")

    def guardar_deteccion(self):
        if self.app.marco_actual_con_dibujo is None:
            messagebox.showinfo("Info", "No hay imagen con detecciones para guardar.")
            return
        nombre_archivo = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPG", "*.jpg"), ("Todos los archivos", "*.*")],
            title="Guardar imagen con detecciones"
        )
        if not nombre_archivo:
            return
        try:
            cv2.imwrite(nombre_archivo, self.app.marco_actual_con_dibujo)
            messagebox.showinfo("Guardado", f"✅ Imagen guardada en:\n{nombre_archivo}")
            mostrar_mensaje_estado(self.app.estado, f"Imagen guardada: {os.path.basename(nombre_archivo)}", "exito")
        except Exception as e:
            messagebox.showerror("Error", f"❌ Error guardando imagen: {str(e)}")
            mostrar_mensaje_estado(self.app.estado, "Error guardando imagen", "error")

    def exportar_excel(self):
        if len(self.app.detecciones) == 0:
            messagebox.showinfo("Info", "No hay detecciones para exportar.")
            return

        try:
            nombre_por_defecto = f"detecciones_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
            ruta = filedialog.asksaveasfilename(
                defaultextension=".xlsx",
                filetypes=[("Excel", "*.xlsx"), ("Todos los archivos", "*.*")],
                title="Guardar como archivo Excel",
                initialfile=nombre_por_defecto
            )
            if not ruta:
                return

            if hasattr(self, '_ultima_tabla_para_excel'):
                dfD = self._ultima_tabla_para_excel.copy()
            else:
                filas_d = []
                for i, d in enumerate(self.app.detecciones):
                    filas_d.append({
                        'ID_Objeto': i,
                        'Tipo_Objeto': d['etiqueta'],
                        'Confianza': round(d['confianza'], 4),
                        'DistMin_px': None
                    })
                dfD = pd.DataFrame(filas_d)

            with pd.ExcelWriter(ruta, engine='openpyxl') as escritor:
                dfD.to_excel(escritor, sheet_name='Detecciones', index=False)

                if self.app.adyacencia is not None and hasattr(self.app, 'grafo'):
                    nombres_objetos = [f"{i}_{det['etiqueta']}" for i, det in enumerate(self.app.detecciones)]
                    df_relaciones = pd.DataFrame(self.app.adyacencia, columns=nombres_objetos)
                    df_relaciones.index = nombres_objetos
                    df_relaciones.to_excel(escritor, sheet_name='Matriz_Relaciones', index=True)

                D = self._obtener_matriz_distancias()
                if D is not None:
                    nombres_objetos = [f"{i}_{det['etiqueta']}" for i, det in enumerate(self.app.detecciones)]
                    
                    # EXPORTAR SOLO MATRIZ DE PÍXELES
                    df_distancias_px = pd.DataFrame(D, columns=nombres_objetos)
                    df_distancias_px.index = nombres_objetos
                    df_distancias_px.to_excel(escritor, sheet_name='Matriz_Distancias_px', index=True)

            messagebox.showinfo("Éxito", f"✅ Archivo Excel creado correctamente:\n{ruta}")
            mostrar_mensaje_estado(self.app.estado, f"Exportado: {os.path.basename(ruta)}", "exito")

        except Exception as e:
            messagebox.showerror("Error al exportar Excel", f"❌ {str(e)}")
            mostrar_mensaje_estado(self.app.estado, "Error exportando Excel", "error")

    def mostrar_matriz_distancias(self):
        if self._obtener_matriz_distancias() is None:
            messagebox.showinfo("Info", "No hay matriz de distancias (ejecuta detección primero).")
            return

        nombres_objetos = []
        for i, det in enumerate(self.app.detecciones):
            nombres_objetos.append(f"{i}_{det['etiqueta']}")

        # MOSTRAR SOLO PÍXELES EN LA MATRIZ
        df = pd.DataFrame(self.app.matriz_distancias, columns=nombres_objetos)
        df.index = nombres_objetos
        mostrar_ventana_dataframe(self.app.raiz, df, titulo="📐 Matriz de Distancias entre Objetos (px)")

    def mostrar_matriz_adyacencia(self):
        if self.app.adyacencia is None:
            messagebox.showinfo("Info", "No hay matriz de adyacencia (ejecuta detección primero).")
            return

        nombres_objetos = []
        for i, det in enumerate(self.app.detecciones):
            nombres_objetos.append(f"{i}_{det['etiqueta']}")

        df = pd.DataFrame(self.app.adyacencia, columns=nombres_objetos)
        df.index = nombres_objetos
        mostrar_ventana_dataframe(self.app.raiz, df, titulo="🔗 Matriz de Relaciones (1=conectado, 0=no conectado)")