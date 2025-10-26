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

from utils import mostrar_ventana_dataframe, mostrar_mensaje_estado

class PestanasManager:
    def __init__(self, app):
        self.app = app
        self.cuaderno = None
        self.lienzo_imagen = None
        self.lienzo_grafo = None
        self.arbol = None
        self.figuras_activas = []  # Para manejar figuras de matplotlib

    def crear_pestanas_principales(self):
        """Crear las pestañas principales de la aplicación"""
        self.cuaderno = self.app.cuaderno

        # Pestaña 1: Visor (Imagen + Grafo)
        self._crear_pestana_visor()
        # Pestaña 2: Tabla de Datos
        self._crear_pestana_tabla()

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

        # Columnas simplificadas (solo ID, Objeto, Confianza)
        columnas = (
            "ID", 
            "Objeto", 
            "Confianza"
        )
        
        self.arbol = ttk.Treeview(self.pestana_tabla, columns=columnas, show="headings", height=18)
        
        # Configurar encabezados
        configuracion_columnas = {
            "ID": {"width": 60, "anchor": tk.CENTER, "text": "ID 🔢"},
            "Objeto": {"width": 120, "anchor": tk.CENTER, "text": "Objeto 🎯"},
            "Confianza": {"width": 100, "anchor": tk.CENTER, "text": "Confianza 📊"}
        }
        
        for col in columnas:
            config = configuracion_columnas[col]
            self.arbol.heading(col, text=config["text"])
            self.arbol.column(col, width=config["width"], anchor=config["anchor"])

        # Scrollbars
        barra_vertical = ttk.Scrollbar(self.pestana_tabla, orient="vertical", command=self.arbol.yview)
        barra_horizontal = ttk.Scrollbar(self.pestana_tabla, orient="horizontal", command=self.arbol.xview)
        self.arbol.configure(yscrollcommand=barra_vertical.set, xscrollcommand=barra_horizontal.set)

        self.arbol.pack(fill=tk.BOTH, expand=True, padx=6, pady=6)
        barra_vertical.pack(side=tk.RIGHT, fill=tk.Y)
        barra_horizontal.pack(side=tk.BOTTOM, fill=tk.X)

        # Panel de información adicional
        marco_info = ttk.Frame(self.pestana_tabla, style='Personalizado.TFrame')
        marco_info.pack(fill=tk.X, padx=6, pady=(0, 6))
        
        # Botones de acción
        marco_botones = ttk.Frame(marco_info, style='Personalizado.TFrame')
        marco_botones.pack(side=tk.LEFT, fill=tk.X, expand=True)
        
        ttk.Button(marco_botones, text="🔄 Actualizar tabla", command=self.llenar_tabla, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(marco_botones, text="📐 Ver matriz de distancias", command=self.mostrar_matriz_distancias, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)
        ttk.Button(marco_botones, text="🔗 Ver relaciones", command=self.mostrar_matriz_adyacencia, style='Personalizado.TButton').pack(side=tk.LEFT, padx=2)

        # Información de resumen
        self.info_resumen = tk.StringVar(value="ℹ️ Carga una imagen y ejecuta detección para ver datos")
        ttk.Label(marco_info, textvariable=self.info_resumen, style='Personalizado.TLabel').pack(side=tk.RIGHT)

    def _limpiar_figuras(self):
        """Limpiar figuras de matplotlib para evitar memory leaks"""
        for fig in self.figuras_activas:
            try:
                plt.close(fig)
            except:
                pass
        self.figuras_activas.clear()

    # Métodos de actualización de UI
    def mostrar_imagen_con_cajas(self):
        if self.app.imagen_bgr is None:
            return
        
        try:
            imagen_dibujada = self.app.imagen_bgr.copy()
            
            if self.app.detecciones:
                colores = [
                    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
                    (255, 0, 255), (0, 255, 255), (128, 0, 128), (255, 165, 0)
                ]
                
                for i, deteccion in enumerate(self.app.detecciones):
                    x1, y1, x2, y2 = deteccion['caja']
                    etiqueta = deteccion['etiqueta']
                    cx, cy = deteccion['centro']
                    confianza = deteccion['confianza']
                    color = colores[i % len(colores)]
                    
                    # Dibujar rectángulo
                    cv2.rectangle(imagen_dibujada, (x1, y1), (x2, y2), color, 2)

                    # Mostrar solo información esencial en la imagen
                    texto_superior = f"{i}: {etiqueta} ({confianza:.1%})"
                    
                    # superior (etiqueta + confianza)
                    cv2.putText(imagen_dibujada, texto_superior, (x1, max(10, y1 - 6)), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
                    
                    # Dibujar centro
                    cv2.circle(imagen_dibujada, (cx, cy), 4, (0, 0, 255), -1)
                    
                    # Si hay grafo, mostrar conexiones
                    if hasattr(self.app, 'grafo') and self.app.grafo is not None:
                        if i in self.app.grados:
                            conexiones = self.app.grados[i]
                            texto_conexiones = f"Conexiones: {conexiones}"
                            cv2.putText(imagen_dibujada, texto_conexiones, (x1, y2 + 20), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
            
            self.app.marco_actual_con_dibujo = imagen_dibujada.copy()
            imagen_rgb = cv2.cvtColor(imagen_dibujada, cv2.COLOR_BGR2RGB)
            imagen_pil = Image.fromarray(imagen_rgb)
            imagen_tk = ImageTk.PhotoImage(imagen_pil.resize((640, 480)))
            self.lienzo_imagen.configure(image=imagen_tk)
            self.lienzo_imagen.image = imagen_tk
            
        except Exception as e:
            print(f"Error mostrando imagen con cajas: {e}")

    def dibujar_grafo(self, G):
        """Dibujar grafo - DEBE ejecutarse en el hilo principal"""
        try:
            # Limpiar figura anterior
            self._limpiar_figuras()
            
            if G is None or len(G) == 0:
                self.lienzo_grafo.configure(image=None)
                self.lienzo_grafo.image = None
                return
                
            # Crear figura con tamaño específico
            fig = plt.figure(figsize=(6, 5), facecolor='#34495e')
            self.figuras_activas.append(fig)
            
            # Usar subplot para mejor control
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
            
            # Usar adjust en lugar de tight_layout para evitar warnings
            plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
            
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', 
                       facecolor='#34495e', edgecolor='none')
            buffer.seek(0)
            
            imagen = Image.open(buffer)
            imagen_tk = ImageTk.PhotoImage(imagen.resize((640, 480)))
            
            self.lienzo_grafo.configure(image=imagen_tk)
            self.lienzo_grafo.image = imagen_tk
            
            # Cerrar y limpiar
            plt.close(fig)
            buffer.close()
            self.figuras_activas.remove(fig)
            
        except Exception as e:
            print(f"Error dibujando grafo: {e}")
            # Limpiar en caso de error
            self.lienzo_grafo.configure(image=None)
            self.lienzo_grafo.image = None

    def llenar_tabla(self):
        """Llenar la tabla con datos organizados y fáciles de entender"""
        try:
            for r in self.arbol.get_children():
                self.arbol.delete(r)
                
            if not self.app.detecciones:
                self.info_resumen.set("ℹ️ No hay detecciones para mostrar")
                return
                
            for i, d in enumerate(self.app.detecciones):
                self.arbol.insert("", "end", values=(
                    i,  # ID
                    d['etiqueta'],  # Objeto
                    f"{d['confianza']:.1%}"  # Confianza en porcentaje
                ))

            # Actualizar información de resumen
            total_objetos = len(self.app.detecciones)
            tipos_objetos = {}
            for d in self.app.detecciones:
                tipo = d['etiqueta']
                tipos_objetos[tipo] = tipos_objetos.get(tipo, 0) + 1
                
            resumen_tipos = ", ".join([f"{v} {k}" for k, v in tipos_objetos.items()])
            self.info_resumen.set(f"📊 {total_objetos} objetos detectados: {resumen_tipos}")
            
        except Exception as e:
            print(f"Error llenando tabla: {e}")

    # Métodos de exportación y utilidad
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
            extension = os.path.splitext(nombre_archivo)[1].lower()
            exito = cv2.imencode(extension, self.app.marco_actual_con_dibujo)[1].tofile(nombre_archivo)
            if exito is None:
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
                
            # Crear DataFrame solo con ID, Objeto y Confianza (sin posiciones)
            filas_d = []
            for i, d in enumerate(self.app.detecciones):
                filas_d.append({
                    'ID_Objeto': i, 
                    'Tipo_Objeto': d['etiqueta'], 
                    'Confianza': round(d['confianza'], 4)
                })
            dfD = pd.DataFrame(filas_d)
            
            with pd.ExcelWriter(ruta, engine='openpyxl') as escritor:
                # Hoja 1: Detecciones básicas
                dfD.to_excel(escritor, sheet_name='Detecciones', index=False)
                
                # Hoja 2: Matriz de Relaciones (si existe)
                if self.app.adyacencia is not None and hasattr(self.app, 'grafo'):
                    # Obtener nombres descriptivos de objetos
                    nombres_objetos = []
                    for i, det in enumerate(self.app.detecciones):
                        nombres_objetos.append(f"{i}_{det['etiqueta']}")
                    
                    df_relaciones = pd.DataFrame(self.app.adyacencia, 
                                               columns=nombres_objetos)
                    df_relaciones.index = nombres_objetos
                    df_relaciones.to_excel(escritor, sheet_name='Matriz_Relaciones', index=True)
                    
                # Hoja 3: Matriz de Distancias (si existe)  
                if self.app.matriz_distancias is not None:
                    # Obtener nombres descriptivos de objetos
                    nombres_objetos = []
                    for i, det in enumerate(self.app.detecciones):
                        nombres_objetos.append(f"{i}_{det['etiqueta']}")
                    
                    df_distancias = pd.DataFrame(self.app.matriz_distancias, 
                                               columns=nombres_objetos)
                    df_distancias.index = nombres_objetos
                    df_distancias.to_excel(escritor, sheet_name='Matriz_Distancias', index=True)
                    
            messagebox.showinfo("Éxito", f"✅ Archivo Excel creado correctamente:\n{ruta}")
            mostrar_mensaje_estado(self.app.estado, f"Exportado: {os.path.basename(ruta)}", "exito")
            
        except PermissionError:
            messagebox.showerror("Error", "❌ Error de permisos")
            mostrar_mensaje_estado(self.app.estado, "Error de permisos al exportar", "error")
        except Exception as e:
            messagebox.showerror("Error al exportar Excel", f"❌ {str(e)}")
            mostrar_mensaje_estado(self.app.estado, "Error exportando Excel", "error")

    def mostrar_matriz_distancias(self):
        if self.app.matriz_distancias is None:
            messagebox.showinfo("Info", "No hay matriz de distancias (ejecuta detección primero).")
            return
        
        # Obtener nombres descriptivos
        nombres_objetos = []
        for i, det in enumerate(self.app.detecciones):
            nombres_objetos.append(f"{i}_{det['etiqueta']}")
        
        df = pd.DataFrame(self.app.matriz_distancias, columns=nombres_objetos)
        df.index = nombres_objetos
        mostrar_ventana_dataframe(self.app.raiz, df, titulo="📐 Matriz de Distancias entre Objetos (píxeles)")

    def mostrar_matriz_adyacencia(self):
        if self.app.adyacencia is None:
            messagebox.showinfo("Info", "No hay matriz de adyacencia (ejecuta detección primero).")
            return
        
        # Obtener nombres descriptivos
        nombres_objetos = []
        for i, det in enumerate(self.app.detecciones):
            nombres_objetos.append(f"{i}_{det['etiqueta']}")
        
        df = pd.DataFrame(self.app.adyacencia, columns=nombres_objetos)
        df.index = nombres_objetos
        mostrar_ventana_dataframe(self.app.raiz, df, titulo="🔗 Matriz de Relaciones (1=conectado, 0=no conectado)")