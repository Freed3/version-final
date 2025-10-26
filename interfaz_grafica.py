import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np

from detector import Detector
from constructor_grafo import ConstructorGrafo
from utils import mostrar_ventana_dataframe, mostrar_mensaje_estado
from interfaz_pestanas import PestanasManager
from interfaz_camara import CamaraManager

class AplicacionRelaciones:
    def __init__(self, raiz):
        self.raiz = raiz
        self.raiz.title("YOLO -> Mapa de relaciones (objetos) - Cámara & Guardar")
        self.raiz.geometry("1250x820")
        self.raiz.configure(bg='#2c3e50')

        # estado / variables
        self.detector = None
        self.imagen_bgr = None
        self.detecciones = []
        self.adyacencia = None
        self.grafo = None
        self.matriz_distancias = None
        self.grados = None
        self.autovectores = None
        self.marco_actual_con_dibujo = None

        # Configurar estilos
        self.configurar_estilos()

        #  C: INICIALIZAR MANAGERS PRIMERO
        self.pestanas_manager = PestanasManager(self)
        self.camara_manager = CamaraManager(self)

        #  Ahora sí crear la UI
        self._crear_ui_superior()
        
        #  Crear cuaderno directamente en la raíz
        self.cuaderno = ttk.Notebook(self.raiz)
        self.cuaderno.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Crear pestañas
        self.pestanas_manager.crear_pestanas_principales()
        
        self._crear_ui_inferior()

    def configurar_estilos(self):

        
        """Configurar estilos con colores atractivos"""
        estilo = ttk.Style()
        estilo.theme_use('clam')
        
        # COLORES DIFERENTES PARA CADA ELEMENTO
        estilo.configure('Superior.TFrame', background='#2c3e50')      # Barra SUPERIOR - Azul oscuro
        estilo.configure('Inferior.TFrame', background='#34495e')      # Barra INFERIOR - Gris azulado  
        
        # Estilos de texto y botones
        estilo.configure('Personalizado.TFrame', background='#34495e')
        estilo.configure('Personalizado.TLabel', background='#34495e', foreground='#ecf0f1', font=('Arial', 9))
        estilo.configure('Personalizado.TButton', background='#3498db', foreground='white', font=('Arial', 9))
        estilo.configure('Acento.TButton', background='#e74c3c', foreground='white', font=('Arial', 9, 'bold'))
        estilo.configure('Exito.TButton', background='#27ae60', foreground='white', font=('Arial', 9))
        estilo.configure('Peligro.TButton', background='#c0392b', foreground='white', font=('Arial', 9))
        estilo.configure('Info.TButton', background='#2980b9', foreground='white', font=('Arial', 9))
        estilo.configure('Personalizado.TEntry', fieldbackground='#ecf0f1')
        estilo.configure('Personalizado.TSpinbox', fieldbackground='#ecf0f1')
        estilo.configure('Estado.TLabel', background='#34495e', foreground='#f39c12', font=('Arial', 9, 'bold'))

    def _crear_ui_superior(self):
        """Crear barra superior de controles - PRIMER MENÚ GRIS"""
        marco_superior = ttk.Frame(self.raiz, style='Superior.TFrame')
        marco_superior.pack(side=tk.TOP, fill=tk.X, padx=8, pady=8)

        ttk.Label(marco_superior, text="Modelo YOLO:", style='Personalizado.TLabel').pack(side=tk.LEFT)
        self.variable_ruta_modelo = tk.StringVar(value="yolov8n.pt")
        ttk.Entry(marco_superior, textvariable=self.variable_ruta_modelo, width=22, style='Personalizado.TEntry').pack(side=tk.LEFT, padx=6)
        ttk.Button(marco_superior, text="Cargar modelo", command=self.cargar_modelo, style='Acento.TButton').pack(side=tk.LEFT, padx=6)

        ttk.Button(marco_superior, text="Cargar imagen", command=self.cargar_imagen, style='Personalizado.TButton').pack(side=tk.LEFT, padx=6)

        ttk.Label(marco_superior, text="Umbral (px):", style='Personalizado.TLabel').pack(side=tk.LEFT, padx=6)
        self.variable_umbral = tk.IntVar(value=140)
        ttk.Spinbox(marco_superior, from_=10, to=2000, textvariable=self.variable_umbral, width=6, style='Personalizado.TSpinbox').pack(side=tk.LEFT)

        ttk.Button(marco_superior, text="Detectar y construir grafo", command=self.ejecutar_deteccion, style='Acento.TButton').pack(side=tk.LEFT, padx=8)

        # ✅ CORRECCIÓN: camara_manager ya está inicializado
        self.camara_manager.crear_botones_camara(marco_superior)

        #  BOTÓN REINICIAR DETECCIÓN
        ttk.Button(marco_superior, text="🔄 Reiniciar", command=self.reiniciar_deteccion, style='Personalizado.TButton').pack(side=tk.LEFT, padx=6)

        ttk.Button(marco_superior, text="💾 Exportar a Excel", command=self.exportar_excel, style='Info.TButton').pack(side=tk.RIGHT, padx=6)
        ttk.Button(marco_superior, text="📸 Guardar imagen", command=self.guardar_deteccion, style='Info.TButton').pack(side=tk.RIGHT, padx=6)

    def _crear_ui_inferior(self):
        """Crear barra inferior de estado - SEGUNDO MENÚ GRIS"""
        marco_inferior = ttk.Frame(self.raiz, style='Inferior.TFrame')
        marco_inferior.pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=8)

        self.estado = tk.StringVar(value="⚡ Modelo no cargado. Carga un modelo YOLO para comenzar.")
        ttk.Label(marco_inferior, textvariable=self.estado, style='Estado.TLabel').pack(side=tk.RIGHT)

    def reiniciar_deteccion(self):
        """ FUNCIÓN: Reiniciar todas las detecciones y limpiar la interfaz"""
        self.detecciones = []
        self.adyacencia = None
        self.grafo = None
        self.matriz_distancias = None
        self.grados = None
        self.autovectores = None
        
        # Limpiar interfaz
        self.pestanas_manager.llenar_tabla()
        self.pestanas_manager.dibujar_grafo(None)
        
        # Si hay imagen original, mostrar solo la imagen sin detecciones
        if self.imagen_bgr is not None:
            self.pestanas_manager.mostrar_imagen_con_cajas()
        
        mostrar_mensaje_estado(self.estado, "Detecciones reiniciadas - Listo para nueva detección", "info")

    # Métodos principales
    def cargar_modelo(self):
        ruta_modelo = self.variable_ruta_modelo.get().strip()
        try:
            self.detector = Detector(ruta_modelo=ruta_modelo, umbral_confianza=0.25)
            mostrar_mensaje_estado(self.estado, f"Modelo cargado: {ruta_modelo}", "exito")
            messagebox.showinfo("Éxito", f"✅ Modelo cargado: {ruta_modelo}")
        except Exception as e:
            messagebox.showerror("Error al cargar modelo", str(e))
            mostrar_mensaje_estado(self.estado, "Error cargando modelo", "error")

    def cargar_imagen(self):
        ruta = filedialog.askopenfilename(
            title="Seleccionar imagen",
            filetypes=[("Imagen", "*.jpg *.png *.jpeg *.bmp"), ("Todos los archivos", "*.*")]
        )
        if not ruta:
            return
        imagen_bgr = cv2.imdecode(np.fromfile(ruta, dtype=np.uint8), cv2.IMREAD_COLOR)
        if imagen_bgr is None:
            messagebox.showerror("Error", "No se pudo leer la imagen.")
            return
        self.imagen_bgr = imagen_bgr
        self.detecciones = []
        self.adyacencia = None
        self.grafo = None
        self.matriz_distancias = None
        self.grados = None
        self.autovectores = None
        self.pestanas_manager.mostrar_imagen_con_cajas()
        self.pestanas_manager.llenar_tabla()
        mostrar_mensaje_estado(self.estado, f"Imagen cargada: {ruta}", "info")

    def ejecutar_deteccion(self):
        if self.detector is None:
            messagebox.showwarning("Modelo no cargado", "Primero carga el modelo YOLO.")
            mostrar_mensaje_estado(self.estado, "Primero carga el modelo YOLO", "advertencia")
            return
        if self.imagen_bgr is None:
            messagebox.showwarning("Imagen no cargada", "Primero carga una imagen.")
            mostrar_mensaje_estado(self.estado, "Primero carga una imagen", "advertencia")
            return

        try:
            detecciones = self.detector.detectar_imagen(self.imagen_bgr)
        except Exception as e:
            messagebox.showerror("Error detección", str(e))
            mostrar_mensaje_estado(self.estado, "Error en detección", "error")
            return

        self.detecciones = detecciones
        self.pestanas_manager.llenar_tabla()
        self.pestanas_manager.mostrar_imagen_con_cajas()

        constructor = ConstructorGrafo(self.detecciones, self.imagen_bgr.shape)
        D = constructor.matriz_distancias()
        umbral = float(self.variable_umbral.get())
        A = constructor.matriz_adyacencia(umbral_pixeles=umbral)
        G = constructor.construir_grafo(A)
        grados, autovectores = constructor.calcular_centralidades(G)

        self.adyacencia = A
        self.grafo = G
        self.grados = grados
        self.autovectores = autovectores
        self.matriz_distancias = D

        self.pestanas_manager.dibujar_grafo(G)
        mostrar_mensaje_estado(self.estado, f"Detectadas {len(self.detecciones)} entidades. Umbral {umbral}px", "info")

    # Métodos de utilidad (delegados a los managers)
    def guardar_deteccion(self):
        self.pestanas_manager.guardar_deteccion()

    def exportar_excel(self):
        self.pestanas_manager.exportar_excel()

    def mostrar_matriz_distancias(self):
        self.pestanas_manager.mostrar_matriz_distancias()

    def mostrar_matriz_adyacencia(self):
        self.pestanas_manager.mostrar_matriz_adyacencia()

    def iniciar_camara(self):
        self.camara_manager.iniciar_camara()

    def detener_camara(self):
        self.camara_manager.detener_camara()

    def al_cerrar(self):
        self.camara_manager.detener_camara()
        self.raiz.quit()
        self.raiz.destroy()