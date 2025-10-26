import threading
import tkinter as tk
from tkinter import ttk, messagebox
import cv2
from PIL import Image, ImageTk
from time import sleep
import queue

from utils import mostrar_mensaje_estado

class CamaraManager:
    def __init__(self, app):
        self.app = app
        self.hilo_camara = None
        self.camara_activa = False
        self.captura = None
        self.cola_actualizaciones = queue.Queue()

    def crear_botones_camara(self, marco_superior):
        """Crear botones de control de cámara"""
        ttk.Button(marco_superior, text="🎥 Iniciar cámara", 
                  command=self.iniciar_camara, style='Exito.TButton').pack(side=tk.LEFT, padx=6)
        ttk.Button(marco_superior, text="⏹️ Parar cámara", 
                  command=self.detener_camara, style='Peligro.TButton').pack(side=tk.LEFT, padx=6)

    def iniciar_camara(self):
        if self.camara_activa:
            return
        try:
            self.captura = cv2.VideoCapture(0)
            if not self.captura.isOpened():
                messagebox.showerror("Error", "No se pudo abrir la cámara.")
                return
            self.camara_activa = True
            self.hilo_camara = threading.Thread(target=self._bucle_camara, daemon=True)
            self.hilo_camara.start()
            self._procesar_cola_actualizaciones()
            mostrar_mensaje_estado(self.app.estado, "Cámara activa", "info")
        except Exception as e:
            messagebox.showerror("Error cámara", str(e))

    def detener_camara(self):
        self.camara_activa = False
        if self.captura:
            self.captura.release()
            self.captura = None
        mostrar_mensaje_estado(self.app.estado, "Cámara detenida", "advertencia")

    def _procesar_cola_actualizaciones(self):
        """Procesar actualizaciones de UI desde el hilo principal"""
        try:
            while True:
                funcion, args = self.cola_actualizaciones.get_nowait()
                funcion(*args)
        except queue.Empty:
            pass
        
        if self.camara_activa:
            self.app.raiz.after(100, self._procesar_cola_actualizaciones)

    def _actualizar_ui_desde_hilo_principal(self, funcion, *args):
        """Encolar actualización para el hilo principal"""
        self.cola_actualizaciones.put((funcion, args))

    def _bucle_camara(self):
        """Bucle principal de la cámara - Ejecutado en hilo secundario"""
        while self.camara_activa and self.captura:
            try:
                ret, frame = self.captura.read()
                if not ret:
                    break
                    
                self.app.imagen_bgr = frame
                
                if self.app.detector is not None:
                    detecciones = self.app.detector.detectar_imagen(frame)
                    self.app.detecciones = detecciones
                    
                    # Actualizar UI en hilo principal
                    self._actualizar_ui_desde_hilo_principal(
                        self.app.pestanas_manager.llenar_tabla
                    )
                    self._actualizar_ui_desde_hilo_principal(
                        self.app.pestanas_manager.mostrar_imagen_con_cajas
                    )
                    
                    if len(detecciones) > 0:
                        from constructor_grafo import ConstructorGrafo
                        constructor = ConstructorGrafo(detecciones, frame.shape)
                        D = constructor.matriz_distancias()
                        umbral = float(self.app.variable_umbral.get())
                        A = constructor.matriz_adyacencia(umbral_pixeles=umbral)
                        G = constructor.construir_grafo(A)
                        grados, autovectores = constructor.calcular_centralidades(G)
                        
                        self.app.adyacencia = A
                        self.app.grafo = G
                        self.app.grados = grados
                        self.app.autovectores = autovectores
                        self.app.matriz_distancias = D
                        
                        # Actualizar grafo en hilo principal
                        self._actualizar_ui_desde_hilo_principal(
                            self.app.pestanas_manager.dibujar_grafo, G
                        )
                        
                        # Actualizar estado con número de detecciones
                        self._actualizar_ui_desde_hilo_principal(
                            mostrar_mensaje_estado, self.app.estado, 
                            f"Detectadas {len(detecciones)} entidades en tiempo real", "info"
                        )
                else:
                    # Mostrar solo la imagen sin detecciones en hilo principal
                    self._actualizar_ui_desde_hilo_principal(
                        self._mostrar_imagen_simple, frame
                    )
                    
                sleep(0.03)  # ~30 FPS
                
            except Exception as e:
                print(f"Error en bucle de cámara: {e}")
                break

    def _mostrar_imagen_simple(self, frame):
        """Mostrar imagen simple sin detecciones - Ejecutado en hilo principal"""
        try:
            imagen_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            imagen_pil = Image.fromarray(imagen_rgb)
            imagen_tk = ImageTk.PhotoImage(imagen_pil.resize((640, 480)))
            
            self.app.pestanas_manager.lienzo_imagen.configure(image=imagen_tk)
            self.app.pestanas_manager.lienzo_imagen.image = imagen_tk
            self.app.marco_actual_con_dibujo = frame.copy()
        except Exception as e:
            print(f"Error mostrando imagen: {e}")