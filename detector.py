import cv2

try:
    from ultralytics import YOLO
except Exception as e:
    YOLO = None
    print("No pudo importarse ultralytics.YOLO:", e)

# Diccionario de traducción al español
TRADUCCIONES_ES = {
    'person': 'persona',
    'bicycle': 'bicicleta', 
    'car': 'coche',
    'motorcycle': 'motocicleta',
    'airplane': 'avión',
    'bus': 'autobús',
    'train': 'tren',
    'truck': 'camión',
    'boat': 'bote',
    'traffic light': 'semáforo',
    'fire hydrant': 'hidrante',
    'stop sign': 'señal de stop',
    'parking meter': 'parquímetro',
    'bench': 'banco',
    'bird': 'pájaro',
    'cat': 'gato',
    'dog': 'perro',
    'horse': 'caballo',
    'sheep': 'oveja',
    'cow': 'vaca',
    'elephant': 'elefante',
    'bear': 'oso',
    'zebra': 'cebra',
    'giraffe': 'jirafa',
    'backpack': 'mochila',
    'umbrella': 'paraguas',
    'handbag': 'bolso',
    'tie': 'corbata',
    'suitcase': 'maleta',
    'frisbee': 'frisbee',
    'skis': 'esquís',
    'snowboard': 'tabla de snowboard',
    'sports ball': 'pelota deportiva',
    'kite': 'cometa',
    'baseball bat': 'bate de béisbol',
    'baseball glove': 'guante de béisbol',
    'skateboard': 'patineta',
    'surfboard': 'tabla de surf',
    'tennis racket': 'raqueta de tenis',
    'bottle': 'botella',
    'wine glass': 'copa de vino',
    'cup': 'taza',
    'fork': 'tenedor',
    'knife': 'cuchillo',
    'spoon': 'cuchara',
    'bowl': 'bol',
    'banana': 'plátano',
    'apple': 'manzana',
    'sandwich': 'sándwich',
    'orange': 'naranja',
    'broccoli': 'brócoli',
    'carrot': 'zanahoria',
    'hot dog': 'perrito caliente',
    'pizza': 'pizza',
    'donut': 'dona',
    'cake': 'pastel',
    'chair': 'silla',
    'couch': 'sofá',
    'potted plant': 'planta en maceta',
    'bed': 'cama',
    'dining table': 'mesa de comedor',
    'toilet': 'inodoro',
    'tv': 'televisor',
    'laptop': 'portátil',
    'mouse': 'ratón',
    'remote': 'control remoto',
    'keyboard': 'teclado',
    'cell phone': 'teléfono móvil',
    'microwave': 'microondas',
    'oven': 'horno',
    'toaster': 'tostadora',
    'sink': 'fregadero',
    'refrigerator': 'refrigerador',
    'book': 'libro',
    'clock': 'reloj',
    'vase': 'florero',
    'scissors': 'tijeras',
    'teddy bear': 'oso de peluche',
    'hair drier': 'secador de pelo',
    'toothbrush': 'cepillo de dientes'
}

class Detector:
    def __init__(self, ruta_modelo='yolov8n.pt', umbral_confianza=0.25):
        if YOLO is None:
            raise ImportError("La librería 'ultralytics' no está disponible. Instala con: pip install ultralytics")
        self.modelo = YOLO(ruta_modelo)
        self.umbral_confianza = umbral_confianza

    def _traducir_etiqueta(self, etiqueta_ingles):
        """Traducir etiqueta del inglés al español"""
        return TRADUCCIONES_ES.get(etiqueta_ingles.lower(), etiqueta_ingles)

    def detectar_imagen(self, imagen_bgr):
        """
        imagen_bgr: imagen en formato OpenCV BGR (numpy array)
        Retorna lista de detecciones:
        [ {'etiqueta': 'persona', 'confianza':0.89, 'caja':[x1,y1,x2,y2], 'centro':(cx,cy)} , ... ]
        """
        imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
        resultados = self.modelo.predict(source=imagen_rgb, conf=self.umbral_confianza, verbose=False)
        detecciones = []
        r = resultados[0]
        cajas = getattr(r, 'boxes', None)
        if cajas is None:
            return detecciones

        for caja in cajas:
            try:
                confianza = float(caja.conf.cpu().numpy())
                indice_clase = int(caja.cls.cpu().numpy())
                coordenadas = caja.xyxy.cpu().numpy().reshape(-1).tolist()
            except Exception:
                continue

            etiqueta_ingles = self.modelo.names.get(indice_clase, str(indice_clase))
            etiqueta_espanol = self._traducir_etiqueta(etiqueta_ingles)
            x1, y1, x2, y2 = [int(round(x)) for x in coordenadas]
            cx = int(round((x1 + x2) / 2))
            cy = int(round((y1 + y2) / 2))

            detecciones.append({
                'etiqueta': etiqueta_espanol,
                'confianza': confianza,
                'caja': [x1, y1, x2, y2],
                'centro': (cx, cy)
            })

        return detecciones


# ======================================================
# 🔥 FUNCIÓN NUEVA PARA DIBUJAR ETIQUETAS SIN SUPERPOSICIÓN
# ======================================================

def dibujar_etiqueta(img, x1, y1, x2, y2, clase, conf):
    texto = f"{clase} ({conf*100:.1f}%)"
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    grosor = 2

    # Tamaño del texto
    (w, h), _ = cv2.getTextSize(texto, font, font_scale, grosor)

    tx = x1
    ty = y1 - 8

    # Si se sale arriba, mover abajo
    if ty - h < 0:
        ty = y2 + h + 10

    # Fondo negro detrás del texto
    cv2.rectangle(
        img,
        (tx - 2, ty - h - 4),
        (tx + w + 4, ty + 4),
        (0, 0, 0),
        -1
    )

    # Texto blanco
    cv2.putText(
        img,
        texto,
        (tx, ty),
        font,
        font_scale,
        (255, 255, 255),
        grosor
    )
