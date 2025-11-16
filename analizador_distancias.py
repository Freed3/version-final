import re
import numpy as np
from typing import List, Dict, Tuple

class AnalizadorDistancias:
    def __init__(self, tolerancia=1.5):
        self.tolerancia = tolerancia
        self.mediciones = []
        self.relacion_referencia = None
        self.objetos_detectados = []
    
    def extraer_mediciones_automaticas(self, texto: str) -> List[Tuple[int, float]]:
        """Extrae automáticamente todas las mediciones del texto"""
        print("🔍 Extrayendo mediciones automáticamente...")
        
        # Extraer objetos detectados
        self._extraer_objetos(texto)
        
        # Extraer mediciones de diferentes formatos
        mediciones_encontradas = []
        
        # Formato: "XXXpx | Y.Ycm"
        patron_basico = r'(\d+)px\s*\|\s*(\d+\.?\d*)cm'
        coincidencias = re.findall(patron_basico, texto)
        for px, cm in coincidencias:
            self._agregar_medicion_sin_duplicados(int(px), float(cm))
            mediciones_encontradas.append((int(px), float(cm)))
        
        # Formato de tabla
        patron_tabla = r'(\d+)px\s*\|\s*(\d+\.?\d*)cm'
        coincidencias_tabla = re.findall(patron_tabla, texto)
        for px, cm in coincidencias_tabla:
            self._agregar_medicion_sin_duplicados(int(px), float(cm))
            mediciones_encontradas.append((int(px), float(cm)))
        
        print(f"✅ Se encontraron {len(mediciones_encontradas)} mediciones")
        return mediciones_encontradas
    
    def _extraer_objetos(self, texto: str):
        """Extrae objetos detectados con sus porcentajes"""
        patron_objetos = r'(\d+:)?\s*(\w+)\s+(\d+)%'
        coincidencias = re.findall(patron_objetos, texto)
        
        for _, objeto, porcentaje in coincidencias:
            self.objetos_detectados.append({
                'objeto': objeto,
                'confianza': int(porcentaje)
            })
    
    def _agregar_medicion_sin_duplicados(self, pixeles: int, centimetros: float):
        """Agrega medición evitando duplicados"""
        # Verificar si ya existe
        for med in self.mediciones:
            if med['px'] == pixeles and med['cm'] == centimetros:
                return
        
        # Agregar nueva medición
        relacion = pixeles / centimetros
        self.mediciones.append({
            'px': pixeles,
            'cm': centimetros, 
            'relacion': relacion,
            'confiable': None,
            'diferencia': 0
        })
    
    def analizar_consistencia(self) -> Dict:
        """Analiza la consistencia de las mediciones encontradas"""
        if not self.mediciones:
            return {"error": "No hay mediciones para analizar"}
        
        # Agrupar relaciones similares
        relaciones = [m['relacion'] for m in self.mediciones]
        grupos = self._agrupar_relaciones(relaciones)
        
        # Encontrar grupo más confiable
        if grupos:
            grupo_mas_grande = max(grupos, key=len)
            self.relacion_referencia = np.mean(grupo_mas_grande)
        else:
            self.relacion_referencia = np.mean(relaciones)
        
        # Evaluar cada medición
        for medicion in self.mediciones:
            diferencia = abs(medicion['relacion'] - self.relacion_referencia)
            medicion['diferencia'] = diferencia
            medicion['confiable'] = diferencia <= self.tolerancia
        
        return self._generar_resultado()
    
    def _agrupar_relaciones(self, relaciones: List[float]) -> List[List[float]]:
        """Agrupa relaciones similares dentro de la tolerancia"""
        grupos = []
        for rel in relaciones:
            encontrado = False
            for grupo in grupos:
                if abs(grupo[0] - rel) <= self.tolerancia:
                    grupo.append(rel)
                    encontrado = True
                    break
            if not encontrado:
                grupos.append([rel])
        return grupos
    
    def _generar_resultado(self) -> Dict:
        """Genera resultado del análisis"""
        mediciones_confiables = [m for m in self.mediciones if m['confiable']]
        
        return {
            'total_mediciones': len(self.mediciones),
            'mediciones_confiables': len(mediciones_confiables),
            'relacion_referencia': round(self.relacion_referencia, 2),
            'objetos_detectados': self.objetos_detectados,
            'detalles_mediciones': [
                {
                    'px': m['px'],
                    'cm': m['cm'], 
                    'relacion': round(m['relacion'], 2),
                    'confiable': m['confiable'],
                    'diferencia': round(m['diferencia'], 2)
                }
                for m in self.mediciones
            ]
        }
    
    def convertir_distancia(self, pixeles: int) -> float:
        """Convierte píxeles a centímetros usando la relación de referencia"""
        if self.relacion_referencia is None:
            raise ValueError("Primero debe ejecutar analizar_consistencia()")
        return round(pixeles / self.relacion_referencia, 1)
    
    def analizar_imagen_completa(self, texto_imagen: str) -> Dict:
        """Análisis completo automático"""
        # Extraer mediciones
        self.extraer_mediciones_automaticas(texto_imagen)
        
        # Analizar consistencia
        resultado = self.analizar_consistencia()
        
        # Agregar conversiones útiles
        if self.relacion_referencia:
            resultado['conversiones_utiles'] = {
                '100px': self.convertir_distancia(100),
                '200px': self.convertir_distancia(200),
                '500px': self.convertir_distancia(500)
            }
        
        return resultado


# Función de uso rápido
def analizar_distancias_rapido(texto_imagen: str) -> Dict:
    """Función rápida para análisis directo"""
    analizador = AnalizadorDistancias()
    return analizador.analizar_imagen_completa(texto_imagen)