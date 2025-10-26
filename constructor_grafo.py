import math
import numpy as np
import networkx as nx

class ConstructorGrafo:
    def __init__(self, detecciones, forma_imagen):
        self.detecciones = detecciones
        self.forma_imagen = forma_imagen
        self.n = len(detecciones)
        self.centros = [d['centro'] for d in detecciones]
        self.etiquetas = [d['etiqueta'] for d in detecciones]

    def matriz_distancias(self):
        n = self.n
        D = np.zeros((n, n), dtype=float)
        for i in range(n):
            for j in range(n):
                if i == j:
                    D[i, j] = 0.0
                else:
                    (x1, y1) = self.centros[i]
                    (x2, y2) = self.centros[j]
                    D[i, j] = math.hypot(x1 - x2, y1 - y2)
        return D

    def matriz_adyacencia(self, umbral_pixeles):
        D = self.matriz_distancias()
        A = (D <= umbral_pixeles).astype(int)
        np.fill_diagonal(A, 0)
        return A

    def construir_grafo(self, adyacencia):
        G = nx.from_numpy_array(adyacencia)
        for i in range(self.n):
            G.nodes[i]['etiqueta'] = self.etiquetas[i]
            G.nodes[i]['centro'] = self.centros[i]
            G.nodes[i]['nombre'] = f"{i}:{self.etiquetas[i]}"
        return G

    def calcular_centralidades(self, G):
        """Calcular centralidades con manejo de errores"""
        grado = dict(G.degree())
        
        # Calcular centralidad de autovector con manejo robusto
        try:
            if len(G) > 0:
                autovector = nx.eigenvector_centrality_numpy(G, max_iter=1000, tol=1e-6)
            else:
                autovector = {n: 0.0 for n in G}
        except (nx.NetworkXError, ValueError, Exception) as e:
            # Fallback a centralidad de grado si falla la de autovector
            print(f"Advertencia: No se pudo calcular centralidad de autovector: {e}")
            autovector = {n: float(grado.get(n, 0)) for n in G}
        
        return grado, autovector