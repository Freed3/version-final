import tkinter as tk
from interfaz_grafica import AplicacionRelaciones
from analizador_distancias import AnalizadorDistancias

def principal():
    raiz = tk.Tk()
    app = AplicacionRelaciones(raiz)
    
    
    app.analizador_distancias = AnalizadorDistancias()
    
    raiz.protocol("WM_DELETE_WINDOW", app.al_cerrar)
    raiz.mainloop()

if __name__ == "__main__":
    principal()