import tkinter as tk
from interfaz_grafica import AplicacionRelaciones

def principal():
    raiz = tk.Tk()
    app = AplicacionRelaciones(raiz)
    raiz.protocol("WM_DELETE_WINDOW", app.al_cerrar)
    raiz.mainloop()

if __name__ == "__main__":
    principal()