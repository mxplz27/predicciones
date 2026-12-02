import os
from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import joblib

# 1. CREAR UNA API
app = FastAPI(
    title="API prediccion de ventas",
    description="API que utiliza un modelo de Machine Learning",
    version="1.0"
)

# 2. CARGAR EL MODELO ENTRENADO
# Ruta absoluta para que funcione sin importar desde donde se ejecute uvicorn
RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_ventas.pkl")
modelo = joblib.load(RUTA_MODELO)
print("Modelo entrenado cargado correctamente")

# 3. DEFINIR LOS DATOS DE ENTRADA

class DatosEntrada(BaseModel):
    clientes: int

# 4. RUTA PRINCIPAL

@app.get("/")
def inicio():
    return {"mensaje": "API de prediccion funcionando"}

# 5. RUTA DE PREDICCION

@app.post("/predecir")
def predecir(datos: DatosEntrada):
    # El nombre de la columna debe ser igual al usado en el entrenamiento ("Clientes")
    entrada = pd.DataFrame({"Clientes": [datos.clientes]})
    prediccion = modelo.predict(entrada)[0]

    return {
        "clientes": datos.clientes,
        "ventas_estimadas": round(float(prediccion), 2)
    }
