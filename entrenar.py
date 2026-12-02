import os
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# Ruta absoluta del modelo (junto a este archivo)
RUTA_MODELO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "modelo_ventas.pkl")

# 1. DATOS DE ENTRENAMIENTO

datos = {
    "Clientes": [2, 4, 6, 8, 10],
    "ventas": [100000, 150000, 200000, 250000, 300000]
}

df = pd.DataFrame(datos)
print(df)

# Identificacion
x = df[["Clientes"]]  # Dato de entrada
y = df["ventas"]      # Variable a predecir

modelo = LinearRegression()
modelo.fit(x, y)  # Entrenar modelo

print("Pendiente:", modelo.coef_[0])
print("Intercepto:", modelo.intercept_)

# Asignar valor a predecir
nuevo_dato = pd.DataFrame({
    "Clientes": [12]
})

prediccion = modelo.predict(nuevo_dato)
print("Ventas estimadas:", prediccion[0])

# MODELO ENTRENADO (se guarda antes de mostrar la grafica)
joblib.dump(modelo, RUTA_MODELO)
print("\nModelo guardado como modelo_ventas.pkl")

# GRAFICA
plt.scatter(
    x["Clientes"],
    y,
    label="Ventas reales"
)

plt.plot(
    x["Clientes"],
    modelo.predict(x),
    color="red",
    label="Línea de regresión"
)

plt.xlabel("Cantidad de clientes")
plt.ylabel("Ventas")
plt.title("Regresión lineal: ventas")
plt.legend()
plt.grid()
plt.show()
