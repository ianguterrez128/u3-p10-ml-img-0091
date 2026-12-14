# ==========================================================
# UIII Act 10 - Aprendizaje Semisupervisado
# Deteccion de fuga de datos internos
# Nombre: Ian Gutierrez
# NC: 0091
# Ejercicio 25
# ==========================================================

import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler

print("==========================================")
print(" DETECCION DE FUGA DE DATOS INTERNOS")
print(" APRENDIZAJE SEMISUPERVISADO - NC 0091")
print("==========================================")

# 1. Crear los datos
datos_exfiltracion = {
    "Empleado_ID": [f"EMP-{i:03d}" for i in range(1, 13)],
    "MB_Subidos_Nube_Dia": [
        45, 60, 8500, 9200, 50, 40,
        55, 65, 8800, 9500, 8100, 9000
    ],
    "Accesos_Fuera_Horario": [
        0, 1, 14, 18, 0, 0,
        1, 0, 15, 20, 12, 16
    ],
    "Etiqueta": [
        0, 0, 1, 1, -1, -1,
        -1, -1, -1, -1, -1, -1
    ]
}

df = pd.DataFrame(datos_exfiltracion)

# 2. Guardar los datos en CSV
df.to_csv(
    "datos-0091/transacciones-0091.csv",
    index=False
)

print("\n1. DATOS ORIGINALES")
print(df.to_string(index=False))

# 3. Preparar las variables
X = df[
    ["MB_Subidos_Nube_Dia", "Accesos_Fuera_Horario"]
]

y = df["Etiqueta"].values

# 4. Normalizar los datos
escalador = StandardScaler()
X_escalado = escalador.fit_transform(X)

# 5. Crear el modelo base
modelo_base = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# 6. Crear el modelo semisupervisado
modelo = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.75,
    max_iter=10
)

# 7. Entrenar el modelo
modelo.fit(X_escalado, y)

print("\n2. ENTRENAMIENTO DEL MODELO")
print("Modelo: SelfTrainingClassifier")
print("Entrenamiento terminado.")

# 8. Obtener las predicciones
predicciones = modelo.predict(X_escalado)

# 9. Mostrar los resultados
df["Prediccion"] = predicciones

df["Resultado"] = df["Prediccion"].map({
    0: "Normal",
    1: "Posible fuga de datos"
})

print("\n3. RESULTADOS DE CLASIFICACION")
print(df.to_string(index=False))

# 10. Mostrar los empleados sin etiqueta original
print("\n4. EMPLEADOS CLASIFICADOS AUTOMATICAMENTE")

sin_etiqueta = df[df["Etiqueta"] == -1]

print(
    sin_etiqueta[
        ["Empleado_ID", "Prediccion", "Resultado"]
    ].to_string(index=False)
)

# 11. Guardar los resultados
df.to_csv(
    "datos-0091/resultados-0091.csv",
    index=False
)

print("\n==========================================")
print("PROCESO TERMINADO CORRECTAMENTE")
print("Archivos guardados en datos-0091")
print("programa realizado por Ian gutierrez NC = 0091")
print("==========================================")