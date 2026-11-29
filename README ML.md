# Predicción de reingresos hospitalarios en pacientes con diabetes

> Proyecto final de Machine Learning · Bootcamp de Data Science e IA

Modelo de clasificación que estima, para cada paciente con diabetes que recibe el alta, la probabilidad de que vuelva al hospital **en menos de 30 días**. El objetivo no es adivinar quién reingresará, sino **ordenar a los pacientes por riesgo** para que el hospital priorice el seguimiento tras el alta.

**Resultado principal:** si el hospital hace seguimiento al 20 % de pacientes con más riesgo, detecta el **35 %** de los reingresos en menos de 30 días, con una precisión del **19 %** frente al 11 % de la población general (1,7 veces más).

## Índice
1. [Problema y objetivo de negocio](#1-problema-y-objetivo-de-negocio)
2. [Datos](#2-datos)
3. [Estructura del repositorio](#3-estructura-del-repositorio)
4. [Metodología](#4-metodología)
5. [Resultados](#5-resultados)
6. [Demo en Streamlit](#6-demo-en-streamlit)
7. [Cómo reproducir el proyecto](#7-cómo-reproducir-el-proyecto)
8. [Limitaciones y próximos pasos](#8-limitaciones-y-próximos-pasos)
9. [Autor](#9-autor)

---

## 1. Problema y objetivo de negocio
Alrededor de 1 de cada 9 pacientes con diabetes vuelve al hospital en menos de 30 días tras el alta. Esos reingresos son costosos y suelen indicar un seguimiento insuficiente. El hospital no puede hacer seguimiento intensivo a todos los pacientes, así que necesita saber **a quién vigilar primero**, de forma parecida a un triaje.

**Objetivos de negocio:**
- Detectar a los pacientes con más riesgo de reingreso.
- Priorizar el seguimiento tras el alta (llamadas o citas de control).
- Aprovechar mejor el tiempo del personal.

## 2. Datos
| | |
|---|---|
| **Fuente** | [Diabetes 130-US Hospitals for years 1999-2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI Machine Learning Repository) |
| **Archivos** | `diabetic_data.csv` e `IDS_mapping.csv` |
| **Registros originales** | 101.766 ingresos |
| **Muestra utilizada** | 3.000 ingresos (muestreo estratificado por la variable objetivo) |
| **Pacientes tras la limpieza** | 2.864 |
| **Variables finales** | 106 |
| **Train / Test** | 2.291 / 573 (80 % / 20 %) |

**Variable objetivo** (`readmitted_num`), con tres clases:

| Valor | Significado | Proporción aprox. |
|---|---|---|
| 0 | `NO`: no vuelve a ingresar | 54 % |
| 1 | `>30`: reingresa pasados 30 días | 35 % |
| 2 | `<30`: reingresa en menos de 30 días (la clase de interés) | 11 % |

## 3. Estructura del repositorio
```
.
├── data/
│   ├── raw/              # datos originales (diabetic_data.csv, IDS_mapping.csv)
│   ├── processed/        # datos tras la limpieza y el feature engineering
│   ├── train/            # train.csv
│   └── test/             # test.csv
├── notebooks/
│   ├── 01_Fuentes.ipynb
│   ├── 02_LimpiezaEDA.ipynb
│   └── 03_Entrenamiento_Evaluacion.ipynb
├── src/
│   ├── data_processing.py
│   ├── training.py
│   └── evaluation.py
├── models/
│   ├── trained_model_1.pkl ... trained_model_7.pkl   # mejor modelo de cada tipo (6 supervisados + KMeans)
│   ├── final_model.pkl                               # modelo final
│   └── columnas.pkl                                  # orden de las columnas que espera el modelo
├── app_streamlit/
│   ├── app.py
│   └── requirements.txt
├── docs/                 # presentaciones y memoria
└── README.md
```

## 4. Metodología

### 4.1 `01_Fuentes.ipynb` · Adquisición de datos
Carga del dataset original, revisión de su estructura y de la variable objetivo, y extracción de una muestra estratificada de 3.000 ingresos que conserva la proporción de las tres clases.

### 4.2 `02_LimpiezaEDA.ipynb` · Limpieza, feature engineering y EDA
- **Limpieza:** se eliminan los pacientes fallecidos o en cuidados paliativos (no pueden reingresar), los registros con género inválido, las columnas casi constantes y las que no aportan información. Se deja **un solo ingreso por paciente** para evitar que el mismo paciente aparezca en train y en test.
- **Datos faltantes:** se tratan como una categoría propia (`Desconocido`) en lugar de borrar filas.
- **Feature engineering:** la edad pasa a número (punto medio del tramo), se crea `visitas_previas` (suma de visitas ambulatorias, a urgencias e ingresos previos) y los diagnósticos se agrupan en grandes tipos de enfermedad.
- **Codificación:** las variables categóricas se convierten en columnas 0/1 (`get_dummies`).
- **Partición:** 80 % train y 20 % test, realizada antes del análisis exploratorio.
- **EDA:** distribuciones, relaciones entre variables y correlaciones con el reingreso.

### 4.3 `03_Entrenamiento_Evaluacion.ipynb` · Modelado y evaluación
Se usa **un único `Pipeline`** (escalado + clasificador) y **un único `GridSearchCV`** (5 folds, 118 combinaciones) con una rejilla por modelo. En cada rejilla cambian el clasificador y sus hiperparámetros (en regresión logística y SVM también el escalador).

| Modelo | Familia |
|---|---|
| Regresión logística | Lineal |
| Árbol de decisión | Árbol |
| Random Forest | Ensamblado (bagging) |
| Gradient Boosting | Ensamblado (boosting) |
| AdaBoost | Ensamblado (boosting) |
| SVM | Núcleo |
| KMeans (k = 3) | No supervisado: perfiles de pacientes |

**Decisiones metodológicas clave:**
- **Métrica de selección: AUC macro (`roc_auc_ovr`).** Solo el 11 % de los pacientes pertenece a la clase `<30`, así que la accuracy es engañosa: un modelo que predijera siempre `NO` acertaría el 54 %. El AUC mide si el modelo ordena bien a los pacientes, sin depender de un corte, y la versión macro da el mismo peso a las tres clases.
- **Probabilidad en lugar de clase.** Predecir la clase más probable casi nunca elige `<30` (recall 0 para esa clase). Por eso el modelo calcula la probabilidad de `<30`, se ordena a los pacientes de mayor a menor riesgo y se marca al **20 % de arriba**. El 20 % es una decisión del hospital según su capacidad de seguimiento.
- **Selección con validación, no con test.** El test solo se usa para comprobar que el modelo generaliza.
- **Intervalos de confianza** (bootstrap con 1.000 remuestreos) para no sobrestimar el resultado, dado que el test solo tiene 63 reingresos `<30`.
- **Interpretación** con importancia por permutación y perfiles de pacientes con KMeans.

## 5. Resultados

### Comparación de modelos (AUC macro)
| Modelo | Validación (CV) | Test |
|---|---|---|
| **Random Forest** | **0,637** | **0,646** |
| Gradient Boosting | 0,626 | 0,637 |
| AdaBoost | 0,624 | 0,626 |
| Regresión logística | 0,617 | 0,627 |
| Árbol de decisión | 0,608 | 0,609 |
| SVM | 0,607 | 0,608 |

Los cuatro primeros están muy próximos (la diferencia entre Random Forest y Gradient Boosting, 0,011, es menor que la desviación entre folds). El AUC de validación y el de test son parecidos, por lo que no hay sobreajuste relevante. El modelo final es el **Random Forest** (300 árboles, profundidad máxima 8, mínimo 10 muestras por hoja).

### Modelo final en test
| Métrica | Valor |
|---|---|
| AUC macro | 0,646 (IC 95 %: 0,61 a 0,69) |
| AUC de la clase `<30` | 0,585 (IC 95 %: 0,50 a 0,67) |
| PR-AUC de la clase `<30` | 0,184 (referencia al azar: 0,11) |
| Accuracy | 0,57 (predecir siempre `NO` daría 0,54) |

### Métrica de negocio: seguimiento al 20 % de mayor riesgo
Sobre los 573 pacientes del test (63 reingresos `<30`), se marca al 20 % con más probabilidad de reingreso (115 pacientes):

| | Valor |
|---|---|
| Reingresos detectados (recall) | **22 de 63 (35 %)** |
| Precisión entre los marcados | **19 %** (22 de 115), frente al 11 % general |
| Reingresos entre los no marcados | 9 % (41 de 458) |
| Mejora frente a marcar al azar | 1,7 veces |

### Variables más importantes
Importancia por permutación (caída del AUC al mezclar la variable): `visitas_previas` (0,032), `number_inpatient` (0,015), `number_diagnoses` (0,007), destino al alta (0,006) y `time_in_hospital` (0,004). El **historial hospitalario previo** concentra casi toda la señal. Es una **asociación, no una causa**: tener ingresos previos probablemente refleja un paciente más enfermo.

### Perfiles de pacientes (KMeans, k = 3)
Un grupo pequeño (162 pacientes, el 7 % de train) con mucho historial previo reingresa en `<30` un 19 %, frente a un 10-11 % en los otros dos grupos.

## 6. Demo en Streamlit
La aplicación carga `models/final_model.pkl` y permite introducir los datos de un paciente al alta. Devuelve la probabilidad de reingreso en menos de 30 días, un aviso de **riesgo alto** (está entre el 20 % de mayor riesgo) o **riesgo estándar**, y las probabilidades de las tres clases. Los datos que no se piden en el formulario toman el valor típico (mediana) de train.

```bash
# desde la raíz del proyecto
pip install -r app_streamlit/requirements.txt
python3 -m streamlit run app_streamlit/app.py
```
Se abre en `http://localhost:8501`.

## 7. Cómo reproducir el proyecto
1. Clonar el repositorio e instalar las dependencias (Python 3.10 o superior):
   ```bash
   pip install pandas numpy scikit-learn matplotlib seaborn streamlit jupyter
   ```
2. Colocar `diabetic_data.csv` e `IDS_mapping.csv` en `data/raw/`.
3. Ejecutar los notebooks **en orden**: `01_Fuentes` → `02_LimpiezaEDA` → `03_Entrenamiento_Evaluacion`. El último guarda los modelos en `models/`.
4. Lanzar la app (apartado 6).

Los modelos están guardados con `pickle`, así que conviene usar la misma versión de scikit-learn con la que se entrenaron.

## 8. Limitaciones y próximos pasos
**Limitaciones**
- Muestra pequeña: solo 63 reingresos `<30` en el test, por lo que los resultados son poco precisos (el intervalo del AUC de `<30` llega a rozar el 0,5).
- Datos de 1999 a 2008, de hospitales de EE. UU., sin datos sociales ni clínicos detallados.
- AUC modesto: el modelo sirve para **priorizar**, no para decidir caso a caso. De cada 5 pacientes marcados, 4 no reingresan.
- No se ha medido si el seguimiento evita realmente el reingreso, solo a quién conviene vigilar.
- Se debe vigilar el sesgo (edad, raza) y explicar cada puntuación a los profesionales.

**Próximos pasos**
- Entrenar con los ~100.000 ingresos originales en lugar de 3.000.
- Reentrenar con datos recientes y añadir variables clínicas y sociales.
- Probar el modelo en un piloto en un servicio del hospital.
- Estimar el ROI con datos reales: coste de un reingreso frente al coste de seguir al 20 % de pacientes.

## 9. Autor
Proyecto individual desarrollado para el módulo de Machine Learning del bootcamp de Data Science e IA.

**Autor:** _tu nombre_
