# 📊 Telecom X – Predicción de Evasión de Clientes (Churn Prediction)

## 📌 Descripción del Proyecto

Este proyecto desarrolla un **pipeline completo de Machine Learning** orientado a predecir la evasión de clientes (*churn*) en una empresa ficticia de telecomunicaciones llamada **Telecom X**.

El objetivo es **identificar patrones asociados a la cancelación del servicio** y construir modelos predictivos capaces de anticipar qué clientes presentan mayor probabilidad de abandonar la compañía, permitiendo implementar **estrategias de retención basadas en datos**.

El proyecto fue desarrollado en el contexto del **Challenge de Ciencia de Datos de Alura LATAM**, incorporando prácticas adicionales propias de un flujo profesional de **Data Science**.

---

# 🎯 Objetivos

* Analizar los factores asociados a la evasión de clientes.
* Construir modelos de **Machine Learning supervisado** para predecir churn.
* Evaluar el desempeño de diferentes algoritmos.
* Identificar **variables críticas que influyen en la cancelación del servicio**.
* Generar recomendaciones estratégicas basadas en evidencia.

---

# 🧠 Metodología

El pipeline implementado sigue las etapas estándar de un proyecto de **Machine Learning aplicado**.

## 1️⃣ Extracción y limpieza de datos

Se carga el dataset previamente depurado (`TelecomX_Data_Limpio.csv`) y se eliminan variables que no aportan valor predictivo, como identificadores únicos.

## 2️⃣ Análisis exploratorio dirigido

Se generan visualizaciones que permiten comprender relaciones relevantes entre variables:

* Matriz de correlación de variables numéricas
* Distribución de **tenure vs churn**
* Distribución de **gasto total vs churn**

Esto permite detectar patrones preliminares de fuga.

## 3️⃣ Preprocesamiento de datos

Incluye las siguientes transformaciones:

* **One-Hot Encoding** para variables categóricas
* **División Train/Test estratificada** para mantener proporciones reales de churn
* **Balanceo de clases mediante SMOTE**, aplicado exclusivamente al conjunto de entrenamiento
* **Estandarización de variables numéricas** mediante `StandardScaler`

Este paso prepara los datos para el entrenamiento de los modelos.

## 4️⃣ Entrenamiento de modelos

Se entrenaron dos algoritmos principales:

### Regresión Logística

Modelo lineal utilizado como **baseline interpretable**, especialmente sensible a la escala de variables.

### Random Forest (Optimizado)

Modelo basado en **ensamble de árboles de decisión**, optimizado mediante **GridSearchCV** para reducir overfitting y mejorar capacidad predictiva.

---

# 📈 Evaluación de Modelos

El rendimiento de los modelos se evaluó mediante múltiples métricas de clasificación:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC
* Precision-Recall Curve

También se generaron:

* **Matrices de confusión**
* **Curvas ROC**
* **Curvas Precision-Recall**

Esto permite analizar el comportamiento del modelo frente a **falsos positivos y falsos negativos**, un aspecto clave en problemas de churn.

---

# 🔎 Importancia de Variables

Para comprender qué factores influyen en la evasión de clientes, se analizaron:

* Magnitud de coeficientes en **Regresión Logística**
* Importancia de variables en **Random Forest (Gini Importance)**

Esto permite identificar **predictores críticos del abandono del servicio**.

---

# 📊 Principales Hallazgos

Los modelos identificaron factores relevantes asociados a la cancelación del servicio:

### 1️⃣ Antigüedad del cliente (*Tenure*)

Clientes con menor tiempo en la empresa presentan mayor probabilidad de abandono.

**Interpretación:** existe una ventana crítica durante los primeros meses del contrato.

---

### 2️⃣ Tipo de contrato

Los contratos **mensuales** presentan mayor riesgo de evasión.

**Interpretación:** los contratos de corto plazo facilitan la cancelación.

---

### 3️⃣ Servicios asociados

Algunos servicios premium, como **fibra óptica**, aparecen asociados a mayor churn.

**Interpretación:** podría existir una brecha entre **precio percibido y calidad del servicio**.

---

# 🧩 Recomendaciones Estratégicas

A partir de los resultados del modelo se sugieren las siguientes acciones:

**Programa de onboarding reforzado**

* Implementar estrategias de fidelización durante los primeros meses.

**Incentivos a contratos de largo plazo**

* Ofrecer descuentos o beneficios por compromisos anuales o bianuales.

**Evaluación de calidad en servicios premium**

* Analizar percepción del cliente en planes de mayor costo.

---

# 🛠 Tecnologías Utilizadas

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-learn
* Imbalanced-learn (SMOTE)
* Joblib

---

# 📂 Estructura del Proyecto

```
telecom-churn-analysis
│
├── telecom_pipeline.py
├── TelecomX_Data_Limpio.csv
├── modelo_rl_churn.pkl
├── scaler_telecomx.pkl
└── README.md
```

---

# 💾 Exportación del Modelo

El pipeline exporta los componentes necesarios para despliegue:

* **modelo_rl_churn.pkl** → modelo de predicción entrenado
* **scaler_telecomx.pkl** → escalador utilizado en preprocesamiento

Esto permite evaluar **nuevos clientes en producción**.

---

# 🚀 Posibles Mejoras Futuras

* Incorporar modelos de **Gradient Boosting (XGBoost o LightGBM)**.
* Implementar **SHAP** para interpretabilidad avanzada del modelo.
* Construir un **pipeline completo con `sklearn.pipeline`**.
* Desarrollar un **dashboard interactivo de riesgo de churn**.

---

# 📎 Conclusión

Este proyecto demuestra cómo un enfoque de **Ciencia de Datos aplicada** permite transformar datos operacionales en **herramientas predictivas para la toma de decisiones estratégicas**.

El modelo desarrollado permite **identificar clientes con alto riesgo de cancelación**, habilitando intervenciones tempranas que pueden mejorar significativamente la **retención y el valor del cliente a largo plazo**.
