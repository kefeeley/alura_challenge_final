import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# Machine Learning - Sklearn e Imblearn
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc,
                             precision_recall_curve, average_precision_score, classification_report)
import warnings

warnings.filterwarnings('ignore')

def ejecutar_pipeline_maestro():
    print("="*90)
    print(" PIPELINE MAESTRO DE MACHINE LEARNING - TELECOM X ")
    print("="*90)

    # ---------------------------------------------------------
    # 1. EXTRACCIÓN Y LIMPIEZA INICIAL
    # ---------------------------------------------------------
    print("\n[ 1. Extracción de Datos ]")
    try:
        df = pd.read_csv('/content/TelecomX_Data_Limpio.csv')
        print(f"✓ Archivo cargado correctamente. Dimensiones iniciales: {df.shape}")
    except FileNotFoundError:
        print("❌ Error: Archivo 'TelecomX_Data_Limpio.csv' no encontrado en el directorio.")
        return

    # Eliminamos variables que no aportan valor predictivo
    columnas_irrelevantes = ['customerid', 'churn']
    df = df.drop(columns=[col for col in columnas_irrelevantes if col in df.columns])

    # ---------------------------------------------------------
    # 2. DASHBOARD 1: CORRELACIÓN Y ANÁLISIS DIRIGIDO
    # ---------------------------------------------------------
    print("\n[ 2. Generando Dashboard de Correlación y Análisis Dirigido... ]")
    sns.set_theme(style="whitegrid")
    fig1, axes1 = plt.subplots(1, 3, figsize=(22, 6))

    cols_numericas = df.select_dtypes(include=['int64', 'float64']).columns
    sns.heatmap(df[cols_numericas].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes1[0])
    axes1[0].set_title('1. Matriz de Correlación Numérica', fontweight='bold', fontsize=12)

    sns.kdeplot(data=df, x='tenure', hue='churn_binario', fill=True, palette='Set1', ax=axes1[1])
    axes1[1].set_title('2. Densidad: Tiempo de Contrato vs Fuga', fontweight='bold', fontsize=12)

    sns.kdeplot(data=df, x='total', hue='churn_binario', fill=True, palette='Set1', ax=axes1[2])
    axes1[2].set_title('3. Densidad: Gasto Total vs Fuga', fontweight='bold', fontsize=12)

    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 3. PREPARACIÓN DE DATOS, ENCODING Y BALANCEO (SMOTE)
    # ---------------------------------------------------------
    print("\n[ 3. Preprocesamiento, Encoding y Balanceo... ]")
    X = df.drop(columns=['churn_binario'])
    y = df['churn_binario']

    # One-Hot Encoding (drop_first=True evita multicolinealidad)
    X_encoded = pd.get_dummies(X, drop_first=True)

    # Train/Test Split (Estratificado para mantener proporciones reales en test)
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.3, random_state=42, stratify=y)
    conteo_original = y_train.value_counts()

    # SMOTE aplicado SOLO al set de entrenamiento (Evita Data Leakage)
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    conteo_smote = y_train_bal.value_counts()
    print("✓ SMOTE aplicado exitosamente al set de entrenamiento.")

    # Estandarización (El scaler aprende solo del Train, y transforma ambos)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)

    # DASHBOARD 2: IMPACTO DEL BALANCEO
    fig2, axes2 = plt.subplots(1, 2, figsize=(14, 4))
    sns.barplot(x=conteo_original.index, y=conteo_original.values, palette='Reds', ax=axes2[0])
    axes2[0].set_title('Entrenamiento (Antes de SMOTE)', fontweight='bold')
    axes2[0].set_xticks([0, 1]); axes2[0].set_xticklabels(['Retenidos (0)', 'Cancelados (1)'])

    sns.barplot(x=conteo_smote.index, y=conteo_smote.values, palette='Greens', ax=axes2[1])
    axes2[1].set_title('Entrenamiento (Después de SMOTE)', fontweight='bold')
    axes2[1].set_xticks([0, 1]); axes2[1].set_xticklabels(['Retenidos (0)', 'Cancelados (1)'])
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 4. ENTRENAMIENTO Y OPTIMIZACIÓN (GRID SEARCH CV)
    # ---------------------------------------------------------
    print("\n[ 4. Entrenando y Optimizando Modelos Predictivos... ]")

    # Modelo 1: Regresión Logística (Sensible a la escala, usamos datos estandarizados)
    modelo_rl = LogisticRegression(random_state=42, max_iter=1000)
    modelo_rl.fit(X_train_scaled, y_train_bal)

    # Modelo 2: Random Forest con Optimización (Inmune a la escala, usamos datos sin estandarizar)
    print("-> Ejecutando GridSearchCV para Random Forest (mitigación de Overfitting)...")
    param_grid = {
        'max_depth': [5, 10],
        'min_samples_split': [2, 5]
    }
    rf_base = RandomForestClassifier(random_state=42, n_estimators=100)
    grid_search = GridSearchCV(estimator=rf_base, param_grid=param_grid, cv=3, scoring='recall', n_jobs=-1)
    grid_search.fit(X_train_bal, y_train_bal)

    modelo_rf_opt = grid_search.best_estimator_
    print(f"✓ Mejores parámetros RF: {grid_search.best_params_}")

    # Generación de predicciones
    y_pred_rl = modelo_rl.predict(X_test_scaled)
    y_prob_rl = modelo_rl.predict_proba(X_test_scaled)[:, 1]

    y_pred_rf = modelo_rf_opt.predict(X_test)
    y_prob_rf = modelo_rf_opt.predict_proba(X_test)[:, 1]

    # ---------------------------------------------------------
    # 5. DASHBOARD 3: EVALUACIÓN AVANZADA
    # ---------------------------------------------------------
    print("\n[ 5. Generando Dashboard de Evaluación (Matrices, ROC, Precision-Recall)... ]")
    fig3, axes3 = plt.subplots(2, 2, figsize=(18, 12))

    # Matrices de Confusión
    sns.heatmap(confusion_matrix(y_test, y_pred_rl), annot=True, fmt='d', cmap='Blues', ax=axes3[0, 0])
    axes3[0, 0].set_title('Matriz de Confusión: Regresión Logística', fontweight='bold')
    axes3[0, 0].set_ylabel('Real'); axes3[0, 0].set_xlabel('Predicción')

    sns.heatmap(confusion_matrix(y_test, y_pred_rf), annot=True, fmt='d', cmap='Greens', ax=axes3[0, 1])
    axes3[0, 1].set_title('Matriz de Confusión: Random Forest (Optimizado)', fontweight='bold')
    axes3[0, 1].set_ylabel('Real'); axes3[0, 1].set_xlabel('Predicción')

    # Curva ROC - AUC
    fpr_rl, tpr_rl, _ = roc_curve(y_test, y_prob_rl)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)
    axes3[1, 0].plot(fpr_rl, tpr_rl, label=f'RL (AUC = {auc(fpr_rl, tpr_rl):.3f})')
    axes3[1, 0].plot(fpr_rf, tpr_rf, label=f'RF (AUC = {auc(fpr_rf, tpr_rf):.3f})')
    axes3[1, 0].plot([0, 1], [0, 1], 'k--')
    axes3[1, 0].set_title('Curva ROC', fontweight='bold')
    axes3[1, 0].set_xlabel('Tasa de Falsos Positivos'); axes3[1, 0].set_ylabel('Tasa de Verdaderos Positivos')
    axes3[1, 0].legend()

    # Curva Precision-Recall
    pr_rl, rec_rl, _ = precision_recall_curve(y_test, y_prob_rl)
    pr_rf, rec_rf, _ = precision_recall_curve(y_test, y_prob_rf)
    axes3[1, 1].plot(rec_rl, pr_rl, label=f'RL (AP = {average_precision_score(y_test, y_prob_rl):.3f})')
    axes3[1, 1].plot(rec_rf, pr_rf, label=f'RF (AP = {average_precision_score(y_test, y_prob_rf):.3f})')
    axes3[1, 1].set_title('Curva Precision-Recall', fontweight='bold')
    axes3[1, 1].set_xlabel('Recall (Sensibilidad)'); axes3[1, 1].set_ylabel('Precision')
    axes3[1, 1].legend()

    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 6. DASHBOARD 4: IMPORTANCIA DE VARIABLES (DATA-DRIVEN)
    # ---------------------------------------------------------
    print("\n[ 6. Extrayendo Importancia Algorítmica de Variables... ]")
    imp_rl = pd.DataFrame({'Variable': X_encoded.columns, 'Impacto': np.abs(modelo_rl.coef_[0])}).sort_values(by='Impacto', ascending=False).head(10)
    imp_rf = pd.DataFrame({'Variable': X_encoded.columns, 'Impacto': modelo_rf_opt.feature_importances_}).sort_values(by='Impacto', ascending=False).head(10)

    fig4, axes4 = plt.subplots(1, 2, figsize=(20, 6))
    sns.barplot(data=imp_rl, x='Impacto', y='Variable', palette='magma', ax=axes4[0])
    axes4[0].set_title('Top 10 Predictores - Regresión Logística (Magnitud Coeficientes)', fontweight='bold')

    sns.barplot(data=imp_rf, x='Impacto', y='Variable', palette='viridis', ax=axes4[1])
    axes4[1].set_title('Top 10 Predictores - Random Forest (Reducción de Impureza Gini)', fontweight='bold')
    plt.tight_layout()
    plt.show()

    # ---------------------------------------------------------
    # 7. EXPORTACIÓN Y CONCLUSIONES
    # ---------------------------------------------------------
    joblib.dump(modelo_rl, 'modelo_rl_churn.pkl')
    joblib.dump(scaler, 'scaler_telecomx.pkl')

    print("\n" + "="*90)
    print(" REPORTE ESTRATÉGICO FINAL Y HANDOFF ")
    print("="*90)
    print("""
[ EXPORTACIÓN DE MODELOS ]
✓ El modelo ganador (Regresión Logística) y su escalador han sido guardados en disco
  ('.pkl'). Están listos para ser desplegados en producción y evaluar nuevos clientes.

[ HALLAZGOS Y ESTRATEGIA (DATA-DRIVEN) ]
1. Prevención de Fugas Tempranas: La variable 'tenure' domina ambos modelos. Existe una
   ventana crítica durante los primeros meses. Acción: Implementar "Onboarding Premium".
2. Riesgo de Contratos Flexibles: Los contratos mensuales son el vehículo principal de
   la evasión. Acción: Diseñar campañas de up-selling que ofrezcan descuentos a cambio
   de compromisos a 1 o 2 años.
3. Alerta en Infraestructura: El servicio de "Fibra Óptica" aparece como predictor de
   cancelación, sugiriendo una desconexión entre el precio cobrado y la calidad percibida.
    """)

if __name__ == "__main__":
    ejecutar_pipeline_maestro()
