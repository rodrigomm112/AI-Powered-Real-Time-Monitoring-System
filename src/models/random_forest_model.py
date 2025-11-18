"""
Modelo Random Forest para predicción de sobrecarga del sistema.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
import joblib
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns


class RandomForestOverloadPredictor:
    """
    Predictor de sobrecarga usando Random Forest Classifier.

    Características:
    - Clasificación binaria (normal/sobrecarga)
    - Optimización de hiperparámetros con GridSearch
    - Análisis de importancia de características
    - Métricas de evaluación completas
    """

    def __init__(self, n_estimators=100, max_depth=None, random_state=42):
        """
        Inicializa el modelo Random Forest.

        Args:
            n_estimators (int): Número de árboles
            max_depth (int): Profundidad máxima de los árboles
            random_state (int): Semilla aleatoria
        """
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
            n_jobs=-1,  # Usar todos los cores
            class_weight='balanced'  # Manejar desbalance de clases
        )

        self.feature_names = None
        self.feature_importances = None
        self.is_trained = False
        self.metrics = {}

    def train(self, X, y, test_size=0.2, random_state=42):
        """
        Entrena el modelo con los datos proporcionados.

        Args:
            X (np.array or pd.DataFrame): Características
            y (np.array or pd.Series): Etiquetas
            test_size (float): Proporción de datos para test
            random_state (int): Semilla aleatoria

        Returns:
            dict: Métricas de evaluación
        """
        print("=== Entrenando Random Forest ===")

        # Convertir a DataFrame si es necesario
        if isinstance(X, pd.DataFrame):
            self.feature_names = X.columns.tolist()
            X = X.values
        else:
            self.feature_names = [f'feature_{i}' for i in range(X.shape[1])]

        # Verificar que hay al menos dos clases
        unique_classes = np.unique(y)
        if len(unique_classes) < 2:
            raise ValueError(
                f"Se necesitan al menos 2 clases para entrenar el modelo, "
                f"pero solo se encontró: {unique_classes}. "
                f"Ajusta los umbrales de sobrecarga o genera más datos con carga variada."
            )

        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )

        print(f"Datos de entrenamiento: {X_train.shape}")
        print(f"Datos de prueba: {X_test.shape}")
        print(f"Clases encontradas: {unique_classes}")

        # Entrenar modelo
        self.model.fit(X_train, y_train)
        self.is_trained = True

        # Obtener importancias
        self.feature_importances = self.model.feature_importances_

        # Predicciones
        y_pred = self.model.predict(X_test)

        # Obtener probabilidades (manejo seguro para una o dos clases)
        proba = self.model.predict_proba(X_test)
        if proba.shape[1] == 2:
            y_pred_proba = proba[:, 1]  # Probabilidad de clase positiva
        else:
            y_pred_proba = proba[:, 0]  # Solo una clase disponible

        # Calcular métricas
        self.metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, zero_division=0),
            'recall': recall_score(y_test, y_pred, zero_division=0),
            'f1_score': f1_score(y_test, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0.0
        }

        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        self.metrics['confusion_matrix'] = cm.tolist()

        # Guardar conjuntos de prueba para análisis
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = y_pred
        self.y_pred_proba = y_pred_proba

        print("\n=== Resultados del entrenamiento ===")
        print(f"Accuracy: {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall: {self.metrics['recall']:.4f}")
        print(f"F1-Score: {self.metrics['f1_score']:.4f}")
        print(f"ROC-AUC: {self.metrics['roc_auc']:.4f}")

        print("\nMatriz de Confusión:")
        print(cm)

        return self.metrics

    def optimize_hyperparameters(self, X, y, cv=5):
        """
        Optimiza hiperparámetros usando GridSearchCV.

        Args:
            X (np.array): Características
            y (np.array): Etiquetas
            cv (int): Número de folds para cross-validation

        Returns:
            dict: Mejores parámetros encontrados
        """
        print("=== Optimizando hiperparámetros ===")

        param_grid = {
            'n_estimators': [50, 100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4]
        }

        grid_search = GridSearchCV(
            self.model,
            param_grid,
            cv=cv,
            scoring='f1',
            n_jobs=-1,
            verbose=2
        )

        grid_search.fit(X, y)

        print(f"\nMejores parámetros: {grid_search.best_params_}")
        print(f"Mejor F1-Score: {grid_search.best_score_:.4f}")

        # Actualizar modelo con mejores parámetros
        self.model = grid_search.best_estimator_

        return grid_search.best_params_

    def predict(self, X):
        """
        Realiza predicciones.

        Args:
            X (np.array or pd.DataFrame): Características

        Returns:
            np.array: Predicciones (0=normal, 1=sobrecarga)
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        return self.model.predict(X)

    def predict_proba(self, X):
        """
        Calcula probabilidades de predicción.

        Args:
            X (np.array or pd.DataFrame): Características

        Returns:
            np.array: Probabilidades para cada clase
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        if isinstance(X, pd.DataFrame):
            X = X.values

        return self.model.predict_proba(X)

    def get_feature_importance(self, top_n=20):
        """
        Obtiene las características más importantes.

        Args:
            top_n (int): Número de características principales

        Returns:
            pd.DataFrame: DataFrame con características e importancias
        """
        if self.feature_importances is None:
            raise ValueError("El modelo no ha sido entrenado.")

        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': self.feature_importances
        }).sort_values('importance', ascending=False)

        return importance_df.head(top_n)

    def plot_feature_importance(self, top_n=20, save_path=None):
        """
        Grafica las características más importantes.

        Args:
            top_n (int): Número de características a mostrar
            save_path (str, optional): Ruta para guardar la figura
        """
        importance_df = self.get_feature_importance(top_n)

        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df, y='feature', x='importance', palette='viridis')
        plt.title(f'Top {top_n} Características Más Importantes')
        plt.xlabel('Importancia')
        plt.ylabel('Característica')
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráfico guardado en: {save_path}")

        plt.close()

    def plot_confusion_matrix(self, save_path=None):
        """
        Grafica la matriz de confusión.

        Args:
            save_path (str, optional): Ruta para guardar la figura
        """
        if 'confusion_matrix' not in self.metrics:
            raise ValueError("No hay matriz de confusión disponible.")

        cm = np.array(self.metrics['confusion_matrix'])

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Sobrecarga'],
                    yticklabels=['Normal', 'Sobrecarga'])
        plt.title('Matriz de Confusión')
        plt.ylabel('Valor Real')
        plt.xlabel('Predicción')
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráfico guardado en: {save_path}")

        plt.close()

    def plot_roc_curve(self, save_path=None):
        """
        Grafica la curva ROC.

        Args:
            save_path (str, optional): Ruta para guardar la figura
        """
        if not hasattr(self, 'y_test'):
            raise ValueError("No hay datos de prueba disponibles.")

        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)

        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {self.metrics["roc_auc"]:.4f})')
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
        plt.xlabel('Tasa de Falsos Positivos')
        plt.ylabel('Tasa de Verdaderos Positivos')
        plt.title('Curva ROC')
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Gráfico guardado en: {save_path}")

        plt.close()

    def save_model(self, path):
        """
        Guarda el modelo entrenado.

        Args:
            path (str): Ruta del archivo
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'feature_importances': self.feature_importances,
            'metrics': self.metrics
        }

        joblib.dump(model_data, path)
        print(f"Modelo guardado en: {path}")

    def load_model(self, path):
        """
        Carga un modelo previamente guardado.

        Args:
            path (str): Ruta del archivo
        """
        model_data = joblib.load(path)

        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.feature_importances = model_data['feature_importances']
        self.metrics = model_data['metrics']
        self.is_trained = True

        print(f"Modelo cargado desde: {path}")

    def save_metrics_report(self, path):
        """
        Guarda un reporte detallado de métricas en JSON.

        Args:
            path (str): Ruta del archivo JSON
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)

        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=4)

        print(f"Reporte de métricas guardado en: {path}")


if __name__ == "__main__":
    print("Módulo Random Forest cargado correctamente.")
