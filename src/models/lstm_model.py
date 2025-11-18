"""
Modelo LSTM para predicción de sobrecarga del sistema usando series temporales.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_auc_score, roc_curve
)
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns


class LSTMOverloadPredictor:
    """
    Predictor de sobrecarga usando LSTM (Long Short-Term Memory).

    Características:
    - Procesa secuencias temporales
    - Captura dependencias temporales
    - Arquitectura Bidirectional LSTM
    - Early stopping y reducción de learning rate
    """

    def __init__(self, sequence_length=10, lstm_units=64, dropout_rate=0.3):
        """
        Inicializa el modelo LSTM.

        Args:
            sequence_length (int): Longitud de secuencias temporales
            lstm_units (int): Número de unidades LSTM
            dropout_rate (float): Tasa de dropout para regularización
        """
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
        self.is_trained = False
        self.metrics = {}

    def build_model(self, input_shape):
        """
        Construye la arquitectura del modelo LSTM.

        Args:
            input_shape (tuple): Forma de entrada (sequence_length, n_features)
        """
        self.model = Sequential([
            # Primera capa LSTM bidireccional
            Bidirectional(
                LSTM(self.lstm_units, return_sequences=True),
                input_shape=input_shape
            ),
            Dropout(self.dropout_rate),

            # Segunda capa LSTM
            Bidirectional(LSTM(self.lstm_units // 2)),
            Dropout(self.dropout_rate),

            # Capa densa
            Dense(32, activation='relu'),
            Dropout(self.dropout_rate / 2),

            # Capa de salida (clasificación binaria)
            Dense(1, activation='sigmoid')
        ])

        # Compilar modelo
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
        )

        print("=== Arquitectura del modelo LSTM ===")
        self.model.summary()

    def train(self, X, y, validation_split=0.2, epochs=50, batch_size=32, verbose=1):
        """
        Entrena el modelo LSTM.

        Args:
            X (np.array): Secuencias de entrada (samples, sequence_length, features)
            y (np.array): Etiquetas
            validation_split (float): Proporción para validación
            epochs (int): Número máximo de epochs
            batch_size (int): Tamaño del batch
            verbose (int): Nivel de verbosidad

        Returns:
            dict: Métricas de evaluación
        """
        print("=== Entrenando LSTM ===")
        print(f"Forma de entrada: {X.shape}")

        # Construir modelo si no existe
        if self.model is None:
            input_shape = (X.shape[1], X.shape[2])  # (sequence_length, n_features)
            self.build_model(input_shape)

        # Dividir datos
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=validation_split, random_state=42, stratify=y
        )

        print(f"Datos de entrenamiento: {X_train.shape}")
        print(f"Datos de prueba: {X_test.shape}")

        # Callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=1
            )
        ]

        # Entrenar
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )

        self.is_trained = True

        # Evaluar modelo
        y_pred_proba = self.model.predict(X_test).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)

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

        # Guardar para análisis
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

    def predict(self, X):
        """
        Realiza predicciones.

        Args:
            X (np.array): Secuencias de entrada

        Returns:
            np.array: Predicciones (0=normal, 1=sobrecarga)
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        y_pred_proba = self.model.predict(X).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)

        return y_pred

    def predict_proba(self, X):
        """
        Calcula probabilidades de predicción.

        Args:
            X (np.array): Secuencias de entrada

        Returns:
            np.array: Probabilidades de sobrecarga
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        return self.model.predict(X).flatten()

    def plot_training_history(self, save_path=None):
        """
        Grafica la historia de entrenamiento.

        Args:
            save_path (str, optional): Ruta para guardar la figura
        """
        if self.history is None:
            raise ValueError("No hay historia de entrenamiento disponible.")

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # Loss
        axes[0, 0].plot(self.history.history['loss'], label='Train Loss')
        axes[0, 0].plot(self.history.history['val_loss'], label='Val Loss')
        axes[0, 0].set_title('Pérdida durante el entrenamiento')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(alpha=0.3)

        # Accuracy
        axes[0, 1].plot(self.history.history['accuracy'], label='Train Accuracy')
        axes[0, 1].plot(self.history.history['val_accuracy'], label='Val Accuracy')
        axes[0, 1].set_title('Precisión durante el entrenamiento')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(alpha=0.3)

        # Precision
        axes[1, 0].plot(self.history.history['precision'], label='Train Precision')
        axes[1, 0].plot(self.history.history['val_precision'], label='Val Precision')
        axes[1, 0].set_title('Precision durante el entrenamiento')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.3)

        # Recall
        axes[1, 1].plot(self.history.history['recall'], label='Train Recall')
        axes[1, 1].plot(self.history.history['val_recall'], label='Val Recall')
        axes[1, 1].set_title('Recall durante el entrenamiento')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(alpha=0.3)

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
        plt.title('Matriz de Confusión - LSTM')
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
        plt.title('Curva ROC - LSTM')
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
            path (str): Ruta del archivo (sin extensión)
        """
        if not self.is_trained:
            raise ValueError("El modelo no ha sido entrenado.")

        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Guardar arquitectura y pesos
        self.model.save(f"{path}.h5")

        # Guardar métricas y configuración
        config = {
            'sequence_length': self.sequence_length,
            'lstm_units': self.lstm_units,
            'dropout_rate': self.dropout_rate,
            'metrics': self.metrics
        }

        with open(f"{path}_config.json", 'w') as f:
            json.dump(config, f, indent=4)

        print(f"Modelo guardado en: {path}.h5")
        print(f"Configuración guardada en: {path}_config.json")

    def load_model(self, path):
        """
        Carga un modelo previamente guardado.

        Args:
            path (str): Ruta del archivo (sin extensión)
        """
        # Cargar modelo
        self.model = keras.models.load_model(f"{path}.h5")

        # Cargar configuración
        with open(f"{path}_config.json", 'r') as f:
            config = json.load(f)

        self.sequence_length = config['sequence_length']
        self.lstm_units = config['lstm_units']
        self.dropout_rate = config['dropout_rate']
        self.metrics = config['metrics']
        self.is_trained = True

        print(f"Modelo cargado desde: {path}.h5")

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
    print("Módulo LSTM cargado correctamente.")
