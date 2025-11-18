"""
Sistema de predicción en tiempo real para sobrecarga del sistema.
"""

import numpy as np
import pandas as pd
from collections import deque
import os
import sys

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from data_collector.collector import SystemMetricsCollector
from preprocessing.preprocessor import DataPreprocessor


class RealtimePredictor:
    """
    Predictor de sobrecarga en tiempo real.

    Funcionalidades:
    - Recolección continua de métricas
    - Preprocesamiento en línea
    - Predicción usando modelos entrenados
    - Mantiene histórico de predicciones
    """

    def __init__(self, model, preprocessor, sequence_length=10, model_type='rf'):
        """
        Inicializa el predictor en tiempo real.

        Args:
            model: Modelo entrenado (RandomForest o LSTM)
            preprocessor: Preprocesador de datos
            sequence_length (int): Longitud de secuencia para LSTM
            model_type (str): Tipo de modelo ('rf' o 'lstm')
        """
        self.model = model
        self.preprocessor = preprocessor
        self.sequence_length = sequence_length
        self.model_type = model_type

        # Recolector de métricas
        self.collector = SystemMetricsCollector(interval=1)

        # Buffer para mantener datos crudos (necesarios para crear features rolling)
        # Necesitamos al menos 20 muestras para las ventanas rolling
        self.raw_data_buffer = deque(maxlen=30)

        # Buffer para secuencias procesadas (para LSTM)
        self.metrics_buffer = deque(maxlen=sequence_length)
        self.predictions_history = []

    def collect_and_preprocess(self):
        """
        Recolecta una muestra y la preprocesa.

        Returns:
            pd.DataFrame: Muestra preprocesada (última fila)
        """
        # Recolectar muestra única
        sample = self.collector.collect_single_sample()

        # Agregar al buffer de datos crudos
        self.raw_data_buffer.append(sample)

        # Si no hay suficientes datos para crear features, procesar sin features
        if len(self.raw_data_buffer) < 20:
            # Convertir a DataFrame
            df_sample = pd.DataFrame([sample])

            # Preprocesar (sin crear etiquetas ni features)
            df_processed = self.preprocessor.full_pipeline(
                df_sample,
                fit=False,
                create_labels=False,
                create_features=False
            )

            return df_processed

        # Hay suficientes datos: procesar todo el buffer con features
        df_buffer = pd.DataFrame(list(self.raw_data_buffer))

        # Preprocesar con features (necesario para rolling windows)
        df_processed = self.preprocessor.full_pipeline(
            df_buffer,
            fit=False,
            create_labels=False,
            create_features=True  # CREAR FEATURES ROLLING
        )

        # Devolver solo la última fila (la más reciente)
        return df_processed.tail(1)

    def predict_single(self):
        """
        Realiza una predicción única en tiempo real.

        Returns:
            dict: Resultado de la predicción con probabilidad y estado
        """
        # Recolectar y preprocesar
        df_processed = self.collect_and_preprocess()

        # Verificar si hay suficientes datos para features
        if len(self.raw_data_buffer) < 20:
            return {
                'prediction': 0,
                'probability': 0.0,
                'status': 'warming_up',
                'samples_needed': 20 - len(self.raw_data_buffer),
                'timestamp': df_processed['timestamp'].values[0]
            }

        # Agregar al buffer
        self.metrics_buffer.append(df_processed)

        # Preparar input según tipo de modelo
        if self.model_type == 'rf':
            # Random Forest: usar última muestra
            X = df_processed.drop(columns=['timestamp']).values

            # Predecir
            prediction = self.model.predict(X)[0]
            probability = self.model.predict_proba(X)[0, 1]

        elif self.model_type == 'lstm':
            # LSTM: necesita secuencia completa
            if len(self.metrics_buffer) < self.sequence_length:
                # No hay suficientes datos aún
                return {
                    'prediction': 0,
                    'probability': 0.0,
                    'status': 'warming_up',
                    'samples_needed': self.sequence_length - len(self.metrics_buffer)
                }

            # Crear secuencia
            sequence_data = []
            for sample_df in self.metrics_buffer:
                features = sample_df.drop(columns=['timestamp']).values[0]
                sequence_data.append(features)

            X_seq = np.array([sequence_data])  # Shape: (1, sequence_length, n_features)

            # Predecir
            probability = self.model.predict_proba(X_seq)[0]
            prediction = 1 if probability > 0.5 else 0

        else:
            raise ValueError(f"Tipo de modelo no válido: {self.model_type}")

        # Resultado
        result = {
            'prediction': int(prediction),
            'probability': float(probability),
            'status': 'overload' if prediction == 1 else 'normal',
            'timestamp': df_processed['timestamp'].values[0]
        }

        # Guardar en histórico
        self.predictions_history.append(result)

        return result

    def predict_continuous(self, duration_seconds=60, callback=None):
        """
        Realiza predicciones continuas durante un período.

        Args:
            duration_seconds (int): Duración de la predicción continua
            callback (callable, optional): Función a llamar con cada predicción

        Returns:
            list: Lista de todas las predicciones realizadas
        """
        import time

        print(f"Iniciando predicción continua por {duration_seconds} segundos...")

        start_time = time.time()
        predictions = []

        while (time.time() - start_time) < duration_seconds:
            try:
                # Realizar predicción
                result = self.predict_single()

                predictions.append(result)

                # Llamar callback si existe
                if callback:
                    callback(result)

                # Esperar 1 segundo
                time.sleep(1)

            except KeyboardInterrupt:
                print("\nPredicción interrumpida por el usuario.")
                break
            except Exception as e:
                print(f"Error durante predicción: {e}")
                continue

        print(f"\nPredicciones completadas: {len(predictions)}")

        return predictions

    def get_current_metrics(self):
        """
        Obtiene las métricas actuales del sistema sin procesar.

        Returns:
            dict: Métricas actuales
        """
        return self.collector.collect_single_sample()

    def get_predictions_summary(self):
        """
        Obtiene un resumen de las predicciones realizadas.

        Returns:
            dict: Resumen estadístico
        """
        if not self.predictions_history:
            return {
                'total_predictions': 0,
                'overload_count': 0,
                'normal_count': 0,
                'avg_probability': 0.0
            }

        df_preds = pd.DataFrame(self.predictions_history)

        summary = {
            'total_predictions': len(df_preds),
            'overload_count': int(df_preds['prediction'].sum()),
            'normal_count': int((df_preds['prediction'] == 0).sum()),
            'avg_probability': float(df_preds['probability'].mean()),
            'max_probability': float(df_preds['probability'].max()),
            'min_probability': float(df_preds['probability'].min())
        }

        return summary

    def clear_history(self):
        """Limpia el histórico de predicciones."""
        self.predictions_history = []
        self.metrics_buffer.clear()
        self.raw_data_buffer.clear()


if __name__ == "__main__":
    print("Módulo de predicción en tiempo real cargado correctamente.")
