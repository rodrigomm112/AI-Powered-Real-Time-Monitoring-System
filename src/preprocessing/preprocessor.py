"""
Preprocesador de datos para el sistema de monitoreo.
Incluye funciones de limpieza, normalización, feature engineering y creación de etiquetas.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import joblib
import os


class DataPreprocessor:
    """
    Clase para preprocesar datos de métricas del sistema.

    Funciones principales:
    - Limpieza de datos (valores nulos, outliers)
    - Normalización/Estandarización
    - Feature engineering (estadísticas móviles, tendencias)
    - Creación de etiquetas (sobrecarga/normal)
    """

    def __init__(self, scaler_type='standard'):
        """
        Inicializa el preprocesador.

        Args:
            scaler_type (str): Tipo de escalador ('standard' o 'minmax')
        """
        self.scaler_type = scaler_type

        if scaler_type == 'standard':
            self.scaler = StandardScaler()
        elif scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError("scaler_type debe ser 'standard' o 'minmax'")

        self.is_fitted = False
        self.feature_columns = None

    def clean_data(self, df):
        """
        Limpia los datos eliminando valores nulos y outliers extremos.

        Args:
            df (pd.DataFrame): DataFrame con datos crudos

        Returns:
            pd.DataFrame: DataFrame limpio
        """
        df_clean = df.copy()

        # Eliminar filas con valores nulos
        initial_rows = len(df_clean)
        df_clean = df_clean.dropna()
        removed_rows = initial_rows - len(df_clean)

        if removed_rows > 0:
            print(f"Filas eliminadas por valores nulos: {removed_rows}")

        # Detectar y eliminar outliers extremos (IQR method)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

        for col in numeric_cols:
            if col != 'timestamp':
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1

                # Usar un rango más amplio (3*IQR) para no ser demasiado agresivo
                lower_bound = Q1 - 3 * IQR
                upper_bound = Q3 + 3 * IQR

                outliers = ((df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)).sum()

                if outliers > 0:
                    df_clean = df_clean[
                        (df_clean[col] >= lower_bound) & (df_clean[col] <= upper_bound)
                    ]
                    print(f"Outliers eliminados en {col}: {outliers}")

        print(f"Total de filas después de limpieza: {len(df_clean)}")
        return df_clean

    def create_features(self, df, window_sizes=[5, 10, 20]):
        """
        Crea características adicionales a partir de las métricas base.

        Features creados:
        - Promedios móviles
        - Desviación estándar móvil
        - Valores máximos y mínimos en ventanas
        - Tendencias (diferencias)

        Args:
            df (pd.DataFrame): DataFrame con datos limpios
            window_sizes (list): Tamaños de ventanas para estadísticas móviles

        Returns:
            pd.DataFrame: DataFrame con features adicionales
        """
        df_features = df.copy()

        # Columnas numéricas a procesar (excluir timestamp)
        numeric_cols = [col for col in df.columns if col not in ['timestamp', 'overload']]

        for col in numeric_cols:
            # Promedios móviles
            for window in window_sizes:
                df_features[f'{col}_rolling_mean_{window}'] = (
                    df_features[col].rolling(window=window, min_periods=1).mean()
                )

                df_features[f'{col}_rolling_std_{window}'] = (
                    df_features[col].rolling(window=window, min_periods=1).std()
                )

                df_features[f'{col}_rolling_max_{window}'] = (
                    df_features[col].rolling(window=window, min_periods=1).max()
                )

                df_features[f'{col}_rolling_min_{window}'] = (
                    df_features[col].rolling(window=window, min_periods=1).min()
                )

            # Tendencia (primera diferencia)
            df_features[f'{col}_diff'] = df_features[col].diff().fillna(0)

            # Aceleración (segunda diferencia)
            df_features[f'{col}_diff2'] = df_features[col].diff().diff().fillna(0)

        # Rellenar NaN generados por rolling con 0 o forward fill
        df_features = df_features.fillna(method='ffill').fillna(0)

        print(f"Features creados: {len(df_features.columns)} columnas totales")
        return df_features

    def create_labels(self, df, thresholds=None):
        """
        Crea etiquetas de sobrecarga basadas en umbrales.

        Criterio de sobrecarga:
        - CPU > 15% O
        - Memoria > 42% O
        - Disco > 78%

        Args:
            df (pd.DataFrame): DataFrame con métricas
            thresholds (dict, optional): Umbrales personalizados

        Returns:
            pd.DataFrame: DataFrame con columna 'overload' (0=normal, 1=sobrecarga)
        """
        df_labeled = df.copy()

        if thresholds is None:
            thresholds = {
                'cpu_percent': 50,
                'memory_percent': 50,
                'disk_percent': 77
            }

        # Crear columna de sobrecarga
        df_labeled['overload'] = 0

        # Marcar sobrecarga si alguna métrica supera su umbral
        for metric, threshold in thresholds.items():
            if metric in df_labeled.columns:
                df_labeled.loc[df_labeled[metric] > threshold, 'overload'] = 1

        overload_count = df_labeled['overload'].sum()
        overload_pct = (overload_count / len(df_labeled)) * 100

        print(f"Muestras con sobrecarga: {overload_count} ({overload_pct:.2f}%)")
        print(f"Muestras normales: {len(df_labeled) - overload_count} ({100-overload_pct:.2f}%)")

        return df_labeled

    def normalize_data(self, df, fit=True):
        """
        Normaliza/estandariza las características numéricas.

        Args:
            df (pd.DataFrame): DataFrame con features
            fit (bool): Si True, ajusta el scaler; si False, usa scaler previamente ajustado

        Returns:
            pd.DataFrame: DataFrame normalizado
        """
        df_normalized = df.copy()

        # Identificar columnas a normalizar (excluir timestamp y overload)
        cols_to_normalize = [
            col for col in df_normalized.columns
            if col not in ['timestamp', 'overload']
        ]

        if fit:
            df_normalized[cols_to_normalize] = self.scaler.fit_transform(
                df_normalized[cols_to_normalize]
            )
            self.is_fitted = True
            self.feature_columns = cols_to_normalize
            print(f"Scaler ajustado con {len(cols_to_normalize)} características")
        else:
            if not self.is_fitted:
                raise ValueError("El scaler no ha sido ajustado. Usa fit=True primero.")

            df_normalized[cols_to_normalize] = self.scaler.transform(
                df_normalized[cols_to_normalize]
            )

        return df_normalized

    def prepare_sequences(self, df, sequence_length=10, target_col='overload'):
        """
        Prepara secuencias temporales para modelos LSTM.

        Args:
            df (pd.DataFrame): DataFrame preprocesado
            sequence_length (int): Longitud de la secuencia temporal
            target_col (str): Columna objetivo

        Returns:
            tuple: (X_sequences, y_labels)
        """
        # Obtener features (excluir timestamp y target)
        feature_cols = [col for col in df.columns if col not in ['timestamp', target_col]]

        X = df[feature_cols].values
        y = df[target_col].values if target_col in df.columns else None

        X_sequences = []
        y_labels = []

        for i in range(len(X) - sequence_length):
            X_sequences.append(X[i:i + sequence_length])

            if y is not None:
                # Etiqueta: estado al final de la secuencia
                y_labels.append(y[i + sequence_length])

        X_sequences = np.array(X_sequences)
        y_labels = np.array(y_labels) if y is not None else None

        print(f"Secuencias creadas: {X_sequences.shape}")

        return X_sequences, y_labels

    def save_scaler(self, path):
        """
        Guarda el scaler entrenado.

        Args:
            path (str): Ruta del archivo
        """
        if not self.is_fitted:
            raise ValueError("El scaler no ha sido ajustado.")

        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            'scaler': self.scaler,
            'feature_columns': self.feature_columns,
            'scaler_type': self.scaler_type
        }, path)

        print(f"Scaler guardado en: {path}")

    def load_scaler(self, path):
        """
        Carga un scaler previamente guardado.

        Args:
            path (str): Ruta del archivo
        """
        data = joblib.load(path)
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']
        self.scaler_type = data['scaler_type']
        self.is_fitted = True

        print(f"Scaler cargado desde: {path}")

    def full_pipeline(self, df, fit=True, create_labels=True, create_features=True):
        """
        Ejecuta el pipeline completo de preprocesamiento.

        Args:
            df (pd.DataFrame): DataFrame crudo
            fit (bool): Si ajustar el scaler
            create_labels (bool): Si crear etiquetas
            create_features (bool): Si crear features adicionales

        Returns:
            pd.DataFrame: DataFrame completamente preprocesado
        """
        print("=== Iniciando pipeline de preprocesamiento ===")

        # 1. Limpiar datos
        df_clean = self.clean_data(df)

        # 2. Crear etiquetas (si se requiere)
        if create_labels:
            df_clean = self.create_labels(df_clean)

        # 3. Crear features (si se requiere)
        if create_features:
            df_clean = self.create_features(df_clean)

        # 4. Normalizar
        df_processed = self.normalize_data(df_clean, fit=fit)

        print("=== Pipeline completado ===")
        return df_processed


if __name__ == "__main__":
    # Ejemplo de uso
    print("Módulo de preprocesamiento cargado correctamente.")
