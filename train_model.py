"""
Script principal de entrenamiento de modelos.

Este script orquesta:
1. Carga de datos recolectados
2. Preprocesamiento
3. Entrenamiento de modelos (Random Forest y LSTM)
4. Evaluación y guardado de resultados
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing.preprocessor import DataPreprocessor
from models.random_forest_model import RandomForestOverloadPredictor
from models.lstm_model import LSTMOverloadPredictor


def train_random_forest(df_processed, output_dir):
    """
    Entrena el modelo Random Forest.

    Args:
        df_processed (pd.DataFrame): Datos preprocesados
        output_dir (str): Directorio de salida

    Returns:
        RandomForestOverloadPredictor: Modelo entrenado
    """
    print("\n" + "="*60)
    print("ENTRENANDO RANDOM FOREST")
    print("="*60)

    # Preparar datos
    X = df_processed.drop(columns=['timestamp', 'overload'])
    y = df_processed['overload']

    # Crear y entrenar modelo
    rf_model = RandomForestOverloadPredictor(
        n_estimators=100,
        max_depth=20,
        random_state=42
    )

    metrics = rf_model.train(X, y, test_size=0.2)

    # Guardar modelo
    model_path = os.path.join(output_dir, 'random_forest_model.pkl')
    rf_model.save_model(model_path)

    # Guardar métricas
    metrics_path = os.path.join(output_dir, 'rf_metrics.json')
    rf_model.save_metrics_report(metrics_path)

    # Generar visualizaciones
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    rf_model.plot_feature_importance(
        top_n=20,
        save_path=os.path.join(plots_dir, 'rf_feature_importance.png')
    )

    rf_model.plot_confusion_matrix(
        save_path=os.path.join(plots_dir, 'rf_confusion_matrix.png')
    )

    rf_model.plot_roc_curve(
        save_path=os.path.join(plots_dir, 'rf_roc_curve.png')
    )

    print(f"\nModelo Random Forest guardado en: {model_path}")

    return rf_model


def train_lstm(df_processed, output_dir, sequence_length=10):
    """
    Entrena el modelo LSTM.

    Args:
        df_processed (pd.DataFrame): Datos preprocesados
        output_dir (str): Directorio de salida
        sequence_length (int): Longitud de secuencias temporales

    Returns:
        LSTMOverloadPredictor: Modelo entrenado
    """
    print("\n" + "="*60)
    print("ENTRENANDO LSTM")
    print("="*60)

    # Crear preprocesador para secuencias
    preprocessor = DataPreprocessor()

    # Preparar secuencias
    X_seq, y_seq = preprocessor.prepare_sequences(
        df_processed,
        sequence_length=sequence_length,
        target_col='overload'
    )

    print(f"\nSecuencias generadas: {X_seq.shape}")

    # Crear y entrenar modelo
    lstm_model = LSTMOverloadPredictor(
        sequence_length=sequence_length,
        lstm_units=64,
        dropout_rate=0.3
    )

    metrics = lstm_model.train(
        X_seq, y_seq,
        validation_split=0.2,
        epochs=50,
        batch_size=32,
        verbose=1
    )

    # Guardar modelo
    model_path = os.path.join(output_dir, 'lstm_model')
    lstm_model.save_model(model_path)

    # Guardar métricas
    metrics_path = os.path.join(output_dir, 'lstm_metrics.json')
    lstm_model.save_metrics_report(metrics_path)

    # Generar visualizaciones
    plots_dir = os.path.join(output_dir, 'plots')
    os.makedirs(plots_dir, exist_ok=True)

    lstm_model.plot_training_history(
        save_path=os.path.join(plots_dir, 'lstm_training_history.png')
    )

    lstm_model.plot_confusion_matrix(
        save_path=os.path.join(plots_dir, 'lstm_confusion_matrix.png')
    )

    lstm_model.plot_roc_curve(
        save_path=os.path.join(plots_dir, 'lstm_roc_curve.png')
    )

    print(f"\nModelo LSTM guardado en: {model_path}.h5")

    return lstm_model


def main():
    """Función principal de entrenamiento."""
    parser = argparse.ArgumentParser(description='Entrenar modelos de predicción de sobrecarga')

    parser.add_argument(
        '--data',
        type=str,
        default='data/raw/system_metrics.csv',
        help='Ruta al archivo de datos CSV'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='data/models_trained',
        help='Directorio de salida para modelos'
    )

    parser.add_argument(
        '--model',
        type=str,
        choices=['rf', 'lstm', 'both'],
        default='both',
        help='Modelo a entrenar: rf (Random Forest), lstm, o both'
    )

    parser.add_argument(
        '--sequence-length',
        type=int,
        default=10,
        help='Longitud de secuencias para LSTM'
    )

    args = parser.parse_args()

    print("="*60)
    print("SISTEMA DE PREDICCIÓN DE SOBRECARGA - ENTRENAMIENTO")
    print("="*60)
    print(f"\nArchivo de datos: {args.data}")
    print(f"Directorio de salida: {args.output}")
    print(f"Modelo(s) a entrenar: {args.model}")

    # Verificar que existen los datos
    if not os.path.exists(args.data):
        print(f"\nERROR: No se encontró el archivo {args.data}")
        print("\nPrimero debes recolectar datos. Ejecuta:")
        print("  python collect_data.py --duration 600")
        return

    # Crear directorio de salida
    os.makedirs(args.output, exist_ok=True)

    # Cargar datos
    print("\n" + "="*60)
    print("CARGANDO Y PREPROCESANDO DATOS")
    print("="*60)

    df = pd.read_csv(args.data)
    print(f"\nDatos cargados: {df.shape}")
    print(f"Columnas: {list(df.columns)}")

    # Preprocesar datos
    preprocessor = DataPreprocessor(scaler_type='standard')

    df_processed = preprocessor.full_pipeline(
        df,
        fit=True,
        create_labels=True,
        create_features=True
    )

    print(f"\nDatos procesados: {df_processed.shape}")

    # Guardar datos procesados
    processed_path = 'data/processed/processed_metrics.csv'
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df_processed.to_csv(processed_path, index=False)
    print(f"Datos procesados guardados en: {processed_path}")

    # Guardar scaler
    scaler_path = os.path.join(args.output, 'scaler.pkl')
    preprocessor.save_scaler(scaler_path)

    # Entrenar modelos según especificación
    if args.model in ['rf', 'both']:
        train_random_forest(df_processed, args.output)

    if args.model in ['lstm', 'both']:
        train_lstm(df_processed, args.output, sequence_length=args.sequence_length)

    print("\n" + "="*60)
    print("ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print(f"\nTodos los modelos y resultados guardados en: {args.output}")
    print("\nArchivos generados:")
    print(f"  - Modelos entrenados")
    print(f"  - Métricas de evaluación (JSON)")
    print(f"  - Visualizaciones (PNG)")
    print(f"  - Scaler normalizado")

    print("\nPara usar los modelos en predicción en tiempo real, ejecuta:")
    print("  streamlit run app.py")


if __name__ == "__main__":
    main()
