"""
Notebook de Análisis Exploratorio de Datos (EDA)

Este script puede ejecutarse en Jupyter Notebook o como script Python normal.
Proporciona un análisis inicial de los datos recolectados.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

# Configuración de gráficos
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


def load_data(filepath='../data/raw/system_metrics.csv'):
    """Carga los datos recolectados."""
    print("=== CARGANDO DATOS ===")
    df = pd.read_csv(filepath)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    print(f"Datos cargados: {df.shape}")
    print(f"Rango temporal: {df['timestamp'].min()} a {df['timestamp'].max()}")
    return df


def basic_statistics(df):
    """Muestra estadísticas básicas."""
    print("\n=== ESTADÍSTICAS BÁSICAS ===")
    print("\nInformación general:")
    print(df.info())

    print("\nEstadísticas descriptivas:")
    print(df.describe())

    print("\nValores nulos:")
    print(df.isnull().sum())


def plot_distributions(df):
    """Grafica distribuciones de métricas principales."""
    print("\n=== GRAFICANDO DISTRIBUCIONES ===")

    metrics = ['cpu_percent', 'memory_percent', 'disk_percent', 'process_count']

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for i, metric in enumerate(metrics):
        if metric in df.columns:
            axes[i].hist(df[metric], bins=50, edgecolor='black', alpha=0.7)
            axes[i].set_title(f'Distribución de {metric}', fontsize=14)
            axes[i].set_xlabel(metric)
            axes[i].set_ylabel('Frecuencia')
            axes[i].axvline(df[metric].mean(), color='red', linestyle='--',
                           label=f'Media: {df[metric].mean():.2f}')
            axes[i].legend()

    plt.tight_layout()
    plt.savefig('../data/processed/distributions.png', dpi=300)
    print("Gráfico guardado: data/processed/distributions.png")
    plt.close()


def plot_time_series(df):
    """Grafica series temporales."""
    print("\n=== GRAFICANDO SERIES TEMPORALES ===")

    metrics = ['cpu_percent', 'memory_percent', 'disk_percent']

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))

    for i, metric in enumerate(metrics):
        if metric in df.columns:
            axes[i].plot(df['timestamp'], df[metric], linewidth=1)
            axes[i].set_title(f'{metric} en el tiempo', fontsize=14)
            axes[i].set_ylabel(metric)
            axes[i].grid(True, alpha=0.3)

    axes[-1].set_xlabel('Tiempo')

    plt.tight_layout()
    plt.savefig('../data/processed/time_series.png', dpi=300)
    print("Gráfico guardado: data/processed/time_series.png")
    plt.close()


def correlation_analysis(df):
    """Análisis de correlaciones."""
    print("\n=== ANÁLISIS DE CORRELACIONES ===")

    # Seleccionar solo columnas numéricas
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()

    # Top correlaciones
    print("\nTop 10 correlaciones positivas:")
    correlations = correlation_matrix.unstack()
    correlations = correlations[correlations < 1.0]
    top_correlations = correlations.sort_values(ascending=False).head(10)
    print(top_correlations)

    # Heatmap
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        correlation_matrix,
        annot=False,
        cmap='coolwarm',
        center=0,
        square=True
    )
    plt.title('Matriz de Correlación', fontsize=16)
    plt.tight_layout()
    plt.savefig('../data/processed/correlation_matrix.png', dpi=300)
    print("Gráfico guardado: data/processed/correlation_matrix.png")
    plt.close()


def detect_outliers(df):
    """Detecta outliers usando IQR."""
    print("\n=== DETECCIÓN DE OUTLIERS ===")

    metrics = ['cpu_percent', 'memory_percent', 'disk_percent']

    for metric in metrics:
        if metric in df.columns:
            Q1 = df[metric].quantile(0.25)
            Q3 = df[metric].quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers = df[(df[metric] < lower_bound) | (df[metric] > upper_bound)]

            print(f"\n{metric}:")
            print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
            print(f"  Límites: [{lower_bound:.2f}, {upper_bound:.2f}]")
            print(f"  Outliers detectados: {len(outliers)} ({len(outliers)/len(df)*100:.2f}%)")


def main():
    """Función principal del análisis."""
    print("="*60)
    print("ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("="*60)

    # Verificar que existen datos
    data_path = '../data/raw/system_metrics.csv'

    if not os.path.exists(data_path):
        print(f"\nERROR: No se encontró el archivo {data_path}")
        print("Primero recolecta datos ejecutando: python collect_data.py")
        return

    # Crear directorio de salida
    os.makedirs('../data/processed', exist_ok=True)

    # Cargar datos
    df = load_data(data_path)

    # Análisis
    basic_statistics(df)
    plot_distributions(df)
    plot_time_series(df)
    correlation_analysis(df)
    detect_outliers(df)

    print("\n" + "="*60)
    print("ANÁLISIS COMPLETADO")
    print("="*60)
    print("\nArchivos generados en: data/processed/")
    print("  - distributions.png")
    print("  - time_series.png")
    print("  - correlation_matrix.png")


if __name__ == "__main__":
    main()
