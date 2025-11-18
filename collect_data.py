"""
Script para recolectar métricas del sistema.

Este script recolecta métricas del sistema durante un período especificado
y las guarda en formato CSV para posterior entrenamiento.
"""

import os
import sys
import argparse
from datetime import datetime

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_collector.collector import SystemMetricsCollector


def main():
    """Función principal de recolección de datos."""
    parser = argparse.ArgumentParser(
        description='Recolectar métricas del sistema para entrenamiento'
    )

    parser.add_argument(
        '--duration',
        type=int,
        default=300,
        help='Duración de la recolección en segundos (default: 300 = 5 minutos)'
    )

    parser.add_argument(
        '--interval',
        type=int,
        default=1,
        help='Intervalo entre muestras en segundos (default: 1)'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='data/raw/system_metrics.csv',
        help='Ruta del archivo CSV de salida'
    )

    args = parser.parse_args()

    print("="*60)
    print("RECOLECCIÓN DE MÉTRICAS DEL SISTEMA")
    print("="*60)

    # Crear directorio de salida si no existe
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Crear recolector
    collector = SystemMetricsCollector(interval=args.interval)

    # Mostrar información del sistema
    print("\n" + "="*60)
    print("INFORMACIÓN DEL SISTEMA")
    print("="*60)
    system_info = collector.get_system_info()
    for key, value in system_info.items():
        print(f"{key}: {value}")

    # Guardar información del sistema
    info_path = 'data/raw/system_info.json'
    collector.save_system_info(info_path)

    # Mostrar configuración
    print("\n" + "="*60)
    print("CONFIGURACIÓN DE RECOLECCIÓN")
    print("="*60)
    print(f"Duración: {args.duration} segundos ({args.duration/60:.1f} minutos)")
    print(f"Intervalo: {args.interval} segundo(s)")
    print(f"Muestras estimadas: {args.duration // args.interval}")
    print(f"Archivo de salida: {args.output}")

    print("\n" + "="*60)
    print("INICIANDO RECOLECCIÓN")
    print("="*60)
    print("\nPresiona Ctrl+C para detener la recolección anticipadamente.")
    print("\nPara generar datos de sobrecarga, se recomienda:")
    print("  - Abrir múltiples aplicaciones")
    print("  - Ejecutar procesos que consuman CPU")
    print("  - Transferir archivos grandes")
    print("  - Navegar por sitios web pesados")
    print("")

    # Recolectar datos
    df = collector.collect_continuous(
        duration_seconds=args.duration,
        save_path=args.output
    )

    # Mostrar estadísticas
    print("\n" + "="*60)
    print("ESTADÍSTICAS DE LOS DATOS RECOLECTADOS")
    print("="*60)
    print(f"\nTotal de muestras: {len(df)}")
    print(f"\nEstadísticas de métricas principales:")
    print(df[['cpu_percent', 'memory_percent', 'disk_percent']].describe())

    print("\n" + "="*60)
    print("RECOLECCIÓN COMPLETADA")
    print("="*60)
    print(f"\nDatos guardados en: {args.output}")
    print("\nPróximos pasos:")
    print("  1. Para entrenar el modelo, ejecuta:")
    print("     python train_model.py --data", args.output)
    print("\n  2. Si necesitas más datos, ejecuta este script nuevamente")
    print("     y los datos se concatenarán al archivo existente.")


if __name__ == "__main__":
    main()
