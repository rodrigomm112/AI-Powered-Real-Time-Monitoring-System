"""
Script para generar carga artificial en el sistema.

Útil para generar datos de sobrecarga durante la recolección.
ADVERTENCIA: Este script consumirá recursos del sistema intencionalmente.
"""

import multiprocessing
import time
import argparse
import sys


def cpu_stress(duration):
    """
    Genera estrés en la CPU mediante cálculos intensivos.

    Args:
        duration (int): Duración en segundos
    """
    end_time = time.time() + duration

    while time.time() < end_time:
        # Cálculo intensivo
        _ = [i**2 for i in range(10000)]


def memory_stress(size_mb, duration):
    """
    Genera estrés en la memoria mediante asignación de arrays grandes.

    Args:
        size_mb (int): Tamaño aproximado en MB
        duration (int): Duración en segundos
    """
    # Crear lista grande
    size = (size_mb * 1024 * 1024) // 8  # 8 bytes por float
    data = []

    end_time = time.time() + duration

    try:
        while time.time() < end_time:
            data.append([0.0] * min(1000000, size))
            time.sleep(0.1)
    except MemoryError:
        print("⚠️ Límite de memoria alcanzado")


def disk_stress(duration):
    """
    Genera estrés en el disco mediante escrituras/lecturas.

    Args:
        duration (int): Duración en segundos
    """
    import os
    import tempfile

    temp_file = os.path.join(tempfile.gettempdir(), 'stress_test.tmp')
    end_time = time.time() + duration

    try:
        while time.time() < end_time:
            # Escribir 10MB
            with open(temp_file, 'wb') as f:
                f.write(b'0' * (10 * 1024 * 1024))

            # Leer
            with open(temp_file, 'rb') as f:
                _ = f.read()

            time.sleep(0.5)

    finally:
        # Limpiar
        if os.path.exists(temp_file):
            os.remove(temp_file)


def main():
    """Función principal."""
    parser = argparse.ArgumentParser(
        description='Generar carga artificial en el sistema'
    )

    parser.add_argument(
        '--duration',
        type=int,
        default=60,
        help='Duración del estrés en segundos (default: 60)'
    )

    parser.add_argument(
        '--type',
        type=str,
        choices=['cpu', 'memory', 'disk', 'all'],
        default='cpu',
        help='Tipo de estrés: cpu, memory, disk, o all'
    )

    parser.add_argument(
        '--cpu-cores',
        type=int,
        default=None,
        help='Número de cores de CPU a usar (default: todos)'
    )

    parser.add_argument(
        '--memory-mb',
        type=int,
        default=500,
        help='MB de memoria a consumir (default: 500)'
    )

    args = parser.parse_args()

    print("="*60)
    print("GENERADOR DE CARGA DEL SISTEMA")
    print("="*60)
    print(f"\nTipo de estrés: {args.type}")
    print(f"Duración: {args.duration} segundos")

    if args.type == 'cpu':
        print(f"Cores de CPU: {args.cpu_cores or 'todos'}")
    elif args.type == 'memory':
        print(f"Memoria a consumir: ~{args.memory_mb} MB")

    print("\n⚠️ ADVERTENCIA: Este script consumirá recursos del sistema")
    print("Presiona Ctrl+C para detener en cualquier momento")
    print("\nIniciando en 3 segundos...")

    time.sleep(3)

    try:
        if args.type == 'cpu' or args.type == 'all':
            print("\n🔥 Generando estrés de CPU...")

            cpu_count = args.cpu_cores or multiprocessing.cpu_count()
            processes = []

            for i in range(cpu_count):
                p = multiprocessing.Process(
                    target=cpu_stress,
                    args=(args.duration,)
                )
                p.start()
                processes.append(p)
                print(f"  Proceso {i+1}/{cpu_count} iniciado")

            # Esperar a que terminen
            for p in processes:
                p.join()

            print("✅ Estrés de CPU completado")

        if args.type == 'memory' or args.type == 'all':
            print("\n🧠 Generando estrés de memoria...")
            memory_stress(args.memory_mb, args.duration)
            print("✅ Estrés de memoria completado")

        if args.type == 'disk' or args.type == 'all':
            print("\n💾 Generando estrés de disco...")
            disk_stress(args.duration)
            print("✅ Estrés de disco completado")

    except KeyboardInterrupt:
        print("\n\n⏸️ Estrés interrumpido por el usuario")
        sys.exit(0)

    print("\n" + "="*60)
    print("GENERACIÓN DE CARGA COMPLETADA")
    print("="*60)


if __name__ == "__main__":
    main()
