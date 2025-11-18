"""
Script de prueba del sistema.

Verifica que todos los componentes funcionen correctamente.
"""

import os
import sys
import time

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_collector.collector import SystemMetricsCollector
from preprocessing.preprocessor import DataPreprocessor


def test_data_collection():
    """Prueba el recolector de métricas."""
    print("\n" + "="*60)
    print("TEST 1: RECOLECCIÓN DE MÉTRICAS")
    print("="*60)

    try:
        collector = SystemMetricsCollector(interval=1)

        # Información del sistema
        print("\nInformación del sistema:")
        system_info = collector.get_system_info()
        for key, value in system_info.items():
            print(f"  {key}: {value}")

        # Muestra única
        print("\nRecolectando muestra única...")
        sample = collector.collect_single_sample()

        print("\nMétricas recolectadas:")
        for key, value in sample.items():
            if key != 'timestamp':
                print(f"  {key}: {value:.2f}")

        print("\n✅ Test de recolección EXITOSO")
        return True

    except Exception as e:
        print(f"\n❌ Test de recolección FALLIDO: {e}")
        return False


def test_preprocessing():
    """Prueba el preprocesador."""
    print("\n" + "="*60)
    print("TEST 2: PREPROCESAMIENTO")
    print("="*60)

    try:
        import pandas as pd
        import numpy as np

        # Crear datos de prueba
        print("\nCreando datos de prueba...")
        test_data = {
            'timestamp': pd.date_range(start='2024-01-01', periods=100, freq='1S'),
            'cpu_percent': np.random.uniform(20, 90, 100),
            'memory_percent': np.random.uniform(40, 85, 100),
            'disk_percent': np.random.uniform(50, 70, 100),
            'process_count': np.random.randint(100, 300, 100)
        }

        df = pd.DataFrame(test_data)
        print(f"Datos de prueba creados: {df.shape}")

        # Preprocesar
        print("\nPreprocesando datos...")
        preprocessor = DataPreprocessor(scaler_type='standard')

        df_processed = preprocessor.full_pipeline(
            df,
            fit=True,
            create_labels=True,
            create_features=False  # Desactivar features para test rápido
        )

        print(f"Datos procesados: {df_processed.shape}")
        print(f"Columnas: {list(df_processed.columns)}")

        # Verificar etiquetas
        overload_count = df_processed['overload'].sum()
        print(f"\nEtiquetas creadas:")
        print(f"  Sobrecarga: {overload_count}")
        print(f"  Normal: {len(df_processed) - overload_count}")

        print("\n✅ Test de preprocesamiento EXITOSO")
        return True

    except Exception as e:
        print(f"\n❌ Test de preprocesamiento FALLIDO: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_imports():
    """Prueba que todas las librerías se importen correctamente."""
    print("\n" + "="*60)
    print("TEST 3: IMPORTACIÓN DE LIBRERÍAS")
    print("="*60)

    libraries = [
        ('psutil', 'Métricas del sistema'),
        ('pandas', 'Manipulación de datos'),
        ('numpy', 'Operaciones numéricas'),
        ('sklearn', 'Machine Learning'),
        ('tensorflow', 'Deep Learning'),
        ('streamlit', 'Dashboard'),
        ('plotly', 'Visualizaciones'),
        ('yaml', 'Configuración')
    ]

    all_ok = True

    for lib_name, description in libraries:
        try:
            __import__(lib_name)
            print(f"  ✅ {lib_name:15s} - {description}")
        except ImportError as e:
            print(f"  ❌ {lib_name:15s} - ERROR: {e}")
            all_ok = False

    if all_ok:
        print("\n✅ Todas las librerías importadas correctamente")
    else:
        print("\n❌ Algunas librerías no se pudieron importar")
        print("\nEjecuta: pip install -r requirements.txt")

    return all_ok


def test_directory_structure():
    """Verifica la estructura de directorios."""
    print("\n" + "="*60)
    print("TEST 4: ESTRUCTURA DE DIRECTORIOS")
    print("="*60)

    required_dirs = [
        'src',
        'src/data_collector',
        'src/preprocessing',
        'src/models',
        'src/prediction',
        'src/utils',
        'data',
        'data/raw',
        'data/processed',
        'data/models_trained',
        'config',
        'logs',
        'notebooks'
    ]

    all_ok = True

    for directory in required_dirs:
        if os.path.exists(directory):
            print(f"  ✅ {directory}")
        else:
            print(f"  ❌ {directory} - FALTANTE")
            all_ok = False

    if all_ok:
        print("\n✅ Estructura de directorios correcta")
    else:
        print("\n⚠️ Algunos directorios faltan (se crearán automáticamente)")

    return all_ok


def main():
    """Función principal de pruebas."""
    print("="*60)
    print("SISTEMA DE PRUEBAS - MONITOREO CON IA")
    print("="*60)

    results = []

    # Ejecutar pruebas
    results.append(("Importación de librerías", test_imports()))
    results.append(("Estructura de directorios", test_directory_structure()))
    results.append(("Recolección de métricas", test_data_collection()))
    results.append(("Preprocesamiento", test_preprocessing()))

    # Resumen
    print("\n" + "="*60)
    print("RESUMEN DE PRUEBAS")
    print("="*60)

    passed = sum(1 for _, result in results if result)
    total = len(results)

    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status:10s} - {test_name}")

    print(f"\nResultado: {passed}/{total} pruebas pasadas")

    if passed == total:
        print("\n🎉 ¡SISTEMA COMPLETAMENTE FUNCIONAL!")
        print("\nPróximos pasos:")
        print("  1. Recolectar datos: python collect_data.py --duration 600")
        print("  2. Entrenar modelo: python train_model.py")
        print("  3. Ejecutar dashboard: streamlit run app.py")
    else:
        print("\n⚠️ Algunas pruebas fallaron. Revisa los errores arriba.")


if __name__ == "__main__":
    main()
