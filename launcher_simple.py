"""
Launcher simple (consola) para el Sistema de Monitoreo con IA
"""

import os
import sys
import subprocess


def clear_screen():
    """Limpia la pantalla."""
    os.system('cls' if os.name == 'nt' else 'clear')


def print_header():
    """Imprime el encabezado."""
    clear_screen()
    print("=" * 60)
    print("  SISTEMA DE MONITOREO EN TIEMPO REAL CON IA")
    print("  Proyecto de Tesis")
    print("=" * 60)
    print()


def print_menu():
    """Imprime el menú."""
    print("  [1] Instalar dependencias (primera vez)")
    print("  [2] Recolectar datos del sistema (10 min)")
    print("  [3] Entrenar modelos de IA (5-7 min)")
    print("  [4] Ejecutar dashboard web")
    print("  [5] Generar carga del sistema (opcional)")
    print()
    print("  [6] Verificar instalación")
    print("  [7] Ver resultados (métricas y gráficos)")
    print("  [8] Limpiar datos y reiniciar")
    print()
    print("  [9] Ayuda y documentación")
    print("  [0] Salir")
    print()
    print("=" * 60)
    print()


def run_command(command):
    """Ejecuta un comando."""
    try:
        subprocess.run(command, shell=True, check=True)
        input("\nPresiona Enter para continuar...")
    except subprocess.CalledProcessError as e:
        print(f"\nError: {e}")
        input("\nPresiona Enter para continuar...")
    except KeyboardInterrupt:
        print("\n\nOperación cancelada por el usuario")
        input("\nPresiona Enter para continuar...")


def instalar():
    """Instala dependencias."""
    print("\n=== INSTALANDO DEPENDENCIAS ===\n")

    if not os.path.exists('venv'):
        print("Creando entorno virtual...")
        run_command('python -m venv venv')

    print("Instalando dependencias...")
    run_command('venv\\Scripts\\pip install -r requirements.txt')


def recolectar():
    """Recolecta datos."""
    print("\n=== RECOLECCIÓN DE DATOS ===\n")

    if not os.path.exists('venv'):
        print("ERROR: Entorno virtual no encontrado")
        print("Primero ejecuta la opción [1] Instalar dependencias")
        input("\nPresiona Enter para continuar...")
        return

    print("Recolectando datos por 10 minutos...")
    print("\nIMPORTANTE:")
    print("  - Primeros 3 min: deja el PC tranquilo")
    print("  - Siguientes 7 min: abre apps, navega, etc.")
    print()

    run_command('venv\\Scripts\\python collect_data.py --duration 600')


def entrenar():
    """Entrena modelos."""
    print("\n=== ENTRENAMIENTO DE MODELOS ===\n")

    if not os.path.exists('data/raw/system_metrics.csv'):
        print("ERROR: No se encontraron datos")
        print("Primero ejecuta la opción [2] Recolectar datos")
        input("\nPresiona Enter para continuar...")
        return

    print("Entrenando modelos de IA...")
    run_command('venv\\Scripts\\python train_model.py --model both')


def dashboard():
    """Ejecuta dashboard."""
    print("\n=== DASHBOARD WEB ===\n")

    if not os.path.exists('data/models_trained'):
        print("ERROR: No se encontraron modelos entrenados")
        print("Primero ejecuta la opción [3] Entrenar modelos")
        input("\nPresiona Enter para continuar...")
        return

    print("Iniciando dashboard...")
    print("Se abrirá en: http://localhost:8501")
    print("\nPresiona Ctrl+C para detener")
    print()

    run_command('venv\\Scripts\\streamlit run app.py')


def generar_carga():
    """Genera carga."""
    print("\n=== GENERAR CARGA DEL SISTEMA ===\n")
    print("Generando carga de CPU por 5 minutos...")
    run_command('venv\\Scripts\\python generate_load.py --type cpu --duration 300')


def verificar():
    """Verifica sistema."""
    print("\n=== VERIFICACIÓN DEL SISTEMA ===\n")
    run_command('venv\\Scripts\\python test_system.py')


def ver_resultados():
    """Muestra resultados."""
    print("\n=== RESULTADOS ===\n")

    if not os.path.exists('data/models_trained'):
        print("ERROR: No se encontraron resultados")
        print("Primero entrena los modelos (opción 3)")
        input("\nPresiona Enter para continuar...")
        return

    print("Abriendo archivos de resultados...")

    if os.path.exists('data/models_trained/rf_metrics.json'):
        os.startfile('data/models_trained/rf_metrics.json')

    if os.path.exists('data/models_trained/lstm_metrics.json'):
        os.startfile('data/models_trained/lstm_metrics.json')

    if os.path.exists('data/models_trained/plots'):
        os.startfile('data/models_trained/plots')

    print("✅ Archivos abiertos")
    input("\nPresiona Enter para continuar...")


def limpiar():
    """Limpia datos."""
    print("\n=== LIMPIAR DATOS ===\n")
    print("ADVERTENCIA: Esto eliminará:")
    print("  - Datos recolectados")
    print("  - Modelos entrenados")
    print("  - Gráficos generados")
    print()

    confirmar = input("¿Estás seguro? (S/N): ")

    if confirmar.upper() != 'S':
        print("Operación cancelada")
        input("\nPresiona Enter para continuar...")
        return

    print("\nLimpiando archivos...")

    try:
        import glob
        for pattern in [
            'data/raw/*.csv',
            'data/processed/*.csv',
            'data/models_trained/*.pkl',
            'data/models_trained/*.h5',
            'data/models_trained/*.json',
            'data/models_trained/plots/*.png'
        ]:
            for file in glob.glob(pattern):
                os.remove(file)
                print(f"  Eliminado: {file}")

        print("\n✅ Limpieza completada")
    except Exception as e:
        print(f"\nError: {e}")

    input("\nPresiona Enter para continuar...")


def ayuda():
    """Muestra ayuda."""
    print("\n=== AYUDA Y DOCUMENTACIÓN ===\n")
    print("Documentación disponible:")
    print("  - WELCOME.md: Página de bienvenida")
    print("  - README.md: Documentación completa")
    print("  - TESIS_GUIDE.md: Guía para la tesis")
    print()
    print("Flujo recomendado:")
    print("  1. Instalar dependencias (opción 1)")
    print("  2. Verificar instalación (opción 6)")
    print("  3. Recolectar datos (opción 2)")
    print("  4. Entrenar modelos (opción 3)")
    print("  5. Ver resultados (opción 7)")
    print("  6. Ejecutar dashboard (opción 4)")
    print()

    if os.path.exists('WELCOME.md'):
        os.startfile('WELCOME.md')

    input("\nPresiona Enter para continuar...")


def main():
    """Función principal."""
    while True:
        print_header()
        print_menu()

        opcion = input("Selecciona una opción (0-9): ")

        if opcion == '1':
            instalar()
        elif opcion == '2':
            recolectar()
        elif opcion == '3':
            entrenar()
        elif opcion == '4':
            dashboard()
        elif opcion == '5':
            generar_carga()
        elif opcion == '6':
            verificar()
        elif opcion == '7':
            ver_resultados()
        elif opcion == '8':
            limpiar()
        elif opcion == '9':
            ayuda()
        elif opcion == '0':
            print("\n¡Éxito con tu tesis! 🎓")
            break
        else:
            print("\nOpción inválida")
            input("\nPresiona Enter para continuar...")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nPrograma terminado por el usuario")
        sys.exit(0)
