"""
Launcher GUI para el Sistema de Monitoreo con IA
Interfaz gráfica simple que reemplaza el menú .BAT
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import subprocess
import os
import sys
import threading


class MonitoringSystemLauncher:
    """Launcher con interfaz gráfica para el sistema de monitoreo."""

    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Monitoreo con IA - Launcher")
        self.root.geometry("700x600")
        self.root.resizable(False, False)

        # Configurar estilo
        self.setup_styles()

        # Crear interfaz
        self.create_header()
        self.create_buttons()
        self.create_console()
        self.create_status_bar()

        # Verificar Python
        self.check_python()

    def setup_styles(self):
        """Configura estilos visuales."""
        style = ttk.Style()
        style.theme_use('clam')

        # Colores
        style.configure('Header.TLabel',
                       font=('Arial', 16, 'bold'),
                       foreground='#1f77b4',
                       padding=10)

        style.configure('Action.TButton',
                       font=('Arial', 10),
                       padding=10)

    def create_header(self):
        """Crea el encabezado."""
        header_frame = ttk.Frame(self.root)
        header_frame.pack(fill='x', padx=10, pady=10)

        title = ttk.Label(
            header_frame,
            text="📊 Sistema de Monitoreo con IA",
            style='Header.TLabel'
        )
        title.pack()

        subtitle = ttk.Label(
            header_frame,
            text="Proyecto de Tesis - Predicción de Sobrecarga del Sistema",
            font=('Arial', 9)
        )
        subtitle.pack()

    def create_buttons(self):
        """Crea los botones de acción."""
        button_frame = ttk.Frame(self.root)
        button_frame.pack(fill='both', expand=True, padx=10, pady=5)

        # Definir botones
        buttons = [
            ("🔧 Instalar Dependencias", self.install, "Instala todo (primera vez, 3-5 min)"),
            ("📊 Recolectar Datos", self.collect_data, "Recolecta métricas (10 min)"),
            ("🧠 Entrenar Modelos", self.train_models, "Entrena IA (5-7 min)"),
            ("🌐 Ejecutar Dashboard", self.run_dashboard, "Abre aplicación web"),
            ("🔥 Generar Carga", self.generate_load, "Carga artificial (opcional)"),
            ("✅ Verificar Sistema", self.verify_system, "Verifica instalación"),
            ("📈 Ver Resultados", self.show_results, "Métricas y gráficos"),
            ("📚 Ayuda", self.show_help, "Documentación"),
        ]

        # Crear botones en grid
        for i, (text, command, tooltip) in enumerate(buttons):
            row = i // 2
            col = i % 2

            btn = ttk.Button(
                button_frame,
                text=text,
                command=command,
                style='Action.TButton',
                width=30
            )
            btn.grid(row=row, column=col, padx=5, pady=5, sticky='ew')

            # Tooltip (descripción)
            self.create_tooltip(btn, tooltip)

        # Configurar grid
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

    def create_console(self):
        """Crea la consola de salida."""
        console_frame = ttk.LabelFrame(self.root, text="Consola de Salida", padding=5)
        console_frame.pack(fill='both', expand=True, padx=10, pady=5)

        self.console = scrolledtext.ScrolledText(
            console_frame,
            height=10,
            bg='black',
            fg='lime',
            font=('Consolas', 9),
            wrap='word'
        )
        self.console.pack(fill='both', expand=True)

        # Hacer read-only
        self.console.config(state='disabled')

        self.log("🎉 Sistema listo. Selecciona una acción arriba.")

    def create_status_bar(self):
        """Crea la barra de estado."""
        self.status_var = tk.StringVar()
        self.status_var.set("Estado: Listo")

        status_bar = ttk.Label(
            self.root,
            textvariable=self.status_var,
            relief='sunken',
            anchor='w',
            padding=5
        )
        status_bar.pack(fill='x', side='bottom')

    def create_tooltip(self, widget, text):
        """Crea un tooltip para un widget."""
        def on_enter(event):
            self.status_var.set(text)

        def on_leave(event):
            self.status_var.set("Estado: Listo")

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    def log(self, message):
        """Escribe en la consola."""
        self.console.config(state='normal')
        self.console.insert('end', f"{message}\n")
        self.console.see('end')
        self.console.config(state='disabled')

    def run_command(self, command, cwd=None):
        """Ejecuta un comando en la consola."""
        def execute():
            try:
                self.log(f"\n▶ Ejecutando: {command}\n")

                process = subprocess.Popen(
                    command,
                    shell=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    cwd=cwd,
                    text=True,
                    bufsize=1
                )

                # Leer salida en tiempo real
                for line in process.stdout:
                    self.log(line.rstrip())

                process.wait()

                if process.returncode == 0:
                    self.log("\n✅ Completado exitosamente\n")
                else:
                    self.log(f"\n⚠️ Terminó con código: {process.returncode}\n")

            except Exception as e:
                self.log(f"\n❌ Error: {e}\n")
                messagebox.showerror("Error", str(e))

        # Ejecutar en thread separado
        thread = threading.Thread(target=execute, daemon=True)
        thread.start()

    def check_python(self):
        """Verifica que Python esté instalado."""
        try:
            result = subprocess.run(
                ['python', '--version'],
                capture_output=True,
                text=True
            )
            version = result.stdout.strip()
            self.log(f"✅ Python detectado: {version}")
        except:
            self.log("⚠️ Python no detectado. Instala Python 3.8-3.11")
            messagebox.showwarning(
                "Python no encontrado",
                "Por favor instala Python 3.8-3.11\nDesde: https://www.python.org/downloads/"
            )

    def install(self):
        """Instala dependencias."""
        if not os.path.exists('venv'):
            self.log("Creando entorno virtual...")
            self.run_command('python -m venv venv')

        self.log("Instalando dependencias...")
        if os.name == 'nt':  # Windows
            self.run_command('venv\\Scripts\\pip install -r requirements.txt')
        else:
            self.run_command('venv/bin/pip install -r requirements.txt')

    def collect_data(self):
        """Recolecta datos."""
        if not os.path.exists('venv'):
            messagebox.showwarning(
                "Entorno no encontrado",
                "Primero instala las dependencias"
            )
            return

        self.log("Recolectando datos del sistema...")
        self.log("Durante los próximos 10 minutos:")
        self.log("  - Primeros 3 min: deja el PC tranquilo")
        self.log("  - Siguientes 7 min: abre apps, navega, etc.\n")

        if os.name == 'nt':
            self.run_command('venv\\Scripts\\python collect_data.py --duration 600')
        else:
            self.run_command('venv/bin/python collect_data.py --duration 600')

    def train_models(self):
        """Entrena modelos."""
        if not os.path.exists('data/raw/system_metrics.csv'):
            messagebox.showwarning(
                "Sin datos",
                "Primero recolecta datos del sistema"
            )
            return

        self.log("Entrenando modelos de IA...")

        if os.name == 'nt':
            self.run_command('venv\\Scripts\\python train_model.py --model both')
        else:
            self.run_command('venv/bin/python train_model.py --model both')

    def run_dashboard(self):
        """Ejecuta el dashboard."""
        if not os.path.exists('data/models_trained'):
            messagebox.showwarning(
                "Sin modelos",
                "Primero entrena los modelos"
            )
            return

        self.log("Iniciando dashboard web...")
        self.log("Se abrirá en: http://localhost:8501\n")

        if os.name == 'nt':
            self.run_command('venv\\Scripts\\streamlit run app.py')
        else:
            self.run_command('venv/bin/streamlit run app.py')

    def generate_load(self):
        """Genera carga del sistema."""
        self.log("Generando carga artificial...")

        if os.name == 'nt':
            self.run_command('venv\\Scripts\\python generate_load.py --type cpu --duration 300')
        else:
            self.run_command('venv/bin/python generate_load.py --type cpu --duration 300')

    def verify_system(self):
        """Verifica el sistema."""
        self.log("Verificando instalación...")

        if os.name == 'nt':
            self.run_command('venv\\Scripts\\python test_system.py')
        else:
            self.run_command('venv/bin/python test_system.py')

    def show_results(self):
        """Muestra resultados."""
        if not os.path.exists('data/models_trained'):
            messagebox.showinfo(
                "Sin resultados",
                "Primero entrena los modelos"
            )
            return

        # Abrir métricas
        if os.path.exists('data/models_trained/rf_metrics.json'):
            os.startfile('data/models_trained/rf_metrics.json')

        if os.path.exists('data/models_trained/lstm_metrics.json'):
            os.startfile('data/models_trained/lstm_metrics.json')

        # Abrir carpeta de gráficos
        if os.path.exists('data/models_trained/plots'):
            os.startfile('data/models_trained/plots')

        self.log("✅ Archivos de resultados abiertos")

    def show_help(self):
        """Muestra ayuda."""
        help_text = """
Sistema de Monitoreo con IA - Ayuda

FLUJO RECOMENDADO:

1. Instalar Dependencias (primera vez, 3-5 min)
   → Instala Python, librerías, etc.

2. Recolectar Datos (10 min)
   → Captura métricas del sistema
   → Genera datos normales y de sobrecarga

3. Entrenar Modelos (5-7 min)
   → Entrena Random Forest y LSTM
   → Genera métricas y gráficos

4. Ver Resultados
   → Abre métricas JSON
   → Muestra gráficos PNG

5. Ejecutar Dashboard
   → Aplicación web en tiempo real
   → URL: http://localhost:8501

DOCUMENTACIÓN:
- WELCOME.md: Bienvenida
- README.md: Documentación completa
- TESIS_GUIDE.md: Guía para tesis
        """

        messagebox.showinfo("Ayuda", help_text)

        # Abrir WELCOME.md
        if os.path.exists('WELCOME.md'):
            os.startfile('WELCOME.md')


def main():
    """Función principal."""
    root = tk.Tk()
    app = MonitoringSystemLauncher(root)
    root.mainloop()


if __name__ == "__main__":
    main()
