"""
Recolector de métricas del sistema en tiempo real.
Utiliza psutil para obtener información de CPU, RAM, disco y red.
"""

import psutil
import time
import pandas as pd
from datetime import datetime
import os
import json


class SystemMetricsCollector:
    """
    Clase para recolectar métricas del sistema operativo.

    Métricas recolectadas:
    - CPU: porcentaje de uso, frecuencia, conteo de procesos
    - RAM: porcentaje de uso, memoria disponible, memoria total
    - Disco: porcentaje de uso, lectura/escritura
    - Red: bytes enviados/recibidos
    """

    def __init__(self, interval=1):
        """
        Inicializa el recolector de métricas.

        Args:
            interval (int): Intervalo en segundos entre mediciones
        """
        self.interval = interval
        self.metrics_history = []

        # Guardar valores iniciales para calcular deltas
        self.prev_net_io = psutil.net_io_counters()
        self.prev_disk_io = psutil.disk_io_counters()
        self.start_time = time.time()

    def collect_single_sample(self):
        """
        Recolecta una muestra única de todas las métricas del sistema.

        Returns:
            dict: Diccionario con todas las métricas recolectadas
        """
        timestamp = datetime.now()

        # Métricas de CPU
        cpu_percent = psutil.cpu_percent(interval=0.5)
        cpu_freq = psutil.cpu_freq()
        cpu_count = psutil.cpu_count()

        # Métricas de RAM
        memory = psutil.virtual_memory()

        # Métricas de Disco
        disk = psutil.disk_usage('/')
        disk_io = psutil.disk_io_counters()

        # Calcular tasas de I/O de disco
        disk_read_rate = 0
        disk_write_rate = 0
        if self.prev_disk_io:
            time_delta = time.time() - self.start_time
            if time_delta > 0:
                disk_read_rate = (disk_io.read_bytes - self.prev_disk_io.read_bytes) / time_delta
                disk_write_rate = (disk_io.write_bytes - self.prev_disk_io.write_bytes) / time_delta

        # Métricas de Red
        net_io = psutil.net_io_counters()

        # Calcular tasas de red
        net_sent_rate = 0
        net_recv_rate = 0
        if self.prev_net_io:
            time_delta = time.time() - self.start_time
            if time_delta > 0:
                net_sent_rate = (net_io.bytes_sent - self.prev_net_io.bytes_sent) / time_delta
                net_recv_rate = (net_io.bytes_recv - self.prev_net_io.bytes_recv) / time_delta

        # Actualizar valores previos
        self.prev_net_io = net_io
        self.prev_disk_io = disk_io
        self.start_time = time.time()

        # Conteo de procesos
        process_count = len(psutil.pids())

        # Crear diccionario de métricas
        metrics = {
            'timestamp': timestamp,

            # CPU
            'cpu_percent': cpu_percent,
            'cpu_freq_current': cpu_freq.current if cpu_freq else 0,
            'cpu_count': cpu_count,

            # RAM
            'memory_percent': memory.percent,
            'memory_available_mb': memory.available / (1024 * 1024),
            'memory_total_mb': memory.total / (1024 * 1024),
            'memory_used_mb': memory.used / (1024 * 1024),

            # Disco
            'disk_percent': disk.percent,
            'disk_read_rate_mbps': disk_read_rate / (1024 * 1024),
            'disk_write_rate_mbps': disk_write_rate / (1024 * 1024),

            # Red
            'net_sent_rate_mbps': net_sent_rate / (1024 * 1024),
            'net_recv_rate_mbps': net_recv_rate / (1024 * 1024),

            # Procesos
            'process_count': process_count,
        }

        return metrics

    def collect_continuous(self, duration_seconds, save_path=None):
        """
        Recolecta métricas continuamente durante un período de tiempo.

        Args:
            duration_seconds (int): Duración de la recolección en segundos
            save_path (str, optional): Ruta donde guardar los datos CSV

        Returns:
            pd.DataFrame: DataFrame con todas las métricas recolectadas
        """
        print(f"Iniciando recolección de métricas por {duration_seconds} segundos...")
        print(f"Intervalo de muestreo: {self.interval} segundo(s)")

        start_time = time.time()
        samples_collected = 0

        while (time.time() - start_time) < duration_seconds:
            try:
                metrics = self.collect_single_sample()
                self.metrics_history.append(metrics)
                samples_collected += 1

                if samples_collected % 10 == 0:
                    elapsed = time.time() - start_time
                    remaining = duration_seconds - elapsed
                    print(f"Muestras recolectadas: {samples_collected} | "
                          f"Tiempo restante: {remaining:.1f}s")

                time.sleep(self.interval)

            except KeyboardInterrupt:
                print("\nRecolección interrumpida por el usuario.")
                break
            except Exception as e:
                print(f"Error durante la recolección: {e}")
                continue

        # Convertir a DataFrame
        df = pd.DataFrame(self.metrics_history)

        print(f"\nRecolección completada: {len(df)} muestras")

        # Guardar si se especificó una ruta
        if save_path:
            df.to_csv(save_path, index=False)
            print(f"Datos guardados en: {save_path}")

        return df

    def get_system_info(self):
        """
        Obtiene información general del sistema.

        Returns:
            dict: Información del sistema
        """
        import platform

        info = {
            'platform': platform.system(),
            'platform_version': platform.version(),
            'architecture': platform.machine(),
            'processor': platform.processor(),
            'cpu_count': psutil.cpu_count(logical=True),
            'cpu_count_physical': psutil.cpu_count(logical=False),
            'total_memory_gb': psutil.virtual_memory().total / (1024**3),
            'total_disk_gb': psutil.disk_usage('/').total / (1024**3),
        }

        return info

    def save_system_info(self, path):
        """
        Guarda información del sistema en un archivo JSON.

        Args:
            path (str): Ruta del archivo JSON
        """
        info = self.get_system_info()

        with open(path, 'w') as f:
            json.dump(info, f, indent=4)

        print(f"Información del sistema guardada en: {path}")


if __name__ == "__main__":
    # Ejemplo de uso
    collector = SystemMetricsCollector(interval=1)

    # Mostrar información del sistema
    print("=== INFORMACIÓN DEL SISTEMA ===")
    system_info = collector.get_system_info()
    for key, value in system_info.items():
        print(f"{key}: {value}")

    print("\n=== MUESTRA ÚNICA ===")
    sample = collector.collect_single_sample()
    for key, value in sample.items():
        if key != 'timestamp':
            print(f"{key}: {value:.2f}")
