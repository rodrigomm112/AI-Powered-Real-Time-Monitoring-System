"""
Sistema de logging para el proyecto.
"""

import logging
import os
from datetime import datetime


def setup_logger(name, log_dir='logs', level=logging.INFO):
    """
    Configura un logger para el proyecto.

    Args:
        name (str): Nombre del logger
        log_dir (str): Directorio para archivos de log
        level: Nivel de logging

    Returns:
        logging.Logger: Logger configurado
    """
    # Crear directorio de logs si no existe
    os.makedirs(log_dir, exist_ok=True)

    # Nombre del archivo de log con timestamp
    timestamp = datetime.now().strftime('%Y%m%d')
    log_file = os.path.join(log_dir, f'{name}_{timestamp}.log')

    # Crear logger
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Evitar duplicados
    if logger.handlers:
        return logger

    # Formato
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    # Handler para archivo
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)

    # Handler para consola
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    # Agregar handlers
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


if __name__ == "__main__":
    # Ejemplo de uso
    logger = setup_logger('test')
    logger.info("Logger configurado correctamente")
