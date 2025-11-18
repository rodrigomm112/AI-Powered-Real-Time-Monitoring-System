"""
Dashboard de Streamlit para el Sistema de Monitoreo en Tiempo Real.

Este dashboard muestra:
- Métricas del sistema en tiempo real
- Predicciones de sobrecarga
- Visualizaciones interactivas
- Histórico de predicciones
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import os
import sys
from datetime import datetime, timedelta

# Agregar src al path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_collector.collector import SystemMetricsCollector
from preprocessing.preprocessor import DataPreprocessor
from models.random_forest_model import RandomForestOverloadPredictor
from models.lstm_model import LSTMOverloadPredictor
from prediction.predictor import RealtimePredictor

# Configuración de la página
st.set_page_config(
    page_title="Sistema de Monitoreo con IA",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS personalizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .overload-alert {
        background-color: #ff4b4b;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        text-align: center;
    }
    .normal-status {
        background-color: #00cc00;
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        font-weight: bold;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_preprocessor(model_type='rf'):
    """
    Carga el modelo y preprocesador entrenados.

    Args:
        model_type (str): Tipo de modelo ('rf' o 'lstm')

    Returns:
        tuple: (modelo, preprocesador)
    """
    try:
        # Cargar preprocesador
        preprocessor = DataPreprocessor()
        preprocessor.load_scaler('data/models_trained/scaler.pkl')

        # Cargar modelo según tipo
        if model_type == 'rf':
            model = RandomForestOverloadPredictor()
            model.load_model('data/models_trained/random_forest_model.pkl')
        elif model_type == 'lstm':
            model = LSTMOverloadPredictor()
            model.load_model('data/models_trained/lstm_model')
        else:
            raise ValueError(f"Tipo de modelo no válido: {model_type}")

        return model, preprocessor

    except Exception as e:
        st.error(f"Error al cargar el modelo: {e}")
        st.info("Asegúrate de haber entrenado el modelo primero ejecutando: python train_model.py")
        return None, None


def plot_gauge_chart(value, title, max_value=100, threshold=80):
    """
    Crea un gráfico de gauge (medidor).

    Args:
        value (float): Valor actual
        title (str): Título del gauge
        max_value (float): Valor máximo
        threshold (float): Umbral de alerta

    Returns:
        plotly.graph_objects.Figure: Figura del gauge
    """
    color = "red" if value > threshold else "green"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 20}},
        delta={'reference': threshold},
        gauge={
            'axis': {'range': [None, max_value], 'tickwidth': 1},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, threshold], 'color': 'lightgreen'},
                {'range': [threshold, max_value], 'color': 'lightcoral'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': threshold
            }
        }
    ))

    fig.update_layout(
        height=250,
        margin=dict(l=10, r=10, t=50, b=10)
    )

    return fig


def plot_time_series(df, columns, title):
    """
    Crea un gráfico de series temporales.

    Args:
        df (pd.DataFrame): DataFrame con datos
        columns (list): Columnas a graficar
        title (str): Título del gráfico

    Returns:
        plotly.graph_objects.Figure: Figura de la serie temporal
    """
    fig = go.Figure()

    for col in columns:
        if col in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index,
                y=df[col],
                mode='lines',
                name=col.replace('_', ' ').title()
            ))

    fig.update_layout(
        title=title,
        xaxis_title="Tiempo",
        yaxis_title="Valor",
        hovermode='x unified',
        height=300
    )

    return fig


def main():
    """Función principal del dashboard."""

    # Header
    st.markdown('<p class="main-header">📊 Sistema de Monitoreo en Tiempo Real con IA</p>',
                unsafe_allow_html=True)

    # Sidebar
    st.sidebar.header("⚙️ Configuración")

    # Selección de modelo
    model_type = st.sidebar.selectbox(
        "Modelo de Predicción",
        options=['rf', 'lstm'],
        format_func=lambda x: 'Random Forest' if x == 'rf' else 'LSTM',
        index=0
    )

    # Parámetros de monitoreo
    st.sidebar.subheader("Parámetros de Monitoreo")
    update_interval = st.sidebar.slider(
        "Intervalo de actualización (segundos)",
        min_value=1,
        max_value=10,
        value=2
    )

    history_size = st.sidebar.slider(
        "Tamaño del histórico (muestras)",
        min_value=10,
        max_value=100,
        value=30
    )

    # Cargar modelo y preprocesador
    model, preprocessor = load_model_and_preprocessor(model_type)

    if model is None or preprocessor is None:
        st.stop()

    # Inicializar estados de sesión
    if 'metrics_history' not in st.session_state:
        st.session_state.metrics_history = []

    if 'predictions_history' not in st.session_state:
        st.session_state.predictions_history = []

    if 'predictor' not in st.session_state:
        sequence_length = 10 if model_type == 'lstm' else 1
        st.session_state.predictor = RealtimePredictor(
            model=model,
            preprocessor=preprocessor,
            sequence_length=sequence_length,
            model_type=model_type
        )

    # Botones de control
    col1, col2, col3 = st.sidebar.columns(3)

    with col1:
        start_monitoring = st.button("▶️ Iniciar", use_container_width=True)

    with col2:
        if st.button("⏸️ Pausar", use_container_width=True):
            st.session_state['monitoring'] = False

    with col3:
        if st.button("🔄 Limpiar", use_container_width=True):
            st.session_state.metrics_history = []
            st.session_state.predictions_history = []
            st.session_state.predictor.clear_history()
            st.rerun()

    if start_monitoring:
        st.session_state['monitoring'] = True

    # Información del modelo
    st.sidebar.subheader("📈 Información del Modelo")
    if hasattr(model, 'metrics') and model.metrics:
        st.sidebar.metric("Accuracy", f"{model.metrics.get('accuracy', 0):.3f}")
        st.sidebar.metric("Precision", f"{model.metrics.get('precision', 0):.3f}")
        st.sidebar.metric("Recall", f"{model.metrics.get('recall', 0):.3f}")
        st.sidebar.metric("F1-Score", f"{model.metrics.get('f1_score', 0):.3f}")

    # Layout principal
    if st.session_state.get('monitoring', False):

        # Recolectar métricas y hacer predicción
        try:
            result = st.session_state.predictor.predict_single()
            current_metrics = st.session_state.predictor.get_current_metrics()

            # Agregar timestamp a current_metrics si no existe
            if 'timestamp' not in current_metrics:
                current_metrics['timestamp'] = datetime.now()

            # Agregar a históricos
            st.session_state.metrics_history.append(current_metrics)
            st.session_state.predictions_history.append(result)

            # Limitar tamaño del histórico
            if len(st.session_state.metrics_history) > history_size:
                st.session_state.metrics_history.pop(0)
            if len(st.session_state.predictions_history) > history_size:
                st.session_state.predictions_history.pop(0)

        except Exception as e:
            st.error(f"Error en la recolección: {e}")
            result = None
            current_metrics = None

    else:
        result = None
        current_metrics = None

    # Mostrar estado actual
    st.subheader("🎯 Estado del Sistema")

    if result:
        if result['status'] == 'overload':
            st.markdown(
                f'<div class="overload-alert">⚠️ ALERTA: SOBRECARGA DETECTADA (Probabilidad: {result["probability"]*100:.1f}%)</div>',
                unsafe_allow_html=True
            )
        elif result['status'] == 'normal':
            st.markdown(
                f'<div class="normal-status">✅ Sistema Normal (Probabilidad de sobrecarga: {result["probability"]*100:.1f}%)</div>',
                unsafe_allow_html=True
            )
        elif result['status'] == 'warming_up':
            st.info(f"🔄 Calentando modelo... Faltan {result.get('samples_needed', 0)} muestras")

    # Métricas en tiempo real
    st.subheader("📊 Métricas en Tiempo Real")

    if current_metrics:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            fig_cpu = plot_gauge_chart(
                current_metrics['cpu_percent'],
                "CPU %",
                max_value=100,
                threshold=80
            )
            st.plotly_chart(fig_cpu, use_container_width=True)

        with col2:
            fig_mem = plot_gauge_chart(
                current_metrics['memory_percent'],
                "Memoria %",
                max_value=100,
                threshold=85
            )
            st.plotly_chart(fig_mem, use_container_width=True)

        with col3:
            fig_disk = plot_gauge_chart(
                current_metrics['disk_percent'],
                "Disco %",
                max_value=100,
                threshold=90
            )
            st.plotly_chart(fig_disk, use_container_width=True)

        with col4:
            fig_proc = plot_gauge_chart(
                current_metrics['process_count'],
                "Procesos",
                max_value=500,
                threshold=300
            )
            st.plotly_chart(fig_proc, use_container_width=True)

        # Métricas adicionales en texto
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Memoria Disponible",
                f"{current_metrics['memory_available_mb']:.1f} MB"
            )
            st.metric(
                "Red - Recepción",
                f"{current_metrics['net_recv_rate_mbps']:.2f} MB/s"
            )

        with col2:
            st.metric(
                "Frecuencia CPU",
                f"{current_metrics['cpu_freq_current']:.0f} MHz"
            )
            st.metric(
                "Red - Envío",
                f"{current_metrics['net_sent_rate_mbps']:.2f} MB/s"
            )

        with col3:
            st.metric(
                "Disco - Lectura",
                f"{current_metrics['disk_read_rate_mbps']:.2f} MB/s"
            )
            st.metric(
                "Disco - Escritura",
                f"{current_metrics['disk_write_rate_mbps']:.2f} MB/s"
            )

    # Gráficos de histórico
    if st.session_state.metrics_history:

        st.subheader("📈 Histórico de Métricas")

        df_history = pd.DataFrame(st.session_state.metrics_history)

        # Gráfico de métricas principales
        col1, col2 = st.columns(2)

        with col1:
            fig_cpu_hist = plot_time_series(
                df_history,
                ['cpu_percent'],
                "Histórico de CPU"
            )
            st.plotly_chart(fig_cpu_hist, use_container_width=True)

        with col2:
            fig_mem_hist = plot_time_series(
                df_history,
                ['memory_percent'],
                "Histórico de Memoria"
            )
            st.plotly_chart(fig_mem_hist, use_container_width=True)

        # Gráfico de predicciones
        if st.session_state.predictions_history:
            st.subheader("🔮 Histórico de Predicciones")

            df_predictions = pd.DataFrame(st.session_state.predictions_history)

            fig_pred = go.Figure()

            # Probabilidad de sobrecarga
            fig_pred.add_trace(go.Scatter(
                y=df_predictions['probability'],
                mode='lines+markers',
                name='Probabilidad',
                line=dict(color='blue', width=2),
                fill='tozeroy'
            ))

            # Línea de umbral
            fig_pred.add_hline(
                y=0.5,
                line_dash="dash",
                line_color="red",
                annotation_text="Umbral de Sobrecarga"
            )

            fig_pred.update_layout(
                title="Probabilidad de Sobrecarga en el Tiempo",
                xaxis_title="Muestra",
                yaxis_title="Probabilidad",
                height=300
            )

            st.plotly_chart(fig_pred, use_container_width=True)

            # Estadísticas de predicciones
            summary = st.session_state.predictor.get_predictions_summary()

            col1, col2, col3, col4 = st.columns(4)

            with col1:
                st.metric("Total Predicciones", summary['total_predictions'])

            with col2:
                st.metric("Alertas de Sobrecarga", summary['overload_count'])

            with col3:
                st.metric("Estados Normales", summary['normal_count'])

            with col4:
                st.metric(
                    "Probabilidad Promedio",
                    f"{summary['avg_probability']*100:.1f}%"
                )

    # Auto-refresh
    if st.session_state.get('monitoring', False):
        time.sleep(update_interval)
        st.rerun()

    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>"
        "Sistema de Monitoreo en Tiempo Real con IA | Desarrollado con Python, Streamlit y Machine Learning"
        "</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
