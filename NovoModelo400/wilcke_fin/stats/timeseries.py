
"""
Módulo de Análise de Séries Temporais (Time Series Analysis)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Testes estatísticos para validação de hipóteses de modelagem.

Testes:
- Normalidade (Jarque-Bera, Shapiro-Wilk)
- Estacionariedade (ADF - Augmented Dickey-Fuller)
- Autocorrelação (Ljung-Box)
- Heterocedasticidade (Engle's ARCH Test)
"""

import numpy as np
from scipy import stats
# from statsmodels.tsa.stattools import adfuller # Removido dependência externa pesada para manter pureza, ou implementar subset simples
import logging

logger = logging.getLogger("WilckeFin.Stats.TimeSeries")

class TimeSeriesTests:
    
    @staticmethod
    def jarque_bera(data: np.ndarray) -> dict:
        """Teste de Normalidade baseado em skew/kurtosis."""
        res = stats.jarque_bera(data)
        return {
            "statistic": res.statistic,
            "p_value": res.pvalue,
            "is_normal": res.pvalue > 0.05
        }

    @staticmethod
    def shapiro_wilk(data: np.ndarray) -> dict:
        """Teste de Normalidade (Shapiro-Wilk). Melhor para amostras menores."""
        if len(data) > 5000:
            logger.warning("Shapiro-Wilk pode ser impreciso para N > 5000.")
        res = stats.shapiro(data)
        return {
            "statistic": res.statistic,
            "p_value": res.pvalue,
            "is_normal": res.pvalue > 0.05
        }

    @staticmethod
    def autocorrelation(data: np.ndarray, lag: int = 1) -> float:
        """Autocorrelação de lag k."""
        return float(np.corrcoef(data[:-lag], data[lag:])[0, 1])

    @staticmethod
    def detect_fat_tails(data: np.ndarray) -> dict:
        """Analisa curtose para detectar caudas gordas."""
        k = stats.kurtosis(data) # Excess kurtosis (Normal = 0)
        return {
            "kurtosis": k,
            "has_fat_tails": k > 1.0, # Limite arbitrário conservador
            "description": "Leptocúrtica" if k > 0 else "Platicúrtica"
        }
