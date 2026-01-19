
"""
Módulo de Métricas de Risco (Risk Metrics)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Cálculo de métricas de risco financeiro de padrão industrial.

Métricas:
- Value at Risk (VaR): Histórico, Paramétrico (Normal/Cornish-Fisher).
- Expected Shortfall (ES/CVaR): Média condicional das perdas.
- Drawdowns: Máximo, Duração.
- Momentos: Skewness, Kurtosis.
"""

import numpy as np
from scipy import stats
import logging

logger = logging.getLogger("WilckeFin.Stats.Risk")

class RiskMetrics:
    def __init__(self, returns: np.ndarray):
        """
        Args:
            returns: Array de retornos (simples ou log).
        """
        self.returns = returns
        self.mu = np.mean(returns)
        self.sigma = np.std(returns)
        self.skew = stats.skew(returns)
        self.kurt = stats.kurtosis(returns) # Excess kurtosis

    def var_historical(self, confidence: float = 0.95) -> float:
        """VaR Histórico (Percentil Empírico)."""
        if confidence > 1: confidence /= 100
        alpha = 1 - confidence
        return np.percentile(self.returns, alpha * 100)

    def var_parametric_gaussian(self, confidence: float = 0.95) -> float:
        """VaR Paramétrico (Suposição Normal)."""
        if confidence > 1: confidence /= 100
        alpha = 1 - confidence
        z_score = stats.norm.ppf(alpha)
        # VaR = mu + z*sigma (normalmente negativo para perda)
        return self.mu + z_score * self.sigma

    def var_cornish_fisher(self, confidence: float = 0.95) -> float:
        """
        VaR Cornish-Fisher (Ajustado para Skewness e Kurtosis).
        Mais preciso para distribuições não-normais (Fat Tails).
        """
        if confidence > 1: confidence /= 100
        alpha = 1 - confidence
        z = stats.norm.ppf(alpha)
        s = self.skew
        k = self.kurt
        
        # Expansão de Cornish-Fisher
        z_adj = z + (z**2 - 1)*s/6 + (z**3 - 3*z)*(k)/24 - (2*z**3 - 5*z)*(s**2)/36
        
        return self.mu + z_adj * self.sigma

    def expected_shortfall(self, confidence: float = 0.95) -> float:
        """CVaR / Expected Shortfall (Histórico)."""
        var_thresh = self.var_historical(confidence)
        losses = self.returns[self.returns <= var_thresh]
        
        if len(losses) == 0:
            return var_thresh
        return np.mean(losses)

    @staticmethod
    def calculate_drawdown(price_series: np.ndarray) -> np.ndarray:
        """Calcula série de drawdown."""
        peak = np.maximum.accumulate(price_series)
        dd = (price_series - peak) / peak
        return dd

    @staticmethod
    def max_drawdown(price_series: np.ndarray) -> float:
        dd = RiskMetrics.calculate_drawdown(price_series)
        return np.min(dd)
