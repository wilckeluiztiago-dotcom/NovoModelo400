
"""
Módulo de Esquemas de Discretização (Discretization Schemes)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Fornece implementações numéricas abstratas para resolver SDEs.
Focadp em suportar esquemas de alta ordem para maior precisão.

Esquemas:
- Euler-Maruyama (Ordem 0.5 forte, 1.0 fraca)
- Milstein (Ordem 1.0 forte) - Requer derivada da difusão.
- Runge-Kutta Estocástico (SRK) - Livre de derivadas.

Teoria:
Dada dS = a(t,S)dt + b(t,S)dW:
Euler: S_{n+1} = S_n + a*dt + b*dW
Milstein: S_{n+1} = Euler + 0.5*b*b'*(dW^2 - dt)
"""

import numpy as np
import logging
from typing import Callable, Optional

logger = logging.getLogger("WilckeFin.Engine.Discretization")

class DiscretizationScheme:
    """Namespace para algoritmos de passo."""
    
    @staticmethod
    def euler_maruyama_step(S: np.ndarray, 
                            drift: np.ndarray, 
                            diffusion: np.ndarray, 
                            dt: float, 
                            dW: np.ndarray) -> np.ndarray:
        """
        Passo padrão de Euler-Maruyama.
        """
        return S + drift * dt + diffusion * dW

    @staticmethod
    def milstein_step(S: np.ndarray, 
                      drift: np.ndarray, 
                      diffusion: np.ndarray, 
                      diffusion_derivative: np.ndarray,
                      dt: float, 
                      dW: np.ndarray) -> np.ndarray:
        """
        Passo de Milstein.
        Termo de correção: 0.5 * b * b' * (dW^2 - dt)
        Melhora convergência forte.
        """
        correction = 0.5 * diffusion * diffusion_derivative * (dW**2 - dt)
        return S + drift * dt + diffusion * dW + correction

    @staticmethod
    def stochastic_runge_kutta_step(drift_func: Callable,
                                    diff_func: Callable,
                                    t: float,
                                    S: np.ndarray,
                                    dt: float,
                                    dW: np.ndarray) -> np.ndarray:
        """
        Método SRK de Ordem 1 (Livre de Derivadas).
        Equivale a Milstein mas estima a derivada numericamente.
        
        Suporte: S_{t+1} = S_n + a*dt + b*dW + 0.5/sqrt(dt) * (b(S_aux) - b(S)) * (dW^2 - dt)
        Onde S_aux = S_n + a*dt + b*sqrt(dt)
        """
        a = drift_func(t, S)
        b = diff_func(t, S)
        
        sqrt_dt = np.sqrt(dt)
        S_aux = S + a*dt + b*sqrt_dt
        
        b_aux = diff_func(t, S_aux)
        
        correction = (0.5 / sqrt_dt) * (b_aux - b) * (dW**2 - dt)
        
        return S + a*dt + b*dW + correction

class SchemeSelector:
    @staticmethod
    def get_step_function(scheme_name: str):
        if scheme_name == 'euler':
            return DiscretizationScheme.euler_maruyama_step
        elif scheme_name == 'milstein':
            return DiscretizationScheme.milstein_step
        elif scheme_name == 'srk':
            return DiscretizationScheme.stochastic_runge_kutta_step
        else:
            raise ValueError(f"Esquema desconhecido: {scheme_name}")
