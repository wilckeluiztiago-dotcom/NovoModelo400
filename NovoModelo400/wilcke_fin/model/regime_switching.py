
"""
Módulo de Mudança de Regime de Markov (Regime Switching)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Este módulo implementa modelos de Mudança de Regime (Markov Regime Switching),
onde os parâmetros do processo estocástico dependem de uma cadeia de Markov oculta
com N estados (ex: 'Alta Volatilidade', 'Baixa Volatilidade').

Conteúdo:
- MarkovChainGenerator: Simula a evolução da cadeia de Markov.
- RegimeSwitchingGBM: Geometric Brownian Motion com parâmetros dependentes de estado.
- TransitionMatrixValidator: Validação de matrizes estocásticas.

Teoria:
O processo segue:
dS_t = mu(s_t) * S_t * dt + sigma(s_t) * S_t * dW_t

Onde s_t é uma cadeia de Markov contínua ou discreta com Matriz de Transição P.
"""

import numpy as np
import logging
from typing import List, Dict, Union
from dataclasses import dataclass
from .sde_base import SDEModelBase, ValidationUtils

logger = logging.getLogger("WilckeFin.Model.RegimeSwitching")

class TransitionMatrixValidator:
    """Valida propriedades de matrizes de transição de Markov."""
    @staticmethod
    def validate(matrix: np.ndarray) -> bool:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            logger.error("Matriz de transição deve ser quadrada.")
            return False
        
        # Soma das linhas deve ser 1 (ou muito próximo)
        row_sums = np.sum(matrix, axis=1)
        if not np.allclose(row_sums, 1.0):
            logger.error(f"Linhas da matriz de transição não somam 1: {row_sums}")
            return False
            
        if np.any(matrix < 0) or np.any(matrix > 1):
            logger.error("Probabilidades devem estar entre 0 e 1.")
            return False
            
        return True

class MarkovChainGenerator:
    """
    Simula trajetórias de estados para uma Cadeia de Markov.
    """
    def __init__(self, transition_matrix: np.ndarray, state_names: List[str]):
        if not TransitionMatrixValidator.validate(transition_matrix):
            raise ValueError("Matriz de Transição Inválida")
            
        # Converter para float64 para precisão
        self.P = transition_matrix.astype(np.float64)
        self.states = state_names
        self.n_states = len(state_names)
        
        # Calcular Probabilidades Acumuladas para amostragem eficiente
        self.P_cumsum = np.cumsum(self.P, axis=1)

    def generate_path(self, steps: int, initial_state: int = 0) -> np.ndarray:
        """
        Gera um caminho de estados (índices 0 a N-1).
        """
        path = np.zeros(steps + 1, dtype=int)
        path[0] = initial_state
        
        current_state = initial_state
        
        # Amostragem vetorizada seria complexa devido à dependência temporal.
        # Loop otimizado é necessário.
        rand_vals = np.random.rand(steps)
        
        for t in range(steps):
            # Encontrar próximo estado baseado na linha atual da matriz
            # np.searchsorted é eficiente para encontrar índice na CDF
            next_state_idx = np.searchsorted(self.P_cumsum[current_state], rand_vals[t])
            # Gararntir limites (embora searchsorted deva retornar válido se P soma 1)
            next_state_idx = min(next_state_idx, self.n_states - 1)
            
            path[t+1] = next_state_idx
            current_state = next_state_idx
            
        return path

    def generate_paths_vectorized(self, steps: int, n_paths: int, initial_state: int = 0) -> np.ndarray:
        """
        Gera múltiplos caminhos de estados.
        Retorna matriz (steps+1, n_paths).
        """
        paths = np.zeros((steps + 1, n_paths), dtype=int)
        paths[0, :] = initial_state
        
        current_states = np.full(n_paths, initial_state, dtype=int)
        rand_vals = np.random.rand(steps, n_paths)
        
        for t in range(steps):
            # Para cada caminho, determinar transição.
            # Isso é lento em Python puro.
            # TODO: Otimizar com Numba/Cython em versão futura.
            
            # Abordagem semi-vetorizada: Iterar sobre estados possíveis (N pequeno)
            next_states = np.zeros(n_paths, dtype=int)
            for s in range(self.n_states):
                # Máscara para caminhos que estão atualmente no estado 's'
                mask = (current_states == s)
                if not np.any(mask): continue
                
                # Amostragem para estes caminhos
                # P[s] é a CDF do estado s
                r = rand_vals[t, mask]
                next_s = np.searchsorted(self.P_cumsum[s], r)
                next_states[mask] = next_s
            
            paths[t+1] = next_states
            current_states = next_states
            
        return paths

class RegimeSwitchingGBM(SDEModelBase):
    """
    Geometric Brownian Motion with Regime Switching.
    Parâmetros mu e sigma mudam conforme o estado da cadeia de Markov.
    """
    def __init__(self, transition_matrix: np.ndarray, regimes: List[Dict[str, float]]):
        super().__init__("Regime Switching GBM", "GBM com Mudança de Regime Markoviana")
        self.n_regimes = len(regimes)
        self.transition_matrix = transition_matrix
        self.markov_gen = MarkovChainGenerator(transition_matrix, [f"R{i}" for i in range(self.n_regimes)])
        
        # Armazenar parâmetros de cada regime
        # regimes = [{'mu': 0.05, 'sigma': 0.1}, {'mu': -0.05, 'sigma': 0.3}]
        self.regime_params = regimes
        self._define_parameters() # Define genéricos se necessário

    def _define_parameters(self):
        # Neste modelo, parâmetros são estruturais, não escalares simples
        # Armazenamos como metadados ou parâmetros indexados
        for i, r in enumerate(self.regime_params):
            self.params.add_parameter(f"mu_{i}", r['mu'], -2, 2, f"Drift Regime {i}")
            self.params.add_parameter(f"sigma_{i}", r['sigma'], 0, 5, f"Vol Regime {i}")

    def drift(self, t, S):
        pass # Depende do estado

    def diffusion(self, t, S):
        pass # Depende do estado

    def simulate(self, S0, T, steps, n_paths, initial_regime: int = 0):
        if not self.validate_state(): raise RuntimeError()
        
        dt = T/steps
        time_grid = np.linspace(0, T, steps+1)
        
        # 1. Simular Cadeia de Markov para todos os caminhos
        # Shape: (steps+1, n_paths)
        regime_paths = self.markov_gen.generate_paths_vectorized(steps, n_paths, initial_regime)
        
        # 2. Construir arrays de parâmetros baseados nos regimes
        # Vetorizar acesso aos parâmetros
        mus = np.array([p['mu'] for p in self.regime_params])
        sigmas = np.array([p['sigma'] for p in self.regime_params])
        
        # shape: (steps, n_paths) - usamos regime no inicio do passo t
        mu_t = mus[regime_paths[:-1]] 
        sigma_t = sigmas[regime_paths[:-1]]
        
        # 3. Simular GBM com parâmetros variáveis no tempo
        dW = self._generate_brownian_motion(T, steps, n_paths)
        S = np.zeros((steps + 1, n_paths))
        S[0] = S0
        
        # Euler-Maruyama Vetorizado
        # S(t+1) = S(t) + S(t)*mu(t)*dt + S(t)*sigma(t)*dW(t)
        # Podemos otimizar fazendo tudo de uma vez? Não, S(t) depende do anterior.
        # Mas mu e sigma já estão pré-calculados/mapeados.
        
        for t in range(steps):
            # Parâmetros locais para cada caminho
            mu_k = mu_t[t]
            sigma_k = sigma_t[t]
            
            dS = S[t] * mu_k * dt + S[t] * sigma_k * dW[t]
            S[t+1] = S[t] + dS
            
            # Manter positivo
            S[t+1] = np.maximum(S[t+1], 1e-8)
            
        return {
            "time": time_grid,
            "prices": S,
            "regimes": regime_paths
        }

if __name__ == "__main__":
    # Teste: Regime 0 (Bull Market, Baixa Vol), Regime 1 (Bear Market, Alta Vol)
    P = np.array([[0.98, 0.02],   # R0 -> R0 (98%), R0 -> R1 (2%)
                  [0.10, 0.90]])  # R1 -> R0 (10%), R1 -> R1 (90%)
                  
    regimes = [
        {'mu': 0.15, 'sigma': 0.10}, # Bull
        {'mu': -0.20, 'sigma': 0.40} # Bear
    ]
    
    rs_model = RegimeSwitchingGBM(P, regimes)
    res = rs_model.simulate(100, 2.0, 504, 10) # 2 anos
    
    # Check simples
    final_prices = res['prices'][-1]
    print(f"Preço Final Médio: {np.mean(final_prices):.2f}")
    
    # Contar tempo em crise
    crisis_time = np.sum(res['regimes'] == 1) / res['regimes'].size
    print(f"Tempo total em crise (Regime 1): {crisis_time:.1%}")
