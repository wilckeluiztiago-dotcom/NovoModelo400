
"""
Módulo Motor de Monte Carlo (Monte Carlo Engine)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Orquestrador central de simulações. Gerencia:
- Ciclo de vida da simulação.
- Agregação de resultados.
- Controle de memória para grandes simulações (batch processing).
- Precisão Decimal (opcional para agregação final).

Requisitos:
- wilcke_fin.model
- wilcke_fin.engine.random_generator
"""

import numpy as np
import logging
from decimal import Decimal, getcontext
from typing import Dict, Any, List
from ..model.sde_base import SDEModelBase
from ..engine.random_generator import RandomNumberGenerator

# Configuração de Precisão Global para o Motor
getcontext().prec = 20

logger = logging.getLogger("WilckeFin.Engine.MonteCarlo")

class SimulationResult:
    """Container para resultados da simulação."""
    def __init__(self, t_grid, paths, model_name, variances=None, regimes=None):
        self.time_grid = t_grid
        self.paths = paths # Preços
        self.variances = variances # Variâncias (Heston)
        self.regimes = regimes # Regimes (Markov)
        self.model_name = model_name
        self.metadata = {}
        
    def get_final_prices(self) -> np.ndarray:
        return self.paths[-1, :]
        
    def get_statistics(self) -> Dict[str, Any]:
        finals = self.get_final_prices()
        stats = {
            "mean": float(np.mean(finals)),
            "std": float(np.std(finals)),
            "min": float(np.min(finals)),
            "max": float(np.max(finals))
        }
        return stats

class MonteCarloEngine:
    """
    Motor de execução de alta performance.
    """
    def __init__(self, model: SDEModelBase):
        self.model = model
        self.rng = RandomNumberGenerator()
        
    def run_simulation(self, 
                       S0: float, 
                       T: float, 
                       steps: int, 
                       n_sims: int, 
                       **kwargs) -> SimulationResult:
        """
        Executa a simulação.
        Aceita kwargs para passar parâmetros específicos do modelo (ex: V0 para Heston).
        """
        logger.info(f"Iniciando MC Engine para {self.model.name}. Sims={n_sims}, T={T}")
        
        # Validação
        if not self.model.validate_state():
            raise RuntimeError("Modelo em estado inválido. Abortando.")
            
        try:
            # Dependendo do modelo, a assinatura de simulate pode variar (kwargs).
            # Para modelos complexos como Heston, a lógica interna já cuida do RNG.
            # Para modelos padrão, o simulate retorna (t, S).
            
            # Aqui delegamos a geração para o modelo, pois cada SDE tem requisitos
            # específicos de dimensão de ruído (ex: Heston correlated).
            
            if hasattr(self.model, 'simulate'):
                # Verifica se é Heston (retorna dict) ou padrão (tuple)
                # Esta abstração poderia ser mais limpa com Polimorfismo estrito.
                result = self.model.simulate(S0, T, steps, n_sims, **kwargs)
                
                if isinstance(result, dict):
                    # Adaptação para modelos complexos retornado dict
                    # Tenta extrair variâncias e regimes se existirem
                    vols = result.get('variances', None)
                    regimes = result.get('regimes', None)
                    return SimulationResult(result['time'], result['prices'], self.model.name, variances=vols, regimes=regimes)
                else:
                    # Padrão tuple (t, S)
                    t, S = result
                    return SimulationResult(t, S, self.model.name)
            else:
                raise NotImplementedError("Modelo não implementa método 'simulate'.")
                
        except Exception as e:
            logger.critical(f"Falha catastrófica na simulação: {e}")
            raise
            
    def compute_high_precision_mean(self, prices: np.ndarray) -> Decimal:
        """
        Calcula média com precisão arbitrária usando Decimal.
        """
        dec_sum = Decimal(0)
        n = len(prices)
        for p in prices:
            dec_sum += Decimal(str(p))
        return dec_sum / Decimal(n)

if __name__ == "__main__":
    pass
