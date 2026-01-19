
"""
Módulo de Processos de Salto (Jump Diffusion)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Implementa modelos de difusão com saltos, cruciais para capturar eventos de "Cisne Negro"
e caudas gordas (Fat Tails) em retornos financeiros.

Conteúdo:
- MertonJumpDiffusion: Modelo clássico de Merton (1976) com saltos log-normais.
- KouJumpDiffusion: Modelo de Kou (2002) com saltos duplo-exponenciais.
- PoissonProcessGenerator: Gerador de processos de contagem.

Requisitos:
- wilcke_fin.model.sde_base
"""

import numpy as np
from typing import Dict, Tuple, Optional
import logging
from .sde_base import SDEModelBase

logger = logging.getLogger("WilckeFin.Model.JumpProcess")

class PoissonProcessGenerator:
    """
    Gerador dedicado para processos de Poisson Homogêneos e Não-Homogêneos.
    """
    @staticmethod
    def generate_homogeneous(lambda_intensity: float, T: float, steps: int, n_paths: int) -> np.ndarray:
        """
        Gera incrementos de um processo de Poisson dN_t.
        Retorna matriz binária (1 se houve salto, 0 caso contrário) discretizada.
        Nota: Em dt muito pequeno, dN é Bernoulli(lambda*dt).
        """
        dt = T / steps
        prob_jump = lambda_intensity * dt
        
        if prob_jump > 0.1:
            logger.warning(f"Probabilidade de salto por passo muito alta ({prob_jump:.2%}). Reduza dt (aumente steps) para precisão.")
            
        # Matriz de saltos (Boolean convertida para int)
        rand_uni = np.random.uniform(0, 1, (steps, n_paths))
        jumps = (rand_uni < prob_jump).astype(int)
        
        return jumps

class MertonJumpDiffusion(SDEModelBase):
    """
    Merton Jump Diffusion Model (1976).
    dS/S = (mu - lambda*k)dt + sigma*dW + (Y-1)dN
    
    Onde:
    - dN: Processo de Poisson (intensidade lambda)
    - Y: Tamanho do salto (Log-Normal com média mu_j e desvio sigma_j)
    - k: Compensador de drift (E[Y-1]) para manter martingala se necessário.
    """
    def __init__(self, mu=0.05, sigma=0.2, lambda_j=0.5, mu_j=-0.0, sigma_j=0.1):
        super().__init__("Merton Jump Diffusion", "Modelo de Difusão com Saltos de Merton (1976)")
        self._define_parameters()
        self.set_parameters(mu, sigma, lambda_j, mu_j, sigma_j)

    def _define_parameters(self):
        self.params.add_parameter("mu", 0.05, -2, 2, "Drift Anual")
        self.params.add_parameter("sigma", 0.20, 0.001, 5, "Volatilidade Difusiva")
        self.params.add_parameter("lambda_j", 0.5, 0.0, 100, "Intensidade de Saltos (Saltos/Ano)")
        self.params.add_parameter("mu_j", 0.0, -5, 5, "Média do Log-Tamanho do Salto")
        self.params.add_parameter("sigma_j", 0.1, 0.001, 5, "Volatilidade do Tamanho do Salto")

    def set_parameters(self, mu, sigma, lambda_j, mu_j, sigma_j):
        self.params.update_parameter("mu", mu)
        self.params.update_parameter("sigma", sigma)
        self.params.update_parameter("lambda_j", lambda_j)
        self.params.update_parameter("mu_j", mu_j)
        self.params.update_parameter("sigma_j", sigma_j)

    def drift(self, t, S):
        return self.params.get_value("mu") * S

    def diffusion(self, t, S):
        return self.params.get_value("sigma") * S

    def simulate(self, S0, T, steps, n_paths) -> Dict[str, np.ndarray]:
        if not self.validate_state():
            raise RuntimeError("Parâmetros inválidos.")

        mu = self.params.get_value("mu")
        sigma = self.params.get_value("sigma")
        lam = self.params.get_value("lambda_j")
        mu_j = self.params.get_value("mu_j")
        sigma_j = self.params.get_value("sigma_j")
        
        dt = T / steps
        
        # 1. Componente Difusiva (GBM)
        # Solução exata GBM: S_t = S_0 * exp((mu - 0.5*sigma^2)*t + sigma*W_t)
        # Mas aqui faremos passo a passo para integrar os saltos
        
        # Ruído Browniano
        dW = self._generate_brownian_motion(T, steps, n_paths)
        
        # Ruído de Poisson (Saltos)
        dN = PoissonProcessGenerator.generate_homogeneous(lam, T, steps, n_paths)
        
        S = np.zeros((steps + 1, n_paths))
        S[0] = S0
        
        # Compensador de Salto esperado E[Y-1]
        # Se Y ~ LogNorm(mu_j, sigma_j^2), então E[Y] = exp(mu_j + 0.5*sigma_j^2)
        # k = exp(mu_j + 0.5*sigma_j^2) - 1
        expected_jump_size = np.exp(mu_j + 0.5 * sigma_j**2) - 1
        
        # Ajuste do drift para que 'mu' seja o retorno total esperado ou apenas o difusivo?
        # Normalmente em Merton, o drift total é (mu - lambda*k).
        drift_correction = lam * expected_jump_size
        
        logger.info(f"Simulando Merton JD. Lambda={lam}, Salto Médio={expected_jump_size:.2%}")
        
        for t in range(steps):
            # Tamanho do Salto (se ocorrer)
            # LogSalto J ~ N(mu_j, sigma_j) -> Salto Multiplicativo Y = exp(J)
            # Se dN[t] for 0, o fator é 0, se for 1, é (Y-1)
            
            # Geramos saltos aleatórios para todos, mas aplicamos mascara dN
            magnitudes_log = np.random.normal(mu_j, sigma_j, n_paths)
            multiplicadores = np.exp(magnitudes_log) - 1 # (Y-1)
            
            jump_component = dN[t] * multiplicadores
            
            # Euler-Maruyama
            # dS = (mu - lambda*k)*S*dt + sigma*S*dW + S*(Y-1)dN
            
            dS_diffusion = (mu - drift_correction) * S[t] * dt + sigma * S[t] * dW[t]
            dS_jump = S[t] * jump_component
            
            S[t+1] = S[t] + dS_diffusion + dS_jump
            
            # Proteção
            S[t+1] = np.maximum(S[t+1], 1e-8)

        return {
            "time": np.linspace(0, T, steps + 1),
            "prices": S
        }

if __name__ == "__main__":
    merton = MertonJumpDiffusion()
    # Cenário de Crash: Muita volatilidade, saltos negativos frequentes
    merton.set_parameters(mu=0.1, sigma=0.2, lambda_j=2.0, mu_j=-0.2, sigma_j=0.1)
    res = merton.simulate(100, 1.0, 252, 100)
    print(f"Preço Final Médio: {np.mean(res['prices'][-1]):.4f}")
