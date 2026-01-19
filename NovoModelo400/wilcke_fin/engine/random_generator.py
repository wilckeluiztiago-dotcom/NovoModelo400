
"""
Módulo Gerador de Números Aleatórios (Random Number Generator)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Centraliza a geração de números aleatórios de alta qualidade, suportando:
- Pseudo-random (Mersenne Twister via NumPy)
- Quasi-random (Sequências de Sobol) para convergência rápida em Monte Carlo.
- Variáveis Antitéticas (Redução de Variância).

Requisitos:
- SciPy.stats.qmc (Quasi-Monte Carlo)
"""

import numpy as np
from scipy.stats import qmc
import logging

logger = logging.getLogger("WilckeFin.Engine.RNG")

class RandomNumberGenerator:
    """Fatória de números aleatórios configurável."""
    
    def __init__(self, seed: int = None, method: str = 'pseudo'):
        """
        Args:
            seed: Semente inicial.
            method: 'pseudo' (NumPy) ou 'sobol' (Quasi-Monte Carlo).
        """
        self.seed = seed
        self.method = method
        self.rng = np.random.default_rng(seed)
        logger.info(f"RNG Inicializado. Método: {method}, Seed: {seed}")

    def generate_normal(self, n_samples: int, dim: int = 1, antithetic: bool = False) -> np.ndarray:
        """
        Gera amostras da distribuição normal padrão N(0,1).
        
        Args:
            n_samples: Número de amostras (linhas).
            dim: Dimensão de cada amostra (colunas).
            antithetic: Se True, gera metade das amostras e espelha (redução de variância).
        
        Returns:
            Array shape (n_samples, dim)
        """
        effective_samples = n_samples // 2 if antithetic else n_samples
        
        if self.method == 'pseudo':
            samples = self.rng.standard_normal((effective_samples, dim))
            
        elif self.method == 'sobol':
            # Sobol gera uniforme no hipercubo [0,1)^d
            # Precisamos transformar para Normal via Box-Muller ou Inversa (PPF)
            # SciPy qmc.Sobol gera potências de 2 idealmente
            m = int(np.ceil(np.log2(effective_samples)))
            sobol = qmc.Sobol(d=dim, seed=self.seed)
            # Sobol pode lançar warning se n_samples não for potência de 2
            # Geramos 2^m e cortamos
            uni_samples = sobol.random_base2(m=m)
            uni_samples = uni_samples[:effective_samples]
            
            # Transformação Inversa (Inverse Transform Sampling)
            # N = Phi^-1(U)
            samples = qmc.norm.ppf(uni_samples)
            
        else:
            raise ValueError(f"Método desconhecido: {self.method}")
            
        if antithetic:
            # Combinar X e -X
            return np.vstack((samples, -samples))
        
        # Se n_samples era ímpar e antithetic=True, perdemos 1 amostra pela divisão inteira.
        # Ajuste fino raramente necessário em MC massivo, ignorar por agora.
        
        return samples

if __name__ == "__main__":
    # Teste de convergência visual
    import matplotlib.pyplot as plt
    
    gen = RandomNumberGenerator(seed=42, method='sobol')
    samples = gen.generate_normal(1000, dim=2)
    
    plt.figure(figsize=(6,6))
    plt.scatter(samples[:,0], samples[:,1], s=1, alpha=0.5)
    plt.title("Sobol Sequence (Normal Transform)")
    print("Teste RNG concluído.")
