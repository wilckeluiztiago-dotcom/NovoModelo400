import numpy as np

class ModeloWilckeSDE:
    """
    Modelo Matemático Avançado Wilcke para Preço de Aivos.
    Combina Volatilidade Estocástica (Heston) com Saltos (Merton Jump Diffusion)
    e um termo de correção de tendência complexa.
    
    Sistema de Equações Diferenciais Estocásticas (SDEs):
    1. dS_t = mu * S_t * dt + sqrt(V_t) * S_t * dW_S_t + S_t * (exp(J) - 1) * dN_t
    2. dV_t = kappa * (theta - V_t) * dt + sigma_v * sqrt(V_t) * dW_V_t
    
    Onde:
    - S_t: Preço do ativo
    - V_t: Variância (Volatilidade^2)
    - dW_S, dW_V: Processos de Wiener correlacionados (rho)
    - dN_t: Processo de Poisson (Saltos) com intensidade lambda_j
    - J: Tamanho do salto ~ N(mu_j, sigma_j^2)
    """
    
    def __init__(self, mu, kappa, theta, sigma_v, rho, lambda_j, mu_j, sigma_j):
        """
        Inicializa os parâmetros do modelo.
        
        Args:
            mu (float): Retorno esperado (drift).
            kappa (float): Taxa de reversão à média da variância.
            theta (float): Variância de longo prazo.
            sigma_v (float): Volatilidade da variância (vol of vol).
            rho (float): Correlação entre dW_S e dW_V.
            lambda_j (float): Intensidade dos saltos (saltos por ano).
            mu_j (float): Média do tamanho do salto (log-retorno).
            sigma_j (float): Desvio padrão do tamanho do salto.
        """
        self.mu = mu
        self.kappa = kappa
        self.theta = theta
        self.sigma_v = sigma_v
        self.rho = rho
        # Parâmetros de Salto
        self.lambda_j = lambda_j
        self.mu_j = mu_j
        self.sigma_j = sigma_j
        
    def simular_caminho(self, S0, V0, T, dt, steps):
        """
        Simula um caminho único usando discretização Euler-Maruyama modificada.
        
        Returns:
            times (array): Vetor de tempo.
            S (array): Vetor de preços simulados.
            V (array): Vetor de variâncias simuladas.
        """
        S = np.zeros(steps + 1)
        V = np.zeros(steps + 1)
        S[0] = S0
        V[0] = V0
        
        # Gerar ruídos correlacionados
        Z1 = np.random.normal(0, 1, steps)
        Z2 = np.random.normal(0, 1, steps)
        dW_S = Z1 * np.sqrt(dt)
        dW_V = (self.rho * Z1 + np.sqrt(1 - self.rho**2) * Z2) * np.sqrt(dt)
        
        # Gerar Saltos (Processo de Poisson Composto)
        # Probabilidade de salto aproximada por lambda * dt
        jump_indices = np.random.rand(steps) < (self.lambda_j * dt)
        
        times = np.linspace(0, T, steps + 1)
        
        for t in range(steps):
            # Garantir variância positiva (Full Truncation Scheme)
            Vt_plus = max(V[t], 0)
            sqrt_Vt = np.sqrt(Vt_plus)
            
            # Evolução da Variância (Heston)
            dV = self.kappa * (self.theta - Vt_plus) * dt + self.sigma_v * sqrt_Vt * dW_V[t]
            V[t+1] = V[t] + dV
            
            # Componente de Salto
            jump_factor = 0.0
            if jump_indices[t]:
                mag_salto = np.random.normal(self.mu_j, self.sigma_j)
                jump_factor = np.exp(mag_salto) - 1.0
            
            # Evolução do Preço
            # dS = mu*S*dt + sqrt(V)*S*dW_S + S*(J)*dN
            drift = self.mu * S[t] * dt
            diff = sqrt_Vt * S[t] * dW_S[t]
            jump = S[t] * jump_factor
            
            S[t+1] = S[t] + drift + diff + jump
            
            # Prevenir preço negativo (embora SDE log-normal teoricamente previna, discretização pode falhar)
            if S[t+1] < 0: S[t+1] = 0.001

        return times, S, V

if __name__ == "__main__":
    # Teste rápido
    modelo = ModeloWilckeSDE(mu=0.10, kappa=2.0, theta=0.04, sigma_v=0.3, 
                             rho=-0.7, lambda_j=0.5, mu_j=-0.05, sigma_j=0.04)
    t, s, v = modelo.simular_caminho(S0=100, V0=0.04, T=1, dt=1/252, steps=252)
    print(f"Preço Final Simulador: {s[-1]:.4f}")
