import numpy as np
from decimal import Decimal, getcontext
from modelo_wilcke import ModeloWilckeSDE

# Configurar precisão para 20 dígitos para garantir 16 finais seguros
getcontext().prec = 20

def executar_simulacao_monte_carlo(modelo: ModeloWilckeSDE, S0: float, V0: float, 
                                   T: float = 1.0, simulacoes: int = 5000):
    """
    Executa simulação de Monte Carlo para o Modelo Wilcke.
    
    Args:
        modelo (ModeloWilckeSDE): Instância do modelo configurado.
        S0 (float): Preço inicial.
        V0 (float): Variância inicial.
        T (float): Horizonte de tempo em anos.
        simulacoes (int): Número de caminhos a simular.
        
    Returns:
        dict: Dicionário com arrays de todos os caminhos (Preços e Vols) e estatísticas finais.
    """
    dt = 1/252 # Passo diário
    steps = int(T * 252)
    
    todos_precos = np.zeros((simulacoes, steps + 1))
    todas_vols = np.zeros((simulacoes, steps + 1))
    
    print(f"Iniciando Monte Carlo: {simulacoes} simulações, {steps} passos...")
    
    for i in range(simulacoes):
        times, S, V = modelo.simular_caminho(S0, V0, T, dt, steps)
        todos_precos[i, :] = S
        todas_vols[i, :] = V
        
    # Processamento de Resultados com Alta Precisão
    precos_finais = todos_precos[:, -1]
    
    # Converter para Decimal para média e desvio padrão precisos
    precos_finais_dec = [Decimal(str(x)) for x in precos_finais]
    
    media_final = sum(precos_finais_dec) / Decimal(simulacoes)
    
    # Cálculo da variância/desvio padrão em Decimal
    var_sum = sum((x - media_final) ** 2 for x in precos_finais_dec)
    desvio_padrao = (var_sum / Decimal(simulacoes)).sqrt()
    
    resultados = {
        'matriz_precos': todos_precos,
        'matriz_vols': todas_vols,
        'tempo': times,
        'media_final_precisa': media_final, # Decimal
        'std_final_precisa': desvio_padrao, # Decimal
        'precos_finais_array': precos_finais
    }
    
    return resultados

if __name__ == "__main__":
    modelo = ModeloWilckeSDE(mu=0.15, kappa=3.0, theta=0.04, sigma_v=0.4, 
                             rho=-0.6, lambda_j=0.8, mu_j=-0.02, sigma_j=0.05)
    res = executar_simulacao_monte_carlo(modelo, S0=30.0, V0=0.04, simulacoes=100)
    print(f"Preço Esperado (16 dígitos): {res['media_final_precisa']:.16f}")
