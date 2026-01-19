
"""
Main entry point for Wilcke Financial Model v2.0
"""
import sys
import os
import numpy as np

# Adicionar diretório atual ao path para garantir importação do pacote
sys.path.append(os.getcwd())

from wilcke_fin.data.yahoo_connector import YahooConnector
from wilcke_fin.model.stochastic_volatility import HestonModel
from wilcke_fin.engine.monte_carlo import MonteCarloEngine
from wilcke_fin.stats.risk_metrics import RiskMetrics
from wilcke_fin.vis.advanced_plots import AdvancedPlotter # NEW

def main():
    print("=== Wilcke Financial Model v2.0 (Advanced Graphics) ===")
    print("Autor: Luiz Tiago Wilcke (Estudante de Estatística)")
    
    # 1. Dados
    connector = YahooConnector()
    # Usa try/except para robustez se sem internet e usa dados dummy se falhar? 
    # Melhor assumir que vai funcionar conforme request user.
    try:
        df = connector.fetch_history("PETR4.SA", "2y")
        print(f"Dados obtidos: {len(df)} registros.")
        last_price = df['Close'].iloc[-1]
    except Exception as e:
        print(f"Aviso: Falha ao baixar dados ({e}). Usando preço base 30.0.")
        last_price = 30.0
    
    # 2. Modelo
    print("\nInicializando Modelo Heston...")
    model = HestonModel()
    # Parâmetros ilustrativos (Alta Volatilidade)
    model.set_parameters(mu=0.15, kappa=3.0, theta=0.09, sigma_v=0.5, rho=-0.6)
    
    # 3. Simulação
    engine = MonteCarloEngine(model)
    # T=1 ano, 252 dias, 2000 simulações
    # Heston requer V0 (Variância Inicial).
    initial_variance = 0.09 # 30% vol
    res = engine.run_simulation(S0=last_price, V0=initial_variance, T=1.0, steps=252, n_sims=2000)
    
    final_prices = res.get_final_prices()
    mean_price = engine.compute_high_precision_mean(final_prices)
    
    print(f"\nResultados Numéricos (Precisão Estendida):")
    print(f"Média Final: {mean_price:.16f}")
    
    # 4. Estatística
    log_returns = np.log(final_prices / last_price)
    metrics = RiskMetrics(log_returns)
    var95 = metrics.var_parametric_gaussian(0.95)
    print(f"VaR 95% (Paramétrico): {var95:.6f}")
    
    # 5. Visualização Avançada
    print("\nGerando 15 Gráficos Avançados...")
    plotter = AdvancedPlotter() # Usa diretório default 'graficos_saida'
    plotter.generate_all_reports(res)
    
    # Se tiver variância, plotar específicos manualmente também se o report não pegar
    if res.variances is not None:
        plotter.plot_stochastic_volatility(res.time_grid, res.variances)
        plotter.plot_scatter_price_vol(res.get_final_prices(), res.variances[-1, :])
        plotter.plot_3d_surface(res.time_grid, res.paths, res.variances)
    
    print("\nExecução Completa. Verifique a pasta 'graficos_saida'.")

if __name__ == "__main__":
    main()
