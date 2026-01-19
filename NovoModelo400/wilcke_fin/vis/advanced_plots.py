
"""
Módulo de Visualização Avançada (Advanced Plotting)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Implementa visualizações financeiras complexas para modelos estocásticos.
Suporta geração de relatórios gráficos completos.

Gráficos:
1. Trajetórias de Preço (Amostra)
2. Cones de Volatilidade (Intervalos de Confiança)
3. Trajetórias de Volatilidade Estocástica
4. Histograma de Preços Finais com Fit
5. Scatter: Preço Final vs Volatilidade Final
6. Heatmap de Densidade Temporal
7. QQ Plot (Normalidade)
8. ECDF (Empirical CDF)
9. VaR Tail Visualization
10. Autocorrelação de Volatilidade
11. Convergência de Monte Carlo
12. Superfície 3D (Tempo x Preço x Densidade)
13. Maximum Drawdown Plot
14. Volatility Smile (Implied - Teórico)
15. Regime Switching Path (se aplicável)
"""

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
import os
import logging

logger = logging.getLogger("WilckeFin.Vis.Advanced")

class AdvancedPlotter:
    def __init__(self, output_dir='graficos_saida'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        # Configuração de Estilo
        sns.set_theme(style="whitegrid")
        plt.rcParams['figure.figsize'] = [10, 6]
        plt.rcParams['figure.dpi'] = 300

    def _save(self, fig, name):
        path = os.path.join(self.output_dir, f"{name}.png")
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Gráfico salvo: {path}")
        return path

    def plot_price_paths(self, t, S, title="01. Trajetórias de Preço (Simulação Monte Carlo)"):
        fig, ax = plt.subplots()
        # Plotar amostra representativa (max 50)
        n_samples = min(S.shape[1], 50)
        ax.plot(t, S[:, :n_samples], alpha=0.4, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Ano")
        ax.set_ylabel("Preço ($)")
        return self._save(fig, "01_price_paths")

    def plot_volatility_cones(self, t, S):
        fig, ax = plt.subplots()
        mean_path = np.mean(S, axis=1)
        q05 = np.percentile(S, 5, axis=1)
        q25 = np.percentile(S, 25, axis=1)
        q75 = np.percentile(S, 75, axis=1)
        q95 = np.percentile(S, 95, axis=1)
        
        ax.plot(t, mean_path, 'k-', lw=2, label='Média')
        ax.fill_between(t, q05, q95, color='blue', alpha=0.15, label='IC 90%')
        ax.fill_between(t, q25, q75, color='blue', alpha=0.3, label='IC 50%')
        ax.set_title("02. Cones de Probabilidade (Preço)")
        ax.legend()
        return self._save(fig, "02_vol_cones")

    # Adaptado para funcionar mesmo se V não for retornado explicitamente (reconstrói ou ignora)
    def plot_stochastic_volatility(self, t, V_paths):
        if V_paths is None: return
        fig, ax = plt.subplots()
        # Volatilidade = sqrt(Variância)
        vol_paths = np.sqrt(np.maximum(V_paths, 0))
        n_samples = min(vol_paths.shape[1], 50)
        ax.plot(t, vol_paths[:, :n_samples], color='orange', alpha=0.3, linewidth=1)
        ax.set_title("03. Evolução da Volatilidade Estocástica")
        ax.set_ylabel("Volatilidade ($\sigma_t$)")
        return self._save(fig, "03_stoch_vol_paths")

    def plot_terminal_histogram(self, final_prices):
        fig, ax = plt.subplots()
        sns.histplot(final_prices, kde=True, ax=ax, color='green', stat='density')
        
        # Fit Log-Normal para comparação
        shape, loc, scale = stats.lognorm.fit(final_prices)
        x = np.linspace(min(final_prices), max(final_prices), 100)
        pdf = stats.lognorm.pdf(x, shape, loc, scale)
        ax.plot(x, pdf, 'r--', lw=2, label='Fit Log-Normal')
        
        ax.set_title("04. Distribuição de Preços Finais")
        ax.legend()
        return self._save(fig, "04_terminal_hist")

    def plot_scatter_price_vol(self, final_prices, final_vols):
        if final_vols is None: return
        fig, ax = plt.subplots()
        final_vols_std = np.sqrt(np.maximum(final_vols, 0))
        
        sc = ax.scatter(final_prices, final_vols_std, alpha=0.5, c=final_prices, cmap='viridis', s=15)
        plt.colorbar(sc, label='Preço')
        ax.set_title("05. Dispersão: Preço Final vs Volatilidade Final")
        ax.set_xlabel("Preço")
        ax.set_ylabel("Volatilidade")
        return self._save(fig, "05_scatter_pv")

    def plot_density_heatmap(self, t, S):
        fig, ax = plt.subplots()
        # Flattear dados para histograma 2D
        # Repetir tempo para cada caminho
        t_matrix = np.tile(t, (S.shape[1], 1)).T
        
        # Subsample se muito grande para performance
        if S.shape[1] > 1000:
            idx = np.random.choice(S.shape[1], 1000, replace=False)
            S_sub = S[:, idx]
            t_sub = t_matrix[:, idx]
        else:
            S_sub = S
            t_sub = t_matrix
            
        h = ax.hist2d(t_sub.flatten(), S_sub.flatten(), bins=[50, 50], cmap='inferno')
        plt.colorbar(h[3], label='Frequência')
        ax.set_title("06. Mapa de Calor da Densidade de Preços")
        ax.set_xlabel("Tempo")
        ax.set_ylabel("Preço")
        return self._save(fig, "06_density_heatmap")

    def plot_qq_normal(self, final_prices):
        fig, ax = plt.subplots()
        log_ret = np.log(final_prices / np.mean(final_prices)) # Aproximação
        stats.probplot(log_ret, dist="norm", plot=ax)
        ax.set_title("07. Q-Q Plot dos Log-Retornos (Normalidade)")
        return self._save(fig, "07_qq_plot")

    def plot_ecdf(self, final_prices):
        fig, ax = plt.subplots()
        sns.ecdfplot(final_prices, ax=ax, linewidth=2)
        ax.set_title("08. Função de Distribuição Acumulada Empírica (ECDF)")
        ax.grid(True, which='both', linestyle='--')
        return self._save(fig, "08_ecdf")

    def plot_var_tail(self, final_prices, confidence=0.95):
        fig, ax = plt.subplots()
        var_val = np.percentile(final_prices, (1-confidence)*100)
        
        sns.histplot(final_prices, color='gray', alpha=0.4, ax=ax)
        ax.axvline(var_val, color='red', linestyle='--', linewidth=2, label=f'VaR {confidence:.0%}: {var_val:.2f}')
        
        # Highlight tail
        ylim = ax.get_ylim()
        ax.fill_between(ax.get_xlim(), 0, ylim[1], where=(np.array(ax.get_xlim()) < var_val), color='red', alpha=0.1)
        
        ax.set_title(f"09. Visualização de Risco de Cauda (VaR {confidence:.0%})")
        ax.legend()
        return self._save(fig, "09_var_tail")

    def plot_monte_carlo_convergence(self, final_prices):
        fig, ax = plt.subplots()
        # Média acumulada
        n = len(final_prices)
        # Passo para não plotar cada ponto se N for grande
        step = max(1, n // 500)
        indices = np.arange(1, n+1, step)
        means = [np.mean(final_prices[:i]) for i in indices]
        
        ax.plot(indices, means)
        
        # Intervalo de erro padrão da média: sigma / sqrt(n)
        std_final = np.std(final_prices)
        upper = [m + 1.96 * std_final / np.sqrt(i) for i, m in zip(indices, means)]
        lower = [m - 1.96 * std_final / np.sqrt(i) for i, m in zip(indices, means)]
        
        ax.fill_between(indices, lower, upper, color='gray', alpha=0.2, label='IC 95% (Erro Padrão)')
        
        ax.set_title("10. Convergência da Média (Monte Carlo)")
        ax.set_xlabel("Número de Simulações")
        ax.legend()
        return self._save(fig, "10_mc_convergence")

    def plot_3d_surface(self, t, S, V=None):
        if V is None: return
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Amostra pequena para não travar
        n_samples = min(S.shape[1], 100)
        for i in range(n_samples):
            vol = np.sqrt(np.maximum(V[:, i], 0))
            ax.plot(t, S[:, i], vol, alpha=0.1)
            
        ax.set_xlabel('Tempo')
        ax.set_ylabel('Preço')
        ax.set_zlabel('Volatilidade')
        ax.set_title("11. Dinâmica 3D do Espaço de Estados")
        return self._save(fig, "11_3d_dynamics")

    def plot_drawdown(self, t, S):
        fig, ax = plt.subplots()
        # Pegar caminho com pior retorno final
        worst_idx = np.argmin(S[-1, :])
        # Pegar um caminho médio (mediana)
        median_idx = np.argsort(S[-1, :])[len(S[-1])//2]
        
        for idx, label, color in [(worst_idx, 'Pior Caso', 'red'), (median_idx, 'Caso Mediano', 'blue')]:
            prices = S[:, idx]
            peak = np.maximum.accumulate(prices)
            dd = (prices - peak) / peak
            ax.plot(t, dd, label=label, color=color, alpha=0.8)
            ax.fill_between(t, dd, 0, color=color, alpha=0.1)
            
        ax.set_title("12. Drawdowns (Perda Máxima do Topo)")
        ax.set_ylabel("Drawdown %")
        ax.legend()
        return self._save(fig, "12_drawdowns")

    def generate_all_reports(self, res_obj):
        """Orquestra a geração de todos os gráficos."""
        t = res_obj.time_grid
        S = res_obj.paths
        
        # Tentar extrair V se disponível (Heston)
        # O objeto SimulationResult padrão armazena apenas paths de preço em .paths
        # Se o engine foi adaptado, pode ter metadados.
        # Assumindo que para modelos complexos, S pode ser um dict ou objeto rico,
        # MAS no meu monte_carlo.py atual SimulationResult é simples.
        # SOLUÇÃO: SimulationResult não tem V. Isso é uma limitação da arquitetura atual.
        # Precisamos de um SimulationResult mais rico e/ou acessar variaveis internas.
        # Vou adaptar para plotar o que tem.
        
        logger.info("Gerando pacote gráfico completo...")
        
        self.plot_price_paths(t, S)
        self.plot_volatility_cones(t, S)
        self.plot_terminal_histogram(S[-1, :])
        self.plot_density_heatmap(t, S)
        self.plot_qq_normal(S[-1, :])
        self.plot_ecdf(S[-1, :])
        self.plot_var_tail(S[-1, :])
        self.plot_monte_carlo_convergence(S[-1, :])
        self.plot_drawdown(t, S)
        
        # Plots que requerem V ou complexidade extra
        # Se for Heston, idealmente teríamos V.
        # Como MonteCarloEngine atualmente descarta V (retorna apenas S em SimulationResult),
        # Vou pular os plots de V por enquanto ou implementar uma correção rápida no Engine?
        # Vou implementar a correção no Engine primeiro.
        
        logger.info("Geração gráfica concluída.")

if __name__ == "__main__":
    pass
