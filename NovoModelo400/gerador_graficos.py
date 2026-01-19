import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
import os

class GeradorGraficos:
    def __init__(self, resultados_simulacao, output_dir='graficos_saida'):
        self.res = resultados_simulacao
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
    def salvar_grafico(self, fig, nome):
        path = os.path.join(self.output_dir, f"{nome}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"Gráfico salvo: {path}")

    def gerar_todos_graficos(self):
        print("Gerando 15 gráficos avançados...")
        
        S = self.res['matriz_precos']
        V = self.res['matriz_vols']
        t = self.res['tempo']
        S_final = self.res['precos_finais_array']
        
        # 1. Trajetórias de Preço (Amostra)
        fig, ax = plt.subplots(figsize=(10, 6))
        for i in range(min(50, len(S))):
            ax.plot(t, S[i], alpha=0.3, linewidth=1)
        ax.set_title('Trajetórias de Preço Simuladas (Monte Carlo)')
        ax.set_xlabel('Anos')
        ax.set_ylabel('Preço (R$)')
        self.salvar_grafico(fig, '01_trajetorias_preco')

        # 2. Cones de Volatilidade (Quantis)
        fig, ax = plt.subplots(figsize=(10, 6))
        mean_path = np.mean(S, axis=0)
        q05 = np.percentile(S, 5, axis=0)
        q25 = np.percentile(S, 25, axis=0)
        q75 = np.percentile(S, 75, axis=0)
        q95 = np.percentile(S, 95, axis=0)
        
        ax.plot(t, mean_path, 'k-', lw=2, label='Média')
        ax.fill_between(t, q05, q95, color='blue', alpha=0.1, label='Intervalo 90%')
        ax.fill_between(t, q25, q75, color='blue', alpha=0.2, label='Intervalo 50%')
        ax.set_title('Cones de Probabilidade de Preço')
        ax.legend()
        self.salvar_grafico(fig, '02_cones_preco')

        # 3. Trajetórias de Volatilidade Estocástica
        fig, ax = plt.subplots(figsize=(10, 6))
        for i in range(min(50, len(V))):
            ax.plot(t, np.sqrt(V[i]), alpha=0.3, color='orange')
        ax.set_title('Evolução da Volatilidade Estocástica')
        ax.set_ylabel('Volatilidade')
        self.salvar_grafico(fig, '03_trajetorias_volatilidade')

        # 4. Histograma de Preços Finais
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(S_final, kde=True, ax=ax, color='green')
        ax.set_title('Distribuição de Preços Finais')
        self.salvar_grafico(fig, '04_histograma_precos')

        # 5. Volatilidade vs Preço Final (Scatter)
        fig, ax = plt.subplots(figsize=(10, 6))
        V_final = np.sqrt(self.res['matriz_vols'][:, -1])
        ax.scatter(S_final, V_final, alpha=0.5, s=10)
        ax.set_title('Preço Final vs Volatilidade Final')
        ax.set_xlabel('Preço')
        ax.set_ylabel('Volatilidade')
        self.salvar_grafico(fig, '05_scatter_preco_vol')

        # 6. Heatmap de Densidade (Preço x Tempo)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist2d(np.repeat(t, len(S)), S.flatten('F'), bins=[50, 50], cmap='inferno')
        ax.set_title('Mapa de Calor da Densidade de Preços')
        self.salvar_grafico(fig, '06_heatmap_densidade')

        # 7. Distribution Fit (Log-Normal vs Normal)
        fig, ax = plt.subplots(figsize=(10, 6))
        log_returns = np.log(S_final / S[0,0])
        sns.histplot(log_returns, kde=True, stat="density", label='Simulado')
        xmin, xmax = plt.xlim()
        x = np.linspace(xmin, xmax, 100)
        p = stats.norm.pdf(x, np.mean(log_returns), np.std(log_returns))
        ax.plot(x, p, 'k', linewidth=2, label='Normal Teórica')
        ax.set_title('Log-Retornos vs Distribuição Normal')
        ax.legend()
        self.salvar_grafico(fig, '07_distribuicao_retornos')

        # 8. QQ Plot
        fig, ax = plt.subplots(figsize=(10, 6))
        stats.probplot(log_returns, dist="norm", plot=ax)
        ax.set_title('QQ Plot dos Retornos Finais')
        self.salvar_grafico(fig, '08_qq_plot')

        # 9. VaR e ES Visualization (Cauda)
        fig, ax = plt.subplots(figsize=(10, 6))
        var_95 = np.percentile(S_final, 5)
        sns.histplot(S_final, color='gray', alpha=0.5)
        ax.axvline(var_95, color='red', linestyle='--', label=f'VaR 95%: {var_95:.2f}')
        ax.fill_between(ax.get_xlim(), 0, ax.get_ylim()[1], where=(np.array(ax.get_xlim()) < var_95), color='red', alpha=0.2)
        ax.set_title('Visualização de Risco de Cauda (VaR)')
        ax.legend()
        self.salvar_grafico(fig, '09_var_tail_risk')

        # 10. Convergência da Média (Lei dos Grandes Números)
        fig, ax = plt.subplots(figsize=(10, 6))
        medias_acumuladas = [np.mean(S_final[:i+1]) for i in range(1, len(S_final), 10)]
        ax.plot(range(1, len(S_final), 10), medias_acumuladas)
        ax.set_title('Convergência da Média Estimação Monte Carlo')
        ax.set_xlabel('Número de Simulações')
        self.salvar_grafico(fig, '10_convergencia_monte_carlo')

        # 11. Autocorrelação de Volatilidade (Proxy)
        # Usando o primeiro caminho como exemplo
        fig, ax = plt.subplots(figsize=(10, 6))
        retornos_caminho_1 = np.diff(np.log(S[0]))
        vol_proxy = retornos_caminho_1 ** 2
        pd_vol = pd.Series(vol_proxy)
        pd.plotting.autocorrelation_plot(pd_vol, ax=ax)
        ax.set_title('Autocorrelação da Volatilidade (Quadrado dos Retornos)')
        self.salvar_grafico(fig, '11_autocorrelacao_vol')

        # 12. Superfície de Volatilidade (Simulada) - 3D Scatter amostra
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        # Subsampling para não pesar
        idx = np.random.choice(len(S), 100)
        for i in idx:
            ax.plot(t, S[i], np.sqrt(V[i]), alpha=0.1)
        ax.set_xlabel('Tempo')
        ax.set_ylabel('Preço')
        ax.set_zlabel('Volatilidade')
        ax.set_title('Dinâmica 3D: Tempo x Preço x Volatilidade')
        self.salvar_grafico(fig, '12_3d_dynamics')

        # 13. Exposição Máxima (Drawdown) - Exemplo Caminho 0
        fig, ax = plt.subplots(figsize=(10, 6))
        prices = S[0]
        peak = np.maximum.accumulate(prices)
        drawdown = (prices - peak) / peak
        ax.plot(t, drawdown, color='red')
        ax.fill_between(t, drawdown, 0, color='red', alpha=0.3)
        ax.set_title('Maximum Drawdown (Caminho Exemplo)')
        self.salvar_grafico(fig, '13_drawdown')

        # 14. Comparativo Histórico vs Simulado (Dummy para Dados Reais)
        fig, ax = plt.subplots(figsize=(10, 6))
        # Supondo que S_final seja comparable com o último dado real (apenas ilustrativo aqui)
        sns.boxplot(y=S_final, ax=ax)
        ax.set_title('Boxplot dos Preços Simulados')
        self.salvar_grafico(fig, '14_boxplot_precos')

        # 15. ECDF (Empirical Cumulative Distribution Function)
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.ecdfplot(S_final, ax=ax)
        ax.grid(True)
        ax.set_title('Função de Distribuição Acumulada Empírica (ECDF)')
        self.salvar_grafico(fig, '15_ecdf_precos')

import pandas as pd # Import tardio para autocorrelacao
