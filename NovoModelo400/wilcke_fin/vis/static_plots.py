
"""
Módulo de Visualização Estática
Autor: Luiz Tiago Wilcke
"""
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import os

class StaticPlotter:
    def __init__(self, output_dir='graficos_saida'):
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            
    def _save(self, fig, name):
        path = os.path.join(self.output_dir, f"{name}.png")
        fig.savefig(path, dpi=300, bbox_inches='tight')
        plt.close(fig)
        return path

    def plot_paths(self, t, S, title="Trajetórias", name="paths"):
        fig, ax = plt.subplots(figsize=(10, 6))
        # Plotar primeiros 100 caminhos no máximo
        n = min(S.shape[1], 100)
        ax.plot(t, S[:, :n], alpha=0.3, linewidth=1)
        ax.set_title(title)
        ax.set_xlabel("Tempo (Anos)")
        ax.set_ylabel("Preço")
        ax.grid(True, alpha=0.3)
        return self._save(fig, name)

    def plot_distribution(self, data, title="Distribuição Final", name="dist"):
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(data, kde=True, ax=ax, color='navy')
        ax.set_title(title)
        return self._save(fig, name)

    def plot_qq(self, data, name="qq"):
        fig, ax = plt.subplots(figsize=(10, 6))
        from scipy import stats
        stats.probplot(data, dist="norm", plot=ax)
        ax.set_title("Q-Q Plot")
        return self._save(fig, name)
