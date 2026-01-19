import numpy as np
from scipy.stats import skew, kurtosis, jarque_bera, norm

class AnalisadorEstatistico:
    def __init__(self, precos_finais):
        self.precos_finais = np.array(precos_finais)
        self.retornos_simulados = np.log(self.precos_finais / self.precos_finais.mean()) # Aproximação baseada na média
        
    def calcular_metricas_risco(self, nivel_confianca=0.95):
        """
        Calcula VaR e Expected Shortfall.
        """
        # VaR - Value at Risk (Percentil)
        percentil = (1 - nivel_confianca) * 100
        var = np.percentile(self.precos_finais, percentil)
        
        # Expected Shortfall (CVaR) - Média das perdas além do VaR
        cauda = self.precos_finais[self.precos_finais <= var]
        es = cauda.mean() if len(cauda) > 0 else var
        
        return var, es

    def teste_normalidade(self):
        """
        Realiza teste Jarque-Bera.
        """
        stat, p_value = jarque_bera(self.precos_finais)
        return stat, p_value

    def estatisticas_descritivas(self):
        return {
            'media': np.mean(self.precos_finais),
            'mediana': np.median(self.precos_finais),
            'desvio_padrao': np.std(self.precos_finais),
            'assimetria': skew(self.precos_finais),
            'curtose': kurtosis(self.precos_finais),
            'minimo': np.min(self.precos_finais),
            'maximo': np.max(self.precos_finais)
        }
        
    def gerar_relatorio_texto(self):
        stats = self.estatisticas_descritivas()
        var95, es95 = self.calcular_metricas_risco(0.95)
        var99, es99 = self.calcular_metricas_risco(0.99)
        jb_stat, jb_p = self.teste_normalidade()
        
        relatorio = f"""
=== RELATÓRIO ESTATÍSTICO AVANÇADO ===
Média: {stats['media']:.6f}
Desvio Padrão: {stats['desvio_padrao']:.6f}
Assimetria (Skewness): {stats['assimetria']:.6f}
Curtose (Kurtosis): {stats['curtose']:.6f}

-- Métricas de Risco --
VaR (95%): {var95:.6f}
ES (95%): {es95:.6f}
VaR (99%): {var99:.6f}
ES (99%): {es99:.6f}

-- Teste de Normalidade (Jarque-Bera) --
Estatística: {jb_stat:.6f}
P-valor: {jb_p:.6e} {"(Normal)" if jb_p > 0.05 else "(Não Normal)"}
======================================
"""
        return relatorio

if __name__ == "__main__":
    dados = np.random.lognormal(0, 0.2, 1000) * 100
    analise = AnalisadorEstatistico(dados)
    print(analise.gerar_relatorio_texto())
