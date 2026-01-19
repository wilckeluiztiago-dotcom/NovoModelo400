import yfinance as yf
import pandas as pd
import numpy as np
import os

def extrair_dados_reais(tickers: list, periodo: str = '2y') -> dict:
    """
    Coleta dados históricos reais da B3 via Yahoo Finance.
    
    Args:
        tickers (list): Lista de códigos das ações (ex: ['PETR4.SA', 'VALE3.SA']).
        periodo (str): Período de dados a coletar (ex: '1y', '2y', '5y').
        
    Returns:
        dict: Dicionário onde chaves são tickers e valores são DataFrames com dados históricos.
    """
    dados_coletados = {}
    print(f"--- Iniciando Coleta de Dados Reais ({periodo}) ---")
    
    for ticker in tickers:
        print(f"Baixando dados para: {ticker}...")
        try:
            # Baixa dados do Yahoo Finance
            acao = yf.Ticker(ticker)
            historico = acao.history(period=periodo)
            
            if historico.empty:
                print(f"AVISO: Nenhum dado encontrado para {ticker}.")
                continue
            
            # Limpeza básica
            historico = historico[['Open', 'High', 'Low', 'Close', 'Volume']]
            historico = historico.dropna()
            
            # Calcular retornos logarítmicos para análises futuras
            historico['Log_Retorno'] = np.log(historico['Close'] / historico['Close'].shift(1))
            historico = historico.dropna()
            
            dados_coletados[ticker] = historico
            print(f" -> {ticker}: {len(historico)} registros coletados com sucesso.")
            
        except Exception as e:
            print(f"ERRO ao baixar {ticker}: {e}")
            
    return dados_coletados

if __name__ == "__main__":
    # Teste rápido se executado diretamente
    result = extrair_dados_reais(['PETR4.SA', 'VALE3.SA'], periodo='3mo')
    for t, df in result.items():
        print(f"\nResumo {t}:")
        print(df.head())
