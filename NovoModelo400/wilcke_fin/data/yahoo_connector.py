import yfinance as yf
import pandas as pd
from .connector_base import BaseConnector

class YahooConnector(BaseConnector):
    """
    Conector específico para Yahoo Finance.
    """
    
    def connect(self):
        print("Conectando ao Yahoo Finance API...")
        return True
        
    def fetch_history(self, ticker: str, period: str = "2y") -> pd.DataFrame:
        """
        Coleta histórico do Yahoo Finance.
        """
        try:
            obj = yf.Ticker(ticker)
            df = obj.history(period=period)
            if df.empty:
                raise ValueError(f"Nenhum dado retornado para {ticker}")
            return df
        except Exception as e:
            print(f"Erro no YahooConnector: {e}")
            return pd.DataFrame()
