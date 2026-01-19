import numpy as np
import pandas as pd

class ReturnCalculator:
    @staticmethod
    def calculate_log_returns(df: pd.DataFrame, col='Close') -> pd.Series:
        return np.log(df[col] / df[col].shift(1))
        
    @staticmethod
    def calculate_simple_returns(df: pd.DataFrame, col='Close') -> pd.Series:
        return df[col].pct_change()
        
    @staticmethod
    def calculate_volatility(returns: pd.Series, window: int = 21) -> pd.Series:
        return returns.rolling(window=window).std() * np.sqrt(252)
