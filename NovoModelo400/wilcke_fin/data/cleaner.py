import pandas as pd
import numpy as np

class DataCleaner:
    @staticmethod
    def remove_missing(df: pd.DataFrame) -> pd.DataFrame:
        return df.dropna()
        
    @staticmethod
    def fill_missing_linear(df: pd.DataFrame) -> pd.DataFrame:
        return df.interpolate(method='linear')
        
    @staticmethod
    def remove_outliers_zscore(df: pd.DataFrame, column: str, threshold: float = 3.0) -> pd.DataFrame:
        z_scores = np.abs((df[column] - df[column].mean()) / df[column].std())
        return df[z_scores < threshold]
