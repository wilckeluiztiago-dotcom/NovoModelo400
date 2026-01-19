import pandas as pd

class DataValidator:
    @staticmethod
    def check_columns(df: pd.DataFrame, required: list) -> bool:
        return all(col in df.columns for col in required)
        
    @staticmethod
    def check_non_negative(df: pd.DataFrame, columns: list) -> bool:
        for col in columns:
            if (df[col] < 0).any():
                return False
        return True
        
    @staticmethod
    def validate_structure(df: pd.DataFrame) -> bool:
        required = ['Open', 'High', 'Low', 'Close', 'Volume']
        if not DataValidator.check_columns(df, required):
            print("Colunas obrigatórias ausentes.")
            return False
            
        if not DataValidator.check_non_negative(df, ['High', 'Low', 'Close', 'Volume']):
            print("Valores negativos detectados.")
            return False
            
        return True
