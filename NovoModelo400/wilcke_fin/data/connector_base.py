from abc import ABC, abstractmethod
import pandas as pd

class BaseConnector(ABC):
    """
    Classe base abstrata para conectores de dados financeiros.
    """
    
    @abstractmethod
    def connect(self):
        pass
        
    @abstractmethod
    def fetch_history(self, ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
        pass
