
"""
Módulo Base para Equações Diferenciais Estocásticas (SDEs)
Autor: Luiz Tiago Wilcke
Versão: 2.0.0
Data: 2026-01-19

Este módulo define a arquitetura fundamental para todos os modelos de SDE
implementados no sistema Wilcke Finance. Ele fornece classes base abstratas
robustas, mecanismos de validação de parâmetros, logging integrado e 
funcionalidades de serialização para garantir que modelos complexos possam
ser salvos, carregados e auditados.

Conteúdo:
- SDEModelBase: Classe abstrata para todos os modelos.
- ParameterContainer: Classe para gerenciamento seguro de parâmetros.
- ModelMetadata: Classe para metadados e versionamento.
- ValidationUtils: Utilitários avançados de validação matemática.

Requisitos:
- Numba para otimização futura (preparação).
- Logging configurado.
- Type hinting estrito.
"""

import numpy as np
from abc import ABC, abstractmethod
import json
import logging
from typing import Dict, Any, Optional, Tuple, List, Union
from datetime import datetime
import uuid
from dataclasses import dataclass, field, asdict

# Configuração de Logs Específica para o Módulo
logger = logging.getLogger("WilckeFin.Model.SDEBase")
logger.setLevel(logging.DEBUG)
handler = logging.StreamHandler()
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
if not logger.handlers:
    logger.addHandler(handler)

@dataclass
class ModelMetadata:
    """
    Mantém metadados sobre uma instância de modelo para fins de auditoria e reprodução.
    """
    model_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    creation_date: str = field(default_factory=lambda: datetime.now().isoformat())
    author: str = "Luiz Tiago Wilcke"
    description: str = ""
    version: str = "1.0.0"
    tags: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ModelMetadata':
        return cls(**data)

class ParameterContainer:
    """
    Container seguro para parâmetros de modelo.
    Realiza validação de tipos, limites (bounds) e dependências.
    """
    def __init__(self):
        self._params: Dict[str, float] = {}
        self._bounds: Dict[str, Tuple[float, float]] = {}
        self._descriptions: Dict[str, str] = {}
        self._locked: bool = False

    def add_parameter(self, name: str, value: float, lower: float = -np.inf, upper: float = np.inf, description: str = ""):
        """Adiciona um novo parâmetro com validação."""
        if self._locked:
            logger.error(f"Tentativa de adicionar parâmetro '{name}' em container travado.")
            raise RuntimeError("Container de parâmetros travado.")
            
        if not lower <= value <= upper:
            logger.error(f"Valor inicial {value} para '{name}' fora dos limites [{lower}, {upper}]")
            raise ValueError(f"Valor {value} fora dos limites para {name}")

        self._params[name] = float(value)
        self._bounds[name] = (lower, upper)
        self._descriptions[name] = description
        logger.debug(f"Parâmetro registrado: {name}={value} [{lower}, {upper}]")

    def update_parameter(self, name: str, value: float):
        """Atualiza um parâmetro existente respeitando os limites."""
        if name not in self._params:
            logger.error(f"Parâmetro '{name}' não existe.")
            raise KeyError(f"Parâmetro desconhecido: {name}")

        lower, upper = self._bounds[name]
        if not lower <= value <= upper:
            logger.warning(f"Valor {value} para '{name}' fora dos limites [{lower}, {upper}]. Ajustando para limite mais próximo.")
            if value < lower: value = lower
            if value > upper: value = upper
        
        self._params[name] = float(value)
        logger.info(f"Parâmetro '{name}' atualizado para {value}")

    def get_value(self, name: str) -> float:
        return self._params.get(name, 0.0)

    def get_all(self) -> Dict[str, float]:
        return self._params.copy()

    def lock(self):
        self._locked = True
        logger.info("Container de parâmetros travado para modificações estruturais.")

    def __repr__(self):
        return f"<ParameterContainer: {len(self._params)} params>"

class ValidationUtils:
    """
    Utilitários estáticos para validação matemática pesada.
    """
    @staticmethod
    def validate_covariance_matrix(matrix: np.ndarray) -> bool:
        """Verifica se a matriz é simétrica e positiva semi-definida."""
        if not np.allclose(matrix, matrix.T):
            logger.error("Matriz de covariância não é simétrica.")
            return False
        eigenvalues = np.linalg.eigvalsh(matrix)
        if np.any(eigenvalues < -1e-8):
            logger.error(f"Matriz não é positiva semi-definida. Autovalores: {eigenvalues}")
            return False
        return True

    @staticmethod
    def validate_simulation_grid(T: float, dt: float, steps: int) -> bool:
        """Valida consistência da grade de tempo."""
        expected_steps = int(T / dt)
        if abs(expected_steps - steps) > 1:
            logger.warning(f"Grade de tempo inconsistente: T={T}, dt={dt} sugere {expected_steps} passos, mas {steps} foram solicitados.")
            return False
        return True

class SDEModelBase(ABC):
    """
    Classe base abstrata para todos os modelos SDE Financeiros.
    
    Esta classe impõe a implementação de métodos de drift, diffusion,
    e simulação, além de fornecer infraestrutura para gerenciamento de sementes,
    validação de estado e documentação automática.
    """

    def __init__(self, name: str, description: str = ""):
        self.metadata = ModelMetadata(description=description)
        self.metadata.tags.append("SDE")
        self.params = ParameterContainer()
        self.name = name
        self._is_calibrated = False
        logger.info(f"Inicializando modelo SDE: {name}")

    @abstractmethod
    def _define_parameters(self):
        """Método interno para definir os parâmetros suportados pelo modelo."""
        pass

    @abstractmethod
    def drift(self, t: float, S: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de drift (determinístico) da SDE.
        mu(t, S_t)
        """
        pass

    @abstractmethod
    def diffusion(self, t: float, S: np.ndarray) -> np.ndarray:
        """
        Calcula o termo de difusão (estocástico) da SDE.
        sigma(t, S_t)
        """
        pass

    @abstractmethod
    def simulate(self, S0: Union[float, np.ndarray], T: float, steps: int, n_paths: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        Executa a simulação completa do processo.
        Deve retornar (time_grid, paths).
        """
        pass

    def get_info(self) -> str:
        """Retorna string formatada com detalhes do modelo."""
        info = []
        info.append(f"Model Name: {self.name}")
        info.append(f"ID: {self.metadata.model_id}")
        info.append(f"Created: {self.metadata.creation_date}")
        info.append("Parameters:")
        for k, v in self.params.get_all().items():
            info.append(f"  - {k}: {v}")
        return "\n".join(info)

    def save_to_json(self, filepath: str):
        """Serializa o modelo completo para arquivo JSON."""
        data = {
            "metadata": self.metadata.to_dict(),
            "parameters": self.params.get_all(),
            "class": self.__class__.__name__
        }
        try:
            with open(filepath, 'w') as f:
                json.dump(data, f, indent=4)
            logger.info(f"Modelo salvo com sucesso em {filepath}")
        except Exception as e:
            logger.error(f"Falha ao salvar modelo: {e}")
            raise

    def load_parameters_from_json(self, filepath: str):
        """Carrega parâmetros de um arquivo JSON."""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Validação básica de compatibilidade
            if data['class'] != self.__class__.__name__:
                logger.warning(f"Carregando parâmetros de {data['class']} em instância de {self.__class__.__name__}")

            for k, v in data['parameters'].items():
                try:
                    self.params.update_parameter(k, v)
                except KeyError:
                    logger.warning(f"Parâmetro {k} no arquivo não existe neste modelo. Ignorado.")
            
            logger.info(f"Parâmetros carregados de {filepath}")
        except Exception as e:
            logger.error(f"Erro ao carregar parâmetros: {e}")
            raise

    def validate_state(self) -> bool:
        """Verifica se o modelo está pronto para simulação."""
        # Implementação padrão verifica se há parâmetros NaN
        params = self.params.get_all()
        for k, v in params.items():
            if np.isnan(v) or np.isinf(v):
                logger.critical(f"Estado inválido: Parâmetro {k} é {v}")
                return False
        return True

    def _generate_brownian_motion(self, T: float, steps: int, n_paths: int, correlation_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Gerador robusto de Movimento Browniano.
        Suporta geração correlacionada via Decomposição de Cholesky.
        
        Args:
            T: Horizonte de tempo
            steps: Número de passos
            n_paths: Número de caminhos
            correlation_matrix: Matriz de correlação (opcional)
            
        Returns:
            dW: Incrementos do processo de Wiener (steps, n_paths, dim)
        """
        dt = T / steps
        
        if correlation_matrix is None:
            # Caso escalar simples (1 dimensão de ruído)
            return np.random.normal(0, np.sqrt(dt), (steps, n_paths))
        else:
            # Caso multivariado
            dim = correlation_matrix.shape[0]
            if not ValidationUtils.validate_covariance_matrix(correlation_matrix):
                raise ValueError("Matriz de correlação inválida para geração de ruído.")
            
            # Decomposição de Cholesky L onde A = LL^T
            try:
                L = np.linalg.cholesky(correlation_matrix)
            except np.linalg.LinAlgError:
                logger.error("Falha na Decomposição de Cholesky. Matriz não é positiva definida.")
                raise

            # Gerar ruídos independentes
            dZ = np.random.normal(0, np.sqrt(dt), (steps, n_paths, dim))
            
            # Aplicar correlação: dW = L * dZ 
            # (Ajuste de dimensões necessário: n_paths x dim)
            dW = np.zeros_like(dZ)
            for t in range(steps):
                dW[t] = np.dot(dZ[t], L.T)
                
            return dW

# Exemplo de extensão para teste (Dummy)
class GeometricBrownianMotion(SDEModelBase):
    """
    Implementação de exemplo do GBM para verificar a classe base.
    dS = mu*S*dt + sigma*S*dW
    """
    def _define_parameters(self):
        self.params.add_parameter("mu", 0.05, -1.0, 1.0, "Drift rate")
        self.params.add_parameter("sigma", 0.20, 0.0001, 5.0, "Volatility")

    def __init__(self, mu=0.05, sigma=0.2):
        super().__init__("GBM Standard", "Geometric Brownian Motion simples")
        self._define_parameters()
        self.params.update_parameter("mu", mu)
        self.params.update_parameter("sigma", sigma)

    def drift(self, t, S):
        return self.params.get_value("mu") * S

    def diffusion(self, t, S):
        return self.params.get_value("sigma") * S

    def simulate(self, S0, T, steps, n_paths):
        dt = T/steps
        S = np.zeros((steps + 1, n_paths))
        S[0] = S0
        dW = self._generate_brownian_motion(T, steps, n_paths)
        
        mu = self.params.get_value("mu")
        sigma = self.params.get_value("sigma")
        
        # Solução exata para GBM
        # S(t) = S(0) * exp((mu - 0.5*sigma^2)t + sigma*W(t))
        # Mas aqui implementaremos Euler-Maruyama para teste
        for t in range(steps):
            dS = mu * S[t] * dt + sigma * S[t] * dW[t]
            S[t+1] = S[t] + dS
            
        time_grid = np.linspace(0, T, steps + 1)
        return time_grid, S

if __name__ == "__main__":
    # Teste de fumaça (Smoke Test)
    gbm = GeometricBrownianMotion()
    print(gbm.get_info())
    t, s = gbm.simulate(100.0, 1.0, 252, 1000)
    print(f"Média Final: {np.mean(s[-1]):.4f}")
    gbm.save_to_json("gbm_model_dump.json")
