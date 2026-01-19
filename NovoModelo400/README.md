
# Modelo Matemático Financeiro Avançado (Wilcke)

**Autor:** Luiz Tiago Wilcke  
**Formação:** Estudante de Estatística
**Instituição:** Unisociesc

## Visão Geral

Este projeto implementa um arcabouço computacional robusto para precificação de ativos e gestão de risco utilizando **Equações Diferenciais Estocásticas (SDEs)** avançadas. O sistema foi projetado com uma arquitetura modular massiva (~80 módulos previstos), focando em extensibilidade, precisão numérica e rigor matemático.

## Funcionalidades Principais

1.  **Modelagem Estocástica Avançada**:
    *   **Modelo de Heston (1993)**: Volatilidade Estocástica com correlação.
    *   **Merton Jump Diffusion (1976)**: Componentes de saltos para capturar "Fat Tails".
    *   **Regime Switching**: Mudança de parâmetros baseada em Cadeias de Markov.
    
2.  **Motor Numérico de Alta Precisão**:
    *   Discretização via **Euler-Maruyama**, **Milstein** e **Quadratic-Exponential (QE)**.
    *   Simulações de Monte Carlo massivas.
    *   Uso de `Decimal` para garantir precisão de até 20 dígitos em agregações críticas.

3.  **Análise Estatística**:
    *   Métricas de Risco: VaR (Value at Risk), Expected Shortfall (CVaR).
    *   Testes de Hipótese: Jarque-Bera (Normalidade), Ljung-Box (Autocorrelação).
    *   Verificação da Condição de Feller para estabilidade de volatilidade.

## Equações Matemáticas

### Modelo de Heston com Salto (Bates Model)

O sistema de equações governante é:

$$
\begin{cases}
dS_t = \mu S_t dt + \sqrt{V_t} S_t dW_t^S + S_t (e^J - 1) dN_t \\
dV_t = \kappa (\theta - V_t) dt + \sigma_v \sqrt{V_t} dW_t^V
\end{cases}
$$

Onde:
*   $\mathbb{E}[dW_t^S dW_t^V] = \rho dt$ (Correlação)
*   $N_t \sim \text{Poisson}(\lambda)$ (Processo de Salto)
*   $J \sim N(\mu_J, \sigma_J^2)$ (Magnitude do Salto)

## Estrutura do Pacote (`wilcke_fin`)

*   `data/`: Conectores (YahooFinance), limpeza e validação.
*   `model/`: Definições de SDEs (Heston, Merton, GBM), Calibração.
*   `engine/`: RNG, Esquemas de Discretização, Monte Carlo.
*   `stats/`: Métricas de Risco, Séries Temporais.
*   `vis/`: Plotters estáticos e interativos.

## Como Executar

```bash
python main.py
```

## Requisitos

*   Python 3.10+
*   NumPy, SciPy, Pandas, Matplotlib, YFinance

---
*Desenvolvido por Luiz Tiago Wilcke, Estudante de Estatística.*
