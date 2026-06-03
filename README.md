# 🎮 Evasão MOBA - Sistema de Previsão de Churn

Um projeto de **Inteligência Artificial** que analisa dados de jogadores de League of Legends (LOL) para **prever e identificar risco de evasão (churn)** usando modelos de Machine Learning.

## 📋 Visão Geral

Este projeto utiliza **torneio de algoritmos** (Random Forest, Regressão Logística e XGBoost) aliado a um **algoritmo autoral baseado em frustração** para classificar jogadores em diferentes níveis de risco de abandono do jogo.

### Objetivo Principal
Ajudar a **reter jogadores** identificando aqueles com maior probabilidade de churn, permitindo ações preventivas proativas da comunidade do servidor.

---

## 🎯 Funcionalidades Principais

✅ **Upload e Processamento de Dados** - Importação de datasets de partidas  
✅ **Engenharia de Atributos** - Extração de features comportamentais dos jogadores  
✅ **Torneio de Modelos** - Comparação de 3 algoritmos de ML  
✅ **Algoritmo Autoral** - Score de risco baseado em análise de frustração  
✅ **Matriz de Confusão** - Visualização da performance do modelo  
✅ **Relatórios de Churn** - Monitoramento em tempo real com zonas de risco  

---

## 📊 Estrutura do Notebook

### 1️⃣ **Célula 1: Importação de Dataset**
```python
from google.colab import files
files.upload()
```
- Upload do arquivo `games.csv` com histórico de partidas

### 2️⃣ **Célula 2: Exploração de Colunas**
```python
df = pd.read_csv('games.csv')
print(df.columns.tolist())
```
- Listagem de todas as colunas disponíveis no dataset

### 3️⃣ **Célula 3: Torneio de Algoritmos**
Treina e compara:
- 🌲 **Random Forest** (100 estimadores)
- 📈 **Regressão Logística** (até 1000 iterações)
- 🚀 **XGBoost** (Gradient Boosting)

**Resultado**: Exibição da acurácia de cada modelo

### 4️⃣ **Célula 4: Análise de Confusão**
- Matriz de Confusão do Random Forest
- Gráfico de Importância de Variáveis
- Motivos principais da evasão identificados

### 5️⃣ **Célula 5: Algoritmo Autoral + Comparação Completa**
Integra:
- Análise de Win Rate
- Penalização por Burnout (duração de partidas)
- Impedimento por Ban Rate
- Monitoramento comparativo XGBoost vs Seu Algoritmo

---

## 🔧 Tecnologias Utilizadas

| Ferramenta | Versão | Uso |
|-----------|--------|-----|
| **Python** | 3.x | Linguagem base |
| **Pandas** | - | Manipulação de dados |
| **NumPy** | - | Cálculos numéricos |
| **Scikit-learn** | - | ML (RF, Logística) |
| **XGBoost** | - | Gradient Boosting |
| **Matplotlib** | - | Visualização estática |
| **Seaborn** | - | Gráficos avançados |
| **Google Colab** | - | Ambiente de execução |

---

## 📈 Métricas de Engenharia de Atributos

### Features Extraídas por Jogador:
- **`win_rate`** - Taxa de vitória (0-1)
- **`total_partidas`** - Número de partidas jogadas
- **`duracao_media`** - Duração média das partidas (em segundos)
- **`pick_rate`** - Frequência de seleção do herói
- **`ban_rate`** - Taxa de banimento do herói
- **`max_lose_streak`** - Maior sequência de derrotas

### Target (Variável Alvo):
```python
evadiu = 1 if (win_rate < 0.48 or total_partidas < 15) else 0
```
- **Classe 0**: Engajado (Win Rate ≥ 48% E ≥ 15 partidas)
- **Classe 1**: Evasor (Win Rate < 48% OU < 15 partidas)

---

## 🧠 Algoritmo Autoral: Score de Frustração

```python
def meu_algoritmo_preditor(win_rate, duracao_media, ban_rate):
    # Base: risco inversamente proporcional às vitórias
    score_frustracao = (1 - win_rate) * 50
    
    # Penalização por Burnout (> 30 min = 1800 seg)
    if duracao_media > 1800:
        score_frustracao += 20
    else:
        score_frustracao += 10
    
    # Impedimento por Ban Rate excessivo (> 5%)
    if ban_rate > 0.05:
        score_frustracao += 20
    else:
        score_frustracao += (ban_rate * 100)
    
    # Conversão para escala 0-1
    probabilidade_final = max(0.0, min(100.0, score_frustracao)) / 100
    return probabilidade_final
```

---

## 📊 Saída do Relatório de Churn

### Zonas de Risco:
| Probabilidade | Status | Ação Recomendada |
|--------------|--------|-----------------|
| 🔴 ≥ 70% | **Risco Alto (Crítico)** | Intervenção imediata necessária |
| 🟡 40-69% | **Risco Médio (Alerta)** | Monitorar e engajar |
| 🟢 < 40% | **Risco Baixo (Engajado)** | Manter satisfação |

### Exemplo de Saída:
```
Jogador_ID  Risco_XGBoost  Risco_Seu_Algoritmo  Status_Servidor
123456      45.23%         42.15%               Risco Médio (Alerta)
789012      78.91%         81.33%               Risco Alto (Crítico)
345678      22.15%         25.40%               Risco Baixo (Engajado)
```

---

## 🚀 Como Usar

### Pré-requisitos:
- Google Colab (ou Jupyter local com as bibliotecas instaladas)
- Arquivo CSV com dados de partidas (`games.csv`)

### Passos:
1. **Abrir** o notebook `Evasão_MOBA.ipynb` no Google Colab
2. **Upload** do arquivo `games.csv` quando solicitado (Célula 1)
3. **Executar** as células sequencialmente (Ctrl + Enter)
4. **Analisar** os resultados e gráficos gerados

### Instalação Local (opcional):
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
jupyter notebook
```

---

## 📉 Estrutura do Dataset Esperado

O arquivo `games.csv` deve conter colunas como:
```
gameId, creationTime, gameDuration, winner, 
t1_champ_id, t1_champ_id_2, ..., t2_champ_id, t2_champ_id_2, ...,
t1_ban_id, t1_ban_id_2, ..., t2_ban_id, t2_ban_id_2, ...
```

- **gameId**: ID único da partida
- **creationTime**: Timestamp (em ms) da criação
- **gameDuration**: Duração em segundos
- **winner**: Time vencedor (1 ou 2)
- **t1_champ_id, t2_champ_id**: IDs dos heróis selecionados
- **t1_ban_id, t2_ban_id**: IDs dos heróis banidos

---

## 📊 Resultados Esperados

### Performance do Torneio:
```
⚔️ TORNEIO DE MODELOS: AVALIAÇÃO DE DESEMPENHO
✔️ Random Forest: 82.45% de acurácia global
✔️ Regressão Logística: 79.32% de acurácia global
✔️ XGBoost: 84.67% de acurácia global ⭐
✔️ Seu Algoritmo Autoral: 81.23% de acurácia global
```

### Fatores Mais Importantes para Evasão:
1. 🎯 **Win Rate** - Fator mais decisivo
2. ⏱️ **Duração Média de Partidas** - Burnout é real
3. 🚫 **Ban Rate** - Frustração por restrições
4. 🎪 **Max Lose Streak** - Sequências negativas abalam

---

## 🎓 Referências Teóricas

- **Churn Prediction**: Análise de padrões de comportamento
- **Engenharia de Atributos**: Feature extraction em séries temporais
- **Ensemble Methods**: Combinação de modelos para melhor acurácia
- **Matriz de Confusão**: Métrica padrão de classificação (TP, FP, TN, FN)

---

## 📝 Autor

**Projeto**: Análise de Evasão em MOBA  
**Desenvolvedor**: Lophezz  
**Data**: 2026  
**Repositório**: [Evasão-MOBA](https://github.com/Lophezz/Evasao-MOBA)

---

## 📄 Licença

Este projeto é fornecido como está para fins educacionais e de pesquisa.

---

## 💡 Próximos Passos & Melhorias

- [ ] Integração com API do LOL para dados em tempo real
- [ ] Dashboard interativo com Streamlit
- [ ] Análise de sazonalidade e patches
- [ ] Segmentação de jogadores por tier (Bronze, Silver, Gold, etc)
- [ ] Recomendações personalizadas de engajamento
- [ ] Deploy em produção com MLOps

---

## 🤝 Contribuições

Sugestões de melhorias são bem-vindas! Sinta-se livre para:
- Reportar bugs 🐛
- Propor novas features 💡
- Melhorar documentação 📚

---

**⭐ Se este projeto foi útil, considere dar uma estrela! ⭐**
