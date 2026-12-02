# Projeto 2VA - Inteligência Artificial

## Integrantes

- Bruno Leonardo
- Ana Nínive
- Everton Luan
- Letícia Silva

## Objetivo

Investigar como a profundidade máxima de uma Árvore de
Decisão influencia seu aprendizado e sua capacidade de
generalização, identificando situações de underfitting,
overfitting e boa generalização.

## Configurações do experimento

- Modelo: DecisionTreeClassifier
- Hiperparâmetro: max_depth
- Dataset: Make Moons
- Quantidade de amostras: 500
- Ruído: 0.3
- Random state: 42
- Validação cruzada: 5-fold estratificada

Profundidades testadas:

1, 2, 3, 4, 5, 7, 10, 15 e 25.

## Metodologia

Para cada profundidade, foram realizados cinco treinamentos
utilizando validação cruzada estratificada, totalizando
45 treinamentos para avaliação.

Foram calculadas as seguintes métricas:

- F1-Score de treinamento e validação;
- Precisão de validação;
- Recall de validação;
- Desvio padrão do F1-Score;
- Gap de generalização.

Também foram treinados três modelos adicionais para a
visualização das fronteiras de decisão.

## Resultados

| Cenário | max_depth | F1 treino | F1 validação | Gap |
|---|---:|---:|---:|---:|
| Underfitting | 1 | 0.8256 | 0.8042 | 0.0214 |
| Boa generalização | 5 | 0.9398 | 0.8953 | 0.0445 |
| Overfitting | 15 | 1.0000 | 0.8697 | 0.1303 |

A profundidade 5 apresentou o maior F1-Score médio de
validação entre os valores testados.

As profundidades 15 e 25 apresentaram resultados
idênticos, com desempenho perfeito no treinamento
e redução do desempenho na validação.

## Gráficos

### Distribuição do dataset

![Dataset Make Moons](dataset.png)

### F1-Score de treinamento e validação

![Desempenho do modelo](grafico.png)

### Comparação das métricas

![F1, precisão e recall](metricas.png)

### Fronteiras de decisão

![Fronteiras de decisão](fronteiras_decisao.png)

## Bibliotecas utilizadas

- Scikit-learn
- Matplotlib
- CSV (biblioteca nativa do Python)

## Como executar

Instale as dependências:

```bash
python -m pip install -r requirements.txt
```

Execute o programa:

```bash
python experimento.py
```

Durante a execução, feche as janelas dos gráficos para
prosseguir até a finalização do programa.

## Arquivos do projeto

- `experimento.py`: código principal.
- `dataset.png`: distribuição das amostras.
- `grafico.png`: desempenho de treinamento e validação.
- `metricas.png`: comparação das métricas.
- `fronteiras_decisao.png`: visualização dos três cenários.
- `resultados.csv`: tabela com os resultados.
- `relatorio.md`: relatório do experimento.
- `requirements.txt`: dependências do projeto.