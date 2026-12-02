# Projeto 2VA – Inteligência Artificial

## Investigação dos efeitos do hiperparâmetro max_depth em uma Árvore de Decisão

**Integrantes:**
- Bruno Leonardo
- Ana Nínive
- Everton Luan
- Letícia Silva

## 1. Introdução

Este projeto tem como objetivo investigar a influência do hiperparâmetro `max_depth` no desempenho de uma Árvore de Decisão. A partir da variação da profundidade máxima do modelo, buscamos identificar três situações: underfitting, boa generalização e overfitting.

## 2. Modelo e dataset

O modelo escolhido foi o `DecisionTreeClassifier`, disponibilizado pela biblioteca Scikit-learn. O hiperparâmetro `max_depth` determina a profundidade máxima permitida para a árvore, influenciando diretamente sua complexidade.

Utilizamos o dataset sintético Make Moons, composto por duas classes distribuídas no formato de luas entrelaçadas. Escolhemos esse conjunto de dados por possuir apenas dois atributos, facilitando a visualização das amostras e das fronteiras de decisão.

As configurações utilizadas foram:

- Quantidade de amostras: 500;
- Quantidade de classes: 2;
- Ruído: 0,3;
- Semente aleatória: 42.

![Distribuição do dataset Make Moons](dataset.png)

## 3. Metodologia

Foram testados nove valores diferentes para o hiperparâmetro `max_depth`: 1, 2, 3, 4, 5, 7, 10, 15 e 25.

Para cada profundidade, utilizamos a validação cruzada estratificada 5-fold. O dataset foi dividido em cinco partes, sendo quatro utilizadas para treinamento e uma para validação a cada rodada.

Ao todo, foram realizados 45 treinamentos para avaliação. Os demais hiperparâmetros foram mantidos fixos durante o experimento.

As métricas utilizadas foram:

- F1-Score de treinamento;
- F1-Score de validação;
- Precisão de validação;
- Recall de validação;
- Desvio padrão do F1-Score;
- Gap de generalização.

O F1-Score médio de validação foi definido como a principal métrica para a escolha do modelo com melhor generalização.

## 4. Resultados obtidos

| max_depth | F1 treino | F1 validação | DP treino | DP validação | Precisão | Recall | Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,8256 | 0,8042 | 0,0115 | 0,0517 | 0,7887 | 0,8320 | 0,0214 |
| 2 | 0,9017 | 0,889