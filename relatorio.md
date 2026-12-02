# Projeto 2VA - Inteligência Artificial

**Integrantes:** Bruno Leonardo, Ana Nínive,
Everton Luan e Letícia Silva.

## 1. Objetivo e metodologia

Investigamos como o hiperparâmetro max_depth influencia
o desempenho de uma Árvore de Decisão, utilizando o
dataset Make Moons com 500 amostras, ruído de 0,3
e random_state igual a 42.

Testamos nove profundidades: 1, 2, 3, 4, 5, 7, 10,
15 e 25. Para cada valor, utilizamos validação cruzada
estratificada 5-fold, totalizando 45 treinamentos.

Os demais hiperparâmetros foram mantidos fixos.
Utilizamos o F1-Score como métrica principal, além
da precisão, recall, desvio padrão e gap de generalização.

## 2. Resultados

| max_depth | F1 treino | F1 val | DP treino | DP val | Precisão | Recall | Gap |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0,8256 | 0,8042 | 0,0115 | 0,0517 | 0,7887 | 0,8320 | 0,0214 |
| 2 | 0,9017 | 0,8890 | 0,0044 | 0,0156 | 0,8651 | 0,9160 | 0,0127 |
| 3 | 0,9021 | 0,8866 | 0,0041 | 0,0193 | 0,8646 | 0,9120 | 0,0155 |
| 4 | 0,9032 | 0,8832 | 0,0051 | 0,0193 | 0,8583 | 0,9120 | 0,0200 |
| 5 | 0,9398 | 0,8953 | 0,0058 | 0,0178 | 0,8998 | 0,8920 | 0,0445 |
| 7 | 0,9595 | 0,8780 | 0,0032 | 0,0177 | 0,8806 | 0,8760 | 0,0815 |
| 10 | 0,9894 | 0,8602 | 0,0044 | 0,0202 | 0,8497 | 0,8720 | 0,1292 |
| 15 | 1,0000 | 0,8697 | 0,0000 | 0,0138 | 0,8608 | 0,8800 | 0,1303 |
| 25 | 1,0000 | 0,8697 | 0,0000 | 0,0138 | 0,8608 | 0,8800 | 0,1303 |

![F1-Score de treinamento e validação](grafico.png)

As barras de erro representam um desvio padrão
acima e abaixo da média dos cinco folds.

## 3. Análise dos cenários

**Underfitting (max_depth = 1):** apresentou os menores
valores de F1 no treinamento (82,56%) e na validação
(80,42%). A baixa profundidade limitou a capacidade
de aprendizado do modelo.

**Boa generalização (max_depth = 5):** apresentou
o maior F1 médio de validação (89,53%), com precisão
de 89,98% e recall de 89,20%.

**Overfitting (max_depth = 15):** apresentou F1 de
100% no treinamento e 86,97% na validação, com um
gap de 13,03 pontos percentuais. Isso indica um
ajuste excessivo aos dados de treinamento.

A profundidade 25 apresentou os mesmos resultados
da profundidade 15. Escolhemos 15 por ser o primeiro
valor com o maior gap.

## 4. Conclusão

O aumento da profundidade melhorou o desempenho no
treinamento, mas não garantiu melhores resultados
na validação.

Entre os valores testados, max_depth = 5 apresentou
o maior F1-Score médio de validação, sendo a melhor
configuração observada neste experimento.

Os gráficos complementares e os resultados em CSV
estão disponíveis no repositório.