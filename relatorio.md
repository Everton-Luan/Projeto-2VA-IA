# Projeto 2: efeito de max_depth em uma Árvore de Decisão

**Modelo:** DecisionTreeClassifier. **Hiperparâmetro:** max_depth (9 valores).
**Dataset:** make_moons (500 amostras, noise=0.3). **Validação:** 5-fold CV.
Os valores abaixo são médias dos 5 folds.

| max_depth | F1 treino | F1 validação | Precisão val. | Recall val. |
|---|---|---|---|---|
| 1  | 0.8256 | 0.8042 | 0.7887 | 0.8320 |
| 2  | 0.9017 | 0.8890 | 0.8651 | 0.9160 |
| 3  | 0.9021 | 0.8866 | 0.8646 | 0.9120 |
| 4  | 0.9032 | 0.8832 | 0.8583 | 0.9120 |
| 5  | 0.9398 | 0.8953 | 0.8998 | 0.8920 |
| 7  | 0.9595 | 0.8780 | 0.8806 | 0.8760 |
| 10 | 0.9894 | 0.8602 | 0.8497 | 0.8720 |
| 15 | 1.0000 | 0.8697 | 0.8608 | 0.8800 |
| 25 | 1.0000 | 0.8697 | 0.8608 | 0.8800 |

![Gráfico](grafico.png)

**Underfitting (max_depth = 1):** a árvore faz só um corte e não separa as luas.
O F1 é baixo no treino (0.826) e na validação (0.804), então o modelo é simples demais.

**Boa generalização (max_depth = 5):** maior F1 de validação (0.895), com diferença
pequena em relação ao treino (0.940).

**Overfitting (max_depth = 15):** o F1 de treino chega a 1.0 (a árvore decorou os
dados, incluindo o ruído), mas na validação cai para 0.870. É a maior diferença entre
treino e validação (0.130). Com max_depth = 25 o resultado é igual, pois a árvore já
está totalmente crescida.

**Conclusão:** aumentar a profundidade sempre melhora o treino, mas a validação sobe
até a profundidade 5 e depois piora, o que mostra que a árvore passou a ajustar ruído.
