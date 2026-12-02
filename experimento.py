import csv

import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import DecisionBoundaryDisplay

# Configurações do experimento
SEMENTE = 42
AMOSTRAS = 500
RUIDO = 0.3
FOLDS = 5

# Dataset: duas luas com ruído (o ruído é o que permite ver o overfitting)

X, y = make_moons(
    n_samples=AMOSTRAS,
    noise=RUIDO,
    random_state=SEMENTE
)

plt.figure(figsize=(8, 6))

plt.scatter(X[y == 0, 0], X[y == 0, 1], 
            color="blue", label="Classe 0", alpha=0.7)

plt.scatter(X[y == 1, 0], X[y == 1, 1], 
            color="red", label="Classe 1", alpha=0.7)

plt.title("Distribuição dos dados - Make Moons")
plt.xlabel("Atributo 1")
plt.ylabel("Atributo 2")
plt.legend()
plt.grid(alpha=0.2)
plt.savefig("dataset.png", dpi=300)
plt.show()
plt.close()

# Hiperparâmetro testado: profundidade máxima da árvore

profundidades = [1, 2, 3, 4, 5, 7, 10, 15, 25]

# Validação cruzada com 5 folds

cv = StratifiedKFold(
    n_splits=FOLDS,
    shuffle=True,
    random_state=SEMENTE
)

f1_treino, f1_val = [], []
desvio_treino, desvio_val = [], []
gaps = []
precisao_val, recall_val = [], []

print("Depth | F1 treino | F1 val | DP treino | DP val | Precisão val | Recall val | Gap")

for d in profundidades:
    modelo = DecisionTreeClassifier(
        max_depth=d,
        random_state=SEMENTE
)
    r = cross_validate(modelo, X, y, cv=cv,
                       scoring=["f1", "precision", "recall"],
                       return_train_score=True)

    f1_treino.append(r["train_f1"].mean())
    f1_val.append(r["test_f1"].mean())

    desvio_treino.append(r["train_f1"].std())
    desvio_val.append(r["test_f1"].std())

    gaps.append(f1_treino[-1] - f1_val[-1])

    precisao_val.append(r["test_precision"].mean())
    recall_val.append(r["test_recall"].mean())

    print(f"{d:5d} | {f1_treino[-1]:.4f}    | "
          f"{f1_val[-1]:.4f} | "
          f"{desvio_treino[-1]:.4f}    | "
          f"{desvio_val[-1]:.4f} | "
          f"{precisao_val[-1]:.4f}       | "
          f"{recall_val[-1]:.4f}     | "
          f"{gaps[-1]:.4f}")
    
# Escolha dos três cenários

i_bom = f1_val.index(max(f1_val))
i_over = gaps.index(max(gaps))
i_under = f1_treino.index(min(f1_treino))

print("\nUnderfitting: max_depth =", profundidades[i_under])
print(f"F1 treino: {f1_treino[i_under]:.4f}")
print(f"F1 validacao: {f1_val[i_under]:.4f}")
print(f"Gap: {gaps[i_under]:.4f}")
print("Criterio: menor F1 de treinamento.")

print("\nBoa generalizacao: max_depth =", profundidades[i_bom])
print(f"F1 treino: {f1_treino[i_bom]:.4f}")
print(f"F1 validacao: {f1_val[i_bom]:.4f}")
print(f"Gap: {gaps[i_bom]:.4f}")
print("Criterio: maior F1 de validacao.")

print("\nOverfitting: max_depth =", profundidades[i_over])
print(f"F1 treino: {f1_treino[i_over]:.4f}")
print(f"F1 validacao: {f1_val[i_over]:.4f}")
print(f"Gap: {gaps[i_over]:.4f}")
print("Criterio: maior gap de generalizacao.")

# Gráfico: F1 no treino x F1 na validação

plt.figure(figsize=(10, 6))

plt.errorbar(profundidades, f1_treino,
             yerr=desvio_treino,
             fmt="o-", capsize=4,
             label="F1 treino")

plt.errorbar(profundidades, f1_val,
             yerr=desvio_val,
             fmt="s-", capsize=4,
             label="F1 validacao")

plt.axvline(profundidades[i_under],
            color="orange", linestyle="--",
            label="Underfitting")

plt.axvline(profundidades[i_bom],
            color="green", linestyle="--",
            label="Boa generalizacao")

plt.axvline(profundidades[i_over],
            color="red", linestyle="--",
            label="Overfitting")

plt.title("Desempenho da Arvore de Decisao")
plt.xlabel("max_depth")
plt.ylabel("F1 medio (5-fold)")
plt.xticks(profundidades)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("grafico.png", dpi=300)
plt.show()
plt.close()

# Gráfico comparativo das métricas de validação
plt.figure(figsize=(10, 6))

plt.plot(profundidades, f1_val,
         "o-", label="F1-Score", color="blue")

plt.plot(profundidades, precisao_val,
         "s-", label="Precisão", color="orange")

plt.plot(profundidades, recall_val,
         "^-", label="Recall", color="green")

plt.title("Comparação das métricas de validação")
plt.xlabel("max_depth")
plt.ylabel("Desempenho médio (5-fold)")
plt.xticks(profundidades)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("metricas.png", dpi=300)
plt.show()
plt.close()

# Fronteiras de decisão dos três cenários
fig, eixos = plt.subplots(1, 3, figsize=(16, 5))

cenarios = [
    ("Underfitting", profundidades[i_under]),
    ("Boa generalização", profundidades[i_bom]),
    ("Overfitting", profundidades[i_over])
]

for eixo, (cenario, profundidade) in zip(eixos, cenarios):

    modelo = DecisionTreeClassifier(
        max_depth=profundidade,
        random_state=SEMENTE
    )

    modelo.fit(X, y)

    DecisionBoundaryDisplay.from_estimator(
        modelo, X,
        response_method="predict",
        cmap="bwr",
        alpha=0.2,
        ax=eixo
    )

    eixo.scatter(
        X[y == 0, 0], X[y == 0, 1],
        color="blue", label="Classe 0",
        alpha=0.7, s=15
    )

    eixo.scatter(
        X[y == 1, 0], X[y == 1, 1],
        color="red", label="Classe 1",
        alpha=0.7, s=15
    )

    eixo.set_title(f"{cenario}\nmax_depth = {profundidade}")
    eixo.set_xlabel("Atributo 1")
    eixo.set_ylabel("Atributo 2")
    eixo.legend()

fig.suptitle("Fronteiras de decisão da Árvore de Decisão")

plt.tight_layout()
plt.savefig("fronteiras_decisao.png", dpi=300)
plt.show()
plt.close()

# Exportação dos resultados em CSV
with open("resultados.csv", "w", newline="", encoding="utf-8-sig") as arquivo:

    escritor = csv.writer(arquivo, delimiter=";")

    escritor.writerow([
        "max_depth",
        "F1 treino",
        "F1 validacao",
        "DP treino",
        "DP validacao",
        "Precisao",
        "Recall",
        "Gap"
    ])

    for i in range(len(profundidades)):
        escritor.writerow([
            profundidades[i],
            f"{f1_treino[i]:.4f}".replace(".", ","),
            f"{f1_val[i]:.4f}".replace(".", ","),
            f"{desvio_treino[i]:.4f}".replace(".", ","),
            f"{desvio_val[i]:.4f}".replace(".", ","),
            f"{precisao_val[i]:.4f}".replace(".", ","),
            f"{recall_val[i]:.4f}".replace(".", ","),
            f"{gaps[i]:.4f}".replace(".", ",")
        ])

print("\nResultados exportados para resultados.csv")
