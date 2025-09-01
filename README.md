# Credit Card Fraud Detection com Scikit-learn (Colab)

## **👤 Integrante**

* [Izadora Luz](https://www.linkedin.com/in/izadoraluz-rsn/)

## **👨‍🏫 Professores**

* [Cesar Almiñana](https://www.linkedin.com/in/ccalminana/) — Professor orientador
* [Crishna Irion](https://www.linkedin.com/in/crishna-irion-7b5aa311/) — Professora de redes neurais

---

## **📝 Descrição**

Este projeto desenvolve e avalia modelos de **classificação binária** para detectar fraudes em transações de cartão de crédito usando o dataset público **Credit Card Fraud Detection (Kaggle – MLG-ULB)**. O conjunto possui \~**284k transações**, das quais **492** são fraudes (≈**0,17%**), configurando um **problema altamente desbalanceado**.

O pipeline foi pensado para rodar no **Google Colab** a partir de um `DataFrame` já carregado (`df`). O fluxo contempla um **modelo base**, **busca de hiperparâmetros** (random e grid search) e **análise comparativa** com métricas adequadas para desbalanceamento (**Precision, Recall, F1 e AUC-ROC**).

---

## **🎯 Objetivos**

1. Treinar um **modelo baseline** para detecção de fraudes.
2. **Medir desempenho** com Accuracy, Precision, Recall, F1-score e AUC-ROC.
3. Definir **faixas de hiperparâmetros** e aplicar **RandomizedSearchCV** (Random Forest) e **GridSearchCV** (Logistic Regression).
4. **Comparar** baseline vs. modelos otimizados e **analisar impactos** dos hiperparâmetros em cada métrica.
5. **Documentar** todo o processo (pré-processamento → modelo → análise).

---

## **⚙️ Funcionalidades implementadas**

### **Pré-processamento**

* Padronização de `Amount` e `Time` via `StandardScaler`.
* Manutenção dos componentes `V1–V28` (já normalizados por PCA no dataset original).
* **Split estratificado** treino/teste (80/20) para preservar a proporção de classes.

### **Modelo (baseline)**

* **Logistic Regression** com `class_weight='balanced'` para mitigar o desbalanceamento.
* Pipeline `ColumnTransformer` + `Pipeline` do scikit-learn.

### **Ajuste fino de hiperparâmetros**

* **RandomizedSearchCV** em **RandomForestClassifier** (5-fold estratificado, `scoring='roc_auc'`).
* **GridSearchCV** em **LogisticRegression** (explorando `solver`, `penalty` e `C`, com 5-fold, `scoring='roc_auc'`).
* Uso de `n_jobs=-1` para paralelizar e `random_state=42` para reprodutibilidade.

### **Avaliação**

* **Métricas no teste:** Accuracy, Precision, Recall, F1 e **AUC-ROC**.
* **Curvas ROC** comparando baseline e modelos otimizados.
* **Classification report** e **matriz de confusão** do melhor modelo.
* **Tabela comparativa** consolidando resultados.

---

## **📁 Estrutura de pastas (sugerida)**

```
.

└── fraud_detection_colab.ipynb # notebook principal 
└── README.md
```

> No Colab, o projeto pode existir apenas como um notebook com o `df` já importado. A pasta é uma sugestão caso você queira versionar no Git.

---

## **💻 Tecnologias Utilizadas**

* **Python 3.x**
* **Scikit-learn** (pré-processamento, modelos, métricas, CV)
* **Pandas & NumPy** (manipulação de dados)
* **Matplotlib** (visualização: ROC)

---

## **🚀 Como reproduzir no Colab**

1. Garanta que `df` esteja carregado com as colunas: `Time`, `Amount`, `V1..V28`, `Class`.
2. Rode o notebook **`fraud_detection_colab.ipynb`** (ou cole o script fornecido na célula do Colab).
3. O notebook:

   * cria o **baseline** (LogReg),
   * faz **RandomizedSearch** (RandomForest) e **GridSearch** (LogReg),
   * gera **tabela de métricas**, **curvas ROC** e **relatório final**.

---

## **🧪 Experimentos e Resultados**

### 1) **Baseline: Logistic Regression (`class_weight='balanced'`)**

* Referência inicial de desempenho.
* Métrica-chave: **AUC-ROC** e **Recall** (detectar o máximo de fraudes, aceitando mais falsos positivos).

### 2) **RandomizedSearchCV em RandomForest**

* Hiperparâmetros explorados (exemplos):
  `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`.
* Seleção do melhor modelo por **AUC-ROC** em validação cruzada (5-fold).
* **Expectativa**: melhora de **AUC** e **Recall** vs. baseline, com possível custo em Precision.

### 3) **GridSearchCV em Logistic Regression**

* Grade explorando **`solver` × `penalty` × `C`** (incluindo `l1` e `l2` quando compatível).
* **Expectativa**: melhora mais sutil, impactando o trade-off viés-variância e a calibragem de scores.

## **🔍 Análise (o que observar)**

* **Impacto do `class_weight`**: ajuda a reduzir falsos negativos (aumentar **Recall**).
* **RandomForest tunado**: tende a capturar relações não lineares; verifique se **Recall** e **AUC** sobem, mesmo que **Precision** caia.
* **LogReg tunada**: ajuste fino de `C` e `penalty` pode melhorar marginalmente **AUC**/**F1** e a **calibração** das probabilidades.
* **Curvas ROC**: o modelo “mais acima à esquerda” é superior.
* **Matriz de confusão**: monitore **FN** (fraudes não detectadas). Em cenários de risco, é aceitável elevar **FP** para reduzir **FN**.

---

## **📌 Decisões**

* **Validação estratificada (5-fold)** para métricas estáveis na classe minoritária.
* **`scoring='roc_auc'`** nas buscas, por ser robusto em desbalanceamento.
* **Pipelines** para evitar vazamento de dados e padronizar apenas `Time`/`Amount`.

---

## **🧭 Próximos passos (ideias)**

* **Ajuste do limiar** de decisão (≠0.5) visando **Recall** ou **F1** conforme o custo do erro.
* **Reamostragem**: **SMOTE**, **undersampling** ou combinações.
* **AUC-PR** e **curva Precision-Recall** para análise mais sensível à classe positiva.
* **Calibração** das probabilidades (Platt / Isotonic) e **cost-sensitive learning**.
* Testar **XGBoost/LightGBM** e **ensembles** (stacking).

---

## **📄 Referências**

* Kaggle – *Credit Card Fraud Detection (MLG-ULB)*.
* Documentação scikit-learn (pipelines, métricas, validação cruzada, buscas de hiperparâmetros).

> **Observação final:** Em detecção de fraudes, **Recall** alto costuma ser prioridade. Ajuste o limiar e a estratégia conforme o **custo operacional** de falsos positivos vs. falsos negativos no seu contexto.
