# Relatório Técnico de Investigação sobre Sepse — PhysioNet / CinC Challenge 2019

**Status da Auditoria Científica:** `VEREDICTO: APROVADO` *(Ciclo #2 — auditado pelo subagente revisor cético [`revisor-cetico-sepse`](.agents/skills/revisor-cetico-sepse/SKILL.md))* — ver [log_revisoes_relatorio.md](log_revisoes_relatorio.md).  
**Ambiente de Execução Completo:** Google Colab (`Python 3.13.16`, `Linux-6.6.159+`, GPU `Tesla T4`, `PyTorch 2.14.1+cu130`, `pandas 2.2.3`, `numpy 2.4.6`) — `SMOKE_TEST = False`.

---

## 1. Sumário Executivo e Principais Achados

Esta investigação avaliou padrões clínicos pré-sépticos e o desempenho comparativo de **técnicas de mineração de dados descritivas e preditivas** (regras clínicas clássicas, modelos lineares, árvores, *ensembles* de *gradient boosting* e redes neurais profundas causais) na detecção precoce da sepse em Unidade de Terapia Intensiva (UTI), utilizando integralmente o conjunto aberto **PhysioNet / Computing in Cardiology Challenge 2019** (**40.336 pacientes adultos** e **1.552.210 registros horários** de dois sistemas hospitalares norte-americanos).

### Destaques Quantitativos
* **Prevalência e Desbalanceamento Severo:** Apenas **7,269% dos pacientes** (**2.932 / 40.336**) desenvolveram sepse (critério **Sepsis-3**), correspondendo a **1,798% das horas monitoradas** (**27.916 / 1.552.210**). Há diferença expressiva entre os hospitais: **8,802%** no Hospital A vs. **5,710%** no Hospital B.
* **Melhor Modelo Hora a Hora (Validação Interna A+B):** **`CatBoost`** liderou a métrica clínica oficial do desafio com **PhysioNet Normalized Utility Score = 0,4141** (**AUPRC = 0,1190**, **AUROC = 0,8390**, detecção de **87,05%** dos pacientes sépticos e *lead time* mediano de **12,0h**), seguido de perto por **`XGBoost`** (**Utility = 0,4030**, **AUPRC = 0,1167**, **AUROC = 0,8359**, **87,73%** de detecção) e pela rede recorrente **`Causal_GRU (PyTorch)`** (**Utility = 0,3769**, maior **F1 = 0,1341**, **AUROC = 0,8131**).
* **Salto Expressivo sobre Protocolos Clínicos Tradicionais:** Todos os modelos de aprendizado de máquina superaram amplamente os escores de beira-leito avaliados no mesmo conjunto de teste: **`SIRS_Score`** obteve **Utility = 0,0909** (`AUROC = 0,6476`, `AUPRC = 0,0303`) e **`qSOFA_Proxy`** obteve **Utility = 0,0141** (`AUROC = 0,5792`, `AUPRC = 0,0224`).
* **Melhor Modelo na Visão Agregada por Paciente (Janela Pré-Sepse de 12h):** **`XGBoost`** alcançou **AUPRC = 0,4271** e **AUROC = 0,8230** (`F1 = 0,4085`), seguido por **`CatBoost`** (`AUPRC = 0,4121`, `AUROC = 0,8189`).
* **Generalização Externa Inter-Hospitalar (Treino no Hospital A → Teste *Zero-Shot* no Hospital B):** O *domain shift* reduziu a Utility Score de todos os modelos, mas **`Causal_GRU (PyTorch)`** apresentou a maior robustez discriminativa entre hospitais (**AUROC = 0,7801**, **AUPRC = 0,0834**, **Utility = 0,2649**), enquanto **`CatBoost`** preservou a maior utilidade clínica (**Utility = 0,2751**, **AUROC = 0,7737**, **AUPRC = 0,0719**).
* **Descoberta Não Supervisionada de Padrões:** O `GMM` identificou 6 perfis pré-sépticos (incluindo um grupo de disfunção orgânica grave com lactato elevado e outro definido pela ausência de coleta laboratorial na janela), e o `FP-Growth` extraiu regras clínicas interpretáveis lideradas por `{ShockIndex > 0,9 + Taquicardia (HR > 100) + Taquipneia (Resp >= 22)} ⇒ SEPSIS_ONSET` (**Lift = 1,5755**, **Confidence = 11,82%**).

---

## 2. Levantamento de Datasets e Caracterização da Base Escolhida

### 2.1 Panorama dos Datasets Médicos Pesquisados (Etapa 1)

| Dataset | Plataforma / Origem | Acesso | Escala | Adequação ao Estudo de Entrada em Sepse |
| :--- | :--- | :--- | :--- | :--- |
| **PhysioNet / CinC Challenge 2019** *(Escolhido)* | PhysioNet / AWS Open Data (`physionet-open`) | **Aberto imediato** | **40.336 pacientes / 1.552.210 horas** | **Ideal:** séries horárias reais de UTI, 40 variáveis clínicas, rótulo Sepsis-3 deslocado -6h e 2 hospitais distintos para validação externa |
| **Sepsis Survival Minimal Clinical Records** | UCI ML Repository (`id=827`) | Aberto imediato | 110.204 internações (Noruega) | Secundário: apenas 3 variáveis (idade, sexo, episódio) e foco em sobrevivência hospitalar (não entrada em sepse) |
| **MIMIC-IV Clinical Database Demo** | PhysioNet (`v2.2`) | Aberto imediato | 100 pacientes | Insuficiente para modelagem (amostra apenas para prototipagem de código) |
| **Datasets comunitários (Kaggle/Zenodo/Figshare)** | Repositórios abertos diversos | Aberto (heterogêneo) | Centenas a poucos milhares | Uso cauteloso: diversos uploads populares no Kaggle são sintéticos ou derivados sem rastreabilidade clínica |
| **MIMIC-IV / MIMIC-IV-ED** | PhysioNet (MIT / BIDMC, EUA) | Credenciado (CITI + DUA) | 70.000+ internações em UTI | Padrão-ouro acadêmico, porém exige certificação ética prévia e aprovação de DUA |
| **eICU-CRD** | PhysioNet (Philips / MIT, EUA) | Credenciado (CITI + DUA) | 200.000+ internações multicêntricas | Excelente para validação multicêntrica, sujeito ao mesmo credenciamento |
| **HiRID** | Inselspital Bern / ETH (Suíça) | Credenciado (Protocolo + DUA) | 33.000+ internações (2 min) | Altíssima frequência temporal, requer aprovação institucional |
| **AmsterdamUMCdb** | Amsterdam UMC (Holanda) | Credenciado (Proposta + DUA) | 23.000+ internações | Alta resolução europeia, requer trâmite ético formal |
| **SICdb** | Univ. Hospital Salzburg (Áustria) | Credenciado (PhysioNet) | 27.000+ internações | Sinais vitais minuto a minuto, requer credenciamento |
| **PIC (Paediatric ICU)** | Zhejiang / PhysioNet | Credenciado / Termos | UTI Pediátrica | Específico para população pediátrica/neonatal |

### 2.2 Detalhamento do Dataset Principal (`PhysioNet / CinC Challenge 2019 v1.0.0`)

* **Fonte:** Arquivos `.psv` (*pipe-separated values*, 1 arquivo por paciente) baixados em paralelo diretamente do bucket oficial na AWS (`s3://physionet-open/challenge-2019/1.0.0/training/`).
* **Definição do Alvo (`SepsisLabel`):** Construído a partir dos critérios **Sepsis-3** (infecção suspeita acompanhada de variação aguda $\ge 2$ pontos no escore SOFA). Para viabilizar intervenção antecipada, o desafio desloca o marcador positivo: `SepsisLabel = 1` inicia **6 horas antes** do instante clínico reconhecido ($t_{\text{sepsis}} - 6\text{h}$) e permanece igual a `1` até o fim do registro observado.
* **Estrutura das 40 Variáveis Originais:**
  * **8 sinais vitais:** `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2`.
  * **26 exames laboratoriais:** `BaseExcess`, `HCO3`, `FiO2`, `pH`, `PaCO2`, `SaO2`, `AST`, `BUN`, `Alkalinephos`, `Calcium`, `Chloride`, `Creatinine`, `Bilirubin_direct`, `Glucose`, `Lactate`, `Magnesium`, `Phosphate`, `Potassium`, `Bilirubin_total`, `TroponinI`, `Hct`, `Hgb`, `PTT`, `WBC`, `Fibrinogen`, `Platelets`.
  * **6 demográficas/administrativas:** `Age`, `Gender`, `Unit1` (UTI clínica/MICU), `Unit2` (UTI cirúrgica/SICU), `HospAdmTime` (intervalo entre admissão hospitalar e entrada na UTI), `ICULOS` (horas de permanência na UTI).

### 2.3 Estatísticas Exploratórias (EDA) e *Informative Missingness*

| Subconjunto | Pacientes | Pacientes c/ Sepse | Prevalência (Paciente) | Registros Horários | Horas `SepsisLabel=1` | Prevalência (Hora) | Mediana `ICULOS` (IQR) | Mediana $t_{\text{label}=1}$ / $t_{\text{sepsis}}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Total (A + B)** | **40.336** | **2.932** | **7,269%** | **1.552.210** | **27.916** | **1,798%** | **39,0h** (24,0–47,0) | **29,0h** / **35,0h** |
| **Hospital A (`training_setA`)** | 20.336 | 1.790 | 8,802% | 790.215 | 17.136 | 2,169% | 40,0h (26,0–48,0) | 29,5h / 35,5h |
| **Hospital B (`training_setB`)** | 20.000 | 1.142 | 5,710% | 761.995 | 10.780 | 1,415% | 38,0h (23,0–47,0) | 28,5h / 34,5h |

A auditoria de valores ausentes (`missingness_audit.csv`) confirma um fenômeno clássico da informática médica — o ***informative missingness***: exames laboratoriais e parâmetros invasivos faltam muito na coorte geral (ex.: `Lactate` ausente em **97,33%** das horas, `pH` em **93,07%**, `FiO2` em **91,67%**, `EtCO2` em **96,29%**, `Bilirubin_direct` em **99,81%**), mas **faltam menos** entre pacientes que desenvolvem sepse, porque a própria suspeita clínica leva a equipe a coletar gasometrias, lactato e culturas com maior frequência:

| Variável | % Ausente Geral | % Ausente (Sepse) | % Ausente (Não-Sepse) | Diferença (Não-Sepse − Sepse) |
| :--- | ---: | ---: | ---: | ---: |
| `FiO2` | 91,67% | 83,26% | 92,72% | **+9,45 pp** |
| `EtCO2` | 96,29% | 89,49% | 97,14% | **+7,64 pp** |
| `DBP` | 31,35% | 25,26% | 32,11% | **+6,85 pp** |
| `pH` | 93,07% | 88,86% | 93,60% | **+4,73 pp** |
| `O2Sat` | 13,06% | 9,16% | 13,55% | **+4,39 pp** |
| `MAP` | 12,45% | 8,61% | 12,93% | **+4,32 pp** |
| `PaCO2` | 94,44% | 90,82% | 94,89% | **+4,07 pp** |
| `BaseExcess` | 94,58% | 91,12% | 95,01% | **+3,89 pp** |
| `HR` | 9,88% | 7,06% | 10,24% | **+3,18 pp** |
| `Lactate` | 97,33% | 94,62% | 97,67% | **+3,05 pp** |
| `Unit1` / `Unit2` | 39,43% | 49,27% | 38,19% | **−11,08 pp** *(assimetria administrativa)* |

> **Observação crítica sobre `Unit1`/`Unit2`:** A diferença negativa de **−11,08 pp** decorre de padrões distintos de preenchimento entre o Hospital A e o Hospital B (e maior prevalência de sepse no Hospital A), um lembrete importante de que indicadores estruturais podem carregar viés institucional entre hospitais.

![Prevalência de sepse, permanência na UTI e início clínico](outputs_sepse/figures/01_eda_prevalence_los.png)

![Auditoria de valores ausentes e informative missingness](outputs_sepse/figures/02_missingness_informative.png)

![Trajetória fisiológica média nas 24h anteriores à sepse](outputs_sepse/figures/03_vitals_trajectory_before_sepsis.png)

Na Figura 03 observa-se a assinatura fisiológica nas 24 horas que antecedem $t_{\text{sepsis}}$: elevação progressiva da **frequência cardíaca** (~88 → >91 bpm) e **frequência respiratória** (~19,9 → 20,6 irpm), queda da **PAM** especialmente entre $-5\text{h}$ e $+1\text{h}$ (~81,5 → <78 mmHg) e elevação de **temperatura** próximo a $t=0$.

---

## 3. Separação dos Dados, Causalidade e Blindagem Anti-Vazamento

Um modelo preditivo em UTI só tem valor clínico se respeitar rigorosamente a ordem temporal e a independência entre pacientes. Aplicamos quatro barreiras contra *data leakage*:

1. **Particionamento Estrito por `Patient_ID`:**
   * **Protocolo Interno (A + B):** `StratifiedShuffleSplit` (semente `42`) estratificado por `(Hospital × ever_sepsis)` dividindo os **40.336 pacientes** em **75% Treino / 10% Validação / 15% Teste**, garantindo `train_pids ∩ val_pids = ∅`, `train_pids ∩ test_pids = ∅` e `val_pids ∩ test_pids = ∅` via `assert` explícito no notebook.
   * **Protocolo Externo Inter-Hospitalar (A → B):** `StratifiedShuffleSplit` dentro dos **20.336 pacientes do Hospital A** (**85% Treino / 15% Validação**) e avaliação *zero-shot* nos **20.000 pacientes do Hospital B**.
2. **Engenharia de Atributos 100% Causal ($t' \le t$):**
   * *Forward-fill* (`ffill`) estritamente dentro de cada `Patient_ID` — **jamais** `bfill` ou interpolação centrada.
   * **Janelas móveis causais à esquerda** (6h e 12h: média, mínimo, máximo, desvio-padrão) e **deltas** (1h e 6h) para 7 sinais vitais (`HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`).
   * **Indicadores causais de *informative missingness*:** contagem cumulativa de coletas até a hora $t$ (`obs_count_*` para 8 exames + `total_labs_measured`) e horas decorridas desde a última coleta (`tsl_*` para `Lactate`, `WBC`, `Temp`, `HR`, `MAP`).
   * **Índices clínicos derivados:** `ShockIndex` ($\text{HR}/\text{SBP}$), `ModifiedShockIndex` ($\text{HR}/\text{MAP}$), `PulsePressure` ($\text{SBP}-\text{DBP}$), `BUN_Creatinine_Ratio`, `SIRS_Score` (0–4), `qSOFA_Proxy` (0–2, explicitando a ausência de Escala de Coma de Glasgow no dataset) e `SOFA_Proxy_Partial` (0–16, somando sub-escores cardiovascular por PAM, coagulação por plaquetas, hepático por bilirrubina e renal por creatinina).
   * Total: **171 features horárias** (incluindo as 40 colunas `raw_*` com `NaN` nativo para GBDTs) e **131 features causais sem `raw_*`** para modelos lineares, árvores `scikit-learn` e MLP.
3. **Separação de Escopo entre Modelagem Preditiva e Análise Descritiva:**
   * **Modelagem Preditiva & Detecção de Anomalias:** `SimpleImputer(median)`, `StandardScaler`, `IsolationForest` (ajustado apenas em não-sépticos de treino), medianas/desvios das sequências `PyTorch` e busca de limiares foram ajustados **exclusivamente nos conjuntos de treino/validação** (nunca no conjunto de teste).
   * **Mineração Descritiva / Exploratória (Sem Alimentar Modelos Supervisionados):** `PCA` (`X_pat_all_sc`), `UMAP`, `K-Means`/`GMM` (sobre os 2.932 pacientes sépticos) e `FP-Growth` foram executados sobre a coorte completa apenas para visualização de estrutura e fenotipagem clínica, sem passar nenhum atributo derivado aos classificadores supervisionados.
4. **Visão por Paciente (`df_patient`) Pareada no Tempo (95 Features):** Para pacientes sépticos, extraiu-se a janela de 12h encerrada em `first_label_hour` (já 6h antes de $t_{\text{sepsis}}$). Para não-sépticos, sorteou-se uma hora de corte a partir da distribuição empírica global de `first_label_hour` (`sepsis_cutoffs`, limitada à permanência real de cada paciente) apenas para eliminar o viés de duração de internação (`ICULOS` leakage), e **`Cutoff_ICULOS` foi explicitamente removida de `PATIENT_FEATURE_COLS`**, restando **95 atributos clínicos agregados** (e nenhum atributo de corte). Na Visão B, os limiares de decisão foram calibrados na validação maximizando **F1-Score** na grade `0,05..0,90` (enquanto na Visão A horária foram calibrados maximizando a **PhysioNet Utility Score**).

---

## 4. Técnicas de Mineração de Dados e Métricas de Validação

### 4.1 Técnicas Avaliadas

| Pilar | Técnica | Papel na Investigação |
| :--- | :--- | :--- |
| **Pilar 2 — Descritivo** | **PCA & UMAP** | Projeção 2D de baixa dimensão para avaliar separabilidade clínica e *domain shift* entre Hospitais A e B |
| **Pilar 2 — Descritivo** | **K-Means & GMM** | Fenotipagem de subtipos clínicos nos **2.932 pacientes pré-sépticos** (seleção de $k$ por *Silhouette* e *BIC*) |
| **Pilar 2 — Descritivo** | **FP-Growth (`mlxtend`)** | Mineração de regras de associação booleanas sobre limiares clínicos (`HR>100`, `MAP<65`, `Resp>=22`, `Lactate>2.0`, `ShockIndex>0.9`, etc.) |
| **Pilar 2 — Descritivo** | **Isolation Forest** | Detecção de anomalias treinada apenas em pacientes de treino **não-sépticos** |
| **Pilar 3 — Baselines** | **`qSOFA_Proxy` & `SIRS_Score`** | Réguas clínicas tradicionais à beira-leito |
| **Pilar 3 — Clássicos & Ensembles** | **`LogisticRegression`, `CART`, `RandomForest`** | Baseline linear regularizado (L2), árvore caixa-branca com extração de regras textuais e *bagging* (`max_samples=200.000`) |
| **Pilar 3 — GBDTs** | **`LightGBM`, `XGBoost`, `CatBoost`** | Estado da arte tabular com suporte nativo a valores ausentes e ponderação de desbalanceamento (`scale_pos_weight` / `Balanced`) |
| **Pilar 3 — Neural Tabular** | **`Tabular_MLP (PyTorch)`** | MLP de 3 camadas (`256 → 128 → 1`, `BatchNorm1d`, `SiLU`, `Dropout 0,25/0,20`, `AdamW lr=1e-3`, `batch=4.096`, `10` épocas, `BCEWithLogitsLoss` com `pos_weight` limitado a `20,0`) |
| **Pilar 4 — Deep Learning Causal** | **`Causal_GRU` & `Causal_TCN` (PyTorch)** | Entrada de **40 canais/hora** (`25` variáveis clínicas após `ffill` — vitais, 12 labs principais e 5 índices derivados — + `ICULOS` + `14` máscaras binárias de observação). `GRU` unidirecional (2 camadas, `hidden=96`, `dropout=0,25`) e `TCN` causal dilatada (4 blocos residuais, `channels=96`, `kernel=3`, dilatações `1,2,4,8`, *padding* apenas à esquerda). Treino com **truncamento para as últimas `72h`** (`DL_MAX_LEN=72`), `batch=128`, `15` épocas, `AdamW lr=1,5e-3`, `CosineAnnealingLR`, **Focal Loss mascarada** ($\gamma=2{,}0$, `pos_weight <= 15,0`) e inferência em **sequência completa sem truncamento** no teste |
| **XAI** | **SHAP (`TreeExplainer`)** | Explicabilidade global (*bar* + *beeswarm*) sobre o modelo `LightGBM` (`5.000` amostras do teste) + trajetórias individuais de risco do vencedor `CatBoost` |

#### Resumo de Hiperparâmetros dos Modelos Principais
* **`LogisticRegression`:** `C=0,5`, regularização L2, `class_weight="balanced"`, `max_iter=300` (horário) / `400` (paciente).
* **`DecisionTree (CART)`:** `max_depth=6` (horário) / `5` (paciente), `min_samples_leaf=100` / `20`, `class_weight="balanced"`.
* **`RandomForest`:** `n_estimators=150` (horário, `max_samples=200.000`) / `200` (paciente), `max_depth=12`, `min_samples_leaf=50` / `10`, `class_weight="balanced_subsample"`.
* **`LightGBM`:** até `1.500` árvores (horário) / `800` (paciente), `lr=0,04`, `num_leaves=63`/`31`, `subsample=0,8`, `colsample_bytree=0,75`/`0,8`, `scale_pos_weight=pos_w`, `early_stopping(50)` em `binary_logloss`.
* **`XGBoost`:** até `1.500` / `800` árvores, `lr=0,04`, `max_depth=6`/`5`, `tree_method="hist"`, `device="cuda"`, `scale_pos_weight=pos_w`, `eval_metric="aucpr"`, `early_stopping_rounds=50`.
* **`CatBoost`:** até `1.500` / `800` iterações, `lr=0,05`, `depth=6`, `auto_class_weights="Balanced"`, `eval_metric="Logloss"`, `task_type="GPU"`, `early_stopping_rounds=50`.

### 4.2 Métricas de Validação

* **PhysioNet 2019 Normalized Utility Score (Métrica Oficial Principal):** Função de utilidade clínica por paciente/hora com recompensa positiva entre $t_{\text{sepsis}} - 12\text{h}$ e $t_{\text{sepsis}} + 3\text{h}$ (pico máximo $+1{,}0$ em $t_{\text{sepsis}} - 6\text{h}$), penalidade de alarme falso $U_{\text{FP}} = -0{,}05/\text{hora}$ e penalidade máxima por detecção tardia/omitida até $U_{\text{FN}} = -2{,}0$, normalizada entre a política nula (`0,0`) e o oráculo perfeito (`1,0`).
* **AUPRC (Área sob a Curva Precision-Recall):** Métrica discriminativa principal em cenários altamente desbalanceados (~1,8% de horas positivas), pois não é inflada pelo grande volume de verdadeiros negativos.
* **AUROC:** Capacidade global de ordenação de risco (*ranking* entre pares positivos e negativos).
* **Lead Time Mediano (h) & Taxa de Detecção por Paciente (%):** Antecedência mediana do **primeiro alarme verdadeiro** dentro da janela útil $[-12\text{h}, +3\text{h}]$ relativa a $t_{\text{sepsis}}$, e proporção de pacientes sépticos detectados dentro dessa janela.
* **F1, Recall, Especificidade, Precision (VPP) e Brier Score:** Equilíbrio operacional no limiar otimizado na validação e qualidade da calibração probabilística.

---

## 5. Resultados da Mineração Descritiva (Pilar 2)

### 5.1 Redução de Dimensionalidade (PCA & UMAP)
* **PCA 2D:** Os dois primeiros componentes principais explicaram **26,21%** da variância total dos atributos agregados por paciente.
* **UMAP 2D:** Mostra sobreposição substancial entre o espaço fisiológico basal de pacientes não-sépticos e a janela de 12h pré-sepse — evidenciando que a sepse **não forma um aglomerado linearmente isolado**, mas sim um gradiente contínuo que exige modelagem não linear e dinâmica temporal. Na projeção por hospital, nota-se agrupamento parcial entre **Hospital A** e **Hospital B**, antecipando o *domain shift* confirmado na Seção 8.

![PCA 2D e UMAP 2D por classe clínica e por hospital](outputs_sepse/figures/04_pca_umap_sepsis_and_hospitals.png)

### 5.2 Fenotipagem Clínica Pré-Sepse (`K-Means` e `GMM`)

* **`K-Means` (ótimo $k = 2$, Silhouette = 0,2712):**
  * **Cluster 0 ($n = 2.351$ pacientes — 80,2% dos casos sépticos):** Perfil pré-séptico mais brando/inicial (`MAP_mean = 82,91 mmHg`, `Lactate_max = 1,68 mmol/L`, `Creatinine_max = 1,01 mg/dL`, `Platelets_min = 225,47`, `SOFA_Proxy_Partial_max = 0,87`).
  * **Cluster 1 ($n = 581$ pacientes — 19,8% dos casos sépticos):** Perfil de **disfunção orgânica múltipla e hipoperfusão** (`MAP_mean = 74,92 mmHg`, `ShockIndex_max = 0,995`, `Lactate_max = 2,91 mmol/L`, `Creatinine_max = 3,27 mg/dL`, `Bilirubin_total_max = 4,00 mg/dL`, `Platelets_min = 137,83`, `SOFA_Proxy_Partial_max = 4,73`).

![Heatmap de Z-Score dos fenótipos K-Means](outputs_sepse/figures/05_sepsis_phenotypes_heatmap.png)

* **`Gaussian Mixture Model — GMM` (ótimo $k = 6$, BIC = 42.491,62):** Revela estratificação clínica mais fina entre os 2.932 casos sépticos:
  * **Cluster 4 ($n=1.117$):** Quadro fisiológico inicialmente compensado (`MAP_mean=83,86`, `Lactate_max=1,39`, `SOFA_Proxy=0,78`).
  * **Cluster 3 ($n=668$):** Pacientes **sem registro de Lactato, WBC, Plaquetas (`Platelets_min`) e Bilirrubina** na janela pré-sepse de 12h (`MAP_mean=80,64`, `SOFA_Proxy=0,20`) — achado que reforça que muitos casos de sepse surgem ou são rotulados antes da bateria laboratorial completa.
  * **Cluster 0 ($n=545$):** Predomínio **renal/idoso** (`Age=65,39`, `Creatinine_max=3,04`, `SOFA_Proxy=3,59`).
  * **Cluster 2 ($n=327$):** Perfil **hiper-inflamatório e taquicárdico** mais jovem (`Age=57,30`, `HR_mean=103,16`, `Resp_mean=21,61`, `Temp_mean=37,23`, `WBC_max=18,26`).
  * **Cluster 1 ($n=141$):** Perfil **hiperlactatêmico / choque circulatório** (`Lactate_max=4,97`, `ShockIndex_max=1,135`, `O2Sat_mean=95,36`, `MAP_mean=75,70`).
  * **Cluster 5 ($n=134$):** Perfil **hepato-hematológico grave** (`Bilirubin_total_max=9,92`, `Platelets_min=95,35`, `Creatinine_max=2,90`, `SOFA_Proxy=6,50`).

### 5.3 Regras de Associação Clínicas (`FP-Growth`)

Todas as 8 regras mineradas com `support >= 0,015` e `confidence >= 0,10` para o consequente `SEPSIS_ONSET` refletem sinais clássicos de instabilidade hemodinâmica, resposta inflamatória e disfunção renal:

| Antecedente Clínico | Support | Confidence | Lift | Conviction |
| :--- | ---: | ---: | ---: | ---: |
| `ShockIndex (>0.9) + Taquicardia (HR>100) + Taquipneia (Resp>=22)` | 0,0159 | **11,82%** | **1,5755** | 1,0490 |
| `Taquicardia (HR>100) + Taquipneia (Resp>=22)` | 0,0226 | 11,67% | 1,5545 | 1,0471 |
| `Creatinina_Alta (>1.5)` | 0,0161 | 11,07% | 1,4757 | 1,0401 |
| `ShockIndex (>0.9) + Taquicardia (HR>100)` | 0,0213 | 11,00% | 1,4654 | 1,0392 |
| `Leucocitose (WBC>12) + Taquipneia (Resp>=22)` | 0,0184 | 10,81% | 1,4400 | 1,0370 |
| `Taquicardia (HR>100)` | 0,0304 | 10,66% | 1,4209 | 1,0354 |
| `ShockIndex (>0.9) + Taquipneia (Resp>=22)` | 0,0198 | 10,39% | 1,3847 | 1,0322 |
| `Leucocitose (WBC>12)` | 0,0268 | 10,14% | 1,3506 | 1,0293 |

![Top regras de associação clínicas FP-Growth](outputs_sepse/figures/06_association_rules_lift_confidence.png)

> **Interpretação clínica:** Embora `Lift ≈ 1,35–1,58` mostre enriquecimento real de risco sobre a taxa basal (~7,3%), a *Confidence* máxima de regras simples (~11,8%) demonstra que **nenhuma combinação binária simples de 2–3 limiares explica a sepse isoladamente**, justificando modelos multivariados e temporais.

---

## 6. Resultados — Visão B: Classificação por Paciente (Janela Pré-Sepse de 12h, 95 Features)

Avaliação sobre os pacientes de teste usando as **95 features agregadas** na janela de 12h (excluindo `Cutoff_ICULOS`), com limiar calibrado na validação por **F1-Score** (`0,05..0,90`):

| Modelo | AUPRC | AUROC | F1 | Recall | Precision | Brier | Treino (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **XGBoost** | **0,4271** | **0,8230** | **0,4085** | 0,3477 | 0,4951 | 0,1327 | 1,52 |
| **CatBoost** | 0,4121 | 0,8189 | 0,4034 | 0,3727 | 0,4397 | 0,1500 | 10,31 |
| **RandomForest** | 0,3592 | 0,7938 | 0,3624 | 0,2500 | **0,6587** | 0,1073 | 4,61 |
| **LogisticRegression** | 0,3474 | 0,7796 | 0,3515 | 0,3659 | 0,3382 | 0,1802 | 4,09 |
| **LightGBM** | 0,3287 | 0,8008 | 0,3508 | 0,3727 | 0,3313 | **0,0666** | 0,54 |
| **DecisionTree (CART)** | 0,3003 | 0,7162 | 0,3438 | 0,3227 | 0,3679 | 0,1799 | 0,60 |
| **IsolationForest (Unsup)** | 0,1549 | 0,6558 | 0,2292 | **0,4159** | 0,1582 | 0,0995 | 0,50 |
| **SIRS_Score** | 0,1038 | 0,5895 | 0,1929 | 0,3205 | 0,1380 | 0,2111 | 0,00 |
| **qSOFA_Proxy** | 0,0836 | 0,5426 | 0,1329 | 0,1795 | 0,1055 | 0,2677 | 0,00 |

**Destaques da Visão B:**
* `XGBoost` e `CatBoost` quintuplicaram a **AUPRC** em relação ao `qSOFA_Proxy` (`0,4271` vs. `0,0836`) e quadruplicaram frente ao `SIRS_Score` (`0,1038`).
* Mesmo sem usar nenhum rótulo no treino, o **`IsolationForest`** superou `SIRS` e `qSOFA` em `AUPRC` (`0,1549`) e `AUROC` (`0,6558`), confirmando que trajetórias pré-sépticas desviam da normalidade multivariada da UTI.

---

## 7. Resultados — Visão A: Predição Precoce Hora a Hora

Avaliação completa no conjunto de teste horário independente (`15%` dos pacientes, limiar calibrado exclusivamente na validação pela Utility Score):

| Modelo | Utility Score | AUPRC | AUROC | F1 | Recall | Specificity | Precision | Brier | Lead Time Mediano | Detecção Pacientes | Limiar | Treino (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | **0,4141** | **0,1190** | **0,8390** | 0,1177 | **0,7052** | 0,8119 | 0,0642 | 0,1384 | 12,0h | 87,05% | 0,4931 | 11,09 |
| **XGBoost** | 0,4030 | 0,1167 | 0,8359 | 0,1177 | 0,6897 | 0,8165 | 0,0644 | 0,1270 | 12,0h | **87,73%** | 0,4745 | 28,71 |
| **Causal_GRU (PyTorch)** | 0,3769 | 0,1010 | 0,8131 | **0,1341** | 0,5705 | 0,8730 | **0,0760** | 0,1283 | 12,0h | 73,64% | 0,4598 | 26,85 |
| **RandomForest** | 0,3716 | 0,0950 | 0,8168 | 0,1144 | 0,6456 | 0,8236 | 0,0628 | 0,0888 | 12,0h | 84,77% | 0,3500 | 53,36 |
| **Causal_TCN (PyTorch)** | 0,3559 | 0,1105 | 0,8095 | 0,1045 | 0,6661 | 0,7971 | 0,0567 | 0,1170 | 12,0h | 85,68% | 0,3829 | 46,42 |
| **Tabular_MLP (PyTorch)** | 0,3306 | 0,0925 | 0,7954 | 0,1045 | 0,6146 | 0,8142 | 0,0571 | 0,0849 | 12,0h | 80,68% | 0,3505 | 124,10 |
| **LogisticRegression** | 0,3137 | 0,0769 | 0,7680 | 0,1060 | 0,5609 | 0,8348 | 0,0585 | 0,1847 | 12,0h | 78,41% | 0,5607 | 34,10 |
| **DecisionTree (CART)** | 0,2947 | 0,0784 | 0,7671 | 0,1155 | 0,4858 | 0,8732 | 0,0655 | 0,1769 | 12,0h | 64,32% | 0,6000 | 43,04 |
| **LightGBM** | 0,2627 | 0,0619 | 0,7566 | 0,1000 | 0,5001 | 0,8444 | 0,0556 | **0,0180** | 12,0h | 66,82% | 0,0714 | 35,52 |
| **SIRS_Score** | 0,0909 | 0,0303 | 0,6476 | 0,0759 | 0,2139 | 0,9191 | 0,0462 | 0,1325 | 8,0h | 49,77% | 0,5500 | 0,00 |
| **qSOFA_Proxy** | 0,0141 | 0,0224 | 0,5792 | 0,0455 | 0,0684 | **0,9645** | 0,0341 | 0,1222 | 7,0h | 25,68% | 0,5500 | 0,00 |

![Curvas ROC, Precision-Recall, Calibração e Utility Score](outputs_sepse/figures/07_roc_pr_calibration_curves.png)

### Diagnóstico Técnico e Cético dos Resultados Horários
1. **Superioridade dos GBDTs + Engenharia Causal:** `CatBoost` e `XGBoost` tiram proveito simultâneo das 131 features causais de tendência/janelas e dos padrões de ausência (`NaN` nativos nas 40 colunas `raw_*`).
2. **Desempenho do Deep Learning Sequencial:** Mesmo recebendo apenas **40 canais sequenciais por hora** (`25` variáveis clínicas `ffill` — vitais, 12 exames principais e 5 índices clínicos — + `ICULOS` + `14` máscaras binárias de observação, sem as janelas móveis de 6h/12h e sem `raw_HospAdmTime`/`raw_Unit1`) e sendo treinadas em janelas de até `72h` (`DL_MAX_LEN=72`, inferência integral no teste), **`Causal_GRU`** alcançou o **maior F1 (0,1341)** e a **maior precisão entre modelos competitivos (0,0760)** com especificidade de **87,30%**, enquanto **`Causal_TCN`** registrou a **3ª maior AUPRC (0,1105)**.
3. **Por que o `LightGBM` ficou abaixo de `CatBoost`/`XGBoost`?** No notebook, `XGBoost` utilizou `eval_metric="aucpr"` para o *early stopping*, ao passo que `LightGBM` usou a perda padrão `binary_logloss` combinada com `scale_pos_weight ≈ 54`. Sob forte peso positivo, a *logloss* diverge rapidamente no conjunto de validação e aciona parada precoce prematura (apenas **36 de 171 features** receberam ganho não-nulo no `LightGBM`), derrubando sua AUPRC para `0,0619`. Em contrapartida, suas probabilidades permaneceram concentradas perto da prevalência real (limiar ótimo `0,0714`, menor Brier `0,0180`).
4. **Calibração e Fadiga de Alarme:** Como visível no painel inferior esquerdo da Figura 07, praticamente todos os modelos com ponderação de classe superestimam a probabilidade absoluta (curva abaixo da diagonal; ex.: probabilidade predita média de `0,80` corresponde a ~`0,09–0,10` de positivos reais), e a precisão horária situa-se entre `5,7%` e `7,6%` (~1 alarme verdadeiro para cada 13–17 horas alarmadas). Antes de uso assistencial real, seria indispensável aplicar **calibração isotônica / Platt** e regras de **supressão/histerese de alarmes**.
5. **Significado de `Median_Lead_Time_h = 12,0h`:** O valor `12,0h` é o **teto máximo da janela de avaliação `[-12h, +3h]`** utilizada em `compute_median_lead_time` (alarmes disparados antes de `-12h` são penalizados a `-0,05/h` na `Utility Score` e não entram no cálculo do lead time). Como os limiares otimizados para `Utility Score` operam com especificidade em torno de `80%–87%`, muitos pacientes com risco basal elevado já recebem o primeiro alerta no início da janela útil (`-12h`). Isso se confirma visualmente na Figura 10 (Pacientes `#171` e `#178` cruzam o limiar `0,49` cedo antes de novo pico pré-séptico).

---

## 8. Validação Externa Inter-Hospitalar (Treino no Hospital A → Teste *Zero-Shot* no Hospital B)

Para testar a transferência entre instituições sem custo redundante de modelos equivalentes, avaliamos **5 famílias representativas** das abordagens da Visão A (`CatBoost`, `XGBoost`, `LightGBM`, `Causal_GRU` e `LogisticRegression`) treinadas exclusivamente no Hospital A e testadas em 100% do Hospital B:

| Modelo | Utility (A→B) | Δ Utility vs. Interno | AUPRC (A→B) | AUROC (A→B) | Δ AUROC vs. Interno | F1 | Recall | Specificity | Precision | Lead Time | Detecção Pacientes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | **0,2751** | −0,1390 | 0,0719 | 0,7737 | −0,0653 | **0,1117** | 0,4635 | 0,9018 | 0,0635 | 12,0h | 61,21% |
| **Causal_GRU (PyTorch)** | 0,2649 | −0,1120 | **0,0834** | **0,7801** | **−0,0330** | 0,0951 | 0,5433 | 0,8581 | 0,0521 | 12,0h | 69,79% |
| **XGBoost** | 0,2611 | −0,1419 | 0,0656 | 0,7710 | −0,0649 | 0,1113 | 0,4365 | **0,9081** | **0,0638** | 12,0h | 62,26% |
| **LightGBM** | 0,2365 | −0,0262 | 0,0518 | 0,7425 | −0,0141 | 0,0876 | 0,5407 | 0,8449 | 0,0476 | 12,0h | 71,28% |
| **LogisticRegression** | 0,1836 | −0,1301 | 0,0576 | 0,7351 | −0,0329 | 0,0756 | **0,5596** | 0,8099 | 0,0405 | 11,0h | **76,53%** |

![Generalização Inter-Hospitalar A para B](outputs_sepse/figures/08_interhospital_generalization.png)

**Achado central de generalização:** A queda de `0,4141 → 0,2751` no `CatBoost` e `0,4030 → 0,2611` no `XGBoost` evidencia forte ***domain shift*** entre os hospitais (prevalência de `8,80%` no A vs. `5,71%` no B, além de protocolos distintos de coleta e codificação de `Unit1`/`Unit2`). Notavelmente, entre os modelos competitivos de alta acurácia, a **`Causal_GRU` perdeu menos AUROC (`−0,0330`, frente a `−0,0653` do `CatBoost` e `−0,0649` do `XGBoost`; `LightGBM` teve `−0,0141` partindo de base fraca `0,7566 → 0,7425`, e `LogisticRegression` `−0,0329` de `0,7680 → 0,7351`)** e **liderou a discriminação inter-hospitalar (`AUROC = 0,7801`, `AUPRC = 0,0834`)**, sugerindo que representações sequenciais baseadas em dinâmica fisiológica generalizam melhor entre instituições do que árvores mais dependentes de limiares absolutos e metadados administrativos do Hospital A.

---

## 9. Explicabilidade Clínica (SHAP), Regras CART e Trajetórias Individuais

### 9.1 Principais Preditores Globais (SHAP sobre `LightGBM`, $n = 5.000$ amostras de teste)

> **Nota de transparência metodológica:** Para evitar incompatibilidades conhecidas do `shap.TreeExplainer` com `XGBoost` e manter tempo viável de execução, os valores SHAP foram calculados sobre o modelo **`LightGBM`** (cuja AUPRC horária foi `0,0619` devido ao *early stopping* precoce — logo, este ranking explica o comportamento do `LightGBM`, não necessariamente a ponderação completa do `CatBoost` ou `XGBoost`).

| Rank | Feature | Mean(\|SHAP\|) | Categoria Clínica / Metodológica |
| ---: | :--- | ---: | :--- |
| 1 | `SIRS_Score` | 0,1349 | Escore inflamatório clássico |
| 2 | `obs_count_Platelets` | 0,1198 | *Informative missingness* (frequência de hemogramas) |
| 3 | `Lactate` | 0,1096 | Biomarcador de hipoperfusão tecidual |
| 4 | `raw_HospAdmTime` | 0,0747 | Variável administrativa (tempo pré-UTI) |
| 5 | `BUN` | 0,0743 | Função renal / catabolismo |
| 6 | `Temp_roll6_mean` | 0,0725 | Tendência térmica causal (6h) |
| 7 | `Temp_roll6_max` | 0,0513 | Pico térmico causal (6h) |
| 8 | `raw_Unit1` | 0,0502 | Tipo de unidade / proxy institucional |
| 9 | `AST` | 0,0399 | Disfunção hepática |
| 10 | `tsl_Lactate` | 0,0389 | *Informative missingness* (recência do lactato) |
| 11 | `MAP_roll6_min` | 0,0371 | Queda hemodinâmica (PAM mínima 6h) |
| 12 | `obs_count_Glucose` | 0,0287 | *Informative missingness* (monitoramento metabólico) |

![SHAP Summary Bar e Beeswarm](outputs_sepse/figures/09_shap_summary_bar_beeswarm.png)

### 9.2 Auditoria das Regras da Árvore CART e Trajetórias Individuais
As regras extraídas de `decision_tree_rules.txt` mostram que a árvore de decisão (`CART`) segmenta inicialmente em `ICULOS <= 52.50`, `SIRS_Score <= 1.50` e `tsl_Lactate <= -0.50` (ou seja, se já houve ao menos uma dosagem de lactato), combinando depois `BUN`, `Temp_roll6_max`, `MAP_roll6_min`, `HR_roll12_max` e `Platelets`. Tanto o SHAP quanto a árvore CART comprovam que os modelos tabulares **exploram intensivamente o comportamento da equipe médica (`obs_count_*`, `tsl_*`, `raw_Unit1`, `raw_HospAdmTime`)** além da fisiologia pura — o que ajuda na detecção, mas representa um **risco de fragilidade** caso o protocolo de solicitação de exames mude em outro hospital.

![Trajetórias individuais de risco do CatBoost em pacientes do teste](outputs_sepse/figures/10_patient_risk_trajectories.png)
*Nota visual da Figura 10: a curva vermelha espessa indica a probabilidade horária do `CatBoost`; no eixo secundário à direita, a linha verde representa `HR` (bpm) e a linha roxa representa `MAP` (mmHg).*

---

## 10. Limitações Críticas e Recomendações para Trabalhos Futuros

1. **Dependência de *Informative Missingness* e Variáveis Administrativas:** `obs_count_Platelets`, `tsl_Lactate`, `raw_HospAdmTime` e `raw_Unit1` figuram entre os maiores preditores SHAP. Para implantação clínica causal mais robusta, recomenda-se treinar uma ablação **sem variáveis administrativas/contagens de exames** e comparar a queda real de desempenho.
2. **Ausência de Escala de Coma de Glasgow (`GCS`) e Terapias:** O PhysioNet 2019 não fornece `GCS` (limitando `qSOFA_Proxy` a 0–2 pontos) nem registro explícito de vasopressores, antibióticos ou ventilação mecânica, impedindo distinguir perfeitamente intervenções já iniciadas antes da marcação Sepsis-3.
3. **Baixa Precisão Horária (Fadiga de Alarme) e Descalibração:** Mesmo no vencedor `CatBoost`, a precisão por hora é `6,42%` (`F1 = 0,1177`) e a curva de calibração mostra superestimação sistemática das probabilidades. Recomenda-se calibração pós-treino (*Isotonic Regression* na validação) e janela de *cooldown* de alertas.
4. **Refinamento do `LightGBM` e SHAP no Vencedor:** Ajustar `LightGBM` usando métrica de parada por `average_precision` (como no `XGBoost`) ou redução de `scale_pos_weight`, além de executar SHAP diretamente no `CatBoost` (`get_feature_importance(type="ShapValues")`).
5. **Validação Prospectiva/Multicêntrica Adicional:** Estender a validação externa para bases com medicação e alta frequência como **MIMIC-IV**, **eICU-CRD** ou **HiRID**.

---

## 11. Inventário de Artefatos Gerados

* Notebook reproduzível: [investigacao_sepse_physionet2019.ipynb](investigacao_sepse_physionet2019.ipynb)
* Métricas consolidadas: [metrics_summary.json](outputs_sepse/metrics_summary.json), [hourly_metrics.csv](outputs_sepse/hourly_metrics.csv), [patient_level_metrics.csv](outputs_sepse/patient_level_metrics.csv), [interhospital_metrics.csv](outputs_sepse/interhospital_metrics.csv)
* EDA, Missingness & Padrões: [eda_summary.json](outputs_sepse/eda_summary.json), [missingness_audit.csv](outputs_sepse/missingness_audit.csv), [cluster_profiles_kmeans.csv](outputs_sepse/cluster_profiles_kmeans.csv), [cluster_profiles_gmm.csv](outputs_sepse/cluster_profiles_gmm.csv), [association_rules_sepsis.csv](outputs_sepse/association_rules_sepsis.csv)
* Explicabilidade: [feature_importance_shap.csv](outputs_sepse/feature_importance_shap.csv), [decision_tree_rules.txt](outputs_sepse/decision_tree_rules.txt)
* Log de Auditoria Cética: [log_revisoes_relatorio.md](log_revisoes_relatorio.md)
