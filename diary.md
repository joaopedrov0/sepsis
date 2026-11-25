# Diário da Sessão — Investigação Profunda sobre Sepse em UTI

Este diário registra, em ordem cronológica, tudo o que foi planejado, decidido, testado, corrigido e entregue durante a sessão de trabalho realizada entre **24/11/2026 (20:07)** e **25/11/2026 (01:25, horário local `UTC-03:00`)** no workspace `C:\root_lab\sepse`.

---

## 1. Contexto & Objetivo da Sessão

- **Meta estabelecida:** Conduzir uma investigação científica completa de mineração de dados e predição precoce de sepse em UTI cobrindo todo o ciclo: levantamento de datasets clínicos → levantamento e seleção de técnicas → criação e validação local de um notebook para Google Colab → execução real em GPU no Colab → consolidação em relatórios (Markdown e HTML didático) → auditoria independente por subagente revisor cético → versionamento em repositório privado no GitHub.
- **Premissa combinada desde o início:** Não agir sob incerteza nas decisões estruturais (datasets, escopo analítico, técnicas, protocolo de validação e exportação) e testar o notebook localmente antes de enviar para execução no Google Colab.
- **Repositório publicado ao final:** [joaopedrov0/sepsis](https://github.com/joaopedrov0/sepsis) (privado, branch `main`, commit `d3bef95`).

---

## 2. Resumo das Principais Decisões Tomadas

| Eixo de Decisão | Escolha Adotada | Alternativas Consideradas / Motivo |
| :--- | :--- | :--- |
| **Dataset Principal** | **PhysioNet / CinC Challenge 2019** (Sets A e B: 40.336 pacientes, 1.552.210 linhas horárias) | Bases credenciadas (MIMIC-IV completo, eICU, HiRID, AmsterdamUMCdb) exigem treinamento CITI e assinatura de *Data Use Agreement* (DUA); PhysioNet 2019 tem acesso aberto imediato e é o padrão de *benchmarking* de alerta precoce. |
| **Fonte de Download no Colab** | **AWS Open Data S3** (`physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/`) via REST API | Os URLs antigos de `.zip` na PhysioNet retornavam erro `404`; validar os endpoints antes evitou falha no Colab. |
| **Escopo Analítico** | **Dupla Visão (Visão A + Visão B)** | Combinar **predição precoce hora a hora** (Visão A, janela causal) com **descoberta de padrões e fenotipagem por paciente/janela** (Visão B, janela fixa pareada). |
| **Orçamento Computacional** | `float32`, detecção automática GPU/CPU e limpeza de RAM | Projeto compatível com **Google Colab Pro**, mas mantendo segurança de memória para rodar também no **Colab gratuito** se necessário. |
| **Suíte de Técnicas** | **Suíte Completa (5 pilares)** | Descritiva (`PCA`, `UMAP`, `K-Means`, `GMM`, `FP-Growth`, `IsolationForest`), baselines clínicos (`qSOFA_Proxy`, `SIRS_Score`), tabulares (`LogisticRegression`, `CART`, `RandomForest`, `LightGBM`, `XGBoost`, `CatBoost`, `Tabular_MLP`), sequenciais causais (`Causal_GRU`, `Causal_TCN`) e explicabilidade (`SHAP`). |
| **Protocolo de Validação** | **Interno por `Patient_ID` + Externo Inter-Hospitalar (`A → B`)** | Divisão estratificada `70/15/15` por paciente no Set A+B + avaliação externa treinando no Hospital A e testando no Hospital B para medir *domain shift*, com blindagem causal ($t' \le t$). |
| **Exportação do Colab** | Arquivo único `resultados_sepse_colab.zip` | Empacotar `metrics_summary.json`, CSVs, regras da árvore, metadados de ambiente e os 10 PNGs em um único `.zip` para retorno rápido. |
| **Controle de Qualidade Científica** | Subagente **Revisor Cético Pós-Relatório** + Skill + Log dedicado | Skill `.agents/skills/revisor-cetico-sepse/SKILL.md` e `log_revisoes_relatorio.md`, exigindo ciclos formais de auditoria até `VEREDICTO: APROVADO` (foram necessários **5 ciclos**). |
| **Apresentação Web (`index.html`)** | Layout wiki de 3 colunas (`tutoriais.html`), paleta azul clínica, KaTeX, 4 SVGs e 4 vídeos Manim em largura total | Evoluiu de um dashboard em cartão para uma página didática centralizada com fontes `Lexend`, `Source Serif 4` e `JetBrains Mono`, fundo transparente no conteúdo, links `target="_blank"` nos 10 datasets, zero `NaN` visível e auditoria mantida apenas no Markdown. |
| **Versionamento GitHub** | Repositório privado `sepsis` em `main` | `.gitignore` filtrando `.venv/`, `__pycache__/`, `media/` e `*.zip`, enviando 35 arquivos versionados. |

---

## 3. Linha do Tempo Cronológica

### Fase 1 — 24/11, 20:07–20:29 | Escopo Inicial, Ambiente Local e Escolha do Dataset
- **20:07:** Definição do roteiro em 4 etapas (1. Datasets; 2. Técnicas; 3. Notebook Colab testado localmente; 4. Relatórios Markdown e HTML).
- **Verificação inicial:** Confirmado Python `3.13.0` disponível no ambiente local para viabilizar testes antes de mandar o notebook ao Colab.
- **Levantamento de Datasets (Etapa 1):** Apresentado o panorama em dois blocos — datasets de acesso aberto imediato (como PhysioNet Challenge 2019, UCI *Sepsis Survival Minimal Clinical Records* `id=827`, MIMIC-IV Clinical Database Demo com 100 pacientes, datasets no Kaggle/Zenodo) vs. grandes bases hospitalares credenciadas (MIMIC-IV completo, eICU-CRD, HiRID, AmsterdamUMCdb).
- **Decisões tomadas (via consulta interativa):**
  1. Dataset escolhido: **PhysioNet Challenge 2019 (Sets A e B — 40.336 pacientes de UTI, acesso aberto)**.
  2. Escopo analítico: **Ambos** (análise de padrões por paciente/janela + predição precoce hora a hora).
  3. Perfil de execução: considerado uso de **Google Pro** com projeto enxuto o bastante (`float32` + limpeza de RAM) para funcionar mesmo em plano gratuito.

### Fase 2 — 24/11, 20:30–20:32 | Levantamento e Escolha das Técnicas de Mineração (Etapa 2)
- **Proposta em 5 pilares:** (1) pré-processamento clínico, *informative missingness* e engenharia temporal causal; (2) mineração descritiva de padrões e fenótipos; (3) modelagem preditiva supervisionada e baselines clínicos; (4) interpretabilidade global/local; (5) validação clínica anti-vazamento e *domain shift*.
- **Decisões tomadas (via consulta interativa):**
  1. Seleção de modelos: **Suíte Completa** (PCA/UMAP/K-Means/GMM/FP-Growth/IsolationForest + qSOFA/SIRS + LogReg/CART/RF/LightGBM/XGBoost/CatBoost/MLP + GRU Causal & TCN + SHAP).
  2. Protocolo de validação: **Validação interna por paciente (Set A+B) + Validação Externa Inter-Hospitalar (`Treino Set A → Teste Set B`)**.
  3. Exportação: pacote único **`resultados_sepse_colab.zip`** (JSON, CSVs e gráficos PNG).

### Fase 3 — 24/11, 20:33–20:50 | Construção do Notebook, Subagente Revisor e Validação Local (Etapa 3)
- **Descoberta de infraestrutura no PhysioNet:** Durante a validação dos links de download, constatou-se que os endpoints antigos em `.zip` da PhysioNet retornavam `404`. **Decisão:** implementar download resiliente diretamente do bucket público **AWS Open Data S3** (`https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/`) via REST API.
- **20:40 — Novo requisito metodológico e de auditoria:** O usuário pediu transparência absoluta sobre datasets, técnicas, separação de dados e métricas no notebook, Markdown e `index.html`, além da criação de uma **skill de revisor cético** acoplada a um subagente pós-relatório que não acreditasse cegamente nas afirmações e documentasse os feedbacks em um log separado até aprovação final.
- **Artefatos criados nesta etapa:**
  - Gerador programático `build_notebook.py` → notebook `investigacao_sepse_physionet2019.ipynb` (**25 células**), com função oficial do *Utility Score* do PhysioNet 2019 corrigida e blindagem anti-vazamento por `Patient_ID` + janelas causais ($t' \le t$).
  - Skill `.agents/skills/revisor-cetico-sepse/SKILL.md` e registro inicial em `log_revisoes_relatorio.md`.
- **Teste ponta a ponta local (`test_notebook_local.py`):** Executado em `.venv` local contra dados reais do PhysioNet 2019. A primeira rodada capturou um erro de compatibilidade do `pandas 3.x` (`.fillna(ndarray)` rejeitado; **decisão:** converter explicitamente para `pd.Series`). Após a correção, o teste local passou de ponta a ponta.

### Fase 4 — 24/11, 21:50–22:34 | Execução no Google Colab e Imprevistos de Runtime
- **21:50 — Uso de memória na célula `[8]`:** O usuário relatou ~11 GB de RAM de sistema e ~0,2 GB de VRAM na GPU. Diagnóstico: comportamento esperado na célula `[8]`, pois ela concentra `qSOFA`, `SIRS`, `LogisticRegression`, `DecisionTree`, `RandomForest` e `LightGBM` em CPU mantendo matrizes imputadas/padronizadas em memória (o uso intenso de GPU acontece no fim da célula `[8]` com XGBoost/CatBoost e na célula `[9]` com `Causal_GRU` e `Causal_TCN`).
- **22:29–22:34 — Falha na exportação (última célula):** Ao final da execução no Colab, ocorreram erros `NameError: name 'env_info' is not defined` e `FileNotFoundError: 'outputs_sepse/metrics_summary.json'`.
  - **Diagnóstico:** serialização JSON estrita no Colab (tipos NumPy / `inf` da métrica *conviction* no FP-Growth) agravada por desconexão/reinício de VM do Colab após o pico de memória.
  - **Ação imediata:** fornecida célula de recuperação 100% baseada em disco para consolidar `outputs_sepse/` e gerar o `.zip` sem precisar re-treinar tudo, além de diagnóstico para verificar se a sessão havia reiniciado.

### Fase 5 — 24/11, 23:19–23:25 | Extração do Colab (`resultados_sepse_colab.zip`) e Geração dos Relatórios (Etapa 4)
- **23:19:** Usuário entregou o arquivo `resultados_sepse_colab.zip` com a execução completa no Google Colab (`Tesla T4`, `Python 3.13.16`, `Linux-6.6.159+`, `torch 2.14.1+cu130`, `40.336` pacientes, `1.552.210` registros horários).
- **Ações tomadas:**
  - Extração integral de JSONs, CSVs, regras CART (`decision_tree_rules.txt`) e das 10 figuras PNG (`outputs_sepse/figures/01..10.png`) para `outputs_sepse/`.
  - Correção definitiva da última célula em `build_notebook.py` e `investigacao_sepse_physionet2019.ipynb` com conversor `_safe_json` (tratando inteiros/floats NumPy, `NaN` e `inf`) e fallback baseado em disco.
  - Geração do relatório técnico completo `relatorio_investigacao_sepse.md` e da primeira versão do `index.html`.
  - Acionamento do subagente **`Revisor Cético Pós-Relatório`** (`441ed236-bdee-4360-994b-77c51eba0bd3`) para auditar os entregáveis.

### Fase 6 — 24/11, 23:25–23:36 | Auditoria Cética: Ciclos #1 e #2
- **Ciclo #1 (`VEREDICTO: REPROVADO — COM PENDÊNCIAS`):**
  1. **[ALTA] Contradição texto vs. código no `PCA`:** Os textos afirmavam que o `PCA` fora ajustado apenas no treino, mas `pca.fit_transform(X_pat_all_sc)` rodava em toda a coorte exclusivamente para visualização/fenotipagem descritiva (sem alimentar nenhum modelo supervisionado). Também faltava documentar o pareamento de `sepsis_cutoffs` pela distribuição global de `first_label_hour`.
  2. **[MÉDIA] Omissões metodológicas:** Faltavam o resumo completo de hiperparâmetros, o truncamento `DL_MAX_LEN=72` com `pos_weight<=15`, a composição exata dos `40` canais sequenciais (`25` variáveis com `ffill` + `ICULOS` + `14` máscaras), as `95` features + calibração de limiar por `F1` na Visão B e a justificativa das 5 famílias testadas no protocolo externo `A → B`.
  3. **[MÉDIA] Glitches HTML e imprecisões textuais:** `$t' > t$` e crases literais apareceram no HTML; cabeçalhos `th` tinham `cursor: pointer;` sem ordenação JS implementada; no Markdown, faltava citar `Platelets_min` no Cluster 3 do GMM e qualificar `Δ AUROC` da `Causal_GRU`.
  4. **[BAIXA] Teto do *Lead Time* e legenda da Figura 10:** Faltava explicitar o teto `[-12h, +3h]` em `compute_median_lead_time` e documentar as cores do eixo secundário (`HR` verde, `MAP` roxo) na Figura 10.
- **Correções aplicadas e Ciclo #2 (`VEREDICTO: APROVADO`):** Todas as 4 categorias foram corrigidas no Markdown, HTML, notebook (`build_notebook.py`) e registradas em `log_revisoes_relatorio.md`. O Ciclo #2 zerou todas as pendências.

### Fase 7 — 25/11, 00:14 | Verificação de Consistência entre Colab Executado e Notebook Atual
- O usuário perguntou se o notebook alterado após a revisão diferia do que havia sido rodado no Colab.
- **Esclarecimento documentado:** 100% da lógica científica (splits por `Patient_ID`, engenharia de atributos, modelos, hiperparâmetros e métricas) permaneceu **idêntica** à executada no Colab. As únicas 3 alterações no `.ipynb` foram: (1) atualização de texto explicativo na Célula 0 sobre o escopo descritivo do `PCA`; (2) unificação da legenda (`ax + ax2`) da Figura 10 no código para execuções futuras; (3) hardening da célula final de exportação JSON/ZIP.

### Fase 8 — 25/11, 00:30–00:48 | Reformulação Didática do `index.html`, Vídeos Manim e Ciclos #3 e #4
- **Novos requisitos do usuário para o HTML:**
  - Centralizar o container de conteúdo na tela e separar o título do subtítulo (antes separados por travessão);
  - Tornar todos os datasets da Seção 2 links clicáveis (`target="_blank"`);
  - Inserir diagramas visuais na Seção 3 para tornar a metodologia clara;
  - Reformular a Seção 4 de forma didática usando diagramas, **KaTeX** e vídeos animados com **Manim** (seguindo a skill de `root_lab/my-skills`), mantendo todo o conteúdo;
  - Deixar a auditoria cética apenas no Markdown (removê-la do `index.html`);
  - Submeter também o novo texto didático e os vídeos ao revisor cético.
- **Execução:**
  - Criado `manim_scenes.py` com 4 animações renderizadas em `assets/videos/` e otimizadas via FFmpeg (H.264 CRF 26, todas `< 250 KB`): `utilityscorephysionet.mp4`, `aurocvsauprcimbalance.mp4`, `gradientboostingtrees.mp4` e `causalgruvstcn.mp4`.
  - Atualizado `index.html` com 15 links `target="_blank"` para os 10 datasets, 4 diagramas SVG (split por `Patient_ID`, linha do tempo causal $t' \le t$, janela pareada de 12h + isolamento de escopo, taxonomia da Seção 4), equações KaTeX e zero menção à auditoria.
- **Ciclo #3 (`VEREDICTO: REPROVADO — COM PENDÊNCIAS`):** A inspeção direta dos frames pelo auditor detectou defeitos visuais em 3 dos 4 vídeos (setas do Random Forest cruzando caixas e subscrito `rₘ₋₁` gerando glifos `□□` no `gradientboostingtrees.mp4`; colisão de rótulos `"Alvo atual: hora t = 6"` vs. `"Futuro (bloqueado)"` no `causalgruvstcn.mp4`; texto `fn_txt` cruzando curva e `y_lbl` encostando em `-3` no `utilityscorephysionet.mp4`), além do pedido de detalhar `max_samples=200.000`, `subsample` e `colsample_bytree` na Seção 4.3.
- **Correção e Ciclo #4 (`VEREDICTO: APROVADO`):** Os 3 vídeos foram corrigidos em `manim_scenes.py`, re-renderizados e inspecionados quadro a quadro junto ao HTML atualizado, recebendo aprovação integral.

### Fase 9 — 25/11, 00:56–01:08 | Redesign Wiki (`tutoriais.html`), Fim do `NaN`, Vídeos Full-Width e Ciclo #5
- **Feedback direto do usuário após revisar a página:**
  - Adotar layout e tipografia da página de referência `https://mastrien.github.io/emmas_librarian/tutoriais.html#busca-federada`, **mantendo a paleta azul clínica**;
  - Corrigir um `NaN` que passou no KaTeX e outro dentro de um vídeo;
  - Fazer os vídeos ocuparem **toda a largura da coluna de leitura**, pois em duas colunas os textos ficavam ilegíveis.
- **Diagnóstico e decisões aplicadas:**
  - **Causa do "NAN" no KaTeX:** sinais literais `<` e `>` não escapados dentro de fórmulas em HTML eram interpretados pelo parser HTML antes do KaTeX (`\lt` e `\gt` resolveram) e ajuste de `t_{\text{primeiro alarme}}` + inicialização via `DOMContentLoaded`.
  - **Causa do `NaN` no vídeo:** em `GradientBoostingTrees` (`manim_scenes.py`), o subtítulo e o selo roxo citavam literalmente `NaN` para explicar roteamento de valores faltantes em XGBoost/LightGBM/CatBoost; foi substituído por *"dados ausentes"* / *"exames não colhidos (dados ausentes)"*, e o vídeo `gradientboostingtrees.mp4` (`223,3 KB`) foi re-renderizado e conferido quadro a quadro.
  - **Redesign estrutural do `index.html`:** aplicada estrutura wiki de **3 colunas** (`.wiki-layout` de `1480px`: navegação lateral de capítulos à esquerda, coluna central `.wiki-content` de `880px` e sumário dinâmico `.chapter-toc` à direita), tipografia `Lexend` (títulos/UI) + `Source Serif 4` (prosa) + `JetBrains Mono` (código), paginação por capítulos (`Anterior`/`Próximo`) + alternador **"Ver tudo em página única"**, e `.video-card` em `width: 100%`.
- **Ciclo #5 (`VEREDICTO: APROVADO`):** O revisor cético validou o redesign, o layout de 3 colunas, a largura total dos vídeos, os novos frames sem `NaN` e o KaTeX — encerrando com `0` pendências.

### Fase 10 — 25/11, 01:11–01:12 | Ajuste Visual Final no `index.html`
- O usuário pediu para remover a caixa branca de fundo de `.wiki-content`, deixando o conteúdo com fundo transparente como na página de referência (`tutoriais.html`), **sem acionar o revisor cético** para essa alteração puramente estética.
- Aplicado em `index.html`: `background: transparent;` e remoção de `border`, `border-radius` e `box-shadow` na regra `.wiki-content` (`BRACE_DELTA: 0` validado via Python).

### Fase 11 — 25/11, 01:18–01:21 | Criação e Push para o Repositório Privado no GitHub
- Criado `.gitignore` filtrando `.venv/`, `__pycache__/`, `*.py[cod]`, `.ipynb_checkpoints/`, `media/`, `*.zip`, `.DS_Store` e `Thumbs.db`.
- Inicializado repositório Git local na branch `main` e realizado o commit `d3bef95` (*"Initial commit: PhysioNet 2019 sepsis investigation, report, HTML showcase, videos, and notebook"* — **35 arquivos**).
- Criado o repositório privado **`sepsis`** na conta `joaopedrov0` (`https://github.com/joaopedrov0/sepsis`) via `gh repo create` e efetuado push da branch `main` para `origin/main` (working tree limpa confirmada ao final).

---

## 4. Síntese dos Resultados Experimentais Verificados (Referência Rápida)

Dados oficiais extraídos de `outputs_sepse/eda_summary.json` e dos CSVs de métricas:

- **Coorte Total (PhysioNet 2019 Sets A+B):** `40.336` pacientes (`2.932` com sepse = `7,269%`) e `1.552.210` linhas horárias (`27.916` positivas = `1,798%`).
  - **Hospital A:** `20.336` pacientes (`1.790` sepse = `8,802%`), `790.215` horas.
  - **Hospital B:** `20.000` pacientes (`1.142` sepse = `5,710%`), `761.995` horas.
- **Visão A — Predição Precoce Hora a Hora (Teste Interno):**
  - `CatBoost`: Utility **`0,4141`** | AUROC `0,8390` | AUPRC `0,1190` | Detecção de pacientes `87,05%` | Lead time mediano `12,0h`
  - `XGBoost`: Utility `0,4030` | AUROC `0,8359` | AUPRC `0,1167` | Detecção `87,73%`
  - `Causal_GRU (PyTorch)`: Utility `0,3769` | AUROC `0,8131` | AUPRC `0,1010` | F1 `0,1341`
  - Baselines clínicos: `SIRS_Score` (Utility `0,0909`, AUROC `0,6476`) e `qSOFA_Proxy` (Utility `0,0141`, AUROC `0,5792`).
- **Visão B — Classificação no Nível de Paciente (Teste Interno):**
  - `XGBoost`: AUPRC **`0,4271`** | AUROC `0,8230` | F1 `0,4085`
  - `CatBoost`: AUPRC `0,4121` | AUROC `0,8189` | F1 `0,4034`
  - Baselines clínicos: `SIRS_Score` (AUPRC `0,1038`) e `qSOFA_Proxy` (AUPRC `0,0836`).
- **Validação Externa Inter-Hospitalar (`Treino Set A → Teste Set B`):**
  - `CatBoost`: Utility **`0,2751`** | AUROC `0,7737` | AUPRC `0,0719`
  - `Causal_GRU (PyTorch)`: Utility `0,2649` | **AUROC `0,7801`** (maior AUROC externo) | **AUPRC `0,0834`** (maior AUPRC externo)
  - `XGBoost`: Utility `0,2611` | AUROC `0,7710` | AUPRC `0,0656`
  - **Achado central:** queda acentuada de desempenho frente à validação interna evidencia *domain shift* significativo entre hospitais (prevalência e dinâmica clínica diferentes entre Set A e Set B), destacando melhor preservação relativa de discriminação na `Causal_GRU` do que nos modelos baseados em árvores.

---

## 5. Inventário Atual de Arquivos e Situação no Git

- **Relatórios e documentação:** [`index.html`](index.html), [`relatorio_investigacao_sepse.md`](relatorio_investigacao_sepse.md), [`log_revisoes_relatorio.md`](log_revisoes_relatorio.md), [`diary.md`](diary.md) *(recém-criado)*
- **Notebook e automação:** [`investigacao_sepse_physionet2019.ipynb`](investigacao_sepse_physionet2019.ipynb), [`build_notebook.py`](build_notebook.py), [`test_notebook_local.py`](test_notebook_local.py), [`manim_scenes.py`](manim_scenes.py)
- **Skill de auditoria:** [`.agents/skills/revisor-cetico-sepse/SKILL.md`](.agents/skills/revisor-cetico-sepse/SKILL.md)
- **Mídia e resultados:** `assets/videos/*.mp4` (4 vídeos) e `outputs_sepse/` (JSONs, CSVs, `decision_tree_rules.txt` e 10 gráficos em `outputs_sepse/figures/`)
- **Nota de versionamento:** Todos os 35 arquivos anteriores foram enviados no commit `d3bef95` (`origin/main`). Este arquivo [`diary.md`](diary.md) foi criado localmente após o push e ainda aguarda `git add diary.md && git commit && git push`, caso queira incluí-lo no repositório remoto.
