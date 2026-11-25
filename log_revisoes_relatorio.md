# Log de Revisões Céticas — Investigação sobre Sepse

Este documento registra formalmente todas as rodadas de auditoria realizadas pelo subagente revisor cético (skill [`revisor-cetico-sepse`](.agents/skills/revisor-cetico-sepse/SKILL.md)) na fase pós-relatório, bem como as correções aplicadas até a aprovação final.

---

## Status Atual
- **Fase atual:** Auditoria pós-relatório concluída com aprovação integral (`index.html` redesenhado no layout wiki de 3 colunas, vídeos Manim em largura total sem `NaN`, KaTeX revisado, Markdown e Notebook).
- **Ciclos executados:** `5`
- **Último veredicto registrado:** `VEREDICTO: APROVADO` *(Ciclo #5)*

---

## Histórico de Ciclos de Revisão

### Ciclo #5 — Auditoria do Redesign Wiki 3 Colunas, Vídeos Largura Total, Remoção de `NaN` e KaTeX
- **Agente Auditor:** Subagente `Revisor Cético Pós-Relatório` (`441ed236-bdee-4360-994b-77c51eba0bd3`)
- **Veredicto:** `VEREDICTO: APROVADO`
- **Pendências abertas:** `0` Críticas | `0` Altas | `0` Médias | `0` Baixas

#### Checklist do Ciclo #5
| Dimensão Auditada | Status | Evidência Verificada |
| :--- | :---: | :--- |
| 1. Layout Wiki Centralizado & Tipografia | `OK` | `Lexend` + `Source Serif 4` + `JetBrains Mono`, `.wiki-layout` 3 colunas (`1480px`), `.wiki-content` (`880px`), paginação e alternador de página única |
| 2. Vídeos em Largura Total & Frames | `OK` | Todos os 4 `.video-card` com `width: 100%`; frames de `gradientboostingtrees.mp4` verificados sem `NaN`, sem `□` e sem colisões |
| 3. Zero `NaN` & KaTeX Seguro | `OK` | Zero `NaN` em textos/SVGs/KaTeX; `\lt`/`\gt`, `t_{\text{primeiro alarme}}` e inicialização `DOMContentLoaded` |
| 4. Links, Remoção de Auditoria & Números | `OK` | `15` links `target="_blank"`, zero menção à auditoria no HTML, 100% fidelidade com `outputs_sepse/*` |

---

### Ciclo #4 — Reauditoria Final do `index.html` Didático e Vídeos Manim
- **Agente Auditor:** Subagente `Revisor Cético Pós-Relatório` (`441ed236-bdee-4360-994b-77c51eba0bd3`)
- **Veredicto:** `VEREDICTO: APROVADO`
- **Pendências abertas:** `0` Críticas | `0` Altas | `0` Médias | `0` Baixas

#### Checklist do Ciclo #4
| Dimensão Auditada | Status | Evidência Verificada |
| :--- | :---: | :--- |
| 1. Layout Centralizado, Título/Subtítulo & Remoção de Auditoria | `OK` | `.page-shell` e `main` centralizados (`margin: 0 auto`); `h1` + `.hero-subtitle` separados; zero menção à auditoria no HTML |
| 2. Links Oficiais dos 10 Datasets (Seção 2) | `OK` | Todos os 10 datasets clicáveis (`target="_blank" rel="noopener noreferrer"`) para URLs oficiais |
| 3. Diagramas SVG (3A, 3B, 3C e 4.1) | `OK` | Sem sobreposições; 100% fiéis ao notebook (`Patient_ID`, `t' <= t`, `-6h`, `171` e `95` features, escopo) |
| 4. Equações KaTeX & Hiperparâmetros (Seção 4) | `OK` | Todas as equações conferem com o código; `max_samples=200.000 (horário)` e `subsample`/`colsample` detalhados |
| 5. Fidelidade Numérica & Integridade de Mídia | `OK` | 100% das métricas batem com `outputs_sepse/*`; 10 PNGs e 4 MP4s (`< 250 KB` cada) presentes |
| 6. Qualidade Visual dos Vídeos Manim | `OK` | Inspeção direta dos frames dos 4 MP4s confirmou zero colisões de setas/rótulos e zero glifos ausentes (`□`) |

---

### Ciclo #3 — Auditoria do Novo `index.html` Didático, KaTeX, SVGs e Vídeos Manim
- **Agente Auditor:** Subagente `Revisor Cético Pós-Relatório` (`441ed236-bdee-4360-994b-77c51eba0bd3`)
- **Veredicto:** `VEREDICTO: REPROVADO (COM PENDÊNCIAS)`

#### Checklist do Ciclo #3
| Dimensão Auditada | Status | Observação |
| :--- | :---: | :--- |
| 1. Layout Centralizado, Título/Subtítulo & Remoção de Auditoria | `OK` | Centralização, subtítulo separado e zero menção à auditoria no HTML verificados |
| 2. Links Oficiais dos 10 Datasets (Seção 2) | `OK` | Todos os 10 datasets clicáveis com `target="_blank"` para URLs oficiais |
| 3. Diagramas SVG (3A, 3B, 3C e 4.1) | `OK` | Sem sobreposição; 100% fiéis ao notebook |
| 4. Equações KaTeX & Explicações Técnicas (Seção 4) | `OK` | Todas as fórmulas conferem com o código; sintaxe segura |
| 5. Fidelidade Numérica & Integridade de Mídia | `OK` | 100% das métricas, 10 PNGs e 4 MP4s (`< 250 KB`) presentes |
| 6. Qualidade Visual dos Vídeos Manim | `FALHA` | Colisões/glifos ausentes detectados na inspeção dos frames em 3 dos 4 `.mp4` |

#### Achados do Ciclo #3 e Correções Aplicadas
1. **[ALTA] Defeitos visuais em 3 vídeos Manim (`gradientboostingtrees.mp4`, `causalgruvstcn.mp4`, `utilityscorephysionet.mp4`)**
   - *Evidências:* (a) `gradientboostingtrees.mp4`: setas do Random Forest atravessavam as caixas horizontais; `rₘ₋₁` gerou glifos `□□`; texto da caixa roxa transbordava; (b) `causalgruvstcn.mp4`: `"Alvo atual: hora t = 6"` colidia com `"Futuro (bloqueado)"`; (c) `utilityscorephysionet.mp4`: `fn_txt` cruzava a curva `U_FN`/`t_sepsis=0h` e `y_lbl` encostava em `-3`.
   - *Correção aplicada:* Em [manim_scenes.py](manim_scenes.py): empilhadas verticalmente as 3 árvores do Random Forest à esquerda, trocado `rₘ₋₁` por `MarkupText` com `<sub>`, ampliado `nan_badge` para `width=12.6` com `font_size=16`, separados `Alvo: t = 6` e `Futuro (bloqueado)` com folga vertical, movido `fn_txt` para área livre à esquerda com seta até `(+3, -2,0)` e reposicionado `y_lbl` no topo do eixo Y; re-renderizados os 3 `.mp4`.
2. **[BAIXA] Detalhe de hiperparâmetros na Seção 4.3 do `index.html`**
   - *Correção aplicada:* Especificado `max_samples=200.000 (horário)` em `RandomForest` e adicionados `subsample=0,8` e `colsample_bytree=0,75/0,8` em `XGBoost` e `LightGBM`.

---

### Ciclo #2 — Reauditoria Pós-Correções (Aprovação Final)
- **Agente Auditor:** Subagente `Revisor Cético Pós-Relatório` (`441ed236-bdee-4360-994b-77c51eba0bd3`)
- **Veredicto:** `VEREDICTO: APROVADO`
- **Pendências abertas:** `0` Críticas | `0` Altas | `0` Médias | `0` Baixas

#### Checklist do Ciclo #2
| Dimensão Auditada | Status | Evidência Verificada |
| :--- | :---: | :--- |
| 1. Fidelidade Numérica (JSON/CSVs ↔ MD/HTML) | `OK` | Todas as métricas conferem integralmente; `Platelets_min` corrigido no Cluster 3 do GMM |
| 2. Existência e Integridade das Figuras | `OK` | Todas as 10 PNGs (`01..10.png`) válidas; cores `HR`/`MAP` documentadas na Fig. 10 e legenda unificada no notebook |
| 3. Causalidade e Blindagem Anti-Vazamento | `OK` | Separação explícita entre transformadores de treino/validação e exploração descritiva (`PCA`/`UMAP`/`K-Means`/`GMM`/`FP-Growth`) em Notebook, MD e HTML |
| 4. Rigor Clínico & *Informative Missingness* | `OK` | `-6h` do `SepsisLabel`, ausência de `GCS`, `obs_count_*`/`tsl_*`, `Unit1`/`Unit2` e teto `12,0h` do *Lead Time* devidamente explicados |
| 5. Validação Externa & Honestidade | `OK` | Justificativa das 5 famílias `A → B` e qualificação exata de `Δ AUROC` da `Causal_GRU` |
| 6. Clareza Metodológica & Qualidade Técnica | `OK` | Hiperparâmetros, 40 canais sequenciais, truncamento `72h`, `95` features/`F1` da Visão B, zero glitches HTML e ordenação JS funcional |

---

### Ciclo #1 — Auditoria Pós-Relatório Inicial
- **Agente Auditor:** Subagente `Revisor Cético Pós-Relatório` (`441ed236-bdee-4360-994b-77c51eba0bd3`)
- **Veredicto:** `VEREDICTO: REPROVADO (COM PENDÊNCIAS)`

#### Checklist do Ciclo #1
| Dimensão Auditada | Status | Observação |
| :--- | :---: | :--- |
| 1. Fidelidade Numérica (JSON/CSVs ↔ MD/HTML) | `OK` | 100% dos números conferidos com os outputs brutos |
| 2. Existência e Integridade das Figuras | `OK` | Todas as 10 imagens (`01..10.png`) válidas e linkadas |
| 3. Causalidade e Blindagem Anti-Vazamento | `FALHA` | Contradição entre texto e código quanto ao ajuste de `PCA` em toda a coorte |
| 4. Rigor Clínico & *Informative Missingness* | `OK` | Deslocamento `-6h`, ausência de `GCS` e papel de `obs_count_*`/`Unit1` bem tratados |
| 5. Validação Externa & Honestidade | `OK` | *Domain shift*, falha do `LightGBM` e descalibração expostos; pequeno ajuste em Δ AUROC |
| 6. Clareza Metodológica & Qualidade HTML/MD | `FALHA` | Omissão de hiperparâmetros/truncamento `72h`/Visão B `95` features + glitches HTML |

#### Achados do Ciclo #1 e Correções Aplicadas
1. **[ALTA] Contradição texto vs. código quanto ao ajuste do `PCA` e escopo descritivo**
   - *Evidência:* Notebook (Célula 0), MD (Seção 3) e HTML (Seção 3) diziam que `PCA` fora ajustado apenas no treino, mas `pca.fit_transform(X_pat_all_sc)` roda na coorte inteira (junto com `UMAP`, `K-Means`/`GMM` e `FP-Growth`, sem alimentar modelos supervisionados), e `sepsis_cutoffs` usa distribuição global de `first_label_hour`.
   - *Correção aplicada:* Separado explicitamente em [build_notebook.py](build_notebook.py) / [investigacao_sepse_physionet2019.ipynb](investigacao_sepse_physionet2019.ipynb), [relatorio_investigacao_sepse.md](relatorio_investigacao_sepse.md) e [index.html](index.html) o que foi ajustado estritamente no treino/validação (modelagem preditiva, `SimpleImputer`, `StandardScaler`, `IsolationForest`, stats PyTorch e limiares) do que foi rodado na coorte completa exclusivamente para exploração/fenotipagem descritiva, além de documentar o pareamento de `sepsis_cutoffs`.
2. **[MÉDIA] Omissões de hiperparâmetros, truncamento `72h`, 40 canais sequenciais, `95` features/F1 na Visão B e seleção `A → B`**
   - *Correção aplicada:* Adicionado resumo completo de hiperparâmetros no MD e HTML, detalhamento exato dos `40` canais sequenciais (`25` variáveis `ffill` + `ICULOS` + `14` máscaras), truncamento de treino em `DL_MAX_LEN=72` com `pos_weight<=15`, `95` features + calibração por `F1` na Visão B e justificativa das 5 famílias avaliadas no protocolo externo `A → B`.
3. **[MÉDIA] Glitches HTML (`$t' > t$`, `` `Label=1` ``, `th { cursor: pointer; }`) e imprecisões textuais no MD (Cluster 3 GMM e Δ AUROC externo)**
   - *Correção aplicada:* Substituídos `$t' > t$` e crases literais por HTML válido em `index.html`; implementada ordenação JS funcional nas colunas de todas as tabelas; incluído `Platelets_min` na descrição do Cluster 3 GMM; qualificada a comparação de `Δ AUROC` da `Causal_GRU` entre os modelos competitivos de alta acurácia.
4. **[BAIXA] Teto de `12,0h` no `Lead Time` e cores do eixo secundário da Figura 10**
   - *Correção aplicada:* Explicitado o teto `[-12h, +3h]` de `compute_median_lead_time` no MD e HTML, adicionada nota de cores (`HR` verde, `MAP` roxo) na legenda da Figura 10 e combinada a legenda `ax + ax2` no `build_notebook.py` para futuras execuções.
