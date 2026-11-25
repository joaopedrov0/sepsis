"""Builds the Google Colab notebook `investigacao_sepse_physionet2019.ipynb`."""
from __future__ import annotations

import json
from pathlib import Path


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": lines,
    }


def code_cell(code: str) -> dict:
    lines = [line + "\n" for line in code.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    md_cell(
        """# Investigação Profunda sobre Sepse — PhysioNet / CinC Challenge 2019 (Sets A & B)

Este notebook executa uma investigação completa e auditável de **mineração de dados clínicos** sobre o diagnóstico precoce da **sepse** em Unidade de Terapia Intensiva (UTI).

---

### 1. Descrição Detalhada do Dataset Utilizado
* **Fonte oficial:** *PhysioNet / Computing in Cardiology Challenge 2019 — Early Prediction of Sepsis from Clinical Data* (v1.0.0), hospedado em acesso aberto no bucket AWS Open Data (`s3://physionet-open/challenge-2019/1.0.0/`).
* **População e Escala:** **40.336 pacientes adultos de UTI** (~1,55 milhão de registros horários) oriundos de dois sistemas hospitalares distintos dos EUA:
  * **Hospital A (`training_setA`):** 20.336 internações.
  * **Hospital B (`training_setB`):** 20.000 internações.
* **Definição Clínica do Alvo (`SepsisLabel`):** Critério internacional **Sepsis-3** (suspeita de infecção + elevação $\\ge 2$ pontos no escore SOFA). No conjunto oficial do desafio, `SepsisLabel = 1` é marcado **6 horas antes** do início clínico reconhecido ($t_{\\text{sepsis}} - 6\\text{h}$) e permanece `1` nas horas seguintes.
* **Variáveis (40 atributos horários):**
  * **8 sinais vitais:** `HR`, `O2Sat`, `Temp`, `SBP`, `MAP`, `DBP`, `Resp`, `EtCO2`.
  * **26 exames laboratoriais:** `Lactate`, `WBC`, `Creatinine`, `Platelets`, `Bilirubin_total`, `Bilirubin_direct`, `BUN`, `Glucose`, `pH`, `FiO2`, `PaCO2`, `SaO2`, `BaseExcess`, `HCO3`, `AST`, `Alkalinephos`, `Calcium`, `Chloride`, `Magnesium`, `Phosphate`, `Potassium`, `TroponinI`, `Hct`, `Hgb`, `PTT`, `Fibrinogen`.
  * **6 variáveis demográficas/administrativas:** `Age`, `Gender`, `Unit1` (MICU), `Unit2` (SICU), `HospAdmTime`, `ICULOS` (horas desde admissão na UTI).
* **Desafios Intrínsecos:** Forte desbalanceamento (~7,3% dos pacientes e ~1,5% das horas são positivas) e alta taxa de valores ausentes (*missingness* realista de UTI), que também carrega sinal clínico (*informative missingness*: médicos solicitam mais exames como Lactato quando suspeitam de deterioração).

### 2. Estratégia de Separação dos Dados e Blindagem Anti-Vazamento (*Anti-Leakage*)
* **Split Interno (A + B combinados):** Divisão estritamente **por `Patient_ID`** (`StratifiedShuffleSplit` estratificado por `Hospital × ever_sepsis`): **75% Treino / 10% Validação / 15% Teste**. Nenhum paciente aparece em mais de um subconjunto.
* **Split Externo Inter-Hospitalar (*Domain Shift*):** Treino (85% do **Hospital A**) e Validação (15% do **Hospital A**) → Teste *zero-shot* em 100% dos pacientes do **Hospital B**.
* **Causalidade Estrita:** Toda imputação (*forward-fill* `ffill`), contagem cumulativa de exames, tempo desde a última medição, janelas móveis (6h e 12h) e deltas (1h e 6h) olham **exclusivamente para $t' \\le t$**. Na **modelagem preditiva e detecção de anomalias**, medianas, médias/desvios (`StandardScaler`), `SimpleImputer`, `IsolationForest` e otimização de limiares são ajustados **apenas no conjunto de treino/validação**. Já as análises **descritivas/exploratórias** (`PCA`, `UMAP`, `K-Means`/`GMM` sobre os casos sépticos e `FP-Growth`) operam sobre a coorte completa apenas para visualização e fenotipagem, sem alimentar os modelos supervisionados.
* **Tabela por Paciente (`df_patient`) sem viés de permanência:** Para sépticos, extrai-se a janela de 12h imediatamente anterior à primeira marcação `SepsisLabel=1`; para não-sépticos, sorteia-se uma hora de corte pareada à distribuição empírica dos tempos pré-sépticos (limitada à permanência real), e `Cutoff_ICULOS` é explicitamente excluída das features preditivas.

### 3. Técnicas de Mineração de Dados e Métricas de Validação
* **Mineração Descritiva (Pilar 2):** `PCA`, `UMAP` (com fallback automático para `t-SNE`), Fenotipagem Clínica (`K-Means` selecionado por *Silhouette Score* e `GMM` por *BIC`), Regras de Associação (`FP-Growth` avaliado por *Support*, *Confidence*, *Lift* e *Conviction*) e Detecção de Anomalias (`Isolation Forest`).
* **Mineração Preditiva Tabular e Baselines Clínicos:** `qSOFA_Proxy` (sem Escala de Glasgow, ausente no dataset), `SIRS_Score`, `Logistic Regression`, `Decision Tree (CART)`, `Random Forest`, `LightGBM`, `XGBoost`, `CatBoost` e `Tabular MLP (PyTorch)`.
* **Deep Learning Sequencial Causal (Pilar 4):** `Causal GRU (PyTorch)` e `Causal TCN Dilatada (PyTorch)` treinadas com **Focal Loss mascarada** e inferência causal em todas as horas reais dos pacientes de teste.
* **Métricas de Validação:** **PhysioNet 2019 Normalized Utility Score** (métrica clínica oficial: recompensa detecção entre $-12\\text{h}$ e $+3\\text{h}$ de $t_{\\text{sepsis}}$, pico $+1{,}0$ em $-6\\text{h}$, penaliza falsos alarmes em $-0{,}05$/h e atrasos/omissões em $-2{,}0$), **AUPRC** (métrica principal sob desbalanceamento), **AUROC**, **Lead Time Mediano (h)**, **Taxa de Detecção por Paciente (%)**, **F1**, **Recall**, **Especificidade**, **Precisão** e **Brier Score**, além de explicabilidade **SHAP**.

> **Como executar no Google Colab:**
> 1. (Recomendado) Ative uma GPU em **Ambiente de execução → Alterar tipo de ambiente de execução → GPU (T4 / L4)** (também funciona em CPU, porém o treinamento de MLP/GRU/TCN é muito mais rápido com GPU).
> 2. Clique em **Ambiente de execução → Executar tudo**.
> 3. Ao final, o arquivo **`resultados_sepse_colab.zip`** será baixado automaticamente (ou ficará disponível no painel de arquivos à esquerda)."""
    ),
    md_cell("## 1. Configuração, Instalação Segura de Dependências e Ambiente"),
    code_cell(
        """import gc
import importlib.util
import json
import os
import platform
import random
import subprocess
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuração global (SMOKE_TEST pode ser ativado via variável de ambiente)
# ---------------------------------------------------------------------------
SMOKE_TEST = os.environ.get("SEPSE_SMOKE_TEST", "0") == "1"

CONFIG = {
    "SMOKE_TEST": SMOKE_TEST,
    "SEED": 42,
    "DATA_DIR": Path("./data_physionet2019"),
    "OUTPUT_DIR": Path("./outputs_sepse"),
    "FIG_DIR": Path("./outputs_sepse/figures"),
    "MAX_PATIENTS_PER_HOSPITAL": 300 if SMOKE_TEST else None,
    "DL_MAX_LEN": 72,
    "DL_EPOCHS": 3 if SMOKE_TEST else 15,
    "DL_BATCH_SIZE": 64 if SMOKE_TEST else 128,
    "RF_MAX_SAMPLES": 8000 if SMOKE_TEST else 200_000,
    "SHAP_SAMPLE_SIZE": 300 if SMOKE_TEST else 5000,
    "UMAP_SAMPLE_SIZE": 350 if SMOKE_TEST else 8000,
    "N_WORKERS_DOWNLOAD": 16 if SMOKE_TEST else 32,
}

CONFIG["DATA_DIR"].mkdir(parents=True, exist_ok=True)
CONFIG["OUTPUT_DIR"].mkdir(parents=True, exist_ok=True)
CONFIG["FIG_DIR"].mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Instalação segura apenas de pacotes ausentes (não toca numpy/pandas/torch)
# ---------------------------------------------------------------------------
OPTIONAL_PACKAGES = [
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
    ("catboost", "catboost"),
    ("shap", "shap"),
    ("mlxtend", "mlxtend"),
    ("umap", "umap-learn"),
    ("seaborn", "seaborn"),
    ("pyarrow", "pyarrow"),
    ("tqdm", "tqdm"),
    ("requests", "requests"),
]

missing_pip = [
    pip_name
    for mod_name, pip_name in OPTIONAL_PACKAGES
    if importlib.util.find_spec(mod_name) is None
]

if missing_pip and os.environ.get("SEPSE_SKIP_PIP", "0") != "1":
    print(f"Instalando pacotes ausentes: {missing_pip}")
    for pkg in missing_pip:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])
        except Exception as exc:
            print(f"[AVISO] Falha ao instalar {pkg}: {exc}. O pipeline fará fallback se necessário.")

import matplotlib
if "google.colab" not in sys.modules and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", context="notebook")
except Exception:
    sns = None

HAS_LGB = importlib.util.find_spec("lightgbm") is not None
HAS_XGB = importlib.util.find_spec("xgboost") is not None
HAS_CAT = importlib.util.find_spec("catboost") is not None
HAS_SHAP = importlib.util.find_spec("shap") is not None
HAS_MLXTEND = importlib.util.find_spec("mlxtend") is not None
HAS_UMAP = importlib.util.find_spec("umap") is not None

# Sementes globais
SEED = CONFIG["SEED"]
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

USE_GPU = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_GPU else "cpu")

env_info = {
    "python": sys.version.split()[0],
    "platform": platform.platform(),
    "in_colab": "google.colab" in sys.modules,
    "smoke_test": SMOKE_TEST,
    "use_gpu": USE_GPU,
    "gpu_name": torch.cuda.get_device_name(0) if USE_GPU else "CPU",
    "cpu_count": os.cpu_count(),
    "packages": {
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "lightgbm": HAS_LGB,
        "xgboost": HAS_XGB,
        "catboost": HAS_CAT,
        "shap": HAS_SHAP,
        "mlxtend": HAS_MLXTEND,
        "umap": HAS_UMAP,
    },
}

with open(CONFIG["OUTPUT_DIR"] / "environment_info.json", "w", encoding="utf-8") as f:
    json.dump(env_info, f, indent=2, ensure_ascii=False)

print("=== Ambiente Configurado ===")
print(json.dumps(env_info, indent=2, ensure_ascii=False))"""
    ),
    md_cell(
        """## 2. Download Resiliente e Carga Otimizada (`float32`) do PhysioNet Challenge 2019

Os dados oficiais de treinamento estão hospedados abertamente no bucket **AWS Open Data** da PhysioNet (`physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training/`) em dois sistemas hospitalares distintos:
- **`training_setA`**: 20.336 pacientes de UTI
- **`training_setB`**: 20.000 pacientes de UTI

Cada arquivo `.psv` representa um paciente hora a hora com 40 variáveis clínicas + `SepsisLabel`. Para máxima velocidade no Colab sem saturar o disco nem a RAM, fazemos a listagem via S3 REST API v2, download paralelo em memória (`ThreadPoolExecutor`) e conversão imediata para `float32` + cache em Parquet."""
    ),
    code_cell(
        """import io
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    HAS_REQUESTS = True
except Exception:
    HAS_REQUESTS = False

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable, **kwargs):
        return iterable

VITAL_COLS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LAB_COLS = [
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC",
    "Fibrinogen", "Platelets",
]
DEMO_COLS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
FEATURE_COLS_RAW = VITAL_COLS + LAB_COLS + DEMO_COLS
TARGET_COL = "SepsisLabel"

S3_BASE = "https://physionet-open.s3.amazonaws.com"
PHYSIONET_FILES_BASE = "https://physionet.org/files/challenge-2019/1.0.0"


def _make_http_session():
    if not HAS_REQUESTS:
        return None
    session = requests.Session()
    retries = Retry(total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504])
    adapter = HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def _list_s3_psv_keys(prefix: str, max_keys_limit: int | None = None) -> list[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys: list[str] = []
    continuation = None
    while True:
        url = f"{S3_BASE}/?list-type=2&prefix={prefix}&max-keys=1000"
        if continuation:
            url += f"&continuation-token={urllib.request.quote(continuation, safe='')}"
        with urllib.request.urlopen(url, timeout=30) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for content in root.findall("s3:Contents", ns):
            k = content.find("s3:Key", ns).text
            if k and k.endswith(".psv"):
                keys.append(k)
                if max_keys_limit is not None and len(keys) >= max_keys_limit:
                    return keys
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=ns)
        if is_trunc.lower() != "true":
            break
        continuation = root.findtext("s3:NextContinuationToken", default="", namespaces=ns)
        if not continuation:
            break
    return keys


def _parse_psv_bytes(raw_bytes: bytes, patient_id: int, hospital_id: int) -> pd.DataFrame:
    df_p = pd.read_csv(io.BytesIO(raw_bytes), sep="|")
    for c in FEATURE_COLS_RAW:
        if c not in df_p.columns:
            df_p[c] = np.nan
        df_p[c] = df_p[c].astype(np.float32)
    df_p[TARGET_COL] = df_p[TARGET_COL].astype(np.int8)
    iculos_fallback = pd.Series(np.arange(1, len(df_p) + 1), index=df_p.index)
    df_p["ICULOS"] = df_p["ICULOS"].fillna(iculos_fallback).astype(np.int16)
    df_p["Patient_ID"] = np.int32(patient_id)
    df_p["Hospital"] = np.int8(hospital_id)
    return df_p[["Patient_ID", "Hospital"] + FEATURE_COLS_RAW + [TARGET_COL]]


def _fetch_one_key(key: str, patient_id: int, hospital_id: int, session=None) -> pd.DataFrame:
    urls = [f"{S3_BASE}/{key}", f"{PHYSIONET_FILES_BASE}/{key.split('challenge-2019/1.0.0/')[-1]}"]
    last_err = None
    raw_bytes = None
    for url in urls:
        for attempt in range(3):
            try:
                if session is not None:
                    r = session.get(url, timeout=20)
                    r.raise_for_status()
                    raw_bytes = r.content
                else:
                    with urllib.request.urlopen(url, timeout=20) as resp:
                        raw_bytes = resp.read()
                break
            except Exception as exc:
                last_err = exc
                time.sleep(0.2 * (attempt + 1))
        if raw_bytes is not None:
            break
    if raw_bytes is None:
        raise RuntimeError(f"Falha ao baixar {key}: {last_err}")
    return _parse_psv_bytes(raw_bytes, patient_id, hospital_id)


def load_physionet2019() -> pd.DataFrame:
    local_sample_dir = os.environ.get("SEPSE_LOCAL_SAMPLE_DIR")
    if local_sample_dir:
        sample_root = Path(local_sample_dir)
        frames = []
        pid_counter = 1
        for hosp_id, sub in [(0, "training_setA"), (1, "training_setB")]:
            files = sorted((sample_root / sub).glob("*.psv"))
            if CONFIG["MAX_PATIENTS_PER_HOSPITAL"]:
                files = files[: CONFIG["MAX_PATIENTS_PER_HOSPITAL"]]
            for fp in files:
                frames.append(_parse_psv_bytes(fp.read_bytes(), pid_counter, hosp_id))
                pid_counter += 1
        df_all = pd.concat(frames, ignore_index=True)
        df_all.sort_values(["Patient_ID", "ICULOS"], inplace=True)
        df_all.reset_index(drop=True, inplace=True)
        return df_all

    cache_name = "physionet2019_smoke.parquet" if SMOKE_TEST else "physionet2019_raw.parquet"
    cache_path = CONFIG["DATA_DIR"] / cache_name
    if cache_path.exists():
        print(f"Carregando cache Parquet local: {cache_path}")
        return pd.read_parquet(cache_path)

    session = _make_http_session()
    all_frames = []
    pid_offset = 1
    limit = CONFIG["MAX_PATIENTS_PER_HOSPITAL"]

    for hosp_id, folder in [(0, "training_setA"), (1, "training_setB")]:
        prefix = f"challenge-2019/1.0.0/training/{folder}/"
        print(f"Listando arquivos de {folder} no bucket público AWS S3...")
        keys = _list_s3_psv_keys(prefix, max_keys_limit=limit)
        print(f"  -> {len(keys):,} pacientes encontrados em {folder}. Baixando em paralelo...")

        hosp_frames = [None] * len(keys)
        with ThreadPoolExecutor(max_workers=CONFIG["N_WORKERS_DOWNLOAD"]) as pool:
            futures = {
                pool.submit(_fetch_one_key, key, pid_offset + i, hosp_id, session): i
                for i, key in enumerate(keys)
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc=folder):
                idx = futures[fut]
                hosp_frames[idx] = fut.result()

        pid_offset += len(keys)
        all_frames.extend(hosp_frames)
        del hosp_frames
        gc.collect()

    df_all = pd.concat(all_frames, ignore_index=True)
    del all_frames
    gc.collect()

    df_all.sort_values(["Patient_ID", "ICULOS"], inplace=True)
    df_all.reset_index(drop=True, inplace=True)

    try:
        df_all.to_parquet(cache_path, index=False)
        print(f"Cache Parquet salvo em {cache_path}")
    except Exception as exc:
        print(f"[AVISO] Não foi possível salvar cache Parquet: {exc}")

    return df_all


t0 = time.time()
df_raw = load_physionet2019()
print(
    f"Dataset carregado em {time.time() - t0:.1f}s | "
    f"Linhas: {len(df_raw):,} | Pacientes: {df_raw['Patient_ID'].nunique():,} | "
    f"RAM DataFrame: {df_raw.memory_usage(deep=True).sum() / 1e6:.1f} MB"
)"""
    ),
    md_cell("## 3. Análise Exploratória (EDA), Auditoria de *Informative Missingness* e Trajetórias Pré-Sepse"),
    code_cell(
        """# ---------------------------------------------------------------------------
# Estatísticas descritivas gerais e por hospital
# ---------------------------------------------------------------------------
patient_meta = (
    df_raw.groupby("Patient_ID", sort=False)
    .agg(
        Hospital=("Hospital", "first"),
        ever_sepsis=(TARGET_COL, "max"),
        icu_hours=("ICULOS", "max"),
        n_rows=(TARGET_COL, "size"),
    )
    .reset_index()
)

# Hora da primeira marcação SepsisLabel == 1 (6h antes de t_sepsis clínico)
sepsis_first_hour = (
    df_raw[df_raw[TARGET_COL] == 1]
    .groupby("Patient_ID")["ICULOS"]
    .min()
    .rename("first_label_hour")
)
patient_meta = patient_meta.merge(sepsis_first_hour, on="Patient_ID", how="left")


def _summarize_subset(meta_sub: pd.DataFrame, df_sub: pd.DataFrame) -> dict:
    sepsis_hours = meta_sub["first_label_hour"].dropna()
    return {
        "n_patients": int(len(meta_sub)),
        "n_sepsis_patients": int(meta_sub["ever_sepsis"].sum()),
        "patient_sepsis_pct": round(float(meta_sub["ever_sepsis"].mean() * 100.0), 3),
        "n_rows": int(len(df_sub)),
        "n_sepsis_rows": int(df_sub[TARGET_COL].sum()),
        "hourly_sepsis_pct": round(float(df_sub[TARGET_COL].mean() * 100.0), 3),
        "median_icu_hours": float(meta_sub["icu_hours"].median()),
        "iqr_icu_hours": [float(meta_sub["icu_hours"].quantile(0.25)), float(meta_sub["icu_hours"].quantile(0.75))],
        "median_first_label_hour": float(sepsis_hours.median()) if len(sepsis_hours) else None,
        "median_clinical_onset_hour": float(sepsis_hours.median() + 6.0) if len(sepsis_hours) else None,
    }


eda_summary = {
    "overall": _summarize_subset(patient_meta, df_raw),
    "hospital_A": _summarize_subset(
        patient_meta[patient_meta["Hospital"] == 0], df_raw[df_raw["Hospital"] == 0]
    ),
    "hospital_B": _summarize_subset(
        patient_meta[patient_meta["Hospital"] == 1], df_raw[df_raw["Hospital"] == 1]
    ),
}
with open(CONFIG["OUTPUT_DIR"] / "eda_summary.json", "w", encoding="utf-8") as f:
    json.dump(eda_summary, f, indent=2, ensure_ascii=False)

print("=== Resumo EDA ===")
print(json.dumps(eda_summary, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------------------
# Auditoria de Valores Ausentes (Informative Missingness)
# ---------------------------------------------------------------------------
septic_pids_set = set(patient_meta.loc[patient_meta["ever_sepsis"] == 1, "Patient_ID"])
is_septic_patient_row = df_raw["Patient_ID"].isin(septic_pids_set)

miss_overall = df_raw[FEATURE_COLS_RAW].isna().mean() * 100.0
miss_sepsis = df_raw.loc[is_septic_patient_row, FEATURE_COLS_RAW].isna().mean() * 100.0
miss_nonsepsis = df_raw.loc[~is_septic_patient_row, FEATURE_COLS_RAW].isna().mean() * 100.0

missing_df = pd.DataFrame(
    {
        "feature": FEATURE_COLS_RAW,
        "missing_overall_pct": miss_overall.values.round(2),
        "missing_sepsis_pct": miss_sepsis.values.round(2),
        "missing_nonsepsis_pct": miss_nonsepsis.values.round(2),
        "diff_nonsepsis_minus_sepsis": (miss_nonsepsis - miss_sepsis).values.round(2),
    }
).sort_values("missing_overall_pct", ascending=False)
missing_df.to_csv(CONFIG["OUTPUT_DIR"] / "missingness_audit.csv", index=False)

# Figura 01: Prevalência e permanência em UTI
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
hosp_df = pd.DataFrame(
    {
        "Hospital": ["Hospital A", "Hospital B", "Total"],
        "Pacientes (%)": [
            eda_summary["hospital_A"]["patient_sepsis_pct"],
            eda_summary["hospital_B"]["patient_sepsis_pct"],
            eda_summary["overall"]["patient_sepsis_pct"],
        ],
        "Horas (%)": [
            eda_summary["hospital_A"]["hourly_sepsis_pct"],
            eda_summary["hospital_B"]["hourly_sepsis_pct"],
            eda_summary["overall"]["hourly_sepsis_pct"],
        ],
    }
)
x_pos = np.arange(len(hosp_df))
axes[0].bar(x_pos - 0.18, hosp_df["Pacientes (%)"], width=0.35, label="Por Paciente", color="#1f77b4")
axes[0].bar(x_pos + 0.18, hosp_df["Horas (%)"], width=0.35, label="Por Hora (Linha)", color="#d62728")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(hosp_df["Hospital"])
axes[0].set_ylabel("Prevalência de Sepse (%)")
axes[0].set_title("Desbalanceamento: Paciente vs. Hora")
axes[0].legend()

los_sep = patient_meta.loc[patient_meta["ever_sepsis"] == 1, "icu_hours"].clip(upper=250)
los_non = patient_meta.loc[patient_meta["ever_sepsis"] == 0, "icu_hours"].clip(upper=250)
axes[1].hist(los_non, bins=30, density=True, alpha=0.55, label="Não-Sepse", color="#4c72b0")
axes[1].hist(los_sep, bins=30, density=True, alpha=0.55, label="Sepse", color="#dd8452")
axes[1].set_xlabel("Tempo de UTI (horas, truncado em 250h)")
axes[1].set_ylabel("Densidade")
axes[1].set_title("Distribuição de Permanência na UTI")
axes[1].legend()

onset_hrs = (patient_meta["first_label_hour"].dropna() + 6.0).clip(upper=250)
axes[2].hist(onset_hrs, bins=30, color="#c44e52", alpha=0.85)
axes[2].axvline(onset_hrs.median(), color="black", linestyle="--", label=f"Mediana: {onset_hrs.median():.0f}h")
axes[2].set_xlabel("Hora Clínica Estimada de Sepse (t_sepsis)")
axes[2].set_ylabel("Pacientes")
axes[2].set_title("Momento de Início Clínico da Sepse")
axes[2].legend()

plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "01_eda_prevalence_los.png", dpi=150)
plt.close()

# Figura 02: Informative Missingness
top_diff = missing_df.sort_values("diff_nonsepsis_minus_sepsis", ascending=False).head(15)
fig, ax = plt.subplots(figsize=(10, 6))
y_idx = np.arange(len(top_diff))
ax.barh(y_idx - 0.18, top_diff["missing_nonsepsis_pct"], height=0.35, label="Sem Sepse", color="#5b8db8")
ax.barh(y_idx + 0.18, top_diff["missing_sepsis_pct"], height=0.35, label="Desenvolveu Sepse", color="#e06d53")
ax.set_yticks(y_idx)
ax.set_yticklabels(top_diff["feature"])
ax.invert_yaxis()
ax.set_xlabel("% de Valores Ausentes")
ax.set_title("Informative Missingness: Menos Exames Faltantes em Pacientes com Sepse")
ax.legend()
plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "02_missingness_informative.png", dpi=150)
plt.close()

# Figura 03: Trajetória fisiológica média antes do início clínico (t_sepsis)
septic_df = df_raw[is_septic_patient_row].merge(
    patient_meta[["Patient_ID", "first_label_hour"]], on="Patient_ID", how="left"
)
# t_rel = 0 corresponde ao início clínico estimado (first_label_hour + 6)
septic_df["t_rel"] = septic_df["ICULOS"] - (septic_df["first_label_hour"] + 6.0)
traj_win = septic_df[(septic_df["t_rel"] >= -24) & (septic_df["t_rel"] <= 6)].copy()

plot_vars = [
    ("HR", "Freq. Cardíaca (bpm)"),
    ("MAP", "PAM (mmHg)"),
    ("Resp", "Freq. Respiratória (irpm)"),
    ("Temp", "Temperatura (°C)"),
    ("Lactate", "Lactato (mmol/L)"),
    ("WBC", "Leucócitos (10^9/L)"),
]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, (col, title) in zip(axes.ravel(), plot_vars):
    grp = traj_win.groupby("t_rel")[col].agg(["mean", "sem", "count"]).reset_index()
    grp = grp[grp["count"] >= 5]
    if len(grp) > 0:
        ci = 1.96 * grp["sem"].fillna(0)
        ax.plot(grp["t_rel"], grp["mean"], color="#b03a2e", linewidth=2)
        ax.fill_between(grp["t_rel"], grp["mean"] - ci, grp["mean"] + ci, color="#b03a2e", alpha=0.2)
    ax.axvline(-6, color="#2471a3", linestyle="--", linewidth=1.2, label="Alvo -6h (SepsisLabel=1)")
    ax.axvline(0, color="black", linestyle=":", linewidth=1.4, label="Início Clínico (t=0)")
    ax.set_title(title)
    ax.set_xlabel("Horas relativas ao início clínico (t_sepsis)")
    ax.legend(fontsize=8)

plt.suptitle("Trajetória Fisiológica Média (± IC 95%) nas 24h Anteriores à Sepse", fontsize=13)
plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "03_vitals_trajectory_before_sepsis.png", dpi=150)
plt.close()

del septic_df, traj_win
gc.collect()
print("EDA concluída e gráficos salvos em", CONFIG["FIG_DIR"])"""
    ),
    md_cell(
        """## 4. Splits Anti-Vazamento (por Paciente) e Engenharia de Atributos Estritamente Causal

Regras metodológicas aplicadas nesta etapa:
1. **Divisão estritamente por `Patient_ID`**: nenhum paciente aparece simultaneamente em treino, validação e teste.
2. **Causalidade estrita**: *forward-fill* apenas para frente no tempo (`ffill`), janelas móveis à esquerda (6h e 12h), diferenças causais (`1h`, `6h`), e tempos/contagens cumulativas desde a última coleta laboratorial. **Nunca** usamos *backward-fill* ou normalização global antes do split.
3. **Tabela agregada por paciente (`df_patient`) sem viés de tempo de internação**: para não-sépticos, sorteamos uma hora de corte pareada com a distribuição empírica dos cortes sépticos (limitada à permanência real do paciente) e extraímos a janela de 12h anterior."""
    ),
    code_cell(
        """from sklearn.model_selection import StratifiedShuffleSplit

# ---------------------------------------------------------------------------
# 1. Splits por Paciente (Interno A+B e Externo A -> B)
# ---------------------------------------------------------------------------
strat_key = patient_meta["Hospital"].astype(int) * 2 + patient_meta["ever_sepsis"].astype(int)

sss_test = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
trainval_idx, test_idx = next(sss_test.split(patient_meta, strat_key))

meta_tv = patient_meta.iloc[trainval_idx].reset_index(drop=True)
strat_tv = meta_tv["Hospital"].astype(int) * 2 + meta_tv["ever_sepsis"].astype(int)
sss_val = StratifiedShuffleSplit(n_splits=1, test_size=0.10 / 0.85, random_state=SEED)
tr_sub_idx, va_sub_idx = next(sss_val.split(meta_tv, strat_tv))

train_pids = set(meta_tv.iloc[tr_sub_idx]["Patient_ID"].tolist())
val_pids = set(meta_tv.iloc[va_sub_idx]["Patient_ID"].tolist())
test_pids = set(patient_meta.iloc[test_idx]["Patient_ID"].tolist())

assert train_pids.isdisjoint(val_pids)
assert train_pids.isdisjoint(test_pids)
assert val_pids.isdisjoint(test_pids)

# Split Externo Inter-Hospitalar (Treino/Val no Hospital A -> Teste zero-shot no Hospital B)
meta_A = patient_meta[patient_meta["Hospital"] == 0].reset_index(drop=True)
sss_ext = StratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
ext_tr_idx, ext_va_idx = next(sss_ext.split(meta_A, meta_A["ever_sepsis"]))
ext_train_pids = set(meta_A.iloc[ext_tr_idx]["Patient_ID"].tolist())
ext_val_pids = set(meta_A.iloc[ext_va_idx]["Patient_ID"].tolist())
ext_test_pids = set(patient_meta.loc[patient_meta["Hospital"] == 1, "Patient_ID"].tolist())

print(
    f"Split Interno (Pacientes) -> Treino: {len(train_pids):,} | Val: {len(val_pids):,} | Teste: {len(test_pids):,}"
)
print(
    f"Split Externo (A -> B)    -> Treino A: {len(ext_train_pids):,} | Val A: {len(ext_val_pids):,} | Teste B: {len(ext_test_pids):,}"
)

# ---------------------------------------------------------------------------
# 2. Engenharia de Atributos Estritamente Causal (Vetorizada em float32)
# ---------------------------------------------------------------------------
t_fe = time.time()
df_fe = df_raw[["Patient_ID", "Hospital", "ICULOS", TARGET_COL]].copy()

# Preserva colunas brutas selecionadas (para GBDTs aproveitarem NaNs nativos)
for col in FEATURE_COLS_RAW:
    df_fe[f"raw_{col}"] = df_raw[col].astype(np.float32)

# Forward-fill causal estritamente dentro de cada paciente
clinical_no_los = [c for c in FEATURE_COLS_RAW if c != "ICULOS"]
df_ff = df_raw.groupby("Patient_ID", sort=False)[clinical_no_los].ffill().astype(np.float32)
for col in clinical_no_los:
    df_fe[col] = df_ff[col]

# Informative Missingness causal: contagem cumulativa e tempo desde última observação
OBS_COUNT_COLS = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total", "pH", "BUN", "Glucose"]
total_labs = np.zeros(len(df_raw), dtype=np.float32)
pid_series = df_raw["Patient_ID"]
iculos_f = df_raw["ICULOS"].astype(np.float32)

for col in OBS_COUNT_COLS:
    is_obs = df_raw[col].notna().astype(np.float32)
    df_fe[f"obs_count_{col}"] = is_obs.groupby(pid_series, sort=False).cumsum().astype(np.float32)
    total_labs += df_fe[f"obs_count_{col}"].to_numpy()
df_fe["total_labs_measured"] = total_labs

TIME_SINCE_COLS = ["Lactate", "WBC", "Temp", "HR", "MAP"]
for col in TIME_SINCE_COLS:
    last_obs_hr = iculos_f.where(df_raw[col].notna()).groupby(pid_series, sort=False).ffill()
    tsl = (iculos_f - last_obs_hr).fillna(-1.0).astype(np.float32)
    df_fe[f"tsl_{col}"] = tsl

# Janelas móveis causais (6h e 12h) e deltas temporais (1h e 6h) sobre sinais vitais
ROLL_VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
grp_ff = df_ff.groupby(pid_series, sort=False)

for w in (6, 12):
    r_mean = grp_ff[ROLL_VITALS].rolling(w, min_periods=1).mean().reset_index(level=0, drop=True)
    r_min = grp_ff[ROLL_VITALS].rolling(w, min_periods=1).min().reset_index(level=0, drop=True)
    r_max = grp_ff[ROLL_VITALS].rolling(w, min_periods=1).max().reset_index(level=0, drop=True)
    r_std = grp_ff[ROLL_VITALS].rolling(w, min_periods=1).std().fillna(0.0).reset_index(level=0, drop=True)
    for col in ROLL_VITALS:
        df_fe[f"{col}_roll{w}_mean"] = r_mean[col].astype(np.float32)
        df_fe[f"{col}_roll{w}_min"] = r_min[col].astype(np.float32)
        df_fe[f"{col}_roll{w}_max"] = r_max[col].astype(np.float32)
        df_fe[f"{col}_roll{w}_std"] = r_std[col].astype(np.float32)

for lag in (1, 6):
    same_pid = pid_series == pid_series.shift(lag)
    shifted = df_ff[ROLL_VITALS].shift(lag)
    for col in ROLL_VITALS:
        delta = (df_ff[col] - shifted[col]).where(same_pid, 0.0).fillna(0.0).astype(np.float32)
        df_fe[f"{col}_delta{lag}h"] = delta

# Índices clínicos de domínio e escores médicos (qSOFA, SIRS, SOFA parcial)
hr_v = df_fe["HR"]
sbp_v = df_fe["SBP"].clip(lower=30.0, upper=300.0)
map_v = df_fe["MAP"].clip(lower=20.0, upper=250.0)
dbp_v = df_fe["DBP"]
resp_v = df_fe["Resp"]
temp_v = df_fe["Temp"]
wbc_v = df_fe["WBC"]

df_fe["ShockIndex"] = (hr_v / sbp_v).astype(np.float32)
df_fe["ModifiedShockIndex"] = (hr_v / map_v).astype(np.float32)
df_fe["PulsePressure"] = (sbp_v - dbp_v).astype(np.float32)
df_fe["BUN_Creatinine_Ratio"] = (df_fe["BUN"] / df_fe["Creatinine"].clip(lower=0.1, upper=30.0)).astype(np.float32)

# SIRS Score (0 a 4)
sirs_temp = ((temp_v > 38.0) | (temp_v < 36.0)).fillna(False).astype(np.int8)
sirs_hr = (hr_v > 90.0).fillna(False).astype(np.int8)
sirs_resp = ((resp_v > 20.0) | (df_fe["PaCO2"] < 32.0)).fillna(False).astype(np.int8)
sirs_wbc = ((wbc_v > 12.0) | (wbc_v < 4.0)).fillna(False).astype(np.int8)
df_fe["SIRS_Score"] = (sirs_temp + sirs_hr + sirs_resp + sirs_wbc).astype(np.float32)

# qSOFA Proxy (0 a 2; Glasgow Coma Scale não está disponível no PhysioNet 2019)
qsofa_resp = (resp_v >= 22.0).fillna(False).astype(np.int8)
qsofa_sbp = (df_fe["SBP"] <= 100.0).fillna(False).astype(np.int8)
df_fe["qSOFA_Proxy"] = (qsofa_resp + qsofa_sbp).astype(np.float32)

# SOFA Parcial Proxy (MAP, Plaquetas, Bilirrubina, Creatinina)
sofa_cv = np.where(df_fe["MAP"] < 70.0, 1.0, 0.0)
plt_v = df_fe["Platelets"]
sofa_coag = np.select([plt_v < 20, plt_v < 50, plt_v < 100, plt_v < 150], [4, 3, 2, 1], default=0)
bil_v = df_fe["Bilirubin_total"]
sofa_liv = np.select([bil_v >= 12.0, bil_v >= 6.0, bil_v >= 2.0, bil_v >= 1.2], [4, 3, 2, 1], default=0)
cre_v = df_fe["Creatinine"]
sofa_ren = np.select([cre_v >= 5.0, cre_v >= 3.5, cre_v >= 2.0, cre_v >= 1.2], [4, 3, 2, 1], default=0)
df_fe["SOFA_Proxy_Partial"] = (sofa_cv + sofa_coag + sofa_liv + sofa_ren).astype(np.float32)

# Lista final de features horárias
HOURLY_FEATURE_COLS = [c for c in df_fe.columns if c not in ("Patient_ID", "Hospital", TARGET_COL)]
CAUSAL_NO_RAW_COLS = [c for c in HOURLY_FEATURE_COLS if not c.startswith("raw_")]

del df_ff, grp_ff
gc.collect()
print(
    f"Engenharia causal concluída em {time.time() - t_fe:.1f}s | "
    f"Features totais: {len(HOURLY_FEATURE_COLS)} | Sem raw: {len(CAUSAL_NO_RAW_COLS)}"
)

# ---------------------------------------------------------------------------
# 3. Tabela Agregada por Paciente (Janela Pré-Sepse de 12h sem Leakage)
# ---------------------------------------------------------------------------
rng_cutoff = np.random.default_rng(SEED)
sepsis_cutoffs = patient_meta["first_label_hour"].dropna().to_numpy()
if len(sepsis_cutoffs) == 0:
    sepsis_cutoffs = np.array([12.0])

cutoff_map = {}
for row in patient_meta.itertuples(index=False):
    if row.ever_sepsis == 1 and pd.notna(row.first_label_hour):
        cutoff_map[row.Patient_ID] = float(row.first_label_hour)
    else:
        sampled = float(rng_cutoff.choice(sepsis_cutoffs))
        cutoff_map[row.Patient_ID] = min(sampled, float(row.icu_hours))

cutoff_series = df_fe["Patient_ID"].map(cutoff_map)
win_mask = (df_fe["ICULOS"] <= cutoff_series) & (df_fe["ICULOS"] > (cutoff_series - 12.0))
df_win12 = df_fe.loc[win_mask].copy()

PATIENT_KEY_VARS = [
    "HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp",
    "Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total",
    "BUN", "Glucose", "pH", "FiO2", "ShockIndex", "ModifiedShockIndex",
    "PulsePressure", "SIRS_Score", "qSOFA_Proxy", "SOFA_Proxy_Partial",
]
agg_dict = {
    "Hospital": ("Hospital", "first"),
    "ever_sepsis": (TARGET_COL, "max"),
    "Age": ("Age", "first"),
    "Gender": ("Gender", "first"),
    "Unit1": ("Unit1", "first"),
    "Unit2": ("Unit2", "first"),
    "Cutoff_ICULOS": ("ICULOS", "max"),
    "total_labs_measured": ("total_labs_measured", "max"),
    "obs_count_Lactate": ("obs_count_Lactate", "max"),
    "obs_count_WBC": ("obs_count_WBC", "max"),
}
for col in PATIENT_KEY_VARS:
    agg_dict[f"{col}_mean"] = (col, "mean")
    agg_dict[f"{col}_max"] = (col, "max")
    agg_dict[f"{col}_min"] = (col, "min")
    agg_dict[f"{col}_last"] = (col, "last")

df_patient = df_win12.groupby("Patient_ID", sort=False).agg(**agg_dict).reset_index()
# Alinha target ever_sepsis diretamente com patient_meta (garante 100% fidelidade)
df_patient["ever_sepsis"] = df_patient["Patient_ID"].map(
    patient_meta.set_index("Patient_ID")["ever_sepsis"]
).astype(np.int8)

PATIENT_FEATURE_COLS = [
    c for c in df_patient.columns if c not in ("Patient_ID", "Hospital", "ever_sepsis", "Cutoff_ICULOS")
]

del df_win12
gc.collect()
print(f"Tabela por paciente (janela pré-sepse 12h): {df_patient.shape}")"""
    ),
    md_cell(
        """## 5. Motor Oficial de Métricas Clínicas (PhysioNet 2019 Normalized Utility Score, Lead Time e Calibração)

A função de utilidade do PhysioNet 2019 recompensa predições precoces entre **12h antes e 3h depois** do início clínico $t_{\\text{sepsis}}$ (pico $+1{,}0$ exatamente **6h antes**), penaliza alarmes falsos em $-0{,}05$/hora e penaliza casos perdidos ou tardios em $-2{,}0$."""
    ),
    code_cell(
        """from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


def compute_prediction_utility_single(
    labels: np.ndarray,
    predictions: np.ndarray,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> float:
    # Implementação exata da função oficial de utilidade do PhysioNet Challenge 2019.
    n = len(labels)
    if np.any(labels):
        is_septic = True
        t_sepsis = int(np.argmax(labels)) - dt_optimal
    else:
        is_septic = False
        t_sepsis = 10**9

    m_1 = max_u_tp / float(dt_optimal - dt_early)
    b_1 = -m_1 * dt_early
    m_2 = -max_u_tp / float(dt_late - dt_optimal)
    b_2 = -m_2 * dt_late
    m_3 = min_u_fn / float(dt_late - dt_optimal)
    b_3 = -m_3 * dt_optimal

    t_arr = np.arange(n, dtype=np.float64)
    active = t_arr <= (t_sepsis + dt_late)
    t_diff = t_arr - t_sepsis

    if is_septic:
        u_tp = np.where(
            t_arr <= (t_sepsis + dt_optimal),
            np.maximum(m_1 * t_diff + b_1, u_fp),
            m_2 * t_diff + b_2,
        )
        u_fn = np.where(
            t_arr <= (t_sepsis + dt_optimal),
            0.0,
            m_3 * t_diff + b_3,
        )
        u_arr = np.where(active, np.where(predictions == 1, u_tp, u_fn), 0.0)
    else:
        u_arr = np.where(predictions == 1, u_fp, u_tn)

    return float(u_arr.sum())


def compute_physionet_utility(patient_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    pids = np.asarray(patient_ids)
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)

    changes = np.flatnonzero(pids[1:] != pids[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(pids)]))

    total_obs = 0.0
    total_best = 0.0
    total_inact = 0.0
    dt_early, dt_optimal, dt_late = -12, -6, 3

    for s, e in zip(starts, ends):
        lbl = yt[s:e]
        prd = yp[s:e]
        uo = compute_prediction_utility_single(lbl, prd)
        if np.any(lbl):
            t_sep = int(np.argmax(lbl)) - dt_optimal
            t_arr = np.arange(len(lbl), dtype=np.int64)
            best_prd = ((t_arr >= t_sep + dt_early) & (t_arr <= t_sep + dt_late)).astype(np.int8)
            ub = compute_prediction_utility_single(lbl, best_prd)
            ui = compute_prediction_utility_single(lbl, np.zeros_like(lbl))
        else:
            ub = 0.0
            ui = 0.0
        total_obs += uo
        total_best += ub
        total_inact += ui

    denom = total_best - total_inact
    if abs(denom) < 1e-12:
        return 0.0
    return float((total_obs - total_inact) / denom)


def compute_median_lead_time(patient_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    pids = np.asarray(patient_ids)
    yt = np.asarray(y_true, dtype=np.int8)
    yp = np.asarray(y_pred, dtype=np.int8)

    changes = np.flatnonzero(pids[1:] != pids[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(pids)]))

    lead_times = []
    detected = 0
    total_septic = 0
    for s, e in zip(starts, ends):
        lbl = yt[s:e]
        if not np.any(lbl):
            continue
        total_septic += 1
        t_sepsis = int(np.argmax(lbl)) + 6
        prd = yp[s:e]
        early_idx = max(0, t_sepsis - 12)
        late_idx = min(len(lbl) - 1, t_sepsis + 3)
        hits = np.flatnonzero(prd[early_idx : late_idx + 1] == 1)
        if len(hits) > 0:
            detected += 1
            first_alarm = early_idx + int(hits[0])
            lead_times.append(float(t_sepsis - first_alarm))

    det_rate = (detected / total_septic * 100.0) if total_septic > 0 else 0.0
    med_lt = float(np.median(lead_times)) if lead_times else 0.0
    return med_lt, float(det_rate)


# Auto-teste da função de Utility Score (Docstring oficial PhysioNet + Oráculo == 1.0 + Zeros == 0.0)
assert abs(
    compute_prediction_utility_single(np.array([0, 0, 0, 0, 1, 1]), np.array([0, 0, 1, 1, 1, 1]))
    - 3.388888888888889
) < 1e-9
_test_pids = np.array([1]*24 + [2]*24)
_test_y = np.array([0]*12 + [1]*12 + [0]*24)
_test_oracle = np.array([0]*6 + [1]*16 + [0]*2 + [0]*24)
_test_zeros = np.zeros(48, dtype=np.int8)
assert abs(compute_physionet_utility(_test_pids, _test_y, _test_oracle) - 1.0) < 1e-6
assert abs(compute_physionet_utility(_test_pids, _test_y, _test_zeros) - 0.0) < 1e-6
print("Auto-teste da Utility Score oficial PhysioNet 2019: PASSOU (Docstring=3.3889, Oracle=1.0, Zeros=0.0)")


def tune_threshold_for_utility(val_pids: np.ndarray, y_val: np.ndarray, p_val: np.ndarray) -> tuple[float, float]:
    # Busca grade densa focada nos quantis relevantes
    q_grid = np.unique(np.quantile(p_val, np.linspace(0.70, 0.995, 30)))
    lin_grid = np.linspace(0.05, 0.95, 19)
    candidates = np.unique(np.clip(np.concatenate([q_grid, lin_grid]), 1e-4, 0.999))

    best_thr = 0.5
    best_util = -1e9
    for thr in candidates:
        u = compute_physionet_utility(val_pids, y_val, (p_val >= thr).astype(np.int8))
        if u > best_util:
            best_util = u
            best_thr = float(thr)
    return best_thr, float(best_util)


def evaluate_hourly_model(
    name: str,
    test_pids_arr: np.ndarray,
    y_test: np.ndarray,
    p_test: np.ndarray,
    threshold: float,
    train_seconds: float,
) -> dict:
    p_clean = np.nan_to_num(np.asarray(p_test, dtype=np.float64), nan=0.0)
    p_clip = np.clip(p_clean, 0.0, 1.0)
    y_bin = (p_clip >= threshold).astype(np.int8)

    auroc = float(roc_auc_score(y_test, p_clip)) if len(np.unique(y_test)) > 1 else 0.0
    auprc = float(average_precision_score(y_test, p_clip)) if len(np.unique(y_test)) > 1 else 0.0
    brier = float(brier_score_loss(y_test, p_clip))
    utility = compute_physionet_utility(test_pids_arr, y_test, y_bin)
    lead_med, det_rate = compute_median_lead_time(test_pids_arr, y_test, y_bin)

    tn, fp, fn, tp = confusion_matrix(y_test, y_bin, labels=[0, 1]).ravel()
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    f1 = float(f1_score(y_test, y_bin, zero_division=0))

    return {
        "Model": name,
        "Utility_Score": round(utility, 4),
        "AUPRC": round(auprc, 4),
        "AUROC": round(auroc, 4),
        "F1": round(f1, 4),
        "Recall": round(recall, 4),
        "Specificity": round(spec, 4),
        "Precision": round(prec, 4),
        "Brier": round(brier, 4),
        "Median_Lead_Time_h": round(lead_med, 2),
        "Patient_Detection_Pct": round(det_rate, 2),
        "Threshold": round(float(threshold), 4),
        "Train_Seconds": round(float(train_seconds), 2),
    }"""
    ),
    md_cell(
        """## 6. Pilar 2 — Mineração Descritiva e Descoberta de Padrões Clínicos

Nesta etapa investigamos os dados de forma não supervisionada para responder:
1. **PCA & UMAP**: como se distribuem os pacientes com e sem sepse e qual a separação entre Hospital A e Hospital B?
2. **Fenotipagem Clínica (`K-Means` e `GMM`)**: quais subtipos clínicos emergem entre os pacientes que entram em sepse?
3. **Regras de Associação (`FP-Growth`)**: quais combinações simultâneas de sinais vitais e exames laboratoriais têm maior *Lift* e *Confidence* para entrada em sepse?
4. **Detecção de Anomalias (`Isolation Forest`)**: o estado pré-séptico se comporta como anomalia estatística em relação a pacientes estáveis?"""
    ),
    code_cell(
        """from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Preparação da matriz de pacientes (imputação + padronização fitadas apenas no treino)
pat_train_mask = df_patient["Patient_ID"].isin(train_pids).to_numpy()
pat_val_mask = df_patient["Patient_ID"].isin(val_pids).to_numpy()
pat_test_mask = df_patient["Patient_ID"].isin(test_pids).to_numpy()

pat_imputer = SimpleImputer(strategy="median")
pat_scaler = StandardScaler()

X_pat_tr_imp = pat_imputer.fit_transform(df_patient.loc[pat_train_mask, PATIENT_FEATURE_COLS])
X_pat_va_imp = pat_imputer.transform(df_patient.loc[pat_val_mask, PATIENT_FEATURE_COLS])
X_pat_te_imp = pat_imputer.transform(df_patient.loc[pat_test_mask, PATIENT_FEATURE_COLS])
X_pat_all_imp = pat_imputer.transform(df_patient[PATIENT_FEATURE_COLS])

X_pat_tr_sc = pat_scaler.fit_transform(X_pat_tr_imp)
X_pat_all_sc = pat_scaler.transform(X_pat_all_imp)

# ---------------------------------------------------------------------------
# 6.1 PCA + UMAP (fallback automático para t-SNE se necessário)
# ---------------------------------------------------------------------------
pca = PCA(n_components=10, random_state=SEED)
X_pca = pca.fit_transform(X_pat_all_sc)
pca_var_2d = float(pca.explained_variance_ratio_[:2].sum() * 100.0)

rng_umap = np.random.default_rng(SEED)
n_sub = min(CONFIG["UMAP_SAMPLE_SIZE"], len(df_patient))
# Amostra balanceando presença de sépticos
sep_idx_all = np.flatnonzero(df_patient["ever_sepsis"].to_numpy() == 1)
non_idx_all = np.flatnonzero(df_patient["ever_sepsis"].to_numpy() == 0)
n_sep_sub = min(len(sep_idx_all), n_sub // 3)
n_non_sub = min(len(non_idx_all), n_sub - n_sep_sub)
sub_idx = np.concatenate([
    rng_umap.choice(sep_idx_all, size=n_sep_sub, replace=False),
    rng_umap.choice(non_idx_all, size=n_non_sub, replace=False),
])

proj_method = "UMAP"
try:
    if HAS_UMAP:
        import umap
        reducer = umap.UMAP(n_components=2, n_neighbors=25, min_dist=0.2, random_state=SEED)
        emb_2d = reducer.fit_transform(X_pat_all_sc[sub_idx])
    else:
        raise ImportError("umap-learn indisponível")
except Exception as exc:
    proj_method = "t-SNE"
    print(f"[AVISO] UMAP fallback para t-SNE ({exc})")
    emb_2d = TSNE(n_components=2, perplexity=min(30, max(5, len(sub_idx) // 10)), random_state=SEED).fit_transform(
        X_pca[sub_idx]
    )

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
y_sub = df_patient["ever_sepsis"].iloc[sub_idx].to_numpy()
h_sub = df_patient["Hospital"].iloc[sub_idx].to_numpy()

axes[0].scatter(X_pca[sub_idx, 0], X_pca[sub_idx, 1], c=y_sub, cmap="coolwarm", alpha=0.5, s=12)
axes[0].set_title(f"PCA 2D (Var. explicada: {pca_var_2d:.1f}%) — Sepse")
axes[0].set_xlabel("PC1")
axes[0].set_ylabel("PC2")

axes[1].scatter(emb_2d[y_sub == 0, 0], emb_2d[y_sub == 0, 1], label="Não-Sepse", alpha=0.35, s=12, color="#3b75af")
axes[1].scatter(emb_2d[y_sub == 1, 0], emb_2d[y_sub == 1, 1], label="Pré-Sepse", alpha=0.65, s=16, color="#d93829")
axes[1].set_title(f"{proj_method} 2D — Separação Clínica")
axes[1].legend()

axes[2].scatter(emb_2d[h_sub == 0, 0], emb_2d[h_sub == 0, 1], label="Hospital A", alpha=0.4, s=12, color="#2ca02c")
axes[2].scatter(emb_2d[h_sub == 1, 0], emb_2d[h_sub == 1, 1], label="Hospital B", alpha=0.4, s=12, color="#9467bd")
axes[2].set_title(f"{proj_method} 2D — Domain Shift (Hospital A vs B)")
axes[2].legend()

plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "04_pca_umap_sepsis_and_hospitals.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 6.2 Fenotipagem Clínica de Pacientes Sépticos (K-Means + GMM)
# ---------------------------------------------------------------------------
PHENO_COLS = [
    "HR_mean", "MAP_mean", "Resp_mean", "Temp_mean", "O2Sat_mean",
    "Lactate_max", "WBC_max", "Creatinine_max", "Platelets_min",
    "Bilirubin_total_max", "Age", "ShockIndex_max", "SOFA_Proxy_Partial_max",
]
sep_df = df_patient[df_patient["ever_sepsis"] == 1].copy()
X_sep_sc = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(sep_df[PHENO_COLS]))

k_candidates = range(2, min(7, len(sep_df)))
best_k_km, best_sil, best_km_labels = 3, -1.0, None
best_k_gmm, best_bic, best_gmm_labels = 3, np.inf, None

for k in k_candidates:
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
    lbl_km = km.fit_predict(X_sep_sc)
    sil = silhouette_score(X_sep_sc, lbl_km)
    if sil > best_sil:
        best_sil, best_k_km, best_km_labels = float(sil), k, lbl_km

    gmm = GaussianMixture(n_components=k, covariance_type="diag", random_state=SEED)
    lbl_gmm = gmm.fit_predict(X_sep_sc)
    bic = gmm.bic(X_sep_sc)
    if bic < best_bic:
        best_bic, best_k_gmm, best_gmm_labels = float(bic), k, lbl_gmm

sep_df["Cluster_KMeans"] = best_km_labels
sep_df["Cluster_GMM"] = best_gmm_labels

km_profiles = sep_df.groupby("Cluster_KMeans")[PHENO_COLS].mean().round(3)
km_profiles["n_patients"] = sep_df.groupby("Cluster_KMeans").size()
km_profiles.to_csv(CONFIG["OUTPUT_DIR"] / "cluster_profiles_kmeans.csv")

gmm_profiles = sep_df.groupby("Cluster_GMM")[PHENO_COLS].mean().round(3)
gmm_profiles["n_patients"] = sep_df.groupby("Cluster_GMM").size()
gmm_profiles.to_csv(CONFIG["OUTPUT_DIR"] / "cluster_profiles_gmm.csv")

# Heatmap dos z-scores dos fenótipos K-Means
z_prof = (km_profiles[PHENO_COLS] - sep_df[PHENO_COLS].mean()) / (sep_df[PHENO_COLS].std() + 1e-6)
fig, ax = plt.subplots(figsize=(13, 4.5))
if sns is not None:
    sns.heatmap(z_prof, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
else:
    ax.imshow(z_prof.to_numpy(), aspect="auto", cmap="RdBu_r")
ax.set_title(f"Fenótipos Clínicos Pré-Sepse (K-Means k={best_k_km}, Silhouette={best_sil:.3f}) — Z-Score")
plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "05_sepsis_phenotypes_heatmap.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# 6.3 Mineração de Regras de Associação Clínicas (FP-Growth)
# ---------------------------------------------------------------------------
top_rules_df = pd.DataFrame()
if HAS_MLXTEND:
    from mlxtend.frequent_patterns import association_rules, fpgrowth

    assoc_df = pd.DataFrame(
        {
            "Taquicardia (HR>100)": (df_patient["HR_max"] > 100),
            "Hipotensao (MAP<65)": (df_patient["MAP_min"] < 65),
            "Taquipneia (Resp>=22)": (df_patient["Resp_max"] >= 22),
            "Febre (>38C)": (df_patient["Temp_max"] > 38.0),
            "Hipotermia (<36C)": (df_patient["Temp_min"] < 36.0),
            "Hipoxemia (O2Sat<92)": (df_patient["O2Sat_min"] < 92),
            "Lactato_Alto (>2.0)": (df_patient["Lactate_max"] > 2.0),
            "Leucocitose (WBC>12)": (df_patient["WBC_max"] > 12.0),
            "Trombocitopenia (<150)": (df_patient["Platelets_min"] < 150.0),
            "Creatinina_Alta (>1.5)": (df_patient["Creatinine_max"] > 1.5),
            "ShockIndex (>0.9)": (df_patient["ShockIndex_max"] > 0.9),
            "Idoso (>=65)": (df_patient["Age"] >= 65),
            "SEPSIS_ONSET": (df_patient["ever_sepsis"] == 1),
        }
    ).fillna(False).astype(bool)

    for min_sup in (0.015, 0.008, 0.004, 0.002):
        freq_items = fpgrowth(assoc_df, min_support=min_sup, use_colnames=True, max_len=4)
        if len(freq_items) == 0:
            continue
        rules = association_rules(freq_items, metric="confidence", min_threshold=0.10)
        rules_sep = rules[rules["consequents"].apply(lambda s: s == frozenset({"SEPSIS_ONSET"}))].copy()
        if len(rules_sep) >= 5:
            break
    else:
        rules_sep = pd.DataFrame()

    if len(rules_sep) > 0:
        rules_sep["antecedents_str"] = rules_sep["antecedents"].apply(lambda s: " + ".join(sorted(list(s))))
        rules_sep["consequents_str"] = "SEPSIS_ONSET"
        top_rules_df = rules_sep[
            ["antecedents_str", "consequents_str", "support", "confidence", "lift", "conviction"]
        ].sort_values(["lift", "confidence"], ascending=False).head(30)
        top_rules_df.to_csv(CONFIG["OUTPUT_DIR"] / "association_rules_sepsis.csv", index=False)

        top12 = top_rules_df.head(12)
        fig, ax = plt.subplots(figsize=(11, 5.5))
        sc = ax.barh(
            np.arange(len(top12)),
            top12["lift"],
            color=plt.cm.YlOrRd(np.clip(top12["confidence"], 0.1, 1.0)),
        )
        ax.set_yticks(np.arange(len(top12)))
        ax.set_yticklabels(top12["antecedents_str"], fontsize=9)
        ax.invert_yaxis()
        ax.set_xlabel("Lift (Força da Associação com Sepse)")
        ax.set_title("Top Regras Clínicas Pré-Sepse (FP-Growth)")
        plt.tight_layout()
        plt.savefig(CONFIG["FIG_DIR"] / "06_association_rules_lift_confidence.png", dpi=150)
        plt.close()
    else:
        pd.DataFrame(columns=["antecedents_str", "consequents_str", "support", "confidence", "lift"]).to_csv(
            CONFIG["OUTPUT_DIR"] / "association_rules_sepsis.csv", index=False
        )

# ---------------------------------------------------------------------------
# 6.4 Detecção de Anomalias Não Supervisionada (Isolation Forest)
# ---------------------------------------------------------------------------
y_pat_tr = df_patient.loc[pat_train_mask, "ever_sepsis"].to_numpy()
y_pat_te = df_patient.loc[pat_test_mask, "ever_sepsis"].to_numpy()

iso_forest = IsolationForest(n_estimators=200, contamination=0.08, random_state=SEED, n_jobs=-1)
iso_forest.fit(X_pat_tr_sc[y_pat_tr == 0])
iso_scores_te = -iso_forest.decision_function(pat_scaler.transform(X_pat_te_imp))

print(
    f"Pilar 2 concluído | K-Means k={best_k_km} (Sil={best_sil:.3f}) | "
    f"GMM k={best_k_gmm} (BIC={best_bic:.0f}) | Regras encontradas: {len(top_rules_df)}"
)"""
    ),
    md_cell("## 7. Visão B — Benchmark de Classificação por Paciente (Janela Pré-Sepse de 12h)"),
    code_cell(
        """from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

y_pat_va = df_patient.loc[pat_val_mask, "ever_sepsis"].to_numpy()
X_pat_va_sc = pat_scaler.transform(X_pat_va_imp)
X_pat_te_sc = pat_scaler.transform(X_pat_te_imp)

patient_results = []


def _eval_patient_model(name: str, p_val: np.ndarray, p_test: np.ndarray, elapsed: float):
    # Seleciona limiar por melhor F1 na validação
    thrs = np.linspace(0.05, 0.90, 35)
    best_t, best_f1 = 0.5, -1.0
    for t in thrs:
        f1_v = f1_score(y_pat_va, (p_val >= t).astype(int), zero_division=0)
        if f1_v > best_f1:
            best_f1, best_t = f1_v, float(t)

    p_clean = np.clip(np.nan_to_num(p_test, nan=0.0), 0.0, 1.0)
    y_bin = (p_clean >= best_t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_pat_te, y_bin, labels=[0, 1]).ravel()
    patient_results.append(
        {
            "Model": name,
            "AUPRC": round(float(average_precision_score(y_pat_te, p_clean)), 4),
            "AUROC": round(float(roc_auc_score(y_pat_te, p_clean)), 4),
            "F1": round(float(f1_score(y_pat_te, y_bin, zero_division=0)), 4),
            "Recall": round(float(tp / (tp + fn)) if (tp + fn) else 0.0, 4),
            "Precision": round(float(tp / (tp + fp)) if (tp + fp) else 0.0, 4),
            "Brier": round(float(brier_score_loss(y_pat_te, p_clean)), 4),
            "Train_Seconds": round(float(elapsed), 2),
        }
    )


# Baselines clínicos por paciente
_eval_patient_model(
    "qSOFA_Proxy",
    (df_patient.loc[pat_val_mask, "qSOFA_Proxy_max"].fillna(0).to_numpy() / 2.0),
    (df_patient.loc[pat_test_mask, "qSOFA_Proxy_max"].fillna(0).to_numpy() / 2.0),
    0.0,
)
_eval_patient_model(
    "SIRS_Score",
    (df_patient.loc[pat_val_mask, "SIRS_Score_max"].fillna(0).to_numpy() / 4.0),
    (df_patient.loc[pat_test_mask, "SIRS_Score_max"].fillna(0).to_numpy() / 4.0),
    0.0,
)

# Isolation Forest (normalizado min-max no val para probabilidade aproximada)
iso_va_raw = -iso_forest.decision_function(X_pat_va_sc)
iso_te_raw = -iso_forest.decision_function(X_pat_te_sc)
iso_min, iso_max = iso_va_raw.min(), iso_va_raw.max() + 1e-8
_eval_patient_model(
    "IsolationForest (Unsup)",
    np.clip((iso_va_raw - iso_min) / (iso_max - iso_min), 0, 1),
    np.clip((iso_te_raw - iso_min) / (iso_max - iso_min), 0, 1),
    0.5,
)

# Modelos Supervisionados Tabulares (por paciente)
pos_w_pat = float((y_pat_tr == 0).sum() / max(1, (y_pat_tr == 1).sum()))

t0 = time.time()
lr_pat = LogisticRegression(C=0.5, class_weight="balanced", max_iter=400, random_state=SEED)
lr_pat.fit(X_pat_tr_sc, y_pat_tr)
_eval_patient_model("LogisticRegression", lr_pat.predict_proba(X_pat_va_sc)[:, 1], lr_pat.predict_proba(X_pat_te_sc)[:, 1], time.time() - t0)

t0 = time.time()
dt_pat = DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, class_weight="balanced", random_state=SEED)
dt_pat.fit(X_pat_tr_imp, y_pat_tr)
_eval_patient_model("DecisionTree (CART)", dt_pat.predict_proba(X_pat_va_imp)[:, 1], dt_pat.predict_proba(X_pat_te_imp)[:, 1], time.time() - t0)

t0 = time.time()
rf_pat = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=10, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
rf_pat.fit(X_pat_tr_imp, y_pat_tr)
_eval_patient_model("RandomForest", rf_pat.predict_proba(X_pat_va_imp)[:, 1], rf_pat.predict_proba(X_pat_te_imp)[:, 1], time.time() - t0)

X_pat_tr_raw = df_patient.loc[pat_train_mask, PATIENT_FEATURE_COLS]
X_pat_va_raw = df_patient.loc[pat_val_mask, PATIENT_FEATURE_COLS]
X_pat_te_raw = df_patient.loc[pat_test_mask, PATIENT_FEATURE_COLS]

if HAS_LGB:
    import lightgbm as lgb
    t0 = time.time()
    lgb_pat = lgb.LGBMClassifier(
        n_estimators=800, learning_rate=0.04, num_leaves=31,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w_pat,
        random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    lgb_pat.fit(
        X_pat_tr_raw, y_pat_tr, eval_set=[(X_pat_va_raw, y_pat_va)],
        callbacks=[lgb.early_stopping(40, verbose=False), lgb.log_evaluation(0)],
    )
    _eval_patient_model("LightGBM", lgb_pat.predict_proba(X_pat_va_raw)[:, 1], lgb_pat.predict_proba(X_pat_te_raw)[:, 1], time.time() - t0)

if HAS_XGB:
    import xgboost as xgb
    t0 = time.time()
    xgb_pat = xgb.XGBClassifier(
        n_estimators=800, learning_rate=0.04, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=pos_w_pat,
        tree_method="hist", device="cuda" if USE_GPU else "cpu",
        eval_metric="aucpr", early_stopping_rounds=40, random_state=SEED,
    )
    xgb_pat.fit(X_pat_tr_raw, y_pat_tr, eval_set=[(X_pat_va_raw, y_pat_va)], verbose=False)
    _eval_patient_model("XGBoost", xgb_pat.predict_proba(X_pat_va_raw)[:, 1], xgb_pat.predict_proba(X_pat_te_raw)[:, 1], time.time() - t0)

if HAS_CAT:
    from catboost import CatBoostClassifier
    t0 = time.time()
    cat_pat = CatBoostClassifier(
        iterations=800, learning_rate=0.05, depth=6,
        auto_class_weights="Balanced", eval_metric="Logloss",
        task_type="GPU" if USE_GPU else "CPU",
        allow_writing_files=False, random_seed=SEED, verbose=False,
    )
    cat_pat.fit(X_pat_tr_raw, y_pat_tr, eval_set=(X_pat_va_raw, y_pat_va), early_stopping_rounds=40, verbose=False)
    _eval_patient_model("CatBoost", cat_pat.predict_proba(X_pat_va_raw)[:, 1], cat_pat.predict_proba(X_pat_te_raw)[:, 1], time.time() - t0)

patient_metrics_df = pd.DataFrame(patient_results).sort_values("AUPRC", ascending=False).reset_index(drop=True)
patient_metrics_df.to_csv(CONFIG["OUTPUT_DIR"] / "patient_level_metrics.csv", index=False)
print("=== Visão B — Resultados por Paciente (Janela Pré-Sepse 12h) ===")
print(patient_metrics_df.to_string(index=False))"""
    ),
    md_cell(
        """## 8. Visão A — Predição Precoce Hora a Hora (Baselines Clínicos, Clássicos, Ensembles GBDT e MLP PyTorch)

Todos os modelos abaixo são treinados exclusivamente nos pacientes de treino (`train_pids`), calibrados em limiar pela **PhysioNet Utility Score** na validação (`val_pids`), e avaliados exatamente nas mesmas linhas horárias dos pacientes de teste (`test_pids`)."""
    ),
    code_cell(
        """from sklearn.tree import export_text

tr_row_mask = df_fe["Patient_ID"].isin(train_pids).to_numpy()
va_row_mask = df_fe["Patient_ID"].isin(val_pids).to_numpy()
te_row_mask = df_fe["Patient_ID"].isin(test_pids).to_numpy()

y_hr_tr = df_fe.loc[tr_row_mask, TARGET_COL].to_numpy(dtype=np.int8)
y_hr_va = df_fe.loc[va_row_mask, TARGET_COL].to_numpy(dtype=np.int8)
y_hr_te = df_fe.loc[te_row_mask, TARGET_COL].to_numpy(dtype=np.int8)

pids_hr_va = df_fe.loc[va_row_mask, "Patient_ID"].to_numpy()
pids_hr_te = df_fe.loc[te_row_mask, "Patient_ID"].to_numpy()

pos_w_hr = float((y_hr_tr == 0).sum() / max(1, (y_hr_tr == 1).sum()))
print(f"Linhas Horárias -> Treino: {len(y_hr_tr):,} | Val: {len(y_hr_va):,} | Teste: {len(y_hr_te):,} | pos_weight: {pos_w_hr:.1f}")

hourly_results = []
hourly_test_probs = {}


def _register_hourly(name: str, p_val: np.ndarray, p_test: np.ndarray, train_secs: float):
    thr, _ = tune_threshold_for_utility(pids_hr_va, y_hr_va, p_val)
    res = evaluate_hourly_model(name, pids_hr_te, y_hr_te, p_test, thr, train_secs)
    hourly_results.append(res)
    hourly_test_probs[name] = np.clip(np.nan_to_num(p_test.astype(np.float32), nan=0.0), 0.0, 1.0)
    print(
        f"  [{name}] Utility={res['Utility_Score']:.4f} | AUPRC={res['AUPRC']:.4f} | "
        f"AUROC={res['AUROC']:.4f} | LeadTime={res['Median_Lead_Time_h']}h | Det={res['Patient_Detection_Pct']}%"
    )


# 8.1 Baselines Clínicos Horários (qSOFA & SIRS)
_register_hourly(
    "qSOFA_Proxy",
    (df_fe.loc[va_row_mask, "qSOFA_Proxy"].fillna(0).to_numpy(dtype=np.float32) / 2.0),
    (df_fe.loc[te_row_mask, "qSOFA_Proxy"].fillna(0).to_numpy(dtype=np.float32) / 2.0),
    0.0,
)
_register_hourly(
    "SIRS_Score",
    (df_fe.loc[va_row_mask, "SIRS_Score"].fillna(0).to_numpy(dtype=np.float32) / 4.0),
    (df_fe.loc[te_row_mask, "SIRS_Score"].fillna(0).to_numpy(dtype=np.float32) / 4.0),
    0.0,
)

# Matrizes imputadas e padronizadas (fit exclusivo no treino) para modelos lineares/árvores/MLP
hr_imputer = SimpleImputer(strategy="median")
hr_scaler = StandardScaler()

X_hr_tr_imp = hr_imputer.fit_transform(df_fe.loc[tr_row_mask, CAUSAL_NO_RAW_COLS]).astype(np.float32)
X_hr_va_imp = hr_imputer.transform(df_fe.loc[va_row_mask, CAUSAL_NO_RAW_COLS]).astype(np.float32)
X_hr_te_imp = hr_imputer.transform(df_fe.loc[te_row_mask, CAUSAL_NO_RAW_COLS]).astype(np.float32)

X_hr_tr_sc = hr_scaler.fit_transform(X_hr_tr_imp).astype(np.float32)
X_hr_va_sc = hr_scaler.transform(X_hr_va_imp).astype(np.float32)
X_hr_te_sc = hr_scaler.transform(X_hr_te_imp).astype(np.float32)

# 8.2 Regressão Logística
t0 = time.time()
lr_hr = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=SEED)
lr_hr.fit(X_hr_tr_sc, y_hr_tr)
_register_hourly("LogisticRegression", lr_hr.predict_proba(X_hr_va_sc)[:, 1], lr_hr.predict_proba(X_hr_te_sc)[:, 1], time.time() - t0)
del lr_hr
gc.collect()

# 8.3 Árvore de Decisão (CART) + Exportação de Regras
t0 = time.time()
dt_hr = DecisionTreeClassifier(max_depth=6, min_samples_leaf=100, class_weight="balanced", random_state=SEED)
dt_hr.fit(X_hr_tr_imp, y_hr_tr)
_register_hourly("DecisionTree (CART)", dt_hr.predict_proba(X_hr_va_imp)[:, 1], dt_hr.predict_proba(X_hr_te_imp)[:, 1], time.time() - t0)
with open(CONFIG["OUTPUT_DIR"] / "decision_tree_rules.txt", "w", encoding="utf-8") as f:
    f.write(export_text(dt_hr, feature_names=CAUSAL_NO_RAW_COLS, max_depth=5))
del dt_hr
gc.collect()

# 8.4 Random Forest (com max_samples seguro para 12 GB RAM)
t0 = time.time()
rf_hr = RandomForestClassifier(
    n_estimators=150, max_depth=12, min_samples_leaf=50,
    max_samples=min(CONFIG["RF_MAX_SAMPLES"], len(X_hr_tr_imp)),
    class_weight="balanced_subsample", n_jobs=-1, random_state=SEED,
)
rf_hr.fit(X_hr_tr_imp, y_hr_tr)
_register_hourly("RandomForest", rf_hr.predict_proba(X_hr_va_imp)[:, 1], rf_hr.predict_proba(X_hr_te_imp)[:, 1], time.time() - t0)
del rf_hr, X_hr_tr_imp, X_hr_va_imp, X_hr_te_imp
gc.collect()

# 8.5 Tabular MLP (PyTorch)
class TabularMLP(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


t0 = time.time()
mlp_model = TabularMLP(X_hr_tr_sc.shape[1]).to(DEVICE)
mlp_opt = torch.optim.AdamW(mlp_model.parameters(), lr=1e-3, weight_decay=1e-4)
# Limita pos_weight para estabilidade numérica na BCE
mlp_pos_w = torch.tensor([min(pos_w_hr, 20.0)], dtype=torch.float32, device=DEVICE)
mlp_crit = nn.BCEWithLogitsLoss(pos_weight=mlp_pos_w)

tr_ds = TensorDataset(torch.from_numpy(X_hr_tr_sc), torch.from_numpy(y_hr_tr.astype(np.float32)))
tr_loader = DataLoader(tr_ds, batch_size=2048 if SMOKE_TEST else 4096, shuffle=True)

best_mlp_auprc, best_mlp_state = -1.0, None
mlp_epochs = 4 if SMOKE_TEST else 10
for ep in range(mlp_epochs):
    mlp_model.train()
    for xb, yb in tr_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        mlp_opt.zero_grad()
        loss = mlp_crit(mlp_model(xb), yb)
        loss.backward()
        mlp_opt.step()

    mlp_model.eval()
    with torch.no_grad():
        va_probs = []
        for i in range(0, len(X_hr_va_sc), 16384):
            va_probs.append(torch.sigmoid(mlp_model(torch.from_numpy(X_hr_va_sc[i : i + 16384]).to(DEVICE))).cpu().numpy())
        va_p = np.concatenate(va_probs)
    va_auprc = average_precision_score(y_hr_va, va_p)
    if va_auprc > best_mlp_auprc:
        best_mlp_auprc = va_auprc
        best_mlp_state = {k: v.cpu().clone() for k, v in mlp_model.state_dict().items()}

if best_mlp_state is not None:
    mlp_model.load_state_dict(best_mlp_state)
mlp_model.eval()
with torch.no_grad():
    va_p_mlp = np.concatenate([
        torch.sigmoid(mlp_model(torch.from_numpy(X_hr_va_sc[i : i + 16384]).to(DEVICE))).cpu().numpy()
        for i in range(0, len(X_hr_va_sc), 16384)
    ])
    te_p_mlp = np.concatenate([
        torch.sigmoid(mlp_model(torch.from_numpy(X_hr_te_sc[i : i + 16384]).to(DEVICE))).cpu().numpy()
        for i in range(0, len(X_hr_te_sc), 16384)
    ])
_register_hourly("Tabular_MLP (PyTorch)", va_p_mlp, te_p_mlp, time.time() - t0)
del mlp_model, tr_ds, tr_loader, X_hr_tr_sc, X_hr_va_sc, X_hr_te_sc
if USE_GPU:
    torch.cuda.empty_cache()
gc.collect()

# 8.6 Modelos Gradient Boosting (com NaNs nativos + features brutas e causais)
X_gbdt_tr = df_fe.loc[tr_row_mask, HOURLY_FEATURE_COLS]
X_gbdt_va = df_fe.loc[va_row_mask, HOURLY_FEATURE_COLS]
X_gbdt_te = df_fe.loc[te_row_mask, HOURLY_FEATURE_COLS]

lgb_model = None
if HAS_LGB:
    import lightgbm as lgb
    t0 = time.time()
    lgb_model = lgb.LGBMClassifier(
        n_estimators=250 if SMOKE_TEST else 1500,
        learning_rate=0.04,
        num_leaves=63,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.75,
        scale_pos_weight=pos_w_hr,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
    )
    lgb_model.fit(
        X_gbdt_tr, y_hr_tr,
        eval_set=[(X_gbdt_va, y_hr_va)],
        callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
    )
    _register_hourly(
        "LightGBM",
        lgb_model.predict_proba(X_gbdt_va)[:, 1],
        lgb_model.predict_proba(X_gbdt_te)[:, 1],
        time.time() - t0,
    )

if HAS_XGB:
    import xgboost as xgb
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        n_estimators=250 if SMOKE_TEST else 1500,
        learning_rate=0.04,
        max_depth=6,
        min_child_weight=20,
        subsample=0.8,
        colsample_bytree=0.75,
        scale_pos_weight=pos_w_hr,
        tree_method="hist",
        device="cuda" if USE_GPU else "cpu",
        eval_metric="aucpr",
        early_stopping_rounds=50,
        random_state=SEED,
    )
    xgb_model.fit(X_gbdt_tr, y_hr_tr, eval_set=[(X_gbdt_va, y_hr_va)], verbose=False)
    _register_hourly(
        "XGBoost",
        xgb_model.predict_proba(X_gbdt_va)[:, 1],
        xgb_model.predict_proba(X_gbdt_te)[:, 1],
        time.time() - t0,
    )
    del xgb_model
    if USE_GPU:
        torch.cuda.empty_cache()
    gc.collect()

if HAS_CAT:
    from catboost import CatBoostClassifier
    t0 = time.time()
    cat_model = CatBoostClassifier(
        iterations=250 if SMOKE_TEST else 1500,
        learning_rate=0.05,
        depth=6,
        auto_class_weights="Balanced",
        eval_metric="Logloss",
        task_type="GPU" if USE_GPU else "CPU",
        allow_writing_files=False,
        random_seed=SEED,
        verbose=False,
    )
    cat_model.fit(X_gbdt_tr, y_hr_tr, eval_set=(X_gbdt_va, y_hr_va), early_stopping_rounds=50, verbose=False)
    _register_hourly(
        "CatBoost",
        cat_model.predict_proba(X_gbdt_va)[:, 1],
        cat_model.predict_proba(X_gbdt_te)[:, 1],
        time.time() - t0,
    )
    del cat_model
    if USE_GPU:
        torch.cuda.empty_cache()
    gc.collect()"""
    ),
    md_cell(
        """## 9. Pilar 4 — Deep Learning Sequencial Causal (GRU Causal & TCN Causal Dilatada)

Os modelos sequenciais modelam diretamente a sequência temporal de cada paciente $(x_1, x_2, \\dots, x_T)$ usando:
- Valores fisiológicos normalizados pelo treino + **máscaras binárias de observação** (`obs_mask_*`) + `ICULOS` normalizado;
- **Focal Loss mascarada** (lida com o desbalanceamento de ~1,5% de horas positivas sem explodir falsos positivos);
- **Causalidade estrita**: GRU unidirecional e Convoluções 1D Dilatadas com *padding* exclusivamente à esquerda;
- Na validação e no teste, processamos **todas as horas reais** do paciente para garantir comparação 1-para-1 com os modelos tabulares."""
    ),
    code_cell(
        """SEQ_CLINICAL_COLS = VITAL_COLS + [
    "Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total",
    "BUN", "Glucose", "pH", "FiO2", "HCO3", "BaseExcess", "PaCO2",
    "ShockIndex", "ModifiedShockIndex", "PulsePressure", "SIRS_Score", "qSOFA_Proxy",
]
SEQ_MASK_SRC = VITAL_COLS + ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total", "pH"]

# Calcula mediana e desvio-padrão estritamente nos pacientes de treino
seq_tr_df = df_fe.loc[tr_row_mask, SEQ_CLINICAL_COLS + ["ICULOS"]]
seq_medians = seq_tr_df.median().fillna(0.0).to_numpy(dtype=np.float32)
seq_stds = seq_tr_df.std().replace(0.0, 1.0).fillna(1.0).to_numpy(dtype=np.float32)

raw_mask_names = [f"raw_{c}" for c in SEQ_MASK_SRC]


def build_patient_sequences(target_pids: set[int]) -> tuple[list[np.ndarray], list[np.ndarray], list[int]]:
    sub_fe = df_fe[df_fe["Patient_ID"].isin(target_pids)]
    pids_arr = sub_fe["Patient_ID"].to_numpy()
    vals = sub_fe[SEQ_CLINICAL_COLS + ["ICULOS"]].to_numpy(dtype=np.float32)
    vals = np.where(np.isnan(vals), seq_medians, vals)
    vals = np.clip((vals - seq_medians) / seq_stds, -8.0, 8.0)

    obs_masks = sub_fe[raw_mask_names].notna().to_numpy(dtype=np.float32)
    x_all = np.concatenate([vals, obs_masks], axis=1).astype(np.float32)
    y_all = sub_fe[TARGET_COL].to_numpy(dtype=np.float32)

    changes = np.flatnonzero(pids_arr[1:] != pids_arr[:-1]) + 1
    starts = np.concatenate(([0], changes))
    ends = np.concatenate((changes, [len(pids_arr)]))

    seqs_x, seqs_y, seq_pids = [], [], []
    for s, e in zip(starts, ends):
        seqs_x.append(x_all[s:e])
        seqs_y.append(y_all[s:e])
        seq_pids.append(int(pids_arr[s]))
    return seqs_x, seqs_y, seq_pids


seq_tr_x, seq_tr_y, _ = build_patient_sequences(train_pids)
seq_va_x, seq_va_y, _ = build_patient_sequences(val_pids)
seq_te_x, seq_te_y, _ = build_patient_sequences(test_pids)

SEQ_IN_DIM = seq_tr_x[0].shape[1]
print(f"Sequências prontas | Dimensão por hora: {SEQ_IN_DIM} | Pacientes Treino: {len(seq_tr_x):,}")


def make_train_tensor_dataset(seqs_x, seqs_y, max_len: int) -> TensorDataset:
    n = len(seqs_x)
    x_pad = np.zeros((n, max_len, SEQ_IN_DIM), dtype=np.float32)
    y_pad = np.zeros((n, max_len), dtype=np.float32)
    m_pad = np.zeros((n, max_len), dtype=np.float32)
    for i, (sx, sy) in enumerate(zip(seqs_x, seqs_y)):
        # Se maior que max_len, usa os últimos max_len passos (capturando o pré-sepse)
        if len(sx) > max_len:
            sx, sy = sx[-max_len:], sy[-max_len:]
        t_len = len(sx)
        x_pad[i, :t_len, :] = sx
        y_pad[i, :t_len] = sy
        m_pad[i, :t_len] = 1.0
    return TensorDataset(torch.from_numpy(x_pad), torch.from_numpy(y_pad), torch.from_numpy(m_pad))


dl_tr_ds = make_train_tensor_dataset(seq_tr_x, seq_tr_y, CONFIG["DL_MAX_LEN"])
dl_tr_loader = DataLoader(dl_tr_ds, batch_size=CONFIG["DL_BATCH_SIZE"], shuffle=True)


class CausalGRU(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 96):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.25)
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Dropout(0.2), nn.Linear(hidden_dim, 1))

    def forward(self, x):
        h, _ = self.gru(self.in_proj(x))
        return self.head(h).squeeze(-1)


class CausalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilation: int, dropout: float = 0.2):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        # x: (B, C, T)
        out = nn.functional.pad(x, (self.pad, 0))
        out = self.drop(self.act(self.bn1(self.conv1(out))))
        out = nn.functional.pad(out, (self.pad, 0))
        out = self.drop(self.act(self.bn2(self.conv2(out))))
        return x + out


class CausalTCN(nn.Module):
    def __init__(self, in_dim: int, channels: int = 96):
        super().__init__()
        self.stem = nn.Conv1d(in_dim, channels, kernel_size=1)
        self.blocks = nn.Sequential(
            CausalConvBlock(channels, kernel_size=3, dilation=1),
            CausalConvBlock(channels, kernel_size=3, dilation=2),
            CausalConvBlock(channels, kernel_size=3, dilation=4),
            CausalConvBlock(channels, kernel_size=3, dilation=8),
        )
        self.head = nn.Conv1d(channels, 1, kernel_size=1)

    def forward(self, x):
        # x: (B, T, F) -> (B, C, T)
        z = self.stem(x.transpose(1, 2))
        z = self.blocks(z)
        return self.head(z).squeeze(1)


def masked_focal_bce(logits, targets, mask, pos_weight: float = 12.0, gamma: float = 2.0):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets == 1.0, probs, 1.0 - probs)
    focal_factor = (1.0 - pt).pow(gamma)
    alpha_w = torch.where(targets == 1.0, pos_weight, 1.0)
    loss = focal_factor * alpha_w * bce * mask
    return loss.sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def predict_full_sequences(model: nn.Module, seqs_x: list[np.ndarray]) -> np.ndarray:
    model.eval()
    # Agrupa em mini-lotes por ordem de comprimento para inferência rápida e 100% exata em todas as horas
    order = np.argsort([len(s) for s in seqs_x])
    preds = [None] * len(seqs_x)
    bs = 128
    for start in range(0, len(order), bs):
        idx_batch = order[start : start + bs]
        max_t = max(len(seqs_x[i]) for i in idx_batch)
        xb = np.zeros((len(idx_batch), max_t, SEQ_IN_DIM), dtype=np.float32)
        for j, i in enumerate(idx_batch):
            xb[j, : len(seqs_x[i]), :] = seqs_x[i]
        logits = model(torch.from_numpy(xb).to(DEVICE))
        probs = torch.sigmoid(logits).cpu().numpy()
        for j, i in enumerate(idx_batch):
            preds[i] = probs[j, : len(seqs_x[i])]
    return np.concatenate(preds).astype(np.float32)


def train_and_eval_seq_model(model_name: str, model: nn.Module, loader: DataLoader, va_x, te_x):
    t0 = time.time()
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG["DL_EPOCHS"])

    best_auprc, best_state = -1.0, None
    for ep in range(CONFIG["DL_EPOCHS"]):
        model.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            opt.zero_grad()
            loss = masked_focal_bce(model(xb), yb, mb, pos_weight=min(pos_w_hr, 15.0), gamma=2.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        va_p = predict_full_sequences(model, va_x)
        va_auprc = average_precision_score(y_hr_va, va_p)
        if va_auprc > best_auprc:
            best_auprc = va_auprc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    va_p_best = predict_full_sequences(model, va_x)
    te_p_best = predict_full_sequences(model, te_x)
    elapsed = time.time() - t0
    _register_hourly(model_name, va_p_best, te_p_best, elapsed)
    return model


gru_model = train_and_eval_seq_model("Causal_GRU (PyTorch)", CausalGRU(SEQ_IN_DIM), dl_tr_loader, seq_va_x, seq_te_x)
tcn_model = train_and_eval_seq_model("Causal_TCN (PyTorch)", CausalTCN(SEQ_IN_DIM), dl_tr_loader, seq_va_x, seq_te_x)

del dl_tr_ds, dl_tr_loader, seq_tr_x, seq_tr_y, seq_va_x, seq_va_y, seq_te_x, seq_te_y, gru_model, tcn_model
if USE_GPU:
    torch.cuda.empty_cache()
gc.collect()"""
    ),
    md_cell(
        """## 10. Validação Externa Inter-Hospitalar (Treino no Hospital A → Teste Zero-Shot no Hospital B)

Um dos maiores desafios da IA clínica é o *domain shift* entre hospitais com protocolos e perfis demográficos distintos. Aqui treinamos os modelos exclusivamente nos pacientes do **Hospital A** e avaliamos sem nenhum re-treino nos pacientes do **Hospital B**."""
    ),
    code_cell(
        """ext_tr_mask = df_fe["Patient_ID"].isin(ext_train_pids).to_numpy()
ext_va_mask = df_fe["Patient_ID"].isin(ext_val_pids).to_numpy()
ext_te_mask = df_fe["Patient_ID"].isin(ext_test_pids).to_numpy()

y_ext_tr = df_fe.loc[ext_tr_mask, TARGET_COL].to_numpy(dtype=np.int8)
y_ext_va = df_fe.loc[ext_va_mask, TARGET_COL].to_numpy(dtype=np.int8)
y_ext_te = df_fe.loc[ext_te_mask, TARGET_COL].to_numpy(dtype=np.int8)
pids_ext_va = df_fe.loc[ext_va_mask, "Patient_ID"].to_numpy()
pids_ext_te = df_fe.loc[ext_te_mask, "Patient_ID"].to_numpy()
pos_w_ext = float((y_ext_tr == 0).sum() / max(1, (y_ext_tr == 1).sum()))

ext_results = []


def _eval_ext(name: str, p_val: np.ndarray, p_test: np.ndarray, train_secs: float):
    thr, _ = tune_threshold_for_utility(pids_ext_va, y_ext_va, p_val)
    res = evaluate_hourly_model(name, pids_ext_te, y_ext_te, p_test, thr, train_secs)
    ext_results.append(res)
    print(f"  [Externo A->B | {name}] Utility={res['Utility_Score']:.4f} | AUPRC={res['AUPRC']:.4f} | AUROC={res['AUROC']:.4f}")


# Logistic Regression Externo
t0 = time.time()
ext_imp = SimpleImputer(strategy="median")
ext_sc = StandardScaler()
X_etr = ext_sc.fit_transform(ext_imp.fit_transform(df_fe.loc[ext_tr_mask, CAUSAL_NO_RAW_COLS])).astype(np.float32)
X_eva = ext_sc.transform(ext_imp.transform(df_fe.loc[ext_va_mask, CAUSAL_NO_RAW_COLS])).astype(np.float32)
X_ete = ext_sc.transform(ext_imp.transform(df_fe.loc[ext_te_mask, CAUSAL_NO_RAW_COLS])).astype(np.float32)
lr_ext = LogisticRegression(C=0.5, class_weight="balanced", max_iter=300, random_state=SEED)
lr_ext.fit(X_etr, y_ext_tr)
_eval_ext("LogisticRegression", lr_ext.predict_proba(X_eva)[:, 1], lr_ext.predict_proba(X_ete)[:, 1], time.time() - t0)
del lr_ext, X_etr, X_eva, X_ete
gc.collect()

X_ext_tr_g = df_fe.loc[ext_tr_mask, HOURLY_FEATURE_COLS]
X_ext_va_g = df_fe.loc[ext_va_mask, HOURLY_FEATURE_COLS]
X_ext_te_g = df_fe.loc[ext_te_mask, HOURLY_FEATURE_COLS]

if HAS_LGB:
    import lightgbm as lgb
    t0 = time.time()
    m = lgb.LGBMClassifier(
        n_estimators=250 if SMOKE_TEST else 1200, learning_rate=0.04, num_leaves=63,
        min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.75,
        scale_pos_weight=pos_w_ext, random_state=SEED, n_jobs=-1, verbosity=-1,
    )
    m.fit(X_ext_tr_g, y_ext_tr, eval_set=[(X_ext_va_g, y_ext_va)], callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    _eval_ext("LightGBM", m.predict_proba(X_ext_va_g)[:, 1], m.predict_proba(X_ext_te_g)[:, 1], time.time() - t0)
    del m

if HAS_XGB:
    import xgboost as xgb
    t0 = time.time()
    m = xgb.XGBClassifier(
        n_estimators=250 if SMOKE_TEST else 1200, learning_rate=0.04, max_depth=6,
        min_child_weight=20, subsample=0.8, colsample_bytree=0.75,
        scale_pos_weight=pos_w_ext, tree_method="hist", device="cuda" if USE_GPU else "cpu",
        eval_metric="aucpr", early_stopping_rounds=50, random_state=SEED,
    )
    m.fit(X_ext_tr_g, y_ext_tr, eval_set=[(X_ext_va_g, y_ext_va)], verbose=False)
    _eval_ext("XGBoost", m.predict_proba(X_ext_va_g)[:, 1], m.predict_proba(X_ext_te_g)[:, 1], time.time() - t0)
    del m

if HAS_CAT:
    from catboost import CatBoostClassifier
    t0 = time.time()
    m = CatBoostClassifier(
        iterations=250 if SMOKE_TEST else 1200, learning_rate=0.05, depth=6,
        auto_class_weights="Balanced", eval_metric="Logloss",
        task_type="GPU" if USE_GPU else "CPU", allow_writing_files=False, random_seed=SEED, verbose=False,
    )
    m.fit(X_ext_tr_g, y_ext_tr, eval_set=(X_ext_va_g, y_ext_va), early_stopping_rounds=50, verbose=False)
    _eval_ext("CatBoost", m.predict_proba(X_ext_va_g)[:, 1], m.predict_proba(X_ext_te_g)[:, 1], time.time() - t0)
    del m

# Causal GRU Externo (A -> B)
t0 = time.time()
ext_seq_med = df_fe.loc[ext_tr_mask, SEQ_CLINICAL_COLS + ["ICULOS"]].median().fillna(0.0).to_numpy(dtype=np.float32)
ext_seq_std = df_fe.loc[ext_tr_mask, SEQ_CLINICAL_COLS + ["ICULOS"]].std().replace(0.0, 1.0).fillna(1.0).to_numpy(dtype=np.float32)

def _build_ext_seq(target_pids_set):
    sub = df_fe[df_fe["Patient_ID"].isin(target_pids_set)]
    pids_a = sub["Patient_ID"].to_numpy()
    vals = sub[SEQ_CLINICAL_COLS + ["ICULOS"]].to_numpy(dtype=np.float32)
    vals = np.clip((np.where(np.isnan(vals), ext_seq_med, vals) - ext_seq_med) / ext_seq_std, -8.0, 8.0)
    obs = sub[raw_mask_names].notna().to_numpy(dtype=np.float32)
    xa = np.concatenate([vals, obs], axis=1).astype(np.float32)
    ya = sub[TARGET_COL].to_numpy(dtype=np.float32)
    ch = np.flatnonzero(pids_a[1:] != pids_a[:-1]) + 1
    sx, sy = [], []
    for s, e in zip(np.concatenate(([0], ch)), np.concatenate((ch, [len(pids_a)]))):
        sx.append(xa[s:e])
        sy.append(ya[s:e])
    return sx, sy

esx_tr, esy_tr = _build_ext_seq(ext_train_pids)
esx_va, _ = _build_ext_seq(ext_val_pids)
esx_te, _ = _build_ext_seq(ext_test_pids)

ext_ds = make_train_tensor_dataset(esx_tr, esy_tr, CONFIG["DL_MAX_LEN"])
ext_loader = DataLoader(ext_ds, batch_size=CONFIG["DL_BATCH_SIZE"], shuffle=True)
gru_ext = CausalGRU(SEQ_IN_DIM).to(DEVICE)
opt_ext = torch.optim.AdamW(gru_ext.parameters(), lr=1.5e-3, weight_decay=1e-4)
best_e_auprc, best_e_st = -1.0, None
for _ in range(CONFIG["DL_EPOCHS"]):
    gru_ext.train()
    for xb, yb, mb in ext_loader:
        xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
        opt_ext.zero_grad()
        loss = masked_focal_bce(gru_ext(xb), yb, mb, pos_weight=min(pos_w_ext, 15.0))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru_ext.parameters(), 1.0)
        opt_ext.step()
    vp = predict_full_sequences(gru_ext, esx_va)
    va_sc = average_precision_score(y_ext_va, vp)
    if va_sc > best_e_auprc:
        best_e_auprc = va_sc
        best_e_st = {k: v.cpu().clone() for k, v in gru_ext.state_dict().items()}
if best_e_st is not None:
    gru_ext.load_state_dict(best_e_st)
_eval_ext("Causal_GRU (PyTorch)", predict_full_sequences(gru_ext, esx_va), predict_full_sequences(gru_ext, esx_te), time.time() - t0)

interhospital_df = pd.DataFrame(ext_results).sort_values("Utility_Score", ascending=False).reset_index(drop=True)
interhospital_df.to_csv(CONFIG["OUTPUT_DIR"] / "interhospital_metrics.csv", index=False)

# Gráfico comparativo Interno vs Externo A->B
hourly_df_tmp = pd.DataFrame(hourly_results)
comp_ext = interhospital_df.merge(
    hourly_df_tmp[["Model", "Utility_Score", "AUROC"]],
    on="Model",
    suffixes=("_Ext_AB", "_Int"),
)
fig, ax = plt.subplots(figsize=(10, 5))
x_c = np.arange(len(comp_ext))
ax.bar(x_c - 0.18, comp_ext["Utility_Score_Int"], width=0.35, label="Validação Interna (A+B)", color="#2e86c1")
ax.bar(x_c + 0.18, comp_ext["Utility_Score_Ext_AB"], width=0.35, label="Externa Zero-Shot (Treino A → Teste B)", color="#e67e22")
ax.set_xticks(x_c)
ax.set_xticklabels(comp_ext["Model"], rotation=20, ha="right")
ax.set_ylabel("PhysioNet Normalized Utility Score")
ax.set_title("Generalização Inter-Hospitalar (Domain Shift A → B)")
ax.legend()
plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "08_interhospital_generalization.png", dpi=150)
plt.close()

del ext_ds, ext_loader, gru_ext, esx_tr, esy_tr, esx_va, esx_te
if USE_GPU:
    torch.cuda.empty_cache()
gc.collect()"""
    ),
    md_cell(
        """## 11. Curvas Comparativas (ROC, PR, Calibração), Explicabilidade SHAP e Trajetórias Individuais de Risco"""
    ),
    code_cell(
        """from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

hourly_metrics_df = pd.DataFrame(hourly_results).sort_values("Utility_Score", ascending=False).reset_index(drop=True)
hourly_metrics_df.to_csv(CONFIG["OUTPUT_DIR"] / "hourly_metrics.csv", index=False)

# Figura 07: ROC, PR, Calibração e Utility Score + Lead Time
top_plot_models = hourly_metrics_df["Model"].head(8).tolist()
fig, axes = plt.subplots(2, 2, figsize=(15, 11))

for m_name in top_plot_models:
    p_m = hourly_test_probs[m_name]
    fpr, tpr, _ = roc_curve(y_hr_te, p_m)
    auc_v = hourly_metrics_df.loc[hourly_metrics_df["Model"] == m_name, "AUROC"].values[0]
    axes[0, 0].plot(fpr, tpr, label=f"{m_name} ({auc_v:.3f})")

    prec_c, rec_c, _ = precision_recall_curve(y_hr_te, p_m)
    ap_v = hourly_metrics_df.loc[hourly_metrics_df["Model"] == m_name, "AUPRC"].values[0]
    axes[0, 1].plot(rec_c, prec_c, label=f"{m_name} ({ap_v:.3f})")

    try:
        prob_true, prob_pred = calibration_curve(y_hr_te, p_m, n_bins=10, strategy="quantile")
        axes[1, 0].plot(prob_pred, prob_true, marker="o", linewidth=1.5, label=m_name)
    except Exception:
        pass

axes[0, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[0, 0].set_title("Curvas ROC (Teste Horário)")
axes[0, 0].set_xlabel("FPR (1 - Especificidade)")
axes[0, 0].set_ylabel("TPR (Sensibilidade)")
axes[0, 0].legend(fontsize=8)

axes[0, 1].set_title("Curvas Precision-Recall (Métrica Principal sob Desbalanceamento)")
axes[0, 1].set_xlabel("Recall (Sensibilidade)")
axes[0, 1].set_ylabel("Precision (VPP)")
axes[0, 1].legend(fontsize=8)

axes[1, 0].plot([0, 1], [0, 1], "k--", alpha=0.5)
axes[1, 0].set_title("Curva de Calibração de Probabilidades")
axes[1, 0].set_xlabel("Probabilidade Predita Média")
axes[1, 0].set_ylabel("Fração Real de Positivos")
axes[1, 0].legend(fontsize=8)

y_u = np.arange(len(hourly_metrics_df))
axes[1, 1].barh(y_u, hourly_metrics_df["Utility_Score"], color="#1f618d")
axes[1, 1].set_yticks(y_u)
axes[1, 1].set_yticklabels([
    f"{r.Model} (LT={r.Median_Lead_Time_h:.1f}h)" for r in hourly_metrics_df.itertuples(index=False)
], fontsize=8.5)
axes[1, 1].invert_yaxis()
axes[1, 1].set_xlabel("PhysioNet 2019 Normalized Utility Score")
axes[1, 1].set_title("Ranking Clínico Oficial + Lead Time Mediano")

plt.tight_layout()
plt.savefig(CONFIG["FIG_DIR"] / "07_roc_pr_calibration_curves.png", dpi=150)
plt.close()

# ---------------------------------------------------------------------------
# Explicabilidade XAI — SHAP sobre LightGBM (nunca XGBoost, evitando base_score bug)
# ---------------------------------------------------------------------------
shap_top_df = pd.DataFrame()
if HAS_SHAP and lgb_model is not None:
    import shap

    n_shap = min(CONFIG["SHAP_SAMPLE_SIZE"], len(X_gbdt_te))
    X_shap = X_gbdt_te.sample(n=n_shap, random_state=SEED)
    explainer = shap.TreeExplainer(lgb_model)
    sv = explainer.shap_values(X_shap)
    if isinstance(sv, list):
        sv_pos = np.asarray(sv[1])
    elif isinstance(sv, np.ndarray) and sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = np.asarray(sv)

    mean_abs_shap = np.abs(sv_pos).mean(axis=0)
    shap_top_df = pd.DataFrame(
        {"feature": X_shap.columns, "mean_abs_shap": mean_abs_shap}
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    shap_top_df.to_csv(CONFIG["OUTPUT_DIR"] / "feature_importance_shap.csv", index=False)

    top20_shap = shap_top_df.head(20)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5))
    axes[0].barh(np.arange(len(top20_shap)), top20_shap["mean_abs_shap"], color="#2874a6")
    axes[0].set_yticks(np.arange(len(top20_shap)))
    axes[0].set_yticklabels(top20_shap["feature"], fontsize=9)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Mean(|SHAP value|)")
    axes[0].set_title("Top 20 Preditores Globais (SHAP — LightGBM)")

    plt.sca(axes[1])
    shap.summary_plot(sv_pos, X_shap, max_display=15, show=False, plot_size=None)
    axes[1].set_title("Direção do Impacto Clínico (Beeswarm)")

    plt.tight_layout()
    plt.savefig(CONFIG["FIG_DIR"] / "09_shap_summary_bar_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()
else:
    pd.DataFrame(columns=["feature", "mean_abs_shap"]).to_csv(
        CONFIG["OUTPUT_DIR"] / "feature_importance_shap.csv", index=False
    )

# ---------------------------------------------------------------------------
# Trajetórias Individuais de Risco Hora a Hora (3 pacientes sépticos do teste)
# ---------------------------------------------------------------------------
best_model_name = hourly_metrics_df.iloc[0]["Model"]
best_thr = float(hourly_metrics_df.iloc[0]["Threshold"])
best_probs = hourly_test_probs[best_model_name]

te_view = df_fe.loc[te_row_mask, ["Patient_ID", "ICULOS", "HR", "MAP", "Resp", TARGET_COL]].copy()
te_view["prob"] = best_probs

septic_te_pids = te_view.loc[te_view[TARGET_COL] == 1, "Patient_ID"].unique()
# Prioriza pacientes onde o melhor modelo acertou um alerta antes de t_sepsis
selected_case_pids = []
for pid in septic_te_pids:
    sub_p = te_view[te_view["Patient_ID"] == pid]
    if (sub_p["prob"] >= best_thr).any() and len(sub_p) >= 15:
        selected_case_pids.append(pid)
    if len(selected_case_pids) == 3:
        break
if len(selected_case_pids) < 3:
    selected_case_pids = list(septic_te_pids[:3])

if len(selected_case_pids) > 0:
    fig, axes = plt.subplots(len(selected_case_pids), 1, figsize=(13, 3.8 * len(selected_case_pids)))
    if len(selected_case_pids) == 1:
        axes = [axes]
    for ax, pid in zip(axes, selected_case_pids):
        sub_p = te_view[te_view["Patient_ID"] == pid].sort_values("ICULOS")
        t_lbl = float(sub_p.loc[sub_p[TARGET_COL] == 1, "ICULOS"].min())
        t_onset = t_lbl + 6.0

        ax.plot(sub_p["ICULOS"], sub_p["prob"], color="#c0392b", linewidth=2.2, label=f"Risco ({best_model_name})")
        ax.axhline(best_thr, color="#7f8c8d", linestyle="--", label=f"Limiar Ótimo ({best_thr:.2f})")
        ax.axvline(t_lbl, color="#2471a3", linestyle=":", linewidth=1.6, label=f"Início Janela -6h ({t_lbl:.0f}h)")
        ax.axvline(t_onset, color="black", linestyle="-.", linewidth=1.6, label=f"Início Clínico ({t_onset:.0f}h)")

        ax2 = ax.twinx()
        ax2.plot(sub_p["ICULOS"], sub_p["HR"], color="#27ae60", alpha=0.45, linewidth=1.2, label="HR (bpm)")
        ax2.plot(sub_p["ICULOS"], sub_p["MAP"], color="#8e44ad", alpha=0.45, linewidth=1.2, label="MAP (mmHg)")
        ax2.set_ylabel("HR / MAP")

        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Probabilidade de Sepse")
        ax.set_xlabel("Hora de UTI (ICULOS)")
        ax.set_title(f"Trajetória Individual — Paciente #{pid}")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)

    plt.tight_layout()
    plt.savefig(CONFIG["FIG_DIR"] / "10_patient_risk_trajectories.png", dpi=150)
    plt.close()

print("Curvas comparativas, SHAP e trajetórias individuais gerados com sucesso.")"""
    ),
    md_cell("## 12. Consolidação Final e Exportação (`resultados_sepse_colab.zip`)"),
    code_cell(
        """import math
import zipfile


def _read_json_safe(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else (default or {})


def _read_csv_records_safe(path: Path, head=None, sort_by=None, ascending=False):
    if not path.exists():
        return []
    df_tmp = pd.read_csv(path)
    if sort_by and sort_by in df_tmp.columns:
        df_tmp = df_tmp.sort_values(sort_by, ascending=ascending)
    if head:
        df_tmp = df_tmp.head(head)
    return df_tmp.to_dict(orient="records")


def _safe_json(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


out_dir = CONFIG["OUTPUT_DIR"]
metrics_summary = {
    "environment": env_info if "env_info" in globals() else _read_json_safe(out_dir / "environment_info.json"),
    "eda_summary": eda_summary if "eda_summary" in globals() else _read_json_safe(out_dir / "eda_summary.json"),
    "top_missingness_diff": (
        missing_df.sort_values("diff_nonsepsis_minus_sepsis", ascending=False).head(15).to_dict(orient="records")
        if "missing_df" in globals()
        else _read_csv_records_safe(out_dir / "missingness_audit.csv", head=15, sort_by="diff_nonsepsis_minus_sepsis", ascending=False)
    ),
    "descriptive_mining": {
        "pca_2d_explained_variance_pct": round(float(pca_var_2d), 2) if "pca_var_2d" in globals() else None,
        "projection_method": proj_method if "proj_method" in globals() else "UMAP",
        "kmeans_best_k": int(best_k_km) if "best_k_km" in globals() else len(_read_csv_records_safe(out_dir / "cluster_profiles_kmeans.csv")),
        "kmeans_silhouette": round(float(best_sil), 4) if "best_sil" in globals() else None,
        "kmeans_cluster_profiles": (
            km_profiles.reset_index().to_dict(orient="records")
            if "km_profiles" in globals()
            else _read_csv_records_safe(out_dir / "cluster_profiles_kmeans.csv")
        ),
        "gmm_best_k": int(best_k_gmm) if "best_k_gmm" in globals() else len(_read_csv_records_safe(out_dir / "cluster_profiles_gmm.csv")),
        "gmm_bic": round(float(best_bic), 2) if "best_bic" in globals() else None,
        "top_association_rules": (
            top_rules_df.head(15).to_dict(orient="records")
            if ("top_rules_df" in globals() and len(top_rules_df))
            else _read_csv_records_safe(out_dir / "association_rules_sepsis.csv", head=15)
        ),
    },
    "patient_level_metrics": (
        patient_metrics_df.to_dict(orient="records")
        if "patient_metrics_df" in globals()
        else _read_csv_records_safe(out_dir / "patient_level_metrics.csv")
    ),
    "hourly_metrics": (
        hourly_metrics_df.to_dict(orient="records")
        if "hourly_metrics_df" in globals()
        else _read_csv_records_safe(out_dir / "hourly_metrics.csv")
    ),
    "interhospital_metrics": (
        interhospital_df.to_dict(orient="records")
        if "interhospital_df" in globals()
        else _read_csv_records_safe(out_dir / "interhospital_metrics.csv")
    ),
    "top_shap_features": (
        shap_top_df.head(25).to_dict(orient="records")
        if ("shap_top_df" in globals() and len(shap_top_df))
        else _read_csv_records_safe(out_dir / "feature_importance_shap.csv", head=25)
    ),
}

with open(out_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2, ensure_ascii=False, default=_safe_json)

zip_path = Path("resultados_sepse_colab.zip")
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for file_path in sorted(out_dir.rglob("*")):
        if file_path.is_file():
            zf.write(file_path, arcname=file_path.relative_to(out_dir.parent))

if "hourly_metrics_df" in globals():
    print("\\n=== RANKING FINAL HORA A HORA (TESTE) ===")
    print(hourly_metrics_df.to_string(index=False))
if "interhospital_df" in globals():
    print("\\n=== RANKING INTER-HOSPITALAR (TREINO A -> TESTE B) ===")
    print(interhospital_df.to_string(index=False))
print(f"\\nPacote exportado: {zip_path.resolve()} ({zip_path.stat().st_size / 1e6:.2f} MB)")

if "google.colab" in sys.modules:
    from google.colab import files
    files.download(str(zip_path))"""
    ),
]


def main() -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11.0",
            },
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
            "accelerator": "GPU",
        },
        "cells": CELLS,
    }
    out_path = Path(__file__).resolve().parent / "investigacao_sepse_physionet2019.ipynb"
    out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"Notebook gerado com sucesso: {out_path} ({len(CELLS)} células)")


if __name__ == "__main__":
    main()
