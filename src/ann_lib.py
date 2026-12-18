import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns
import time
from IPython.display import display, HTML

# Lista das 21 features normalizadas do dataset Cardiotocography (CTG)
CTG_FEATURES = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP",
    "ASTV", "MSTV", "ALTV", "MLTV", "Width",
    "Min", "Max", "Nmax", "Nzeros", "Mode",
    "Mean", "Median", "Variance", "Tendency"
]

# Na folha 'Data' de CTG.xls, AC..DP aparecem primeiro como contagens brutas (colunas 2..7)
# e depois como taxas por segundo (colunas 11..16, renomeadas pelo pandas para AC.1..DP.1).
CTG_DATA_SHEET_COLS = [
    "LB", "AC.1", "FM.1", "UC.1", "DL.1", "DS.1", "DP.1",
    "ASTV", "MSTV", "ALTV", "MLTV", "Width",
    "Min", "Max", "Nmax", "Nzeros", "Mode",
    "Mean", "Median", "Variance", "Tendency"
]

# Identificadores da folha Raw Data para inspeção e análise de leakage
CTG_AUX_COLS = ["A", "B", "C", "D", "E", "AD", "DE", "LD", "FS", "SUSP", "CLASS"]

# STEP 1
def load_bank(filepath: str) -> pd.DataFrame:
    """
    Carrega o dataset Bank Marketing (bank.csv) a partir do caminho especificado,
    removendo espaços em branco das colunas e valores categóricos.

    Parâmetros:
        - filepath : str (caminho para o ficheiro bank.csv)

    Retorna:
        - df : pd.DataFrame (DataFrame limpo com os dados do Bank Marketing)
    """
    df = pd.read_csv(filepath, sep=";")
    df.columns = [c.strip() for c in df.columns]
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


def load_ctg(filepath: str) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """
    Carrega o dataset Cardiotocography (CTG) a partir do caminho especificado,
    removendo linhas vazias ou rodapé sem alvo NSP, 
    e extrai identificadores da folha Raw Data para inspeção e análise de leakage.

    Parâmetros:
        - filepath : str (caminho para o ficheiro CTG.xls)
    
    Retorna:
        - X_df : pd.DataFrame (DataFrame com as 21 features do CTG)
        - y_ser : pd.Series (Série com o alvo NSP, ajustado para 0, 1, 2)
        - meta_df : pd.DataFrame (DataFrame com os identificadores FileName, SegFile e CLASS para análise de leakage)
    """
    df_data = pd.read_excel(filepath, sheet_name="Data", header=1)
    # Remove linhas vazias ou linhas de rodapé sem alvo NSP
    df_data = df_data.dropna(subset=["NSP"]).reset_index(drop=True)

    # Seleciona as 21 features temporais por unidade de tempo (AC.1..DP.1) e não as contagens brutas
    cols_to_select = CTG_DATA_SHEET_COLS if "AC.1" in df_data.columns else CTG_FEATURES
    X_df = df_data[cols_to_select].astype(np.float64)
    X_df.columns = CTG_FEATURES
    y_ser = df_data["NSP"].astype(np.int64) - 1

    # Extrai identificadores da folha Raw Data para inspeção e análise de leakage
    df_raw = pd.read_excel(filepath, sheet_name="Raw Data")
    df_raw = df_raw.dropna(subset=["NSP"]).reset_index(drop=True)

    meta_df = pd.DataFrame({
        "FileName": df_raw["FileName"].astype(str),
        "SegFile": df_raw["SegFile"].astype(str),
        "CLASS": df_data["CLASS"].astype(np.int64)
    })

    return X_df, y_ser, meta_df


def inspect_bank(df: pd.DataFrame) -> dict:
    """
    Executa a inspeção inicial completa do dataset Bank Marketing (Step 1):
    tipos, distribuição de classes, omissos explícitos e ocultos ('unknown', pdays=-1),
    duplicados e verificação de domínios UCI.

    Parâmetros:
        - df : pd.DataFrame (DataFrame com os dados do Bank Marketing)
    Retorna:
        - dict : dicionário com estatísticas resumidas (n_rows, n_dups, pdays_neg1)
    """
    n_rows, n_cols = df.shape
    n_dups = int(df.duplicated().sum())
    target_counts = df["y"].value_counts()

    print("=" * 88)
    print(f" INSPEÇÃO INICIAL: Bank Marketing (N = {n_rows} observações, {n_cols} colunas)")
    print("=" * 88)
    print(f"Linhas duplicadas : {n_dups}")
    print(f"Distribuição Alvo : no = {target_counts['no']} ({100*target_counts['no']/n_rows:.2f}%), "
          f"yes = {target_counts['yes']} ({100*target_counts['yes']/n_rows:.2f}%)\n")

    print("--- Variáveis Numéricas ---")
    print(f"{'Variável':<12} | {'Tipo':<8} | {'Mín':>8} | {'Mediana':>8} | {'Média':>8} | {'Std':>8} | {'Máx':>8} | {'NaNs':>4}")
    print("-" * 88)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        s = df[col]
        print(f"{col:<12} | {str(s.dtype):<8} | {s.min():>8.1f} | {s.median():>8.1f} | "
              f"{s.mean():>8.2f} | {s.std():>8.2f} | {s.max():>8.1f} | {s.isna().sum():>4d}")

    pdays_neg1 = int((df["pdays"] == -1).sum())
    print(f"\n[Omissos Ocultos Numéricos] pdays == -1: {pdays_neg1} ({100*pdays_neg1/n_rows:.2f}%)")
    print(f"[Verificação UCI] day min={df['day'].min()}, max={df['day'].max()} (dia do mês [1..31])")

    print("\n--- Variáveis Categóricas ---")
    print(f"{'Variável':<12} | {'Únicos':>6} | {'\"unknown\"':>10} | {'% unk':>7} | {'Categorias principais'}")
    print("-" * 88)
    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        vc = df[col].value_counts()
        unk_cnt = int(vc.get("unknown", 0))
        top_cats = ", ".join(list(vc.index[:4]))
        print(f"{col:<12} | {df[col].nunique():>6d} | {unk_cnt:>10d} | {100*unk_cnt/n_rows:>6.2f}% | {top_cats}")
    print("=" * 88 + "\n")

    return {"n_rows": n_rows, "n_dups": n_dups, "pdays_neg1": pdays_neg1}


def inspect_ctg(X_df: pd.DataFrame, y_ser: pd.Series, meta_df: pd.DataFrame) -> dict:
    """
    Executa a inspeção inicial completa do dataset Cardiotocography (Step 1):
    estatísticas das 21 variáveis, distribuição das 3 classes NSP, duplicados e IDs.

    Parâmetros:
        - X_df : pd.DataFrame (DataFrame com as 21 features do CTG)
        - y_ser : pd.Series (Série com o alvo NSP, ajustado para 0, 1, 2)
        - meta_df : pd.DataFrame (DataFrame com os identificadores FileName, SegFile e CLASS para análise de leakage)
    Retorna:
        - dict : dicionário com estatísticas resumidas (n_rows, n_dups_x, n_dups_xy)
    """
    n_rows, n_cols = X_df.shape
    n_dups_x = int(X_df.duplicated().sum())
    full_tmp = X_df.copy()
    full_tmp["NSP"] = y_ser
    n_dups_xy = int(full_tmp.duplicated().sum())

    class_names = {0: "1 (Normal)", 1: "2 (Suspect)", 2: "3 (Pathologic)"}
    vc = y_ser.value_counts().sort_index()

    print("=" * 88)
    print(f" INSPEÇÃO INICIAL: Cardiotocography (N = {n_rows} observações, {n_cols} features)")
    print("=" * 88)
    print(f"Gravações únicas (FileName) : {meta_df['FileName'].nunique()} em {n_rows} segmentos")
    print(f"Duplicados (só 21 features) : {n_dups_x} (com mesmo NSP: {n_dups_xy} | NSP distinto: {n_dups_x - n_dups_xy})")
    print("Distribuição Alvo (NSP):")
    for k, cnt in vc.items():
        print(f"  Classe {class_names[k]:<15}: {cnt:4d} ({100*cnt/n_rows:.2f}%)")

    print("\n--- Estatísticas das 21 Features ---")
    print(f"{'Variável':<10} | {'Mín':>9} | {'Mediana':>9} | {'Média':>9} | {'Std':>9} | {'Máx':>9} | {'NaNs':>4}")
    print("-" * 88)
    for col in X_df.columns:
        s = X_df[col]
        print(f"{col:<10} | {s.min():>9.4f} | {s.median():>9.4f} | {s.mean():>9.4f} | "
              f"{s.std():>9.4f} | {s.max():>9.4f} | {s.isna().sum():>4d}")
    print("=" * 88 + "\n")

    return {"n_rows": n_rows, "n_dups_x": n_dups_x, "n_dups_xy": n_dups_xy}

# STEP 2
def eda_bank(df: pd.DataFrame, fig_dir: str) -> dict:
    """
    Gera e guarda todos os gráficos e estatísticas da EDA do Bank Marketing:
      1. eda_bank_target_unk_rates.png : Distribuição do alvo, frequência de 'unknown' e taxa de subscrição por categoria (job, month, poutcome, contact, education, housing).
      2. eda_bank_num_hist_box.png     : Histogramas das 7 numéricas + distribuições por classe e verificação de outliers.
      3. eda_bank_cat_bars.png         : Gráficos de barras das 9 variáveis categóricas.
      4. eda_bank_corr.png             : Matriz de correlação de Pearson das variáveis numéricas.

    Parâmetros:
        - df : pd.DataFrame (DataFrame limpo devolvido por load_bank)
        - fig_dir : str (diretoria onde as figuras PNG serão guardadas)
    Retorna:
        - eda_summary : dict (dicionário com matriz de correlação e contagem de outliers por variável numérica)
    """
    os.makedirs(fig_dir, exist_ok=True)
    df_tmp = df.copy()
    df_tmp["y_bin"] = (df_tmp["y"] == "yes").astype(int)

    num_cols = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
    cat_cols = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]

# 1. Distribuição do alvo, Frequência de 'unknown' e Taxas de Subscrição por Categoria
    fig, axes = plt.subplots(2, 4, figsize=(18, 8.5))
    axes = axes.ravel()

    # 1a. Bar chart do alvo com contagens
    vc_y = df_tmp["y"].value_counts()
    bars = axes[0].bar(vc_y.index, vc_y.values, color=["#4C72B0", "#DD8452"], edgecolor="black")
    axes[0].set_title("Distribuição do Alvo (y)", fontweight="bold")
    axes[0].set_ylabel("Contagem")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 60,
                     f"{int(b.get_height())} ({100*b.get_height()/len(df_tmp):.1f}%)",
                     ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, vc_y.max() * 1.15)
    axes[0].grid(axis="y", linestyle="--", alpha=0.5)

    # 1b. Frequência de valores 'unknown'
    unk_counts = {c: int((df_tmp[c] == "unknown").sum()) for c in cat_cols if (df_tmp[c] == "unknown").sum() > 0}
    unk_ser = pd.Series(unk_counts).sort_values(ascending=False)
    b_unk = axes[1].bar(unk_ser.index, unk_ser.values, color="#8172B3", edgecolor="black")
    axes[1].set_title("Frequência de 'unknown'", fontweight="bold")
    axes[1].set_ylabel("Registos")
    for b in b_unk:
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 50,
                     f"{int(b.get_height())}\n({100*b.get_height()/len(df_tmp):.1f}%)",
                     ha="center", fontsize=8)
    axes[1].set_ylim(0, unk_ser.max() * 1.22)
    axes[1].grid(axis="y", linestyle="--", alpha=0.5)

    # 1c. Taxa de subscrição por categoria (job, month, poutcome, contact, education, housing)
    rate_cols = ["job", "month", "poutcome", "contact", "education", "housing"]
    month_order = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    for idx, col in enumerate(rate_cols):
        ax = axes[idx + 2]
        if col == "month":
            rates = df_tmp.groupby(col)["y_bin"].mean().reindex(month_order) * 100
        else:
            rates = df_tmp.groupby(col)["y_bin"].mean().sort_values(ascending=False) * 100
        ax.bar(rates.index, rates.values, color="#55A868", edgecolor="black")
        ax.axhline(100 * df_tmp["y_bin"].mean(), color="red", linestyle="--", linewidth=1, label="Média global (11.5%)")
        ax.set_title(f"Taxa de Subscrição: {col}", fontweight="bold")
        ax.set_ylabel("Subscrição (%)")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        if idx == 0:
            ax.legend(fontsize=7.5)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_bank_target_unk_rates.png"), dpi=300)
    plt.show()
    plt.close(fig)

# 2. Histogramas das 7 Numéricas (linha 1) + Distribuição por Classe (linha 2)
    fig, axes = plt.subplots(2, 7, figsize=(21, 6.8))
    outlier_summary = {}
    for j, col in enumerate(num_cols):
        # Linha superior: Histograma global
        axes[0, j].hist(df_tmp[col], bins=25, color="#4C72B0", edgecolor="white")
        axes[0, j].set_title(f"Hist: {col}", fontsize=9.5, fontweight="bold")
        if j == 0:
            axes[0, j].set_ylabel("Frequência")
        axes[0, j].grid(axis="y", linestyle="--", alpha=0.4)

        # Linha inferior: Boxplot por classe y (com escala symlog para variáveis muito assimétricas)
        sns.boxplot(data=df_tmp, x="y", y=col, hue="y", palette=["#4C72B0", "#DD8452"],
                    legend=False, ax=axes[1, j], fliersize=2)
        if col in ["balance", "duration", "pdays"]:
            axes[1, j].set_yscale("symlog")
        axes[1, j].set_title(f"{col} por Classe", fontsize=9.5, fontweight="bold")
        axes[1, j].set_xlabel("")
        if j > 0:
            axes[1, j].set_ylabel("")
        axes[1, j].grid(axis="y", linestyle="--", alpha=0.4)

        # Contagem de outliers via regra IQR
        q25, q75 = np.percentile(df_tmp[col], [25, 75])
        iqr = q75 - q25
        out_cnt = int(((df_tmp[col] < q25 - 1.5 * iqr) | (df_tmp[col] > q75 + 1.5 * iqr)).sum())
        outlier_summary[col] = {"count": out_cnt, "pct": 100.0 * out_cnt / len(df_tmp)}

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_bank_num_hist_box.png"), dpi=300)
    plt.show()
    plt.close(fig)

    # 3. Gráficos de Barras de todas as 9 Variáveis Categóricas
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes = axes.ravel()
    for j, col in enumerate(cat_cols):
        vc = df_tmp[col].value_counts()
        if col == "month":
            vc = vc.reindex(month_order)
        axes[j].bar(vc.index, vc.values, color="#64B5CD", edgecolor="black")
        axes[j].set_title(f"Distribuição: {col}", fontweight="bold")
        axes[j].set_ylabel("Contagem")
        axes[j].tick_params(axis="x", rotation=40, labelsize=8.5)
        axes[j].grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_bank_cat_bars.png"), dpi=300)
    plt.show()
    plt.close(fig)

    # 4. Matriz de Correlação das Variáveis Numéricas
    corr_mat = df_tmp[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriz de Correlação (Variáveis Numéricas) - Bank", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_bank_corr.png"), dpi=300)
    plt.show()
    plt.close(fig)

    return {"corr_mat": corr_mat, "outliers": outlier_summary}


def eda_ctg(X_df: pd.DataFrame, y_ser: pd.Series, fig_dir: str) -> dict:
    """
    Gera e guarda todos os gráficos e estatísticas da EDA do Cardiotocography (CTG):
      1. eda_ctg_target_and_hist.png  : Bar chart do alvo NSP + histogramas das 21 variáveis e verificações de outliers.
      2. eda_ctg_boxplots_by_class.png: Boxplots das 21 variáveis por classe NSP.
      3. eda_ctg_corr.png             : Matriz de correlação 21x21 anotada.
      4. eda_ctg_pairplot.png         : Pairplot de 6 variáveis relevantes coloridas por classe.

    Parâmetros:
        - X_df : pd.DataFrame (DataFrame com as 21 features do CTG)
        - y_ser : pd.Series (Série com o alvo NSP, ajustado para 0, 1, 2)
        - fig_dir : str (diretoria onde as figuras PNG serão guardadas)
    Retorna:
        - eda_summary : dict (dicionário com matriz de correlação, pares fortemente correlacionados e contagem de outliers por variável)
    """
    os.makedirs(fig_dir, exist_ok=True)
    df_tmp = X_df.copy()
    label_map = {0: "Normal (1)", 1: "Suspect (2)", 2: "Pathologic (3)"}
    df_tmp["Estado Fetal"] = y_ser.map(label_map)
    feats = list(X_df.columns)

# 1. Alvo NSP + Histogramas das 21 Features (grelha 4 x 6 = 24 subplots)
    fig, axes = plt.subplots(4, 6, figsize=(20, 13))
    axes = axes.ravel()

    vc = y_ser.value_counts().sort_index()
    bars = axes[0].bar(["Normal (1)", "Suspect (2)", "Pathologic (3)"], vc.values,
                       color=["#55A868", "#DD8452", "#C44E52"], edgecolor="black")
    axes[0].set_title("Alvo: NSP", fontweight="bold", color="#C44E52")
    axes[0].set_ylabel("Contagem")
    for b in bars:
        axes[0].text(b.get_x() + b.get_width() / 2, b.get_height() + 30,
                     f"{int(b.get_height())}\n({100*b.get_height()/len(y_ser):.1f}%)",
                     ha="center", fontsize=7.5, fontweight="bold")
    axes[0].set_ylim(0, vc.max() * 1.22)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Verificação de outliers via regra IQR para cada feature
    outlier_summary = {}
    for j, col in enumerate(feats):
        ax = axes[j + 1]
        ax.hist(df_tmp[col], bins=22, color="#4C72B0", edgecolor="white")
        ax.set_title(col, fontsize=9.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.4)

        q25, q75 = np.percentile(df_tmp[col], [25, 75])
        iqr = q75 - q25
        out_cnt = int(((df_tmp[col] < q25 - 1.5 * iqr) | (df_tmp[col] > q75 + 1.5 * iqr)).sum())
        outlier_summary[col] = {"count": out_cnt, "pct": 100.0 * out_cnt / len(df_tmp)}

    for k in range(22, 24):
        axes[k].axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_ctg_target_and_hist.png"), dpi=300)
    plt.show()
    plt.close(fig)

# 2. Distribuição das 21 Variáveis por Classe (Boxplots 3 x 7)
    fig, axes = plt.subplots(3, 7, figsize=(21, 10.5))
    axes = axes.ravel()
    palette = {"Normal (1)": "#55A868", "Suspect (2)": "#DD8452", "Pathologic (3)": "#C44E52"}
    for j, col in enumerate(feats):
        sns.boxplot(data=df_tmp, x="Estado Fetal", y=col, hue="Estado Fetal",
                    palette=palette, legend=False, ax=axes[j], fliersize=1.8)
        axes[j].set_title(col, fontsize=9.5, fontweight="bold")
        axes[j].set_xlabel("")
        axes[j].set_ylabel("")
        axes[j].set_xticks([0, 1, 2])
        axes[j].set_xticklabels(["N", "S", "P"], fontsize=8)
        axes[j].grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_ctg_boxplots_by_class.png"), dpi=300)
    plt.show()
    plt.close(fig)

# 3. Matriz de Correlação 21x21
    corr_mat = X_df.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", annot_kws={"size": 7},
                cmap="coolwarm", vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriz de Correlação (21 Features) - Cardiotocography", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_ctg_corr.png"), dpi=300)
    plt.show()
    plt.close(fig)

    # Identifica pares fortemente correlacionados (|r| >= 0.65)
    strong_pairs = []
    for i in range(len(feats)):
        for j in range(i + 1, len(feats)):
            r = corr_mat.iloc[i, j]
            if abs(r) >= 0.65:
                strong_pairs.append((feats[i], feats[j], float(r)))
    strong_pairs.sort(key=lambda x: abs(x[2]), reverse=True)

# 4. Pairplot de 6 variáveis relevantes coloridas por classe
    selected_vars = ["ASTV", "ALTV", "MSTV", "DP", "AC", "Mean"]
    g = sns.pairplot(df_tmp[selected_vars + ["Estado Fetal"]], hue="Estado Fetal",
                     palette=palette, diag_kind="kde", plot_kws={"alpha": 0.55, "s": 16})
    g.figure.suptitle("Pairplot de Variáveis Relevantes por Estado Fetal - CTG", y=1.02, fontweight="bold")
    g.savefig(os.path.join(fig_dir, "eda_ctg_pairplot.png"), dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(g.figure)

    return {"corr_mat": corr_mat, "strong_pairs": strong_pairs, "outliers": outlier_summary}


# STEP 3 & STEP 4

def stratified_split_indices(y: np.ndarray,ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calcula índices para partição estratificada (treino / validação / teste)
    preservando as proporções de cada classe em todos os subconjuntos.

    Parâmetros:
        - y : np.ndarray (vetor 1D com rótulos inteiros 0..K-1)
        - ratios : tuple (proporções de treino, validação, teste)
        - seed : int (seed fixa para reprodutibilidade)
    Retorna:
        - idx_tr, idx_va, idx_te : tuple de np.ndarray (índices inteiros)
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)

    tr_list, va_list, te_list = [], [], []
    for c in classes:
        c_idx = np.where(y == c)[0]
        c_idx = rng.permutation(c_idx)
        n_c = len(c_idx)

        n_tr = int(round(ratios[0] * n_c))
        n_va = int(round(ratios[1] * n_c))

        tr_list.append(c_idx[:n_tr])
        va_list.append(c_idx[n_tr:n_tr + n_va])
        te_list.append(c_idx[n_tr + n_va:])

    idx_tr = rng.permutation(np.concatenate(tr_list))
    idx_va = rng.permutation(np.concatenate(va_list))
    idx_te = rng.permutation(np.concatenate(te_list))
    return idx_tr, idx_va, idx_te


def compute_class_weights(y_tr: np.ndarray, num_classes: int) -> np.ndarray:
    """
    Calcula os pesos de classe w_c = n / (K * n_c) exclusivamente no treino.

    Parâmetros:
        - y_tr : np.ndarray (rótulos inteiros 0..K-1 no conjunto de treino)
        - num_classes : int (número total de classes K)
    Retorna:
        - weights : np.ndarray (vetor float64 de tamanho K)
    """
    n_total = len(y_tr)
    weights = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        n_c = np.sum(y_tr == c)
        weights[c] = n_total / (num_classes * max(1, n_c))
    return weights


def prepare_bank_data(df: pd.DataFrame,ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),seed: int = 42,include_duration: bool = False) -> dict:
    """
    Executa a partição estratificada (Step 4) e o pré-processamento completo (Step 3)
    do dataset Bank Marketing, ajustando todas as estatísticas APENAS no treino.

    Transformações aplicadas:
      - Alvo y: 'yes' -> 1.0, 'no' -> 0.0 (float64, shape (N, 1)).
      - Exclusão de 'duration' por omissão (conhecida apenas após a chamada).
      - Tratamento de pdays = -1: criação de indicador binário 'prev_contacted' (pdays != -1)
        e substituição de -1 por 0 antes da normalização.
      - Transformação de assimetria: signed log1p em 'balance' e log1p em 'campaign',
        'previous' (e 'duration' se incluída).
      - Binárias ('default', 'housing', 'loan'): mapeamento 'yes' -> 1.0, 'no' -> 0.0.
      - Categóricas nominais ('job', 'marital', 'education', 'contact', 'month', 'poutcome'):
        manutenção de 'unknown' como categoria explícita e One-Hot Encoding ajustado
        apenas nas categorias vistas no treino (categorias novas -> vetor zero).
      - Normalização Z-score aplicada apenas às colunas numéricas contínuas com média/std do treino.

    Parâmetros:
        - df : pd.DataFrame (DataFrame devolvido por load_bank)
        - ratios : tuple (proporções 70/15/15)
        - seed : int (seed fixa)
        - include_duration : bool (False para modelo realista; True para estudo opcional)
    Retorna:
        - data : dict (matrizes X_tr, Y_tr, X_va, Y_va, X_te, Y_te, nomes das features, pesos e índices)
    """
    y_all = (df["y"].values == "yes").astype(np.int64)
    idx_tr, idx_va, idx_te = stratified_split_indices(y_all, ratios=ratios, seed=seed)

    def _extract_raw_blocks(sub_df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        # 1. Numéricas com tratamento de pdays=-1 e mitigação de assimetria
        age = sub_df["age"].values.astype(np.float64)
        bal = sub_df["balance"].values.astype(np.float64)
        bal_log = np.sign(bal) * np.log1p(np.abs(bal))
        day = sub_df["day"].values.astype(np.float64)
        camp_log = np.log1p(sub_df["campaign"].values.astype(np.float64))

        pdays_raw = sub_df["pdays"].values.astype(np.float64)
        prev_contacted = (pdays_raw != -1.0).astype(np.float64)
        pdays_clean = np.where(pdays_raw == -1.0, 0.0, pdays_raw)
        prev_log = np.log1p(sub_df["previous"].values.astype(np.float64))

        cols = [age, bal_log, day, camp_log, pdays_clean, prev_log]
        names = ["age", "signed_log_balance", "day", "log_campaign", "pdays_clean", "log_previous"]

        if include_duration:
            dur_log = np.log1p(sub_df["duration"].values.astype(np.float64))
            cols.append(dur_log)
            names.append("log_duration")

        # Indicadores binários diretos (não escalados por Z-score para preservar {0, 1})
        bin_cols = ["default", "housing", "loan"]
        bin_arrays = [prev_contacted]
        bin_names = ["prev_contacted"]
        for bc in bin_cols:
            bin_arrays.append((sub_df[bc].values == "yes").astype(np.float64))
            bin_names.append(f"{bc}_yes")

        X_num = np.column_stack(cols)
        X_bin = np.column_stack(bin_arrays)
        return X_num, X_bin, names, bin_names

    X_num_tr, X_bin_tr, num_names, bin_names = _extract_raw_blocks(df.iloc[idx_tr])
    X_num_va, X_bin_va, _, _ = _extract_raw_blocks(df.iloc[idx_va])
    X_num_te, X_bin_te, _, _ = _extract_raw_blocks(df.iloc[idx_te])

    # Z-score ajustado exclusivamente no conjunto de treino
    num_mean = np.mean(X_num_tr, axis=0)
    num_std = np.std(X_num_tr, axis=0)
    num_std[num_std == 0.0] = 1.0

    X_num_tr_sc = (X_num_tr - num_mean) / num_std
    X_num_va_sc = (X_num_va - num_mean) / num_std
    X_num_te_sc = (X_num_te - num_mean) / num_std

    # One-Hot Encoding ajustado exclusivamente nas categorias vistas no treino
    ohe_cols = ["job", "marital", "education", "contact", "month", "poutcome"]
    learned_categories = {}
    ohe_names = []
    for col in ohe_cols:
        cats = sorted(df.iloc[idx_tr][col].unique().tolist())
        learned_categories[col] = cats
        for cat in cats:
            ohe_names.append(f"{col}_{cat}")

    def _encode_ohe(sub_df: pd.DataFrame) -> np.ndarray:
        """
        Codifica as colunas categóricas em One-Hot Encoding, usando apenas as categorias aprendidas no treino.

        Parâmetros:
            - sub_df : pd.DataFrame (subconjunto de treino, validação ou teste)
        Retorna:
            - np.ndarray (matriz 2D com codificação OHE)
        """
        blocks = []
        for col in ohe_cols:
            cats = learned_categories[col]
            vals = sub_df[col].values
            mat = np.zeros((len(sub_df), len(cats)), dtype=np.float64)
            for j, cat in enumerate(cats):
                mat[:, j] = (vals == cat).astype(np.float64)
            blocks.append(mat)
        return np.hstack(blocks)

    X_ohe_tr = _encode_ohe(df.iloc[idx_tr])
    X_ohe_va = _encode_ohe(df.iloc[idx_va])
    X_ohe_te = _encode_ohe(df.iloc[idx_te])

    X_tr = np.hstack([X_num_tr_sc, X_bin_tr, X_ohe_tr]).astype(np.float64)
    X_va = np.hstack([X_num_va_sc, X_bin_va, X_ohe_va]).astype(np.float64)
    X_te = np.hstack([X_num_te_sc, X_bin_te, X_ohe_te]).astype(np.float64)

    Y_tr = y_all[idx_tr].reshape(-1, 1).astype(np.float64)
    Y_va = y_all[idx_va].reshape(-1, 1).astype(np.float64)
    Y_te = y_all[idx_te].reshape(-1, 1).astype(np.float64)

    class_weights = compute_class_weights(y_all[idx_tr], num_classes=2)

    return {
        "X_tr": X_tr, "Y_tr": Y_tr, "y_tr_int": y_all[idx_tr],
        "X_va": X_va, "Y_va": Y_va, "y_va_int": y_all[idx_va],
        "X_te": X_te, "Y_te": Y_te, "y_te_int": y_all[idx_te],
        "idx_tr": idx_tr, "idx_va": idx_va, "idx_te": idx_te,
        "feature_names": num_names + bin_names + ohe_names,
        "learned_categories": learned_categories,
        "scaler": {"mean": num_mean, "std": num_std},
        "class_weights": class_weights,
        "task": "binary"
    }


def prepare_ctg_data(X_df: pd.DataFrame,y_ser: pd.Series,meta_df: pd.DataFrame,ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),seed: int = 42) -> dict:
    """
    Executa a partição estratificada (Step 4) e a normalização Z-score (Step 3)
    do dataset Cardiotocography (21 features numéricas), ajustando estatísticas
    exclusivamente no treino e verificando a sobreposição de gravações (FileName).

    Parâmetros:
        - X_df : pd.DataFrame (2126 x 21 features numéricas)
        - y_ser : pd.Series (rótulos inteiros {0, 1, 2})
        - meta_df : pd.DataFrame (metadados com coluna FileName)
        - ratios : tuple (proporções 70/15/15)
        - seed : int (seed fixa)
    Retorna:
        - data : dict (matrizes X_tr, Y_tr_onehot, X_va, Y_va_onehot, X_te, Y_te_onehot, pesos, leakage info)
    """
    X_all = X_df.values.astype(np.float64)
    y_all = y_ser.values.astype(np.int64)
    idx_tr, idx_va, idx_te = stratified_split_indices(y_all, ratios=ratios, seed=seed)

    # Normalização Z-score calculada exclusivamente no treino
    x_mean = np.mean(X_all[idx_tr], axis=0)
    x_std = np.std(X_all[idx_tr], axis=0)
    x_std[x_std == 0.0] = 1.0

    X_tr = ((X_all[idx_tr] - x_mean) / x_std).astype(np.float64)
    X_va = ((X_all[idx_va] - x_mean) / x_std).astype(np.float64)
    X_te = ((X_all[idx_te] - x_mean) / x_std).astype(np.float64)

    def _to_onehot(y_int: np.ndarray, k: int = 3) -> np.ndarray:
        """
        Converte rótulos inteiros 0..K-1 em codificação One-Hot (matriz N x K).

        Parâmetros:
            - y_int : np.ndarray (vetor 1D com rótulos inteiros)
            - k : int (número de classes K)
        Retorna:
            - np.ndarray (matriz 2D com codificação One-Hot)
        """
        oh = np.zeros((len(y_int), k), dtype=np.float64)
        oh[np.arange(len(y_int)), y_int] = 1.0
        return oh

    Y_tr = _to_onehot(y_all[idx_tr], 3)
    Y_va = _to_onehot(y_all[idx_va], 3)
    Y_te = _to_onehot(y_all[idx_te], 3)

    # Análise de data leakage por gravação (FileName) entre subconjuntos
    files_tr = set(meta_df.iloc[idx_tr]["FileName"])
    files_va = set(meta_df.iloc[idx_va]["FileName"])
    files_te = set(meta_df.iloc[idx_te]["FileName"])

    leakage_info = {
        "unique_files_total": int(meta_df["FileName"].nunique()),
        "files_tr": len(files_tr),
        "files_va": len(files_va),
        "files_te": len(files_te),
        "overlap_tr_va": len(files_tr.intersection(files_va)),
        "overlap_tr_te": len(files_tr.intersection(files_te)),
        "pct_te_files_in_tr": 100.0 * len(files_tr.intersection(files_te)) / max(1, len(files_te))
    }

    class_weights = compute_class_weights(y_all[idx_tr], num_classes=3)

    return {
        "X_tr": X_tr, "Y_tr": Y_tr, "y_tr_int": y_all[idx_tr],
        "X_va": X_va, "Y_va": Y_va, "y_va_int": y_all[idx_va],
        "X_te": X_te, "Y_te": Y_te, "y_te_int": y_all[idx_te],
        "idx_tr": idx_tr, "idx_va": idx_va, "idx_te": idx_te,
        "feature_names": list(X_df.columns),
        "scaler": {"mean": x_mean, "std": x_std},
        "class_weights": class_weights,
        "leakage_info": leakage_info,
        "task": "multiclass"
    }


def print_split_summary(data: dict, dataset_name: str, class_labels: list[str]) -> None:
    """
    Imprime a tabela de distribuição de classes nos conjuntos de treino, validação e teste,
    bem como o número de features resultantes e os pesos de classe calculados no treino.

    Parâmetros:
        - data : dict (dicionário devolvido por prepare_bank_data ou prepare_ctg_data)
        - dataset_name : str (nome do dataset, ex: "Bank Marketing" ou "Cardiotocography")
        - class_labels : list[str] (rótulos das classes, ex: ["No", "Yes"] ou ["Normal", "Suspect", "Pathologic"])
    Retorna:
        - None (imprime diretamente no console)
    """
    print("=" * 88)
    print(f" PARTIÇÃO ESTRATIFICADA (70/15/15) E PRÉ-PROCESSAMENTO: {dataset_name}")
    print("=" * 88)
    print(f"Dimensão final das entradas (d) : {data['X_tr'].shape[1]} features")
    print(f"Pesos de classe (treino)        : {np.round(data['class_weights'], 4)}\n")

    print(f"{'Classe':<18} | {'Treino (70%)':>16} | {'Validação (15%)':>16} | {'Teste (15%)':>16} | {'Total':>8}")
    print("-" * 88)
    y_tr, y_va, y_te = data["y_tr_int"], data["y_va_int"], data["y_te_int"]
    for c_idx, c_name in enumerate(class_labels):
        n_tr = int(np.sum(y_tr == c_idx))
        n_va = int(np.sum(y_va == c_idx))
        n_te = int(np.sum(y_te == c_idx))
        n_tot = n_tr + n_va + n_te
        print(f"{c_name:<18} | {n_tr:4d} ({100*n_tr/len(y_tr):5.2f}%) | "
              f"{n_va:4d} ({100*n_va/len(y_va):5.2f}%) | "
              f"{n_te:4d} ({100*n_te/len(y_te):5.2f}%) | {n_tot:8d}")
    print("-" * 88)
    print(f"{'Total':<18} | {len(y_tr):4d} (100.0%) | {len(y_va):4d} (100.0%) | {len(y_te):4d} (100.0%) | "
          f"{len(y_tr)+len(y_va)+len(y_te):8d}")

    if "leakage_info" in data:
        lk = data["leakage_info"]
        print(f"\n[Análise de Leakage - Gravações FileName]")
        print(f"  Gravações únicas totais : {lk['unique_files_total']} "
              f"(Treino: {lk['files_tr']}, Val: {lk['files_va']}, Teste: {lk['files_te']})")
        print(f"  Gravações do Teste também presentes no Treino : {lk['overlap_tr_te']} "
              f"({lk['pct_te_files_in_tr']:.1f}% das gravações de teste)")
    print("=" * 88 + "\n")


# STEP 5
def build_arch(d_in: int, arch_id: str, d_out: int = 1) -> list[int]:
    """
    Constrói a lista de dimensões das camadas para as 3 arquiteturas do estudo:
      - A (Reference) : [d_in, 10, d_out]
      - B (Wide)      : [d_in, 100, d_out]
      - C (Deep)      : [d_in, 10, 10, ..., 10 (10x), d_out]
    
    Parâmetros:
        - d_in : int (dimensão de entrada)
        - arch_id : str (identificador da arquitetura: 'A', 'B' ou 'C')
        - d_out : int (dimensão de saída, default=1)
    Retorna:
        - list[int] (lista de dimensões das camadas)
    """
    n_hidden = 10
    aid = arch_id.strip().upper()
    if aid == "A":
        return [d_in, n_hidden, d_out]
    elif aid == "B":
        return [d_in, 10 * n_hidden, d_out]
    elif aid == "C":
        return [d_in] + [n_hidden] * 10 + [d_out]
    else:
        raise ValueError(f"Arquitetura inválida '{arch_id}'. Escolha 'A', 'B' ou 'C'.")


def init_params(layers: list[int], seed: int) -> np.ndarray:
    """
    Inicializa pesos e biases num vetor 1D theta usando Glorot/Xavier uniforme.

    Parâmetros:
        - layers : list[int] (lista de dimensões das camadas)
        - seed : int (seed fixa para reprodutibilidade)
    Retorna:
        - theta : np.ndarray (vetor 1D com todos os parâmetros concatenados)
    """
    rng = np.random.default_rng(seed)
    total_params = sum(layers[l] * layers[l + 1] + layers[l + 1] for l in range(len(layers) - 1))
    theta = np.zeros(total_params, dtype=np.float64)

    idx = 0
    for l in range(len(layers) - 1):
        n_in, n_out = layers[l], layers[l + 1]
        limit = np.sqrt(6.0 / (n_in + n_out))
        W = rng.uniform(-limit, limit, size=(n_in, n_out))
        b = np.zeros(n_out, dtype=np.float64)

        n_w = n_in * n_out
        theta[idx : idx + n_w] = W.ravel()
        idx += n_w
        theta[idx : idx + n_out] = b
        idx += n_out

    return theta


def unpack_params(theta: np.ndarray, layers: list[int]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """
    Desempacota o vetor 1D theta nas listas de matrizes W e vetores b.

    Parâmetros:
        - theta : np.ndarray (vetor 1D com todos os parâmetros concatenados)
        - layers : list[int] (lista de dimensões das camadas)
    Retorna:
        - W_list : list[np.ndarray] (lista de matrizes de pesos)
        - b_list : list[np.ndarray] (lista de vetores de bias)
    """
    W_list, b_list = [], []
    idx = 0
    for l in range(len(layers) - 1):
        n_in, n_out = layers[l], layers[l + 1]
        n_w = n_in * n_out
        W_list.append(theta[idx : idx + n_w].reshape(n_in, n_out))
        idx += n_w
        b_list.append(theta[idx : idx + n_out].reshape(1, n_out))
        idx += n_out
    return W_list, b_list


def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Calcula sigmoid(z) de forma numericamente estável.

    Parâmetros:
        - z : np.ndarray (vetor ou matriz de entrada)
    Retorna:
        - np.ndarray (mesma forma de z com valores de sigmoid)
    """
    z = np.asarray(z, dtype=np.float64)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_z = np.exp(z[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def stable_softmax(z: np.ndarray) -> np.ndarray:
    """
    Calcula softmax(z) linha a linha usando o deslocamento pelo máximo.

    Parâmetros:
        - z : np.ndarray (matriz 2D de logits)
    Retorna:
        - np.ndarray (mesma forma de z com valores de softmax)
    """
    z_shift = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shift)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def forward_pass(theta: np.ndarray,layers: list[int],X: np.ndarray,task: str = "binary") -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    """
    Propagação direta (tanh nas camadas escondidas; logits e probabilidades na saída).

    Parâmetros:
        - theta : np.ndarray (vetor 1D com todos os parâmetros concatenados)
        - layers : list[int] (lista de dimensões das camadas)
        - X : np.ndarray (matriz de entrada N x d_in)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
    Retorna:
        - probs  : probabilidades previstas (N x 1 para binary; N x K para multiclass)
        - logits : valores lineares da última camada Z_L
        - A_list : ativações de cada camada (A_list[0] = X)
        - W_list : matrizes de pesos de cada camada
    """
    num_layers = len(layers) - 1
    A_list = [X]
    W_list = []

    idx = 0
    for l in range(num_layers):
        n_in, n_out = layers[l], layers[l + 1]
        n_w = n_in * n_out

        W = theta[idx : idx + n_w].reshape(n_in, n_out)
        idx += n_w
        b = theta[idx : idx + n_out].reshape(1, n_out)
        idx += n_out

        W_list.append(W)
        Z = A_list[l] @ W + b
        if l < num_layers - 1:
            A_list.append(np.tanh(Z))
        else:
            logits = Z
            A_list.append(logits)

    if task == "binary":
        probs = stable_sigmoid(logits)
    elif task == "multiclass":
        probs = stable_softmax(logits)
    else:
        raise ValueError(f"Tarefa desconhecida '{task}'. Use 'binary' ou 'multiclass'.")

    return probs, logits, A_list, W_list



def loss_grad(theta: np.ndarray,layers: list[int],X: np.ndarray,Y: np.ndarray,task: str = "binary",sample_weights: np.ndarray | None = None) -> tuple[float, np.ndarray]:
    """
    Calcula a Cross-Entropy (binária ou categórica) de forma numericamente estável
    diretamente a partir dos logits e o gradiente analítico exato em relação a theta.
    
    Parâmetros:
        - theta : np.ndarray (vetor 1D com todos os parâmetros concatenados)
        - layers : list[int] (lista de dimensões das camadas)
        - X : np.ndarray (matriz de entrada N x d_in)
        - Y : np.ndarray (matriz de rótulos N x 1 para binary; N x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - loss : float (valor da função de perda média ponderada)
        - grad : np.ndarray (vetor 1D com o gradiente em relação a theta)
    """
    N = X.shape[0]
    probs, logits, A_list, W_list = forward_pass(theta, layers, X, task=task)

    if sample_weights is None:
        w = np.ones((N, 1), dtype=np.float64)
    else:
        w = np.asarray(sample_weights, dtype=np.float64).reshape(N, 1)

    if task == "binary":
        # BCE estável a partir dos logits: max(z, 0) - z*y + log(1 + exp(-|z|))
        per_sample_loss = np.maximum(logits, 0.0) - logits * Y + np.log1p(np.exp(-np.abs(logits)))
        loss = float(np.sum(w * per_sample_loss) / N)
        delta = (w * (probs - Y)) / N
    elif task == "multiclass":
        # CCE estável a partir dos logits via log-sum-exp
        z_max = np.max(logits, axis=1, keepdims=True)
        z_shift = logits - z_max
        log_sum_exp = z_max + np.log(np.sum(np.exp(z_shift), axis=1, keepdims=True))
        log_probs = logits - log_sum_exp
        per_sample_loss = -np.sum(Y * log_probs, axis=1, keepdims=True)
        loss = float(np.sum(w * per_sample_loss) / N)
        delta = (w * (probs - Y)) / N
    else:
        raise ValueError(f"Tarefa desconhecida '{task}'.")

    # Backpropagation
    num_layers = len(layers) - 1
    grad = np.zeros_like(theta)
    idx_end = len(theta)

    for l in range(num_layers - 1, -1, -1):
        dW = A_list[l].T @ delta
        db = np.sum(delta, axis=0)

        n_b = db.size
        n_w = dW.size

        grad[idx_end - n_b : idx_end] = db.ravel()
        idx_end -= n_b

        grad[idx_end - n_w : idx_end] = dW.ravel()
        idx_end -= n_w

        if l > 0:
            delta = (delta @ W_list[l].T) * (1.0 - A_list[l] ** 2)

    return loss, grad


def check_gradient(layers: list[int],X: np.ndarray,Y: np.ndarray,task: str = "binary",seed: int = 42,eps_fd: float = 1e-6) -> float:
    """
    Verifica o gradiente analítico contra diferenças finitas centradas para todos os
    pesos e biases, devolvendo o erro relativo máximo: |g_ana - g_num| / max(|g_ana| + |g_num|, 1e-12).
    
    Parâmetros:
        - layers : list[int] (lista de dimensões das camadas)
        - X : np.ndarray (matriz de entrada N x d_in)
        - Y : np.ndarray (matriz de rótulos N x 1 para binary; N x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - seed : int (seed fixa para inicialização dos parâmetros)
        - eps_fd : float (passo para diferenças finitas)
    Retorna:
        - max_rel_error : float (erro relativo máximo entre gradiente analítico e numérico)
    """
    theta = init_params(layers, seed)
    _, g_ana = loss_grad(theta, layers, X, Y, task=task)

    n_params = len(theta)
    g_num = np.zeros(n_params, dtype=np.float64)

    for i in range(n_params):
        orig_val = theta[i]

        theta[i] = orig_val + eps_fd
        L_plus, _ = loss_grad(theta, layers, X, Y, task=task)

        theta[i] = orig_val - eps_fd
        L_minus, _ = loss_grad(theta, layers, X, Y, task=task)

        theta[i] = orig_val
        g_num[i] = (L_plus - L_minus) / (2.0 * eps_fd)

    denom = np.maximum(np.abs(g_ana) + np.abs(g_num), 1e-12)
    rel_errors = np.abs(g_ana - g_num) / denom
    return float(np.max(rel_errors))


def _binary_roc_auc_from_scratch(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """
    Calcula a área sob a curva ROC (AUC) de raiz usando ordenação e atribuição
    de postos médios (average ranks) para empates (estatística U de Mann-Whitney).

    Parâmetros:
        - y_true_bin : np.ndarray (rótulos binários 0/1)
        - y_score : np.ndarray (pontuações contínuas do modelo)
    Retorna:
        - auc : float (valor da AUC entre 0.0 e 1.0)
    """
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = int(np.sum(y_true_bin == 1))
    n_neg = int(np.sum(y_true_bin == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true_bin[order]

    n = len(y_score)
    ranks = np.zeros(n, dtype=np.float64)

    # Atribui ranks 1..n com média em grupos empatados
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[i:j] = avg_rank
        i = j

    sum_pos_ranks = np.sum(ranks[sorted_labels == 1])
    auc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def compute_classification_metrics(y_true: np.ndarray,y_prob: np.ndarray,task: str = "binary",threshold: float = 0.5) -> dict:
    """
    Implementação de raiz (NumPy) de todas as métricas de classificação exigidas:
      - Matriz de confusão (K x K)
      - Precision, Recall e F1 por classe
      - Precision, Recall e F1 (médias macro e micro)
      - Accuracy e Balanced Accuracy
      - ROC-AUC (binária; e multiclasse OvR macro e weighted)

    Parâmetros:
        - y_true : np.ndarray (rótulos verdadeiros 0..K-1)
        - y_prob : np.ndarray (probabilidades previstas N x 1 para binário; N x K para multiclasse)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - threshold : float (limiar para classificação binária)
    Retorna:
        - dict (dicionário com todas as métricas calculadas)
    """
    y_true = np.asarray(y_true, dtype=np.int64).ravel()

    if task == "binary":
        num_classes = 2
        p_pos = np.asarray(y_prob, dtype=np.float64).ravel()
        y_pred = (p_pos >= threshold).astype(np.int64)
        prob_mat = np.column_stack([1.0 - p_pos, p_pos])
    elif task == "multiclass":
        prob_mat = np.asarray(y_prob, dtype=np.float64)
        num_classes = prob_mat.shape[1]
        y_pred = np.argmax(prob_mat, axis=1).astype(np.int64)
    else:
        raise ValueError(f"Tarefa desconhecida '{task}'.")

    # 1. Matriz de Confusão (linhas = real, colunas = previsto)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    # 2. Métricas por classe
    tp = np.diag(cm).astype(np.float64)
    fp = np.sum(cm, axis=0).astype(np.float64) - tp
    fn = np.sum(cm, axis=1).astype(np.float64) - tp
    support = np.sum(cm, axis=1).astype(np.float64)

    precision_per_class = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall_per_class = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1_per_class = np.divide(
        2.0 * precision_per_class * recall_per_class,
        precision_per_class + recall_per_class,
        out=np.zeros_like(tp),
        where=(precision_per_class + recall_per_class) > 0
    )

    # 3. Médias Macro e Micro
    precision_macro = float(np.mean(precision_per_class))
    recall_macro = float(np.mean(recall_per_class))
    f1_macro = float(np.mean(f1_per_class))

    tp_sum = float(np.sum(tp))
    fp_sum = float(np.sum(fp))
    fn_sum = float(np.sum(fn))

    precision_micro = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0.0
    recall_micro = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0.0
    f1_micro = (
        2.0 * precision_micro * recall_micro / (precision_micro + recall_micro)
        if (precision_micro + recall_micro) > 0 else 0.0
    )

    # 4. Accuracy e Balanced Accuracy (média dos recalls por classe)
    accuracy = float(tp_sum / len(y_true)) if len(y_true) > 0 else 0.0
    balanced_accuracy = recall_macro

    # 5. ROC-AUC
    if task == "binary":
        roc_auc = _binary_roc_auc_from_scratch(y_true, p_pos)
        roc_auc_ovr_macro = roc_auc
        roc_auc_ovr_weighted = roc_auc
    else:
        aucs = np.zeros(num_classes, dtype=np.float64)
        for c in range(num_classes):
            y_bin_c = (y_true == c).astype(np.int64)
            aucs[c] = _binary_roc_auc_from_scratch(y_bin_c, prob_mat[:, c])
        roc_auc_ovr_macro = float(np.mean(aucs))
        roc_auc_ovr_weighted = float(np.sum(aucs * support) / np.sum(support))
        roc_auc = roc_auc_ovr_macro

    return {
        "confusion_matrix": cm,
        "precision_per_class": precision_per_class,
        "recall_per_class": recall_per_class,
        "f1_per_class": f1_per_class,
        "precision_macro": precision_macro,
        "recall_macro": recall_macro,
        "f1_macro": f1_macro,
        "precision_micro": float(precision_micro),
        "recall_micro": float(recall_micro),
        "f1_micro": float(f1_micro),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": roc_auc,
        "roc_auc_ovr_macro": roc_auc_ovr_macro,
        "roc_auc_ovr_weighted": roc_auc_ovr_weighted,
        # Atalhos para classe positiva (binário)
        "precision_pos": float(precision_per_class[1]),
        "recall_pos": float(recall_per_class[1]),
        "f1_pos": float(f1_per_class[1]),
    }


def verify_metrics_against_sklearn(y_true: np.ndarray,y_prob: np.ndarray,task: str = "binary",threshold: float = 0.5) -> dict:
    """
    Compara numa execução única todas as métricas calculadas de raiz com as
    equivalentes do scikit-learn, devolvendo a diferença absoluta máxima.

    Parâmetros:
        - y_true : np.ndarray (rótulos verdadeiros 0..K-1)
        - y_prob : np.ndarray (probabilidades previstas N x 1 para binário; N x K para multiclasse)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - threshold : float (limiar para classificação binária)
    Retorna:
        - dict (dicionário com a diferença máxima, diferenças individuais e métricas de raiz)
    """
    from sklearn.metrics import (
        confusion_matrix,
        precision_score,
        recall_score,
        f1_score,
        balanced_accuracy_score,
        roc_auc_score,
    )

    m_ours = compute_classification_metrics(y_true, y_prob, task=task, threshold=threshold)
    y_true = np.asarray(y_true, dtype=np.int64).ravel()

    if task == "binary":
        p_pos = np.asarray(y_prob, dtype=np.float64).ravel()
        y_pred = (p_pos >= threshold).astype(np.int64)
        sk_auc_macro = roc_auc_score(y_true, p_pos)
        sk_auc_weighted = sk_auc_macro
    else:
        prob_mat = np.asarray(y_prob, dtype=np.float64)
        y_pred = np.argmax(prob_mat, axis=1).astype(np.int64)
        sk_auc_macro = roc_auc_score(y_true, prob_mat, multi_class="ovr", average="macro")
        sk_auc_weighted = roc_auc_score(y_true, prob_mat, multi_class="ovr", average="weighted")

    sk_cm = confusion_matrix(y_true, y_pred)
    cm_diff = float(np.max(np.abs(m_ours["confusion_matrix"] - sk_cm)))

    diffs = {
        "confusion_matrix": cm_diff,
        "precision_macro": abs(m_ours["precision_macro"] - precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": abs(m_ours["recall_macro"] - recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": abs(m_ours["f1_macro"] - f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision_micro": abs(m_ours["precision_micro"] - precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "recall_micro": abs(m_ours["recall_micro"] - recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_micro": abs(m_ours["f1_micro"] - f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "balanced_accuracy": abs(m_ours["balanced_accuracy"] - balanced_accuracy_score(y_true, y_pred)),
        "roc_auc_macro": abs(m_ours["roc_auc_ovr_macro"] - sk_auc_macro),
        "roc_auc_weighted": abs(m_ours["roc_auc_ovr_weighted"] - sk_auc_weighted),
    }
    max_diff = float(max(diffs.values()))
    return {"max_diff": max_diff, "diffs": diffs, "ours": m_ours}


# STEP 6
def train_gd(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    Mini-batch Gradient Descent otimizado com seleção pela menor cross-entropy de validação.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'lr', 'batch_size', 'max_epochs', 'eval_every', 'eval_tr', 'seed')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor cross-entropy de validação)
        - history : dict (dicionário com histórico de perdas, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    N = X_tr.shape[0]
    B = int(opts["batch_size"])
    lr = float(opts["lr"])
    max_epochs = int(opts["max_epochs"])
    eval_every = int(opts.get("eval_every", 1))
    eval_tr = bool(opts.get("eval_tr", True))

    rng = np.random.default_rng(int(opts["seed"]) + 1000)

    tr_loss = np.zeros(max_epochs, dtype=np.float64)
    va_loss = np.zeros(max_epochs, dtype=np.float64)
    epoch_eq = np.arange(1, max_epochs + 1, dtype=np.float64)

    curr_va, _ = loss_grad(theta, layers, X_va, Y_va, task=task)
    best_va_loss = curr_va
    best_theta = theta.copy()

    for ep in range(max_epochs):
        perm = rng.permutation(N)
        X_shuf = X_tr[perm]
        Y_shuf = Y_tr[perm]
        w_shuf = sample_weights[perm] if sample_weights is not None else None

        ep_loss_sum = 0.0
        for start_idx in range(0, N, B):
            end_idx = min(start_idx + B, N)
            bs = end_idx - start_idx
            w_batch = w_shuf[start_idx:end_idx] if w_shuf is not None else None
            b_loss, g = loss_grad(
                theta, layers,
                X_shuf[start_idx:end_idx],
                Y_shuf[start_idx:end_idx],
                task=task,
                sample_weights=w_batch
            )
            theta -= lr * g
            ep_loss_sum += b_loss * bs

        curr_tr = ep_loss_sum / N if eval_tr else 0.0

        if ((ep + 1) % eval_every == 0) or (ep + 1 == max_epochs):
            curr_va, _ = loss_grad(theta, layers, X_va, Y_va, task=task)
            if np.isfinite(curr_va) and curr_va < best_va_loss:
                best_va_loss = curr_va
                best_theta = theta.copy()

        tr_loss[ep] = curr_tr
        va_loss[ep] = curr_va

    return best_theta, {
        "tr_loss": tr_loss,
        "va_loss": va_loss,
        "epoch_eq": epoch_eq,
        "best_va_loss": float(best_va_loss),
        "grad_evals": max_epochs,
        "elapsed_time": float(time.perf_counter() - t_start),
    }


def line_search_wolfe(theta: np.ndarray,p: np.ndarray,f0: float,g0: np.ndarray,layers: list[int],X: np.ndarray,Y: np.ndarray,task: str,rem_evals: int,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[float, float, np.ndarray, int]:
    """
    Pesquisa linear de Strong Wolfe para o algoritmo BFGS.

    Parâmetros:
        - theta : np.ndarray (vetor 1D com parâmetros atuais)
        - p : np.ndarray (direção de descida)
        - f0 : float (valor da função de perda atual)
        - g0 : np.ndarray (gradiente atual)
        - layers : list[int] (lista de dimensões das camadas)
        - X : np.ndarray (matriz de entrada N x d_in)
        - Y : np.ndarray (matriz de rótulos N x 1 para binary; N x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - rem_evals : int (número máximo de avaliações de função restantes)
        - opts : dict (dicionário de opções: 'wolfe_c1', 'wolfe_c2', 'max_ls_evals')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - alpha : float (passo ótimo encontrado)
        - f_new : float (valor da função de perda no novo ponto)
        - g_new : np.ndarray (gradiente no novo ponto)
        - evals : int (número de avaliações de função realizadas)
    """
    c1 = float(opts.get("wolfe_c1", 1e-4))
    c2 = float(opts.get("wolfe_c2", 0.9))
    max_ls_cfg = int(opts.get("max_ls_evals", 15))

    alpha = 1.0
    alpha_low = 0.0
    alpha_high = np.inf
    dg0 = float(np.dot(p, g0))
    evals = 0

    best_alpha = 0.0
    best_f = f0
    best_g = g0
    found_valid = False
    f_prev = f0

    max_ls = min(max_ls_cfg, max(1, rem_evals))

    for k in range(1, max_ls + 1):
        f_try, g_try = loss_grad(theta + alpha * p, layers, X, Y, task=task, sample_weights=sample_weights)
        evals += 1

        if not np.isfinite(f_try) or not np.all(np.isfinite(g_try)):
            alpha_high = alpha
            alpha = 0.5 * (alpha_low + alpha_high)
            continue

        if (not found_valid) or (f_try < best_f):
            best_alpha = alpha
            best_f = f_try
            best_g = g_try
            found_valid = True

        dg_try = float(np.dot(p, g_try))

        if (f_try > f0 + c1 * alpha * dg0) or (k > 1 and f_try >= f_prev):
            alpha_high = alpha
            alpha = 0.5 * (alpha_low + alpha_high)
        else:
            if abs(dg_try) <= -c2 * dg0:
                return alpha, f_try, g_try, evals
            if dg_try >= 0.0:
                alpha_high = alpha
            else:
                alpha_low = alpha
            if np.isinf(alpha_high):
                alpha = 2.0 * alpha
            else:
                alpha = 0.5 * (alpha_low + alpha_high)

        f_prev = f_try

    return best_alpha, best_f, best_g, evals


def _bfgs_update_inplace(H: np.ndarray, s: np.ndarray, y_vec: np.ndarray) -> None:
    """
    Atualização inversa BFGS de rank-2 executada in-place sem alocar matrizes temporárias P x P.

    Parâmetros:
        - H : np.ndarray (matriz de aproximação da Hessiana inversa P x P)
        - s : np.ndarray (vetor de passo P x 1)
        - y_vec : np.ndarray (vetor de diferença de gradiente P x 1)
    Retorna:
        - None (H é atualizado in-place)
    """
    ys = float(np.dot(s, y_vec))
    if ys <= 1e-14:
        return
    rho = 1.0 / ys
    Hy = H @ y_vec
    yHy = float(np.dot(y_vec, Hy))
    c_ss = rho + (rho * rho) * yHy

    # Evita criar matrizes temporárias gigantes, otimizando assim o algoritmo e tornando a execução mais rápida
    np.add(H, c_ss * np.multiply.outer(s, s), out=H)
    np.subtract(H, rho * np.multiply.outer(Hy, s), out=H)
    np.subtract(H, rho * np.multiply.outer(s, Hy), out=H)


def train_bfgs(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    Treina a rede neuronal com BFGS (Quasi-Newton full-batch) e pesquisa linear de Strong Wolfe.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'max_epochs', 'gtol', 'stol', 'ftol', 'wolfe_c1', 'wolfe_c2', 'max_ls_evals')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor cross-entropy de validação)
        - history : dict (dicionário com histórico de perdas, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    n_params = len(theta)
    H = np.eye(n_params, dtype=np.float64)

    max_evals = int(opts["max_epochs"])
    gtol = float(opts.get("gtol", 1e-6))
    stol = float(opts.get("stol", 1e-8))
    ftol = float(opts.get("ftol", 1e-9))

    f, g = loss_grad(theta, layers, X_tr, Y_tr, task=task, sample_weights=sample_weights)
    evals = 1

    tr_loss = np.zeros(max_evals + 1, dtype=np.float64)
    va_loss = np.zeros(max_evals + 1, dtype=np.float64)
    epoch_eq = np.zeros(max_evals + 1, dtype=np.float64)
    rec_idx = 0

    va_curr, _ = loss_grad(theta, layers, X_va, Y_va, task=task)
    best_va_loss = va_curr
    best_theta = theta.copy()

    tr_loss[rec_idx] = f
    va_loss[rec_idx] = va_curr
    epoch_eq[rec_idx] = evals

    while evals < max_evals:
        if np.max(np.abs(g)) <= gtol:
            break

        p = -(H @ g)
        if np.dot(p, g) >= 0.0:
            H.fill(0.0)
            np.fill_diagonal(H, 1.0)
            p = -g

        alpha, f_new, g_new, ls_evals = line_search_wolfe(
            theta, p, f, g, layers, X_tr, Y_tr, task, max_evals - evals, opts, sample_weights=sample_weights
        )
        evals += ls_evals

        s = alpha * p
        y_vec = g_new - g
        theta += s
        _bfgs_update_inplace(H, s, y_vec)

        delta_f = abs(f - f_new)
        f = f_new
        g = g_new

        va_curr, _ = loss_grad(theta, layers, X_va, Y_va, task=task)

        rec_idx += 1
        tr_loss[rec_idx] = f
        va_loss[rec_idx] = va_curr
        epoch_eq[rec_idx] = evals

        if np.isfinite(va_curr) and va_curr < best_va_loss:
            best_va_loss = va_curr
            best_theta = theta.copy()

        if np.linalg.norm(s) < stol or (rec_idx > 5 and delta_f < ftol):
            break

    return best_theta, {
        "tr_loss": tr_loss[: rec_idx + 1],
        "va_loss": va_loss[: rec_idx + 1],
        "epoch_eq": epoch_eq[: rec_idx + 1],
        "best_va_loss": float(best_va_loss),
        "grad_evals": int(evals),
        "elapsed_time": float(time.perf_counter() - t_start),
    }


def train_adam(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    Otimizador Adam (beta1=0.9, beta2=0.999, eps=1e-8) otimizado com seleção pela menor perda de validação.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'lr', 'batch_size', 'max_epochs', 'eval_every', 'eval_tr', 'seed')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor perda de validação)
        - history : dict (dicionário com histórico de perdas, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    N = X_tr.shape[0]
    B = int(opts["batch_size"])
    lr = float(opts["lr"])
    max_epochs = int(opts["max_epochs"])
    eval_every = int(opts.get("eval_every", 1))
    eval_tr = bool(opts.get("eval_tr", True))

    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    b1_pow, b2_pow = 1.0, 1.0

    rng = np.random.default_rng(int(opts["seed"]) + 1000)

    tr_loss = np.zeros(max_epochs, dtype=np.float64)
    va_loss = np.zeros(max_epochs, dtype=np.float64)
    epoch_eq = np.arange(1, max_epochs + 1, dtype=np.float64)

    curr_va, _ = loss_grad(theta, layers, X_va, Y_va, task=task)
    best_va_loss = curr_va
    best_theta = theta.copy()

    for ep in range(max_epochs):
        perm = rng.permutation(N)
        X_shuf = X_tr[perm]
        Y_shuf = Y_tr[perm]
        w_shuf = sample_weights[perm] if sample_weights is not None else None

        ep_loss_sum = 0.0
        for start_idx in range(0, N, B):
            end_idx = min(start_idx + B, N)
            bs = end_idx - start_idx
            w_batch = w_shuf[start_idx:end_idx] if w_shuf is not None else None
            b_loss, g = loss_grad(
                theta, layers,
                X_shuf[start_idx:end_idx],
                Y_shuf[start_idx:end_idx],
                task=task,
                sample_weights=w_batch
            )

            b1_pow *= beta1
            b2_pow *= beta2
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g ** 2)
            lr_t = lr * np.sqrt(1.0 - b2_pow) / (1.0 - b1_pow)
            theta -= lr_t * m / (np.sqrt(v) + eps_adam)
            ep_loss_sum += b_loss * bs

        curr_tr = ep_loss_sum / N if eval_tr else 0.0

        if ((ep + 1) % eval_every == 0) or (ep + 1 == max_epochs):
            curr_va, _ = loss_grad(theta, layers, X_va, Y_va, task=task)
            if np.isfinite(curr_va) and curr_va < best_va_loss:
                best_va_loss = curr_va
                best_theta = theta.copy()

        tr_loss[ep] = curr_tr
        va_loss[ep] = curr_va

    return best_theta, {
        "tr_loss": tr_loss,
        "va_loss": va_loss,
        "epoch_eq": epoch_eq,
        "best_va_loss": float(best_va_loss),
        "grad_evals": max_epochs,
        "elapsed_time": float(time.perf_counter() - t_start),
    }


def tune_learning_rates(dataset_dict: dict,dataset_name: str,lr_grid: np.ndarray,n_reps: int = 5,tune_epochs: int = 80,batch_size: int = 32,fig_dir: str = "../outputs/tuning") -> dict:
    """
    Ajusta o learning rate de Mini-batch GD e Adam na validação para cada arquitetura (A, B, C),
    usando seeds disjuntas de 1..30 (seeds 101..100+n_reps) e selecionando pela mediana da cross-entropy de validação.

    Parâmetros:
        - dataset_dict : dict (dicionário com X_tr, Y_tr, X_va, Y_va, task)
        - dataset_name : str (nome do dataset)
        - lr_grid : np.ndarray (vetor 1D com valores de learning rate a serem testados)
        - n_reps : int (número de repetições para cada combinação de arquitetura, algoritmo e learning rate)
        - tune_epochs : int (número de épocas para cada execução de tuning)
        - batch_size : int (tamanho do mini-batch)
        - fig_dir : str (diretório para salvar a figura resumo)
    Retorna:
        - dict (dicionário com resultados do tuning: mediana, média, std e melhor learning rate para cada combinação de arquitetura e algoritmo)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = ["A", "B", "C"]
    alg_names = ["GD", "Adam"]
    d_in = dataset_dict["X_tr"].shape[1]
    d_out = dataset_dict["Y_tr"].shape[1]
    task = dataset_dict["task"]
    n_lrs = len(lr_grid)

    val_med = np.zeros((3, 2, n_lrs), dtype=np.float64)
    val_mean = np.zeros((3, 2, n_lrs), dtype=np.float64)
    val_std = np.zeros((3, 2, n_lrs), dtype=np.float64)
    best_lr = np.zeros((3, 2), dtype=np.float64)

    print("=" * 88)
    print(f" STEP 6 - TUNING DE LEARNING RATE: {dataset_name} "
          f"({n_lrs} LRs x {n_reps} reps x {tune_epochs} épocas, B={batch_size})")
    print("=" * 88)

    for a_idx, aid in enumerate(arch_ids):
        layers = build_arch(d_in, aid, d_out=d_out)

        for alg_idx, alg in enumerate(alg_names):
            for l_idx, lr_val in enumerate(lr_grid):
                rep_losses = np.zeros(n_reps, dtype=np.float64)

                for r in range(n_reps):
                    seed_tune = 101 + r  
                    theta0 = init_params(layers, seed_tune)
                    opts = {
                        "batch_size": batch_size,
                        "lr": float(lr_val),
                        "max_epochs": tune_epochs,
                        "seed": seed_tune,
                        "eval_every": 5,
                        "eval_tr": False,
                    }
                    if alg == "GD":
                        _, hist = train_gd(
                            theta0, layers,
                            dataset_dict["X_tr"], dataset_dict["Y_tr"],
                            dataset_dict["X_va"], dataset_dict["Y_va"],
                            task=task, opts=opts
                        )
                    else:
                        _, hist = train_adam(
                            theta0, layers,
                            dataset_dict["X_tr"], dataset_dict["Y_tr"],
                            dataset_dict["X_va"], dataset_dict["Y_va"],
                            task=task, opts=opts
                        )

                    val_loss_r = hist["best_va_loss"]
                    rep_losses[r] = val_loss_r if np.isfinite(val_loss_r) else 1e3

                val_med[a_idx, alg_idx, l_idx] = np.median(rep_losses)
                val_mean[a_idx, alg_idx, l_idx] = np.mean(rep_losses)
                val_std[a_idx, alg_idx, l_idx] = np.std(rep_losses)

            med_curve = val_med[a_idx, alg_idx, :]
            best_idx = int(np.argmin(med_curve))
            best_lr[a_idx, alg_idx] = lr_grid[best_idx]

            print(f"  Arq {aid} | {alg:<4} -> Melhor lr = {lr_grid[best_idx]:.3e} "
                  f"(Mediana Val CE = {med_curve[best_idx]:.4f} | Média = {val_mean[a_idx, alg_idx, best_idx]:.4f})")
        print("-" * 88)

    # Figura resumo das curvas de tuning na validação
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for a_idx, aid in enumerate(arch_ids):
        ax = axes[a_idx]
        gd_curve = np.minimum(val_med[a_idx, 0, :], 2.5)
        adam_curve = np.minimum(val_med[a_idx, 1, :], 2.5)

        ax.semilogx(lr_grid, gd_curve, "-o", color="#C44E52", linewidth=1.8, label="Mini-batch GD")
        ax.semilogx(lr_grid, adam_curve, "-s", color="#4C72B0", linewidth=1.8, label="Adam")

        ax.scatter([best_lr[a_idx, 0]], [np.min(gd_curve)], color="#C44E52", s=90, zorder=5, edgecolor="black")
        ax.scatter([best_lr[a_idx, 1]], [np.min(adam_curve)], color="#4C72B0", s=90, zorder=5, edgecolor="black")

        ax.set_title(f"{dataset_name} — Arquitetura {aid}", fontweight="bold")
        ax.set_xlabel("Learning Rate (η)")
        if a_idx == 0:
            ax.set_ylabel("Mediana Val Cross-Entropy")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5)

    plt.tight_layout()
    fname = f"tuning_{dataset_name.lower()}.png"
    plt.savefig(os.path.join(fig_dir, fname), dpi=300)
    plt.show()
    plt.close(fig)

    return {
        "dataset_name": dataset_name,
        "lr_grid": lr_grid,
        "arch_ids": arch_ids,
        "alg_names": alg_names,
        "val_med": val_med,
        "val_mean": val_mean,
        "val_std": val_std,
        "best_lr": best_lr,
        "batch_size": batch_size,
        "tune_epochs": tune_epochs,
        "n_reps": n_reps,
    }


# STEP 7
def _average_precision_from_scratch(y_true_bin: np.ndarray, y_score: np.ndarray) -> float:
    """
    Calcula a Average Precision (área sob a curva Precision-Recall) de raiz em NumPy.

    Parâmetros:
        - y_true_bin : np.ndarray (rótulos binários verdadeiros 0/1)
        - y_score : np.ndarray (pontuações previstas contínuas)
    Retorna:
        - float (valor da Average Precision)
    """
    y_true_bin = np.asarray(y_true_bin, dtype=np.int64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = int(np.sum(y_true_bin == 1))
    if n_pos == 0:
        return 0.0

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true_bin[order]

    tps = np.cumsum(y_sorted == 1).astype(np.float64)
    fps = np.cumsum(y_sorted == 0).astype(np.float64)

    precisions = tps / (tps + fps)
    recalls = tps / n_pos

    recalls_prev = np.concatenate(([0.0], recalls[:-1]))
    return float(np.sum((recalls - recalls_prev) * precisions))


def find_optimal_threshold_val(y_va_int: np.ndarray, p_va: np.ndarray) -> tuple[float, float]:
    """
    Seleciona na validação o limiar de decisão tau* que maximiza o F1 da classe positiva.

    Parâmetros:
        - y_va_int : np.ndarray (rótulos inteiros verdadeiros da validação)
        - p_va : np.ndarray (probabilidades previstas da classe positiva na validação)
    Retorna:
        - tau_star : float (limiar ótimo que maximiza o F1)
        - f1_star : float (valor máximo do F1 obtido com tau_star)
    """
    y_va_int = np.asarray(y_va_int, dtype=np.int64).ravel()
    p_va = np.asarray(p_va, dtype=np.float64).ravel()

    candidates = np.linspace(0.05, 0.95, 181)
    best_tau = 0.5
    best_f1 = -1.0

    for tau in candidates:
        y_pred = (p_va >= tau).astype(np.int64)
        tp = float(np.sum((y_va_int == 1) & (y_pred == 1)))
        fp = float(np.sum((y_va_int == 0) & (y_pred == 1)))
        fn = float(np.sum((y_va_int == 1) & (y_pred == 0)))
        denom = 2.0 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_tau = float(tau)

    return best_tau, float(best_f1)


def _fast_macro_f1(y_true: np.ndarray, probs: np.ndarray, task: str) -> float:
    """
    Calcula a macro-F1 na validação época a época.

    Parâmetros:
        - y_true : np.ndarray (rótulos inteiros verdadeiros)
        - probs : np.ndarray (probabilidades previstas)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
    Retorna:
        - float (valor da macro-F1)
    """
    if task == "binary":
        y_pred = (probs.ravel() >= 0.5).astype(np.int64)
        k = 2
    else:
        y_pred = np.argmax(probs, axis=1)
        k = probs.shape[1]

    f1_sum = 0.0
    for c in range(k):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        if denom > 0.0:
            f1_sum += (2.0 * tp) / denom
    return f1_sum / k


def _val_loss_and_macro_f1(theta: np.ndarray,layers: list[int],X_va: np.ndarray,Y_va: np.ndarray,y_va_int: np.ndarray,task: str) -> tuple[float, float]:
    """
    Avalia cross-entropy e macro-F1 na validação num único forward_pass.

    Parâmetros:
        - theta : np.ndarray (vetor 1D com parâmetros atuais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - y_va_int : np.ndarray (rótulos inteiros verdadeiros da validação)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
    Retorna:
        - va_ce : float (cross-entropy de validação)
        - va_f1 : float (macro-F1 de validação)
    """
    probs, logits, _, _ = forward_pass(theta, layers, X_va, task=task)
    if task == "binary":
        va_ce = float(np.mean(np.maximum(logits, 0.0) - logits * Y_va + np.log1p(np.exp(-np.abs(logits)))))
    else:
        z_max = np.max(logits, axis=1, keepdims=True)
        lse = z_max + np.log(np.sum(np.exp(logits - z_max), axis=1, keepdims=True))
        va_ce = float(np.mean(-np.sum(Y_va * (logits - lse), axis=1, keepdims=True)))
    va_f1 = _fast_macro_f1(y_va_int, probs, task)
    return va_ce, va_f1


def compute_full_eval_metrics(y_true_int: np.ndarray,Y_onehot: np.ndarray,logits: np.ndarray,probs: np.ndarray,task: str,threshold: float = 0.5) -> dict:
    """
    Calcula o conjunto completo de métricas exigido no Step 7.

    Parâmetros:
        - y_true_int : np.ndarray (rótulos inteiros verdadeiros)
        - Y_onehot : np.ndarray (rótulos one-hot verdadeiros)
        - logits : np.ndarray (logits previstos)
        - probs : np.ndarray (probabilidades previstas)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - threshold : float (limiar de decisão para a classe positiva em tarefas binárias)
    Retorna:
        - dict (dicionário com métricas: cross_entropy, average_precision, threshold, accuracy, precision, recall, f1, macro_f1)
    """
    base = compute_classification_metrics(y_true_int, probs, task=task, threshold=threshold)

    if task == "binary":
        per_sample_loss = np.maximum(logits, 0.0) - logits * Y_onehot + np.log1p(np.exp(-np.abs(logits)))
        ce_loss = float(np.mean(per_sample_loss))
        ap = _average_precision_from_scratch(y_true_int, probs.ravel())
    else:
        z_max = np.max(logits, axis=1, keepdims=True)
        log_sum_exp = z_max + np.log(np.sum(np.exp(logits - z_max), axis=1, keepdims=True))
        per_sample_loss = -np.sum(Y_onehot * (logits - log_sum_exp), axis=1, keepdims=True)
        ce_loss = float(np.mean(per_sample_loss))
        ap = float("nan")

    base["cross_entropy"] = ce_loss
    base["average_precision"] = ap
    base["threshold"] = float(threshold)
    return base


def _train_gd_with_val_f1(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,y_va_int: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    Mini-batch GD registando loss de treino/validação e macro-F1 de validação em cada época.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - y_va_int : np.ndarray (rótulos inteiros verdadeiros da validação)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'lr', 'batch_size', 'max_epochs', 'seed')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor cross-entropy de validação)
        - history : dict (dicionário com histórico de perdas, macro-F1, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    N = X_tr.shape[0]
    B = int(opts["batch_size"])
    lr = float(opts["lr"])
    max_epochs = int(opts["max_epochs"])
    rng = np.random.default_rng(int(opts["seed"]) + 1000)

    tr_loss = np.zeros(max_epochs, dtype=np.float64)
    va_loss = np.zeros(max_epochs, dtype=np.float64)
    va_macro_f1 = np.zeros(max_epochs, dtype=np.float64)
    epoch_eq = np.arange(1, max_epochs + 1, dtype=np.float64)

    curr_va, _ = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)
    best_va_loss = curr_va
    best_theta = theta.copy()
    diverged = False

    for ep in range(max_epochs):
        perm = rng.permutation(N)
        X_shuf = X_tr[perm]
        Y_shuf = Y_tr[perm]
        w_shuf = sample_weights[perm] if sample_weights is not None else None

        ep_loss_sum = 0.0
        for start_idx in range(0, N, B):
            end_idx = min(start_idx + B, N)
            bs = end_idx - start_idx
            w_b = w_shuf[start_idx:end_idx] if w_shuf is not None else None
            b_loss, g = loss_grad(
                theta, layers, X_shuf[start_idx:end_idx], Y_shuf[start_idx:end_idx],
                task=task, sample_weights=w_b
            )
            theta -= lr * g
            ep_loss_sum += b_loss * bs

        curr_tr = ep_loss_sum / N
        curr_va, curr_f1 = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)

        if not np.isfinite(curr_tr) or not np.isfinite(curr_va) or curr_va > 10.0:
            diverged = True

        if np.isfinite(curr_va) and curr_va < best_va_loss:
            best_va_loss = curr_va
            best_theta = theta.copy()

        tr_loss[ep] = curr_tr
        va_loss[ep] = curr_va
        va_macro_f1[ep] = curr_f1

    return best_theta, {
        "tr_loss": tr_loss,
        "va_loss": va_loss,
        "va_macro_f1": va_macro_f1,
        "epoch_eq": epoch_eq,
        "best_va_loss": float(best_va_loss),
        "grad_evals": max_epochs,
        "elapsed_time": float(time.perf_counter() - t_start),
        "diverged": diverged,
    }


def _train_adam_with_val_f1(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,y_va_int: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    Adam registando loss de treino/validação e macro-F1 de validação em cada época.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - y_va_int : np.ndarray (rótulos inteiros verdadeiros da validação)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'lr', 'batch_size', 'max_epochs', 'seed')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor cross-entropy de validação)
        - history : dict (dicionário com histórico de perdas, macro-F1, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    N = X_tr.shape[0]
    B = int(opts["batch_size"])
    lr = float(opts["lr"])
    max_epochs = int(opts["max_epochs"])
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8

    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    b1_pow, b2_pow = 1.0, 1.0
    rng = np.random.default_rng(int(opts["seed"]) + 1000)

    tr_loss = np.zeros(max_epochs, dtype=np.float64)
    va_loss = np.zeros(max_epochs, dtype=np.float64)
    va_macro_f1 = np.zeros(max_epochs, dtype=np.float64)
    epoch_eq = np.arange(1, max_epochs + 1, dtype=np.float64)

    curr_va, _ = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)
    best_va_loss = curr_va
    best_theta = theta.copy()
    diverged = False

    for ep in range(max_epochs):
        perm = rng.permutation(N)
        X_shuf = X_tr[perm]
        Y_shuf = Y_tr[perm]
        w_shuf = sample_weights[perm] if sample_weights is not None else None

        ep_loss_sum = 0.0
        for start_idx in range(0, N, B):
            end_idx = min(start_idx + B, N)
            bs = end_idx - start_idx
            w_b = w_shuf[start_idx:end_idx] if w_shuf is not None else None
            b_loss, g = loss_grad(
                theta, layers, X_shuf[start_idx:end_idx], Y_shuf[start_idx:end_idx],
                task=task, sample_weights=w_b
            )

            b1_pow *= beta1
            b2_pow *= beta2
            m = beta1 * m + (1.0 - beta1) * g
            v = beta2 * v + (1.0 - beta2) * (g ** 2)
            lr_t = lr * np.sqrt(1.0 - b2_pow) / (1.0 - b1_pow)
            theta -= lr_t * m / (np.sqrt(v) + eps_adam)
            ep_loss_sum += b_loss * bs

        curr_tr = ep_loss_sum / N
        curr_va, curr_f1 = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)

        if not np.isfinite(curr_tr) or not np.isfinite(curr_va) or curr_va > 10.0:
            diverged = True

        if np.isfinite(curr_va) and curr_va < best_va_loss:
            best_va_loss = curr_va
            best_theta = theta.copy()

        tr_loss[ep] = curr_tr
        va_loss[ep] = curr_va
        va_macro_f1[ep] = curr_f1

    return best_theta, {
        "tr_loss": tr_loss,
        "va_loss": va_loss,
        "va_macro_f1": va_macro_f1,
        "epoch_eq": epoch_eq,
        "best_va_loss": float(best_va_loss),
        "grad_evals": max_epochs,
        "elapsed_time": float(time.perf_counter() - t_start),
        "diverged": diverged,
    }


def _train_bfgs_with_val_f1(theta0: np.ndarray,layers: list[int],X_tr: np.ndarray,Y_tr: np.ndarray,X_va: np.ndarray,Y_va: np.ndarray,y_va_int: np.ndarray,task: str,opts: dict,sample_weights: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """
    BFGS otimizado (in-place) registando loss de treino/validação e macro-F1 de validação.

    Parâmetros:
        - theta0 : np.ndarray (vetor 1D com parâmetros iniciais)
        - layers : list[int] (lista de dimensões das camadas)
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - Y_tr : np.ndarray (matriz de rótulos de treino N x 1 para binary; N x K para multiclass)
        - X_va : np.ndarray (matriz de validação M x d_in)
        - Y_va : np.ndarray (matriz de rótulos de validação M x 1 para binary; M x K para multiclass)
        - y_va_int : np.ndarray (rótulos inteiros verdadeiros da validação)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - opts : dict (dicionário de opções: 'max_epochs', 'gtol', 'stol', 'ftol', 'seed')
        - sample_weights : np.ndarray | None (vetor de pesos de amostra N x 1; se None, assume pesos iguais)
    Retorna:
        - best_theta : np.ndarray (vetor 1D com os parâmetros que obtiveram a menor cross-entropy de validação)
        - history : dict (dicionário com histórico de perdas, macro-F1, épocas, melhor perda de validação, número de avaliações de gradiente e tempo decorrido)
    """
    t_start = time.perf_counter()
    theta = theta0.copy()
    n_params = len(theta)
    H = np.eye(n_params, dtype=np.float64)

    max_evals = int(opts["max_epochs"])
    gtol = float(opts.get("gtol", 1e-6))
    stol = float(opts.get("stol", 1e-8))
    ftol = float(opts.get("ftol", 1e-9))

    f, g = loss_grad(theta, layers, X_tr, Y_tr, task=task, sample_weights=sample_weights)
    evals = 1

    tr_loss = np.zeros(max_evals + 1, dtype=np.float64)
    va_loss = np.zeros(max_evals + 1, dtype=np.float64)
    va_macro_f1 = np.zeros(max_evals + 1, dtype=np.float64)
    epoch_eq = np.zeros(max_evals + 1, dtype=np.float64)
    rec_idx = 0

    va_curr, va_f1 = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)
    best_va_loss = va_curr
    best_theta = theta.copy()
    diverged = False

    tr_loss[rec_idx] = f
    va_loss[rec_idx] = va_curr
    va_macro_f1[rec_idx] = va_f1
    epoch_eq[rec_idx] = evals

    while evals < max_evals:
        if np.max(np.abs(g)) <= gtol:
            break

        p = -(H @ g)
        if np.dot(p, g) >= 0.0:
            H.fill(0.0)
            np.fill_diagonal(H, 1.0)
            p = -g

        alpha, f_new, g_new, ls_evals = line_search_wolfe(
            theta, p, f, g, layers, X_tr, Y_tr, task, max_evals - evals, opts, sample_weights=sample_weights
        )
        evals += ls_evals

        s = alpha * p
        y_vec = g_new - g
        theta += s
        _bfgs_update_inplace(H, s, y_vec)

        delta_f = abs(f - f_new)
        f = f_new
        g = g_new

        va_curr, va_f1 = _val_loss_and_macro_f1(theta, layers, X_va, Y_va, y_va_int, task)

        if not np.isfinite(f) or not np.isfinite(va_curr) or va_curr > 10.0:
            diverged = True

        rec_idx += 1
        tr_loss[rec_idx] = f
        va_loss[rec_idx] = va_curr
        va_macro_f1[rec_idx] = va_f1
        epoch_eq[rec_idx] = evals

        if np.isfinite(va_curr) and va_curr < best_va_loss:
            best_va_loss = va_curr
            best_theta = theta.copy()

        if np.linalg.norm(s) < stol or (rec_idx > 5 and delta_f < ftol):
            break

    return best_theta, {
        "tr_loss": tr_loss[: rec_idx + 1],
        "va_loss": va_loss[: rec_idx + 1],
        "va_macro_f1": va_macro_f1[: rec_idx + 1],
        "epoch_eq": epoch_eq[: rec_idx + 1],
        "best_va_loss": float(best_va_loss),
        "grad_evals": int(evals),
        "elapsed_time": float(time.perf_counter() - t_start),
        "diverged": diverged,
    }


def run_final_experiments(dataset_dict: dict,dataset_name: str,tuning_res: dict,bfgs_opts: dict,max_epochs: int = 120,batch_size: int = 32,n_runs: int = 30) -> dict:
    """
    Executa as 9 combinações (3 arquiteturas x 3 algoritmos) para um dataset ao longo
    de n_runs repetições emparelhadas (seeds 1..30), avaliando o conjunto de teste
    uma única vez após selecionar cada modelo pela menor perda de validação.

    Parâmetros:
        - dataset_dict : dict (dicionário com X_tr, Y_tr, X_va, Y_va, y_va_int, X_te, Y_te, y_te_int, task)
        - dataset_name : str (nome do dataset)
        - tuning_res : dict (resultados da otimização)
        - bfgs_opts : dict (opções para o algoritmo BFGS)
        - max_epochs : int (número máximo de épocas)
        - batch_size : int (tamanho do lote)
        - n_runs : int (número de repetições)
    Retorna:
        - dict (dicionário com resultados das experiências finais: históricos, melhores parâmetros, métricas de teste, limiares selecionados, número de avaliações de gradiente, tempo de treino, flags de divergência)
    """
    arch_ids = ["A", "B", "C"]
    alg_names = ["GD", "BFGS", "Adam"]
    d_in = dataset_dict["X_tr"].shape[1]
    d_out = dataset_dict["Y_tr"].shape[1]
    task = dataset_dict["task"]

    histories = {}
    best_thetas = {}
    test_metrics_default = {}
    test_metrics_tuned_th = {}
    selected_thresholds = np.full((3, 3, n_runs), 0.5, dtype=np.float64)
    grad_evals = np.zeros((3, 3, n_runs), dtype=np.int64)
    train_time = np.zeros((3, 3, n_runs), dtype=np.float64)
    diverged_flags = np.zeros((3, 3, n_runs), dtype=bool)

    print("=" * 88)
    print(f" STEP 7 - EXPERIÊNCIAS FINAIS: {dataset_name} "
          f"(3 Arqs x 3 Algs x {n_runs} runs | Orçamento = {max_epochs} ep-eq)")
    print("=" * 88)

    for a_idx, aid in enumerate(arch_ids):
        layers = build_arch(d_in, aid, d_out=d_out)
        lr_gd = float(tuning_res["best_lr"][a_idx, 0])
        lr_adam = float(tuning_res["best_lr"][a_idx, 1])
        n_params = len(init_params(layers, 1))

        print(f"Arquitetura {aid} ({n_params} parâmetros): a executar {n_runs} runs emparelhadas...")

        for k in range(n_runs):
            seed_k = k + 1  # Seeds 1 a 30
            theta0 = init_params(layers, seed_k)

            # 1. Mini-batch GD
            opts_gd = {"batch_size": batch_size, "lr": lr_gd, "max_epochs": max_epochs, "seed": seed_k}
            th_gd, hs_gd = _train_gd_with_val_f1(
                theta0, layers, dataset_dict["X_tr"], dataset_dict["Y_tr"],
                dataset_dict["X_va"], dataset_dict["Y_va"], dataset_dict["y_va_int"], task, opts_gd
            )

            # 2. BFGS
            opts_bf = dict(bfgs_opts)
            opts_bf["max_epochs"] = max_epochs
            th_bf, hs_bf = _train_bfgs_with_val_f1(
                theta0, layers, dataset_dict["X_tr"], dataset_dict["Y_tr"],
                dataset_dict["X_va"], dataset_dict["Y_va"], dataset_dict["y_va_int"], task, opts_bf
            )

            # 3. Adam
            opts_ad = {"batch_size": batch_size, "lr": lr_adam, "max_epochs": max_epochs, "seed": seed_k}
            th_ad, hs_ad = _train_adam_with_val_f1(
                theta0, layers, dataset_dict["X_tr"], dataset_dict["Y_tr"],
                dataset_dict["X_va"], dataset_dict["Y_va"], dataset_dict["y_va_int"], task, opts_ad
            )

            for alg_idx, (th_best, hs_curr) in enumerate([(th_gd, hs_gd), (th_bf, hs_bf), (th_ad, hs_ad)]):
                histories[(a_idx, alg_idx, k)] = hs_curr
                best_thetas[(a_idx, alg_idx, k)] = th_best
                grad_evals[a_idx, alg_idx, k] = hs_curr["grad_evals"]
                train_time[a_idx, alg_idx, k] = hs_curr["elapsed_time"]
                diverged_flags[a_idx, alg_idx, k] = hs_curr["diverged"]

                probs_te, logits_te, _, _ = forward_pass(th_best, layers, dataset_dict["X_te"], task=task)
                m_def = compute_full_eval_metrics(
                    dataset_dict["y_te_int"], dataset_dict["Y_te"], logits_te, probs_te, task=task, threshold=0.5
                )
                test_metrics_default[(a_idx, alg_idx, k)] = m_def

                if task == "binary":
                    probs_va, _, _, _ = forward_pass(th_best, layers, dataset_dict["X_va"], task=task)
                    tau_star, _ = find_optimal_threshold_val(dataset_dict["y_va_int"], probs_va)
                    selected_thresholds[a_idx, alg_idx, k] = tau_star
                    m_tuned = compute_full_eval_metrics(
                        dataset_dict["y_te_int"], dataset_dict["Y_te"], logits_te, probs_te, task=task, threshold=tau_star
                    )
                    test_metrics_tuned_th[(a_idx, alg_idx, k)] = m_tuned
                else:
                    test_metrics_tuned_th[(a_idx, alg_idx, k)] = m_def

        for alg_idx, alg in enumerate(alg_names):
            accs = [test_metrics_default[(a_idx, alg_idx, k)]["accuracy"] for k in range(n_runs)]
            f1s = [test_metrics_default[(a_idx, alg_idx, k)]["f1_macro"] for k in range(n_runs)]
            n_div = int(np.sum(diverged_flags[a_idx, alg_idx, :]))
            print(f"  -> {alg:<4} | Test Acc: {np.mean(accs):.4f} ± {np.std(accs):.4f} | "
                  f"Macro-F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f} | "
                  f"Ep-Eq: {np.mean(grad_evals[a_idx, alg_idx]):.0f} | "
                  f"Tempo: {np.mean(train_time[a_idx, alg_idx]):.2f}s | Div: {n_div}")
        print("-" * 88)

    return {
        "dataset_name": dataset_name,
        "task": task,
        "arch_ids": arch_ids,
        "alg_names": alg_names,
        "max_epochs": max_epochs,
        "n_runs": n_runs,
        "histories": histories,
        "best_thetas": best_thetas,
        "test_metrics_default": test_metrics_default,
        "test_metrics_tuned_th": test_metrics_tuned_th,
        "selected_thresholds": selected_thresholds,
        "grad_evals": grad_evals,
        "train_time": train_time,
        "diverged_flags": diverged_flags,
    }


def run_duration_ablation(bank_with_dur: dict,tune_bank: dict,max_epochs: int = 120,batch_size: int = 32,n_runs: int = 30) -> dict:
    """
    Experiência adicional opcional (Step 3): quantifica o efeito da inclusão da
    variável post-hoc 'duration' no Bank Marketing (Arquitetura A + Adam, 30 runs).

    Parâmetros:
        - bank_with_dur : dict (dicionário com X_tr, Y_tr, X_va, Y_va, y_va_int, X_te, Y_te, y_te_int)
        - tune_bank : dict (dicionário com os hiperparâmetros otimizados)
        - max_epochs : int (número máximo de épocas)
        - batch_size : int (tamanho do lote)
        - n_runs : int (número de execuções)
    Retorna:
        - dict (dicionário com métricas de teste para cada execução)
    """
    d_in = bank_with_dur["X_tr"].shape[1]
    layers = build_arch(d_in, "A", d_out=1)
    lr_adam = float(tune_bank["best_lr"][0, 1])

    metrics_list = []
    for k in range(n_runs):
        seed_k = k + 1
        theta0 = init_params(layers, seed_k)
        opts = {"batch_size": batch_size, "lr": lr_adam, "max_epochs": max_epochs, "seed": seed_k}
        th_best, _ = _train_adam_with_val_f1(
            theta0, layers, bank_with_dur["X_tr"], bank_with_dur["Y_tr"],
            bank_with_dur["X_va"], bank_with_dur["Y_va"], bank_with_dur["y_va_int"], "binary", opts
        )
        probs_te, logits_te, _, _ = forward_pass(th_best, layers, bank_with_dur["X_te"], task="binary")
        m = compute_full_eval_metrics(bank_with_dur["y_te_int"], bank_with_dur["Y_te"], logits_te, probs_te, task="binary", threshold=0.5)
        metrics_list.append(m)

    accs = [m["accuracy"] for m in metrics_list]
    f1s = [m["f1_macro"] for m in metrics_list]
    aucs = [m["roc_auc"] for m in metrics_list]
    aps = [m["average_precision"] for m in metrics_list]

    print("=" * 88)
    print(" EXPERIÊNCIA ADICIONAL: Bank Marketing COM 'duration' (Arq A + Adam, 30 runs)")
    print("=" * 88)
    print(f"  Test Acc: {np.mean(accs):.4f} ± {np.std(accs):.4f} | Macro-F1: {np.mean(f1s):.4f} ± {np.std(f1s):.4f} | "
          f"ROC-AUC: {np.mean(aucs):.4f} ± {np.std(aucs):.4f} | AP: {np.mean(aps):.4f} ± {np.std(aps):.4f}")
    print("=" * 88 + "\n")
    return {"metrics": metrics_list}


def stratified_kfold_cv_logistic(X_tr: np.ndarray,y_tr_int: np.ndarray,Y_tr: np.ndarray,task: str,n_splits: int = 5,lr_candidates: tuple[float, ...] = (0.01, 0.05, 0.1),epochs: int = 120,seed: int = 42) -> dict:
    """
    Validação cruzada estratificada K-fold implementada de raiz para
    seleção de hiperparâmetros de um classificador linear (regressão logística
    binária ou multinomial treinada via gradiente descendente de raiz).

    Parâmetros:
        - X_tr : np.ndarray (matriz de treino N x d_in)
        - y_tr_int : np.ndarray (rótulos inteiros de treino N x 1)
        - Y_tr : np.ndarray (rótulos one-hot de treino N x 1 para binary; N x K para multiclass)
        - task : str (tipo de tarefa: 'binary' ou 'multiclass')
        - n_splits : int (número de folds para validação cruzada)
        - lr_candidates : tuple[float, ...] (candidatos a learning rate para teste)
        - epochs : int (número máximo de épocas para cada fold)
        - seed : int (semente para reprodutibilidade)
    Retorna:
        - dict (dicionário com o melhor learning rate, scores de macro-F1 por candidato e número de folds)
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y_tr_int)
    folds = [[] for _ in range(n_splits)]

    for c in classes:
        c_idx = rng.permutation(np.where(y_tr_int == c)[0])
        for i, idx_val in enumerate(c_idx):
            folds[i % n_splits].append(int(idx_val))

    folds = [np.array(f, dtype=np.int64) for f in folds]
    d_in = X_tr.shape[1]
    d_out = Y_tr.shape[1]
    layers_lin = [d_in, d_out]

    cv_scores = {}
    for lr in lr_candidates:
        fold_f1s = []
        for f_idx in range(n_splits):
            val_idx = folds[f_idx]
            tr_idx = np.concatenate([folds[j] for j in range(n_splits) if j != f_idx])

            theta0 = init_params(layers_lin, seed + f_idx)
            opts = {"batch_size": 32, "lr": float(lr), "max_epochs": epochs, "seed": seed + f_idx}
            th_best, _ = _train_gd_with_val_f1(
                theta0, layers_lin, X_tr[tr_idx], Y_tr[tr_idx],
                X_tr[val_idx], Y_tr[val_idx], y_tr_int[val_idx], task, opts
            )
            probs_va, _, _, _ = forward_pass(th_best, layers_lin, X_tr[val_idx], task=task)
            m_va = compute_classification_metrics(y_tr_int[val_idx], probs_va, task=task)
            fold_f1s.append(m_va["f1_macro"])
        cv_scores[float(lr)] = float(np.mean(fold_f1s))

    best_lr = max(cv_scores, key=cv_scores.get)
    return {"best_lr": best_lr, "cv_macro_f1_by_lr": cv_scores, "n_splits": n_splits}

# STEP 8
def run_imbalance_study(dataset_dict: dict,exp_res_unweighted: dict,tuning_res: dict,chosen_alg: str = "Adam",max_epochs: int = 150,batch_size: int = 32,n_runs: int = 30) -> dict:
    """
    Estuda o efeito da perda ponderada por classe w_c = n / (K * n_c) nas 3 arquiteturas
    (A, B, C) ao longo de 30 runs (seeds 1..30) usando o otimizador escolhido (Adam),
    comparando com os resultados sem ponderação do Step 7 e com otimização de limiar
    na validação no problema binário.

    Parâmetros:
        - dataset_dict : dict (dicionário com X_tr, Y_tr, X_va, Y_va, X_te, Y_te, y_va_int, y_te_int, task, class_weights)
        - exp_res_unweighted : dict (resultados do Step 7 sem ponderação)
        - tuning_res : dict (resultados do tuning de learning rate do Step 6)
        - chosen_alg : str (algoritmo de otimização a ser usado: 'GD', 'BFGS' ou 'Adam')
        - max_epochs : int (número máximo de épocas/iterações para cada run)
        - batch_size : int (tamanho do mini-batch para GD e Adam)
        - n_runs : int (número de repetições emparelhadas para cada combinação de arquitetura e algoritmo)
    Retorna:
        - dict (dicionário com métricas ponderadas, limiares selecionados e comparação com resultados sem ponderação)
    """
    arch_ids = ["A", "B", "C"]
    alg_map = {"GD": 0, "BFGS": 1, "Adam": 2}
    alg_idx_ref = alg_map[chosen_alg]

    d_in = dataset_dict["X_tr"].shape[1]
    d_out = dataset_dict["Y_tr"].shape[1]
    task = dataset_dict["task"]
    cw = dataset_dict["class_weights"]
    y_tr_int = dataset_dict["y_tr_int"]

    # Vetor de pesos por observação de treino: w_i = w_{y_i}
    sample_weights_tr = cw[y_tr_int]

    weighted_metrics_def = {}
    weighted_metrics_tuned = {}
    weighted_thresholds = np.full((3, n_runs), 0.5, dtype=np.float64)

    print("=" * 88)
    print(f" STEP 8 - ESTUDO DE DESBALANCEAMENTO ({dataset_dict.get('task', '').upper()} | Algoritmo: {chosen_alg})")
    print(f" Pesos de classe aplicados no treino: {np.round(cw, 4)}")
    print("=" * 88)

    for a_idx, aid in enumerate(arch_ids):
        layers = build_arch(d_in, aid, d_out=d_out)
        lr_val = float(tuning_res["best_lr"][a_idx, 0 if chosen_alg == "GD" else 1])

        for k in range(n_runs):
            seed_k = k + 1
            theta0 = init_params(layers, seed_k)
            opts = {"batch_size": batch_size, "lr": lr_val, "max_epochs": max_epochs, "seed": seed_k}

            if chosen_alg == "Adam":
                th_w, _ = _train_adam_with_val_f1(
                    theta0, layers, dataset_dict["X_tr"], dataset_dict["Y_tr"],
                    dataset_dict["X_va"], dataset_dict["Y_va"], dataset_dict["y_va_int"],
                    task, opts, sample_weights=sample_weights_tr
                )
            else:
                th_w, _ = _train_gd_with_val_f1(
                    theta0, layers, dataset_dict["X_tr"], dataset_dict["Y_tr"],
                    dataset_dict["X_va"], dataset_dict["Y_va"], dataset_dict["y_va_int"],
                    task, opts, sample_weights=sample_weights_tr
                )

            probs_te, logits_te, _, _ = forward_pass(th_w, layers, dataset_dict["X_te"], task=task)
            m_def = compute_full_eval_metrics(
                dataset_dict["y_te_int"], dataset_dict["Y_te"], logits_te, probs_te, task=task, threshold=0.5
            )
            weighted_metrics_def[(a_idx, k)] = m_def

            if task == "binary":
                probs_va, _, _, _ = forward_pass(th_w, layers, dataset_dict["X_va"], task=task)
                tau_w, _ = find_optimal_threshold_val(dataset_dict["y_va_int"], probs_va)
                weighted_thresholds[a_idx, k] = tau_w
                weighted_metrics_tuned[(a_idx, k)] = compute_full_eval_metrics(
                    dataset_dict["y_te_int"], dataset_dict["Y_te"], logits_te, probs_te, task=task, threshold=tau_w
                )
            else:
                weighted_metrics_tuned[(a_idx, k)] = m_def

        # Extrai comparação direta com Step 7 (sem pesos)
        unw_def = [exp_res_unweighted["test_metrics_default"][(a_idx, alg_idx_ref, k)] for k in range(n_runs)]
        w_def = [weighted_metrics_def[(a_idx, k)] for k in range(n_runs)]

        print(f"Arquitetura {aid} ({chosen_alg}):")
        if task == "binary":
            print(
                f"  Sem pesos (tau=0.5)  -> Acc: {np.mean([m['accuracy'] for m in unw_def]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in unw_def]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in unw_def]):.4f} | "
                f"Prec(yes): {np.mean([m['precision_pos'] for m in unw_def]):.4f} | "
                f"Rec(yes): {np.mean([m['recall_pos'] for m in unw_def]):.4f}"
            )
            print(
                f"  Com pesos (tau=0.5)  -> Acc: {np.mean([m['accuracy'] for m in w_def]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in w_def]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in w_def]):.4f} | "
                f"Prec(yes): {np.mean([m['precision_pos'] for m in w_def]):.4f} | "
                f"Rec(yes): {np.mean([m['recall_pos'] for m in w_def]):.4f}"
            )
            unw_tun = [exp_res_unweighted["test_metrics_tuned_th"][(a_idx, alg_idx_ref, k)] for k in range(n_runs)]
            w_tun = [weighted_metrics_tuned[(a_idx, k)] for k in range(n_runs)]
            print(
                f"  Sem pesos (tau* val) -> Acc: {np.mean([m['accuracy'] for m in unw_tun]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in unw_tun]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in unw_tun]):.4f} | "
                f"Prec(yes): {np.mean([m['precision_pos'] for m in unw_tun]):.4f} | "
                f"Rec(yes): {np.mean([m['recall_pos'] for m in unw_tun]):.4f} | "
                f"tau*={np.mean(exp_res_unweighted['selected_thresholds'][a_idx, alg_idx_ref]):.3f}"
            )
            print(
                f"  Com pesos (tau* val) -> Acc: {np.mean([m['accuracy'] for m in w_tun]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in w_tun]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in w_tun]):.4f} | "
                f"Prec(yes): {np.mean([m['precision_pos'] for m in w_tun]):.4f} | "
                f"Rec(yes): {np.mean([m['recall_pos'] for m in w_tun]):.4f} | "
                f"tau*={np.mean(weighted_thresholds[a_idx]):.3f}"
            )
        else:
            print(
                f"  Sem pesos    -> Acc: {np.mean([m['accuracy'] for m in unw_def]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in unw_def]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in unw_def]):.4f} | "
                f"Suspect(P/R): {np.mean([m['precision_per_class'][1] for m in unw_def]):.4f}/{np.mean([m['recall_per_class'][1] for m in unw_def]):.4f} | "
                f"Pathologic(P/R): {np.mean([m['precision_per_class'][2] for m in unw_def]):.4f}/{np.mean([m['recall_per_class'][2] for m in unw_def]):.4f}"
            )
            print(
                f"  Com pesos w_c-> Acc: {np.mean([m['accuracy'] for m in w_def]):.4f} | "
                f"BalAcc: {np.mean([m['balanced_accuracy'] for m in w_def]):.4f} | "
                f"Macro-F1: {np.mean([m['f1_macro'] for m in w_def]):.4f} | "
                f"Suspect(P/R): {np.mean([m['precision_per_class'][1] for m in w_def]):.4f}/{np.mean([m['recall_per_class'][1] for m in w_def]):.4f} | "
                f"Pathologic(P/R): {np.mean([m['precision_per_class'][2] for m in w_def]):.4f}/{np.mean([m['recall_per_class'][2] for m in w_def]):.4f}"
            )
        print("-" * 88)

    return {
        "chosen_alg": chosen_alg,
        "alg_idx_ref": alg_idx_ref,
        "task": task,
        "class_weights": cw,
        "weighted_metrics_def": weighted_metrics_def,
        "weighted_metrics_tuned": weighted_metrics_tuned,
        "weighted_thresholds": weighted_thresholds,
        "n_runs": n_runs,
    }


# STEP 9
def eval_reference_baselines(dataset_dict: dict, dataset_name: str) -> dict:
    """
    Avalia os dois modelos de referência exigidos no Step 9 sobre o conjunto de teste:
      1. Majority-Class Classifier (prevê sempre a classe mais frequente no treino)
      2. Logistic Regression (binária ou multinomial via scikit-learn)

    Parâmetros:
        - dataset_dict : dict (dicionário com X_tr, Y_tr, X_te, Y_te, y_tr_int, y_te_int, task)
        - dataset_name : str (nome do dataset)
    Retorna:    
    - dict (dicionário com métricas de avaliação para cada modelo de referência)
    """
    from sklearn.linear_model import LogisticRegression

    X_tr, y_tr = dataset_dict["X_tr"], dataset_dict["y_tr_int"]
    X_te, y_te, Y_te = dataset_dict["X_te"], dataset_dict["y_te_int"], dataset_dict["Y_te"]
    task = dataset_dict["task"]
    n_classes = Y_te.shape[1] if task == "multiclass" else 2

    # 1. Majority-Class Classifier
    vals, counts = np.unique(y_tr, return_counts=True)
    maj_class = int(vals[np.argmax(counts)])
    if task == "binary":
        probs_maj = np.full((len(y_te), 1), float(maj_class), dtype=np.float64)
        logits_maj = np.full((len(y_te), 1), 10.0 if maj_class == 1 else -10.0, dtype=np.float64)
    else:
        probs_maj = np.zeros((len(y_te), n_classes), dtype=np.float64)
        probs_maj[:, maj_class] = 1.0
        logits_maj = np.full((len(y_te), n_classes), -10.0, dtype=np.float64)
        logits_maj[:, maj_class] = 10.0

    m_maj = compute_full_eval_metrics(y_te, Y_te, logits_maj, probs_maj, task=task, threshold=0.5)

    # 2. Logistic Regression (scikit-learn)
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_tr, y_tr)
    raw_probs = clf.predict_proba(X_te)
    logits_lr = clf.decision_function(X_te)
    if task == "binary":
        probs_lr = raw_probs[:, 1:2]
        logits_lr = logits_lr.reshape(-1, 1)
    else:
        probs_lr = raw_probs

    m_lr = compute_full_eval_metrics(y_te, Y_te, logits_lr, probs_lr, task=task, threshold=0.5)

    print("=" * 88)
    print(f" STEP 9 - MODELOS DE REFERÊNCIA (CONJUNTO DE TESTE): {dataset_name}")
    print("=" * 88)
    print(f"  Majority Class (c={maj_class}) -> Acc: {m_maj['accuracy']:.4f} | "
          f"BalAcc: {m_maj['balanced_accuracy']:.4f} | Macro-F1: {m_maj['f1_macro']:.4f}")
    extra_lr = f" | ROC-AUC: {m_lr['roc_auc']:.4f} | AP: {m_lr['average_precision']:.4f}" if task == "binary" else f" | ROC-AUC(OvR): {m_lr['roc_auc']:.4f}"
    print(f"  Logistic Regression    -> Acc: {m_lr['accuracy']:.4f} | "
          f"BalAcc: {m_lr['balanced_accuracy']:.4f} | Macro-F1: {m_lr['f1_macro']:.4f}{extra_lr}")
    print("=" * 88 + "\n")

    return {"majority": m_maj, "logistic_regression": m_lr}


def print_summary_tables(exp_res: dict) -> None:
    """
    Imprime as duas tabelas resumo 3x3 exigidas no Step 9 para um dataset:
      - Tabela 1: Test Accuracy (M±Std), Macro-F1 (M±Std), Mediana, Melhor, Pior e Tempo médio.
      - Tabela 2: Balanced Accuracy, Micro-F1, Test CE e ROC-AUC / AP (ou métricas por classe).
    
    Parâmetros:
        - exp_res : dict (dicionário com resultados das experiências finais do Step 7)
    Retorna:
        - None (imprime as tabelas no console)
    """
    arch_ids = exp_res["arch_ids"]
    alg_names = exp_res["alg_names"]
    n_runs = exp_res["n_runs"]
    task = exp_res["task"]

    print("=" * 104)
    print(f" TABELA 1 (3x3): {exp_res['dataset_name']} — Accuracy, Macro-F1 e Tempo (30 runs, threshold=0.5)")
    print("=" * 104)
    print(f"{'Arq':<4} | {'Alg':<5} | {'Accuracy (M±Std)':<18} | {'Macro-F1 (M±Std)':<18} | "
          f"{'Med F1':>7} | {'Melhor':>7} | {'Pior':>7} | {'Tempo(s)':>8}")
    print("-" * 104)
    for a_idx, aid in enumerate(arch_ids):
        for alg_idx, alg in enumerate(alg_names):
            ms = [exp_res["test_metrics_default"][(a_idx, alg_idx, k)] for k in range(n_runs)]
            accs = np.array([m["accuracy"] for m in ms])
            f1s = np.array([m["f1_macro"] for m in ms])
            tms = exp_res["train_time"][a_idx, alg_idx, :]
            print(f"{aid:<4} | {alg:<5} | {np.mean(accs):.4f} ± {np.std(accs):.4f}  | "
                  f"{np.mean(f1s):.4f} ± {np.std(f1s):.4f}  | "
                  f"{np.median(f1s):7.4f} | {np.max(f1s):7.4f} | {np.min(f1s):7.4f} | {np.mean(tms):8.2f}")
        if a_idx < 2:
            print("-" * 104)
    print("=" * 104 + "\n")

    print("=" * 104)
    print(f" TABELA 2 (3x3): {exp_res['dataset_name']} — Restantes Métricas de Teste (Média ± Std, 30 runs)")
    print("=" * 104)
    if task == "binary":
        print(f"{'Arq':<4} | {'Alg':<5} | {'Bal. Acc':<15} | {'Test CE':<15} | {'ROC-AUC':<15} | {'Avg Prec (PR)':<15} | {'F1+(tau*)':<15}")
        print("-" * 104)
        for a_idx, aid in enumerate(arch_ids):
            for alg_idx, alg in enumerate(alg_names):
                ms = [exp_res["test_metrics_default"][(a_idx, alg_idx, k)] for k in range(n_runs)]
                ms_t = [exp_res["test_metrics_tuned_th"][(a_idx, alg_idx, k)] for k in range(n_runs)]
                bacc = [m["balanced_accuracy"] for m in ms]
                ce = [m["cross_entropy"] for m in ms]
                auc = [m["roc_auc"] for m in ms]
                ap = [m["average_precision"] for m in ms]
                f1p_t = [m["f1_pos"] for m in ms_t]
                print(f"{aid:<4} | {alg:<5} | {np.mean(bacc):.4f}±{np.std(bacc):.4f} | "
                      f"{np.mean(ce):.4f}±{np.std(ce):.4f} | "
                      f"{np.mean(auc):.4f}±{np.std(auc):.4f} | "
                      f"{np.mean(ap):.4f}±{np.std(ap):.4f} | "
                      f"{np.mean(f1p_t):.4f}±{np.std(f1p_t):.4f}")
            if a_idx < 2:
                print("-" * 104)
    else:
        print(f"{'Arq':<4} | {'Alg':<5} | {'Bal. Acc':<15} | {'Micro-F1':<15} | {'Test CE':<15} | {'ROC-AUC(OvR)':<15} | {'F1 Pathologic':<15}")
        print("-" * 104)
        for a_idx, aid in enumerate(arch_ids):
            for alg_idx, alg in enumerate(alg_names):
                ms = [exp_res["test_metrics_default"][(a_idx, alg_idx, k)] for k in range(n_runs)]
                bacc = [m["balanced_accuracy"] for m in ms]
                mif1 = [m["f1_micro"] for m in ms]
                ce = [m["cross_entropy"] for m in ms]
                auc = [m["roc_auc"] for m in ms]
                f1_p = [m["f1_per_class"][2] for m in ms]
                print(f"{aid:<4} | {alg:<5} | {np.mean(bacc):.4f}±{np.std(bacc):.4f} | "
                      f"{np.mean(mif1):.4f}±{np.std(mif1):.4f} | "
                      f"{np.mean(ce):.4f}±{np.std(ce):.4f} | "
                      f"{np.mean(auc):.4f}±{np.std(auc):.4f} | "
                      f"{np.mean(f1_p):.4f}±{np.std(f1_p):.4f}")
            if a_idx < 2:
                print("-" * 104)
    print("=" * 104 + "\n")


def plot_training_progress(exp_res: dict, fig_dir: str) -> None:
    """
    Gera 6 figuras por dataset (3 vs epoch-equivalents + 3 vs tempo decorrido),
    mostrando mediana e intervalo interquartil (Q25-Q75) em escala vertical logarítmica.

    Parâmetros:
        - exp_res : dict (dicionário com resultados das experiências finais do Step 7)
        - fig_dir : str (diretório onde as figuras serão salvas)
    Retorna:
        - None (salva as figuras no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = exp_res["arch_ids"]
    alg_names = exp_res["alg_names"]
    max_ep = exp_res["max_epochs"]
    n_runs = exp_res["n_runs"]
    ds_lower = exp_res["dataset_name"].lower()
    ep_grid = np.arange(1, max_ep + 1, dtype=np.float64)
    colors = ["#C44E52", "#55A868", "#4C72B0"]

    for a_idx, aid in enumerate(arch_ids):
        tr_all = np.zeros((3, n_runs, max_ep), dtype=np.float64)
        va_all = np.zeros((3, n_runs, max_ep), dtype=np.float64)
        tm_all = np.zeros((3, n_runs, max_ep), dtype=np.float64)

        for alg_idx in range(3):
            for k in range(n_runs):
                hs = exp_res["histories"][(a_idx, alg_idx, k)]
                eq = hs["epoch_eq"]
                tr = hs["tr_loss"]
                va = hs["va_loss"]

                if len(eq) == max_ep and np.all(eq == ep_grid):
                    tr_interp, va_interp = tr, va
                else:
                    # Interpolação step-wise (previous) para grelha comum de epoch-equivalents
                    indices = np.searchsorted(eq, ep_grid, side="right") - 1
                    indices = np.clip(indices, 0, len(eq) - 1)
                    tr_interp = tr[indices]
                    va_interp = va[indices]

                tr_all[alg_idx, k, :] = np.maximum(tr_interp, 1e-6)
                va_all[alg_idx, k, :] = np.maximum(va_interp, 1e-6)
                tm_all[alg_idx, k, :] = np.linspace(0.0, hs["elapsed_time"], max_ep)

        # 1. Progresso vs Epoch-Equivalents (Treino e Validação lado a lado)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        for panel, (mat_src, title_suffix) in enumerate([(tr_all, "Treino"), (va_all, "Validação")]):
            ax = axes[panel]
            for alg_idx, alg in enumerate(alg_names):
                q25, q50, q75 = np.percentile(mat_src[alg_idx], [25, 50, 75], axis=0)
                ax.plot(ep_grid, q50, color=colors[alg_idx], linewidth=1.9, label=f"{alg} (Mediana)")
                ax.fill_between(ep_grid, q25, q75, color=colors[alg_idx], alpha=0.18)
            ax.set_yscale("log")
            ax.set_xlim(1, max_ep)
            ax.set_xlabel("Epoch-Equivalents")
            ax.set_ylabel("Cross-Entropy (escala log)")
            ax.set_title(f"{exp_res['dataset_name']} — Arq {aid} ({title_suffix})", fontweight="bold")
            ax.grid(True, which="both", linestyle="--", alpha=0.45)
            ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"progress_ep_{ds_lower}_arch{aid}.png"), dpi=300)
        plt.show()
        plt.close(fig)

        # 2. Progresso da Validação vs Tempo Decorrido (s)
        fig, ax = plt.subplots(figsize=(6.8, 4.4))
        for alg_idx, alg in enumerate(alg_names):
            q50_va = np.median(va_all[alg_idx], axis=0)
            q50_tm = np.median(tm_all[alg_idx], axis=0)
            ax.plot(q50_tm, q50_va, color=colors[alg_idx], linewidth=1.9, label=alg)
        ax.set_yscale("log")
        ax.set_xlabel("Tempo Mediano Decorrido (s)")
        ax.set_ylabel("Validação Cross-Entropy (escala log)")
        ax.set_title(f"{exp_res['dataset_name']} — Arq {aid} (Convergência vs Tempo)", fontweight="bold")
        ax.grid(True, which="both", linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"progress_time_{ds_lower}_arch{aid}.png"), dpi=300)
        plt.show()
        plt.close(fig)


def plot_confusion_matrices_grid(exp_res: dict, class_labels: list[str], fig_dir: str) -> None:
    """
    Desenha a grelha 3x3 das matrizes de confusão normalizadas por linha
    (média sobre as 30 runs) implementada de raiz sem scikit-learn/seaborn.

    Parâmetros:
        - exp_res : dict (dicionário com resultados das experiências finais do Step 7)
        - class_labels : list[str] (lista de rótulos das classes)
        - fig_dir : str (diretório onde a figura será salva)
    Retorna:
        - None (salva a figura no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = exp_res["arch_ids"]
    alg_names = exp_res["alg_names"]
    n_runs = exp_res["n_runs"]
    ds_lower = exp_res["dataset_name"].lower()
    K = len(class_labels)

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 11))
    for a_idx, aid in enumerate(arch_ids):
        for alg_idx, alg in enumerate(alg_names):
            ax = axes[a_idx, alg_idx]
            cms = np.array([exp_res["test_metrics_default"][(a_idx, alg_idx, k)]["confusion_matrix"] for k in range(n_runs)], dtype=np.float64)
            mean_cm = np.mean(cms, axis=0)
            row_sums = np.sum(mean_cm, axis=1, keepdims=True)
            norm_cm = np.divide(mean_cm, row_sums, out=np.zeros_like(mean_cm), where=row_sums > 0) * 100.0

            im = ax.imshow(norm_cm, cmap="Blues", vmin=0.0, vmax=100.0)
            for r in range(K):
                for c in range(K):
                    val = norm_cm[r, c]
                    txt_col = "white" if val > 55.0 else "black"
                    ax.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")

            ax.set_xticks(range(K))
            ax.set_yticks(range(K))
            ax.set_xticklabels(class_labels, fontsize=8)
            ax.set_yticklabels(class_labels, fontsize=8)
            ax.set_title(f"Arq {aid} + {alg}", fontsize=9.5, fontweight="bold")
            if a_idx == 2:
                ax.set_xlabel("Previsto", fontsize=8.5)
            if alg_idx == 0:
                ax.set_ylabel("Real", fontsize=8.5)

    plt.suptitle(f"Matrizes de Confusão Normalizadas por Linha (Média 30 Runs) — {exp_res['dataset_name']}", fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"cm_grid_{ds_lower}.png"), dpi=300, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def plot_custom_boxplots(exp_res: dict, fig_dir: str) -> None:
    """
    Desenha box plots da macro-F1 final no teste das 9 combinações (3 arqs x 3 algs)
    implementados inteiramente de raiz

    Parâmetros:
        - exp_res : dict (dicionário com resultados das experiências finais do Step 7)
        - fig_dir : str (diretório onde a figura será salva)
    Retorna:
        - None (salva a figura no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = exp_res["arch_ids"]
    alg_names = exp_res["alg_names"]
    n_runs = exp_res["n_runs"]
    ds_lower = exp_res["dataset_name"].lower()

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    colors = ["#C44E52", "#55A868", "#4C72B0"]
    labels = []
    box_w = 0.26
    pos = 0

    for a_idx, aid in enumerate(arch_ids):
        for alg_idx, alg in enumerate(alg_names):
            pos += 1
            labels.append(f"{aid}-{alg}")
            vals = np.sort([exp_res["test_metrics_default"][(a_idx, alg_idx, k)]["f1_macro"] for k in range(n_runs)])

            q25, q50, q75 = np.percentile(vals, [25, 50, 75])
            iqr = q75 - q25
            low_w = float(np.min(vals[vals >= q25 - 1.5 * iqr]))
            high_w = float(np.max(vals[vals <= q75 + 1.5 * iqr]))
            outliers = vals[(vals < low_w) | (vals > high_w)]

            col = colors[alg_idx]
            rect = plt.Rectangle((pos - box_w, q25), 2 * box_w, q75 - q25, facecolor=col, edgecolor="black", linewidth=1.1, alpha=0.85)
            ax.add_patch(rect)
            ax.plot([pos - box_w, pos + box_w], [q50, q50], color="black", linewidth=2.0)
            ax.plot([pos, pos], [q75, high_w], linestyle="--", color="black", linewidth=1.0)
            ax.plot([pos, pos], [low_w, q25], linestyle="--", color="black", linewidth=1.0)
            ax.plot([pos - 0.5 * box_w, pos + 0.5 * box_w], [high_w, high_w], color="black", linewidth=1.2)
            ax.plot([pos - 0.5 * box_w, pos + 0.5 * box_w], [low_w, low_w], color="black", linewidth=1.2)
            if len(outliers) > 0:
                ax.scatter(np.full_like(outliers, pos), outliers, facecolors="white", edgecolors="black", s=24, zorder=4)

    ax.axvline(3.5, linestyle=":", color="gray", linewidth=1.1)
    ax.axvline(6.5, linestyle=":", color="gray", linewidth=1.1)
    ax.set_xlim(0.3, 9.7)
    ax.set_xticks(range(1, 10))
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Test Macro-F1")
    ax.set_title(f"Distribuição da Macro-F1 de Teste (30 Runs) — {exp_res['dataset_name']}", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"boxplot_macro_f1_{ds_lower}.png"), dpi=300)
    plt.show()
    plt.close(fig)


def plot_roc_pr_curves_binary(exp_res_bank: dict, bank_dict: dict, fig_dir: str) -> None:
    """
    Constrói de raiz e guarda as curvas ROC e Precision-Recall
    no conjunto de teste do Bank Marketing para a run mediana de cada arquitetura com o seu melhor algoritmo.

    Parâmetros:
        - exp_res_bank : dict (dicionário com resultados das experiências finais do Step 7 para o Bank Marketing)
        - bank_dict : dict (dicionário com X_te, y_te_int do Bank Marketing)
        - fig_dir : str (diretório onde a figura será salva)
    Retorna:
        - None (salva a figura no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = exp_res_bank["arch_ids"]
    alg_names = exp_res_bank["alg_names"]
    n_runs = exp_res_bank["n_runs"]
    d_in = bank_dict["X_te"].shape[1]
    y_te = bank_dict["y_te_int"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    colors = ["#4C72B0", "#55A868", "#DD8452"]

    for a_idx, aid in enumerate(arch_ids):
        # Escolhe o algoritmo com maior mediana de ROC-AUC (ou Macro-F1)
        med_aucs = [
            np.median([exp_res_bank["test_metrics_default"][(a_idx, j, k)]["roc_auc"] for k in range(n_runs)])
            for j in range(3)
        ]
        best_alg = int(np.argmax(med_aucs))

        # Seleciona a run mediana desse algoritmo
        run_aucs = np.array([exp_res_bank["test_metrics_default"][(a_idx, best_alg, k)]["roc_auc"] for k in range(n_runs)])
        med_k = int(np.argsort(run_aucs)[n_runs // 2])

        layers = build_arch(d_in, aid, d_out=1)
        th_med = exp_res_bank["best_thetas"][(a_idx, best_alg, med_k)]
        probs_te, _, _, _ = forward_pass(th_med, layers, bank_dict["X_te"], task="binary")
        scores = probs_te.ravel()

        # Cálculo de raiz das curvas ROC e PR ordenando os scores decrescentemente
        order = np.argsort(-scores, kind="mergesort")
        y_ord = y_te[order]
        P_tot = float(np.sum(y_te == 1))
        N_tot = float(np.sum(y_te == 0))

        tps = np.cumsum(y_ord == 1).astype(np.float64)
        fps = np.cumsum(y_ord == 0).astype(np.float64)

        tpr = np.concatenate(([0.0], tps / P_tot))
        fpr = np.concatenate(([0.0], fps / N_tot))
        prec = np.concatenate(([1.0], tps / (tps + fps)))
        rec = np.concatenate(([0.0], tps / P_tot))

        auc_val = _binary_roc_auc_from_scratch(y_te, scores)
        ap_val = _average_precision_from_scratch(y_te, scores)
        lbl = f"Arq {aid} + {alg_names[best_alg]} (AUC={auc_val:.3f}, AP={ap_val:.3f})"

        axes[0].plot(fpr, tpr, color=colors[a_idx], linewidth=1.9, label=lbl)
        axes[1].plot(rec, prec, color=colors[a_idx], linewidth=1.9, label=lbl)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.1, label="Aleatório (AUC=0.500)")
    axes[0].set_xlabel("False Positive Rate (1 - Especificidade)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("Curvas ROC no Teste — Bank Marketing", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.5, loc="lower right")

    pos_rate = float(np.mean(y_te == 1))
    axes[1].axhline(pos_rate, linestyle="--", color="gray", linewidth=1.1, label=f"Baseline ({pos_rate:.3f})")
    axes[1].set_xlabel("Recall (Sensibilidade)")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Curvas Precision-Recall no Teste — Bank Marketing", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.5, loc="upper right")

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "roc_pr_bank.png"), dpi=300)
    plt.show()
    plt.close(fig)


def plot_ctg_per_class_bars(exp_res_ctg: dict, fig_dir: str) -> None:
    """
    Gráfico de barras de Precision, Recall e F1 por classe (Normal, Suspect, Pathologic)
    no conjunto de teste do CTG para o melhor algoritmo de cada arquitetura (média ± std em 30 runs).

    Parâmetros:
        - exp_res_ctg : dict (dicionário com resultados das experiências finais do Step 7 para o CTG)
        - fig_dir : str (diretório onde a figura será salva)
    Retorna:
        - None (salva a figura no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = exp_res_ctg["arch_ids"]
    alg_names = exp_res_ctg["alg_names"]
    n_runs = exp_res_ctg["n_runs"]
    class_names = ["Normal (1)", "Suspect (2)", "Pathologic (3)"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5), sharey=True)
    x = np.arange(3)
    width = 0.25

    for a_idx, aid in enumerate(arch_ids):
        med_f1s = [
            np.median([exp_res_ctg["test_metrics_default"][(a_idx, j, k)]["f1_macro"] for k in range(n_runs)])
            for j in range(3)
        ]
        best_alg = int(np.argmax(med_f1s))
        ms = [exp_res_ctg["test_metrics_default"][(a_idx, best_alg, k)] for k in range(n_runs)]

        prec_m = np.mean([m["precision_per_class"] for m in ms], axis=0)
        prec_s = np.std([m["precision_per_class"] for m in ms], axis=0)
        rec_m = np.mean([m["recall_per_class"] for m in ms], axis=0)
        rec_s = np.std([m["recall_per_class"] for m in ms], axis=0)
        f1_m = np.mean([m["f1_per_class"] for m in ms], axis=0)
        f1_s = np.std([m["f1_per_class"] for m in ms], axis=0)

        ax = axes[a_idx]
        ax.bar(x - width, prec_m, width, yerr=prec_s, capsize=3, color="#4C72B0", edgecolor="black", label="Precision")
        ax.bar(x, rec_m, width, yerr=rec_s, capsize=3, color="#55A868", edgecolor="black", label="Recall")
        ax.bar(x + width, f1_m, width, yerr=f1_s, capsize=3, color="#DD8452", edgecolor="black", label="F1-Score")

        ax.set_xticks(x)
        ax.set_xticklabels(class_names, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_title(f"CTG — Arq {aid} ({alg_names[best_alg]})", fontweight="bold")
        if a_idx == 0:
            ax.set_ylabel("Pontuação no Teste (Média ± Std)")
            ax.legend(fontsize=8.5, loc="lower left")
        ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "ctg_per_class_metrics.png"), dpi=300)
    plt.show()
    plt.close(fig)


def plot_imbalance_comparison(exp_res_unweighted: dict,imb_res: dict,dataset_name: str,fig_dir: str) -> None:
    """
    Gera a figura comparativa do Step 8 entre perda sem pesos vs perda ponderada por classe
    
    Parâmetros:
        - exp_res_unweighted : dict (dicionário com resultados das experiências finais do Step 7 sem pesos)
        - imb_res : dict (dicionário com resultados das experiências finais do Step 7 com pesos)
        - dataset_name : str (nome do dataset)
        - fig_dir : str (diretório onde a figura será salva)
    Retorna:
        - None (salva a figura no diretório especificado)
    """
    os.makedirs(fig_dir, exist_ok=True)
    arch_ids = ["A", "B", "C"]
    alg_idx = imb_res["alg_idx_ref"]
    n_runs = imb_res["n_runs"]
    task = imb_res["task"]

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6), sharey=True)

    if task == "binary":
        x = np.arange(4)
        w = 0.19
        for a_idx, aid in enumerate(arch_ids):
            u_def = [exp_res_unweighted["test_metrics_default"][(a_idx, alg_idx, k)] for k in range(n_runs)]
            u_tun = [exp_res_unweighted["test_metrics_tuned_th"][(a_idx, alg_idx, k)] for k in range(n_runs)]
            w_def = [imb_res["weighted_metrics_def"][(a_idx, k)] for k in range(n_runs)]
            w_tun = [imb_res["weighted_metrics_tuned"][(a_idx, k)] for k in range(n_runs)]

            def _vals(lst):
                """Extrai médias de Balanced Accuracy, Macro-F1, Precision(yes) e Recall(yes)."""
                return [
                    np.mean([m["balanced_accuracy"] for m in lst]),
                    np.mean([m["f1_macro"] for m in lst]),
                    np.mean([m["precision_pos"] for m in lst]),
                    np.mean([m["recall_pos"] for m in lst]),
                ]

            ax = axes[a_idx]
            ax.bar(x - 1.5 * w, _vals(u_def), w, color="#4C72B0", edgecolor="black", label="Sem pesos (τ=0.5)")
            ax.bar(x - 0.5 * w, _vals(u_tun), w, color="#64B5CD", edgecolor="black", label="Sem pesos (τ* val)")
            ax.bar(x + 0.5 * w, _vals(w_def), w, color="#DD8452", edgecolor="black", label="Com pesos (τ=0.5)")
            ax.bar(x + 1.5 * w, _vals(w_tun), w, color="#C44E52", edgecolor="black", label="Com pesos (τ* val)")
            ax.set_xticks(x)
            ax.set_xticklabels(["Bal. Acc", "Macro-F1", "Prec (yes)", "Rec (yes)"], fontsize=8.5)
            ax.set_ylim(0, 1.0)
            ax.set_title(f"{dataset_name} — Arq {aid} ({imb_res['chosen_alg']})", fontweight="bold")
            if a_idx == 0:
                ax.set_ylabel("Média no Teste (30 runs)")
                ax.legend(fontsize=7.5, loc="upper left")
            ax.grid(axis="y", linestyle="--", alpha=0.45)
    else:
        x = np.arange(6)
        w = 0.34
        for a_idx, aid in enumerate(arch_ids):
            u_def = [exp_res_unweighted["test_metrics_default"][(a_idx, alg_idx, k)] for k in range(n_runs)]
            w_def = [imb_res["weighted_metrics_def"][(a_idx, k)] for k in range(n_runs)]

            def _vals_mc(lst):
                """Extrai médias de Balanced Accuracy, Macro-F1 e Precision/Recall das minoritárias."""
                return [
                    np.mean([m["balanced_accuracy"] for m in lst]),
                    np.mean([m["f1_macro"] for m in lst]),
                    np.mean([m["precision_per_class"][1] for m in lst]),
                    np.mean([m["recall_per_class"][1] for m in lst]),
                    np.mean([m["precision_per_class"][2] for m in lst]),
                    np.mean([m["recall_per_class"][2] for m in lst]),
                ]

            ax = axes[a_idx]
            ax.bar(x - 0.5 * w, _vals_mc(u_def), w, color="#4C72B0", edgecolor="black", label="Sem pesos")
            ax.bar(x + 0.5 * w, _vals_mc(w_def), w, color="#C44E52", edgecolor="black", label="Com pesos (w_c)")
            ax.set_xticks(x)
            ax.set_xticklabels(["Bal.Acc", "Macro-F1", "P(Susp)", "R(Susp)", "P(Path)", "R(Path)"], fontsize=8, rotation=20)
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{dataset_name} — Arq {aid} ({imb_res['chosen_alg']})", fontweight="bold")
            if a_idx == 0:
                ax.set_ylabel("Média no Teste (30 runs)")
                ax.legend(fontsize=8.5, loc="lower right")
            ax.grid(axis="y", linestyle="--", alpha=0.45)

    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, f"imbalance_{dataset_name.lower()}.png"), dpi=300)
    plt.show()
    plt.close(fig)


# Funções auxiliares para exportação de resultados finais
def save_processed_datasets(
    bank_data: dict,
    bank_with_dur: dict,
    ctg_data: dict,
    processed_dir: str = "../data/processed"
) -> None:
    """
    Guarda os conjuntos de dados pré-processados e particionados (70/15/15)
    em formato CSV legível na diretoria data/processed.

    Parâmetros:
        - bank_data : dict (dados pré-processados do Bank Marketing sem duration)
        - bank_with_dur : dict (dados pré-processados do Bank Marketing com duration)
        - ctg_data : dict (dados pré-processados do Cardiotocography)
        - processed_dir : str (caminho da diretoria de destino)
    Retorna:
        - None
    """
    os.makedirs(processed_dir, exist_ok=True)

    def _export_split_csv(data_dict: dict, filename: str) -> None:
        frames = []
        for split_name, x_key, y_key in [
            ("train", "X_tr", "y_tr_int"),
            ("val", "X_va", "y_va_int"),
            ("test", "X_te", "y_te_int"),
        ]:
            df_part = pd.DataFrame(data_dict[x_key], columns=data_dict["feature_names"])
            df_part["target"] = data_dict[y_key]
            df_part["split"] = split_name
            frames.append(df_part)
        df_full = pd.concat(frames, ignore_index=True)
        df_full.to_csv(os.path.join(processed_dir, filename), index=False, float_format="%.6f")

    _export_split_csv(bank_data, "bank_processed.csv")
    _export_split_csv(bank_with_dur, "bank_with_dur_processed.csv")
    _export_split_csv(ctg_data, "ctg_processed.csv")
    print(f"Datasets pré-processados guardados em CSV em: {processed_dir}")

def _build_runs_dataframe(exp_res: dict) -> pd.DataFrame:
    """
    Constrói um DataFrame tabular com todas as métricas por run (3 arqs x 3 algs x 30 runs).

    Parâmetros:
        - exp_res : dict (dicionário devolvido por run_final_experiments)
    Retorna:
        - pd.DataFrame (tabela completa de resultados por run)
    """
    rows = []
    arch_ids = exp_res["arch_ids"]
    alg_names = exp_res["alg_names"]
    n_runs = exp_res["n_runs"]
    task = exp_res["task"]

    for a_idx, aid in enumerate(arch_ids):
        for alg_idx, alg in enumerate(alg_names):
            for k in range(n_runs):
                m_d = exp_res["test_metrics_default"][(a_idx, alg_idx, k)]
                m_t = exp_res["test_metrics_tuned_th"][(a_idx, alg_idx, k)]
                row = {
                    "dataset": exp_res["dataset_name"],
                    "architecture": aid,
                    "algorithm": alg,
                    "run": k + 1,
                    "seed": k + 1,
                    "accuracy": m_d["accuracy"],
                    "balanced_accuracy": m_d["balanced_accuracy"],
                    "macro_precision": m_d["precision_macro"],
                    "macro_recall": m_d["recall_macro"],
                    "macro_f1": m_d["f1_macro"],
                    "micro_f1": m_d["f1_micro"],
                    "test_cross_entropy": m_d["cross_entropy"],
                    "roc_auc": m_d["roc_auc"],
                    "grad_evals": int(exp_res["grad_evals"][a_idx, alg_idx, k]),
                    "elapsed_time_sec": float(exp_res["train_time"][a_idx, alg_idx, k]),
                    "diverged": bool(exp_res["diverged_flags"][a_idx, alg_idx, k]),
                }
                if task == "binary":
                    row["average_precision"] = m_d["average_precision"]
                    row["tuned_threshold"] = float(exp_res["selected_thresholds"][a_idx, alg_idx, k])
                    row["tuned_macro_f1"] = m_t["f1_macro"]
                    row["tuned_f1_pos"] = m_t["f1_pos"]
                else:
                    row["f1_normal"] = float(m_d["f1_per_class"][0])
                    row["f1_suspect"] = float(m_d["f1_per_class"][1])
                    row["f1_pathologic"] = float(m_d["f1_per_class"][2])
                rows.append(row)

    return pd.DataFrame(rows)


def save_experiment_results(
    tune_bank: dict,
    tune_ctg: dict,
    res_bank: dict,
    res_ctg: dict,
    imb_bank: dict,
    imb_ctg: dict,
    base_bank: dict,
    base_ctg: dict,
    total_runtime_sec: float,
    results_dir: str = "../outputs/results"
) -> None:
    """
    Guarda todos os resultados em formatos diretamente legíveis (.csv e .json)
    na diretoria outputs/results:
      - tuning_results.csv
      - final_results_bank.csv
      - final_results_ctg.csv
      - final_results_all.csv e final_results_all.json

    Parâmetros:
        - tune_bank, tune_ctg : dict (resultados do Step 6)
        - res_bank, res_ctg : dict (resultados das 30 runs do Step 7)
        - imb_bank, imb_ctg : dict (resultados do estudo de desequilíbrio do Step 8)
        - base_bank, base_ctg : dict (resultados dos modelos de referência do Step 9)
        - total_runtime_sec : float (tempo total de execução do estudo em segundos)
        - results_dir : str (diretoria de destino)
    Retorna:
        - None
    """
    import json

    os.makedirs(results_dir, exist_ok=True)

    # 1. tuning_results.csv
    tune_rows = []
    for tune_res in (tune_bank, tune_ctg):
        ds = tune_res["dataset_name"]
        for a_idx, aid in enumerate(tune_res["arch_ids"]):
            for alg_idx, alg in enumerate(tune_res["alg_names"]):
                for l_idx, lr_val in enumerate(tune_res["lr_grid"]):
                    tune_rows.append({
                        "dataset": ds,
                        "architecture": aid,
                        "algorithm": alg,
                        "learning_rate": float(lr_val),
                        "val_ce_median": float(tune_res["val_med"][a_idx, alg_idx, l_idx]),
                        "val_ce_mean": float(tune_res["val_mean"][a_idx, alg_idx, l_idx]),
                        "val_ce_std": float(tune_res["val_std"][a_idx, alg_idx, l_idx]),
                        "is_selected": bool(np.isclose(lr_val, tune_res["best_lr"][a_idx, alg_idx])),
                    })
    pd.DataFrame(tune_rows).to_csv(os.path.join(results_dir, "tuning_results.csv"), index=False, float_format="%.6f")

    # 2. final_results_bank.csv, final_results_ctg.csv e final_results_all.csv
    df_bank_runs = _build_runs_dataframe(res_bank)
    df_ctg_runs = _build_runs_dataframe(res_ctg)
    df_all_runs = pd.concat([df_bank_runs, df_ctg_runs], ignore_index=True)

    df_bank_runs.to_csv(os.path.join(results_dir, "final_results_bank.csv"), index=False, float_format="%.6f")
    df_ctg_runs.to_csv(os.path.join(results_dir, "final_results_ctg.csv"), index=False, float_format="%.6f")
    df_all_runs.to_csv(os.path.join(results_dir, "final_results_all.csv"), index=False, float_format="%.6f")

    # 3. final_results_all.json (resumo legível de hiperparâmetros, baselines, imbalance e tempo total)
    summary_json = {
        "total_runtime_sec": round(total_runtime_sec, 3),
        "total_runtime_min": round(total_runtime_sec / 60.0, 3),
        "selected_learning_rates": {
            "Bank": {
                aid: {"GD": float(tune_bank["best_lr"][i, 0]), "Adam": float(tune_bank["best_lr"][i, 1])}
                for i, aid in enumerate(["A", "B", "C"])
            },
            "CTG": {
                aid: {"GD": float(tune_ctg["best_lr"][i, 0]), "Adam": float(tune_ctg["best_lr"][i, 1])}
                for i, aid in enumerate(["A", "B", "C"])
            },
        },
        "baselines": {
            "Bank": {
                "majority_macro_f1": round(float(base_bank["majority"]["f1_macro"]), 4),
                "logreg_macro_f1": round(float(base_bank["logistic_regression"]["f1_macro"]), 4),
                "logreg_roc_auc": round(float(base_bank["logistic_regression"]["roc_auc"]), 4),
            },
            "CTG": {
                "majority_macro_f1": round(float(base_ctg["majority"]["f1_macro"]), 4),
                "logreg_macro_f1": round(float(base_ctg["logistic_regression"]["f1_macro"]), 4),
                "logreg_accuracy": round(float(base_ctg["logistic_regression"]["accuracy"]), 4),
            },
        },
        "imbalance_weighted_macro_f1_mean": {
            "Bank_Adam": {
                aid: round(float(np.mean([imb_bank["weighted_metrics_def"][(i, k)]["f1_macro"] for k in range(30)])), 4)
                for i, aid in enumerate(["A", "B", "C"])
            },
            "CTG_Adam": {
                aid: round(float(np.mean([imb_ctg["weighted_metrics_def"][(i, k)]["f1_macro"] for k in range(30)])), 4)
                for i, aid in enumerate(["A", "B", "C"])
            },
        },
    }

    with open(os.path.join(results_dir, "final_results_all.json"), "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print(f"Resultados guardados em formato legível (.csv e .json) em: {results_dir}")


def display_all_runs_tables(
    tune_bank: dict,
    tune_ctg: dict,
    res_bank: dict,
    res_ctg: dict,
) -> None:
    """
    Exibe no notebook as tabelas completas de todas as execuções de tuning
    e de todas as 540 execuções finais (2 datasets x 3 arquiteturas x 3 algoritmos x 30 runs),
    formatadas em HTML com cabeçalho fixo para que cada run fique numa única linha.

    Parâmetros:
    - tune_bank : dict (resultados do Step 6 para o Bank Marketing)
    - tune_ctg : dict (resultados do Step 6 para o Cardiotocography)
    - res_bank : dict (resultados do Step 7 para o Bank Marketing)
    - res_ctg : dict (resultados do Step 7 para o Cardiotocography)
    Retorna:
    - None (renderiza as tabelas HTML na saída do notebook)
    """
    tune_rows = []
    for tune_res in (tune_bank, tune_ctg):
        ds = tune_res["dataset_name"]
        for a_idx, aid in enumerate(tune_res["arch_ids"]):
            for alg_idx, alg in enumerate(tune_res["alg_names"]):
                for l_idx, lr_val in enumerate(tune_res["lr_grid"]):
                    tune_rows.append({
                        "dataset": ds,
                        "arch": aid,
                        "alg": alg,
                        "lr": float(lr_val),
                        "val_ce_med": float(tune_res["val_med"][a_idx, alg_idx, l_idx]),
                        "val_ce_mean": float(tune_res["val_mean"][a_idx, alg_idx, l_idx]),
                        "val_ce_std": float(tune_res["val_std"][a_idx, alg_idx, l_idx]),
                        "selected": bool(np.isclose(lr_val, tune_res["best_lr"][a_idx, alg_idx])),
                    })
    df_tune = pd.DataFrame(tune_rows)

    def _add_history_cols(df_runs: pd.DataFrame, exp_res: dict) -> pd.DataFrame:
        """Anexa colunas de resumo do histórico de perdas e compacta nomes para caber em linha."""
        arch_ids = exp_res["arch_ids"]
        alg_names = exp_res["alg_names"]
        n_runs = exp_res["n_runs"]
        tr_init, tr_final, va_init, va_best, best_ep = [], [], [], [], []
        for a_idx, _ in enumerate(arch_ids):
            for alg_idx, _ in enumerate(alg_names):
                for k in range(n_runs):
                    hs = exp_res["histories"][(a_idx, alg_idx, k)]
                    va_arr = hs["va_loss"]
                    best_i = int(np.argmin(va_arr))
                    tr_init.append(float(hs["tr_loss"][0]))
                    tr_final.append(float(hs["tr_loss"][-1]))
                    va_init.append(float(va_arr[0]))
                    va_best.append(float(hs["best_va_loss"]))
                    best_ep.append(int(round(float(hs["epoch_eq"][best_i]))))
        df_out = df_runs.copy()
        df_out["tr_0"] = tr_init
        df_out["tr_end"] = tr_final
        df_out["va_0"] = va_init
        df_out["va_best"] = va_best
        df_out["best_ep"] = best_ep

        rename_map = {
            "architecture": "arch",
            "algorithm": "alg",
            "accuracy": "acc",
            "balanced_accuracy": "bal_acc",
            "macro_precision": "macro_p",
            "macro_recall": "macro_r",
            "test_cross_entropy": "test_ce",
            "grad_evals": "grad_ev",
            "elapsed_time_sec": "time_s",
            "average_precision": "pr_auc",
            "tuned_threshold": "thr",
            "tuned_macro_f1": "tuned_f1",
            "tuned_f1_pos": "f1_pos",
            "f1_normal": "f1_norm",
            "f1_suspect": "f1_susp",
            "f1_pathologic": "f1_path",
        }
        return df_out.rename(columns={k: v for k, v in rename_map.items() if k in df_out.columns})

    def _render_html_table(df: pd.DataFrame, title: str, float_fmt: str = "{:.4f}", highlight_col: str = None) -> None:
        """Renderiza DataFrame em HTML sem quebra de linha e com cabeçalho fixo."""
        df_disp = df.copy()
        for col in df_disp.select_dtypes(include=["float64", "float32"]).columns:
            df_disp[col] = df_disp[col].map(lambda x: float_fmt.format(x))

        rows_html = []
        for _, row in df_disp.iterrows():
            is_sel = bool(highlight_col and row.get(highlight_col, False))
            row_style = ' style="background-color:#dcfce7;font-weight:bold;"' if is_sel else ""
            cells = "".join(f"<td>{val}</td>" for val in row)
            rows_html.append(f"<tr{row_style}>{cells}</tr>")

        headers = "".join(f"<th>{col}</th>" for col in df_disp.columns)
        html = f"""
        <style>
            .runs-table {{
                border-collapse: collapse;
                font-family: monospace;
                font-size: 11.5px;
                width: max-content;
                table-layout: auto;
            }}
            .runs-table th, .runs-table td {{
                padding: 4px 10px;
                border-bottom: 1px solid #e2e8f0;
                text-align: right;
                white-space: nowrap;
            }}
            .runs-table thead th {{
                background-color: #1e293b;
                color: #f8fafc;
                position: sticky;
                top: 0;
                z-index: 1;
            }}
            .runs-table tbody tr:nth-child(even) {{ background-color: #f8fafc; }}
            .runs-table tbody tr:hover {{ background-color: #eff6ff; }}
        </style>
        <div style="margin: 14px 0;">
            <div style="font-family:sans-serif;font-weight:bold;font-size:13px;margin-bottom:6px;color:#111827;">
                {title} ({len(df_disp)} linhas)
            </div>
            <div style="max-height:420px;overflow:auto;border:1px solid #cbd5e1;border-radius:6px;">
                <table class="runs-table">
                    <thead>
                        <tr>{headers}</tr>
                    </thead>
                    <tbody>
                        {''.join(rows_html)}
                    </tbody>
                </table>
            </div>
        </div>
        """
        display(HTML(html))

    df_bank_full = _add_history_cols(_build_runs_dataframe(res_bank), res_bank)
    df_ctg_full = _add_history_cols(_build_runs_dataframe(res_ctg), res_ctg)

    _render_html_table(
        df_tune,
        "REGISTO COMPLETO DE TUNING (STEP 6 — TODAS AS COMBINAÇÕES E LEARNING RATES)",
        float_fmt="{:.6g}",
        highlight_col="selected",
    )
    _render_html_table(
        df_bank_full,
        "REGISTO COMPLETO POR RUN — BANK MARKETING (STEP 7 — 270 RUNS)",
        float_fmt="{:.4f}",
    )
    _render_html_table(
        df_ctg_full,
        "REGISTO COMPLETO POR RUN — CARDIOTOCOGRAPHY (STEP 7 — 270 RUNS)",
        float_fmt="{:.4f}",
    )