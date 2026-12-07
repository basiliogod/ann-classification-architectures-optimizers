import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Lista das 21 features do dataset Cardiotocography (CTG)
CTG_FEATURES = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP",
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
        - filepath : str (caminho para o ficheiro CTG.xlsx)
    
    Retorna:
        - X_df : pd.DataFrame (DataFrame com as 21 features do CTG)
        - y_ser : pd.Series (Série com o alvo NSP, ajustado para 0, 1, 2)
        - meta_df : pd.DataFrame (DataFrame com os identificadores FileName, SegFile e CLASS para análise de leakage)
    """
    df_data = pd.read_excel(filepath, sheet_name="Data", header=1)
    # Remove linhas vazias ou linhas de rodapé sem alvo NSP
    df_data = df_data.dropna(subset=["NSP"]).reset_index(drop=True)

    X_df = df_data[CTG_FEATURES].astype(np.float64)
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
    plt.close(fig)

    # 4. Matriz de Correlação das Variáveis Numéricas
    corr_mat = df_tmp[num_cols].corr()
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriz de Correlação (Variáveis Numéricas) - Bank", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_bank_corr.png"), dpi=300)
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
    plt.close(fig)

# 3. Matriz de Correlação 21x21
    corr_mat = X_df.corr()
    fig, ax = plt.subplots(figsize=(13, 11))
    sns.heatmap(corr_mat, annot=True, fmt=".2f", annot_kws={"size": 7},
                cmap="coolwarm", vmin=-1, vmax=1, square=True, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Matriz de Correlação (21 Features) - Cardiotocography", fontweight="bold", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(fig_dir, "eda_ctg_corr.png"), dpi=300)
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