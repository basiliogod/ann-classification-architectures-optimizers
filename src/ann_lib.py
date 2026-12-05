import numpy as np
import pandas as pd

# Lista das 21 features do dataset Cardiotocography (CTG)
CTG_FEATURES = [
    "LB", "AC", "FM", "UC", "DL", "DS", "DP",
    "ASTV", "MSTV", "ALTV", "MLTV", "Width",
    "Min", "Max", "Nmax", "Nzeros", "Mode",
    "Mean", "Median", "Variance", "Tendency"
]

# Identificadores da folha Raw Data para inspeção e análise de leakage
CTG_AUX_COLS = ["A", "B", "C", "D", "E", "AD", "DE", "LD", "FS", "SUSP", "CLASS"]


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