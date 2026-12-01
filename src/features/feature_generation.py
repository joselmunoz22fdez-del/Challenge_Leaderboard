import sys
import argparse
import pandas as pd

from pathlib import Path

# ============================================================
# RUTAS DEL PROYECTO
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Añadir raíz del proyecto para importar src.*
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.challenge_utils import load_train, load_test

from src.data.preprocessing import (
    filter_outliers_tensor,
    summarize_filter
)

from src.data.processed_io import save_results, save_features
from src.features.feature_generation import generate_features


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def run_pipeline(prefer_format="auto", filter_test=True, make_features=True):

    print("\n" + "=" * 65)
    print("TENNIS HAR - PREPROCESSING PIPELINE")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. CARGAR TRAIN
    # --------------------------------------------------------

    print("\n[1/6] Cargando datos de entrenamiento...")

    X_train, y_train, meta_train = load_train(
        data_dir=str(RAW_DIR),
        prefer_format=prefer_format
    )

    print(f"Train tensor: {X_train.shape}")
    print(f"Etiquetas: {len(y_train)}")
    print(f"Sujetos: {meta_train['subject_id'].nunique()}")

    # --------------------------------------------------------
    # 2. FILTRAR TRAIN
    # --------------------------------------------------------

    print("\n[2/6] Aplicando filtro de outliers a TRAIN...")

    X_train_corr, log_train = filter_outliers_tensor(
        X_train,
        meta_train,
        y=y_train
    )

    summarize_filter(X_train, X_train_corr, log_train)

    save_results(X_train_corr, meta_train, PROCESSED_DIR, "train_filtered", y=y_train)

    # --------------------------------------------------------
    # 3. CARGAR TEST
    # --------------------------------------------------------

    print("\n[3/6] Cargando datos de test...")

    X_test, meta_test = load_test(
        data_dir=str(RAW_DIR),
        labeled=False,
        prefer_format=prefer_format
    )

    print(f"Test tensor: {X_test.shape}")
    print(f"Sujetos: {meta_test['subject_id'].nunique()}")

    # --------------------------------------------------------
    # 4. FILTRAR TEST
    # --------------------------------------------------------

    if filter_test:

        print("\n[4/6] Aplicando filtro de outliers a TEST...")

        X_test_corr, log_test = filter_outliers_tensor(
            X_test,
            meta_test,
            y=None
        )

        summarize_filter(X_test, X_test_corr, log_test)

    else:

        print("\n[4/6] Se conserva TEST sin filtrar.")

        X_test_corr = X_test.copy()
        log_test = pd.DataFrame()

    save_results(X_test_corr, meta_test, PROCESSED_DIR, "test_unlabeled_filtered")

    # --------------------------------------------------------
    # 5. GENERAR FEATURES (sobre los tensores ya filtrados)
    # --------------------------------------------------------

    if make_features:

        print("\n[5/6] Generando features...")

        F_train, names = generate_features(X_train_corr, meta_train)
        F_test, names_test = generate_features(X_test_corr, meta_test)

        if names != names_test:
            raise ValueError("Train y test producen distintas features.")

        print(f"Features train: {F_train.shape} | test: {F_test.shape}")

        save_features(F_train, names, meta_train, PROCESSED_DIR,
                      "train_features", y=y_train)
        save_features(F_test, names, meta_test, PROCESSED_DIR,
                      "test_unlabeled_features")

    else:

        print("\n[5/6] Generación de features omitida.")

    # --------------------------------------------------------
    # 6. GUARDAR LOG
    # --------------------------------------------------------

    print("\n[6/6] Guardando registros de corrección...")

    if not log_train.empty:
        log_train["dataset"] = "train"

    if not log_test.empty:
        log_test["dataset"] = "test"

    logs = [log for log in [log_train, log_test] if not log.empty]

    df_log = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log_path = PROCESSED_DIR / "outlier_log.csv"
    df_log.to_csv(log_path, index=False)

    print(f"[Guardado] {log_path}")

    # --------------------------------------------------------
    # FINAL
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("PIPELINE FINALIZADO CORRECTAMENTE")
    print("=" * 65)

    print(f"Train original: {X_train.shape}")
    print(f"Train filtrado: {X_train_corr.shape}")

    print(f"Test original:  {X_test.shape}")
    print(f"Test filtrado:  {X_test_corr.shape}")

    print(f"\nResultados guardados en: {PROCESSED_DIR}")


# ============================================================
# EJECUCIÓN DESDE TERMINAL
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--format",
        choices=["auto", "parquet", "csv", "npz"],
        default="auto"
    )

    parser.add_argument("--skip-test-filter", action="store_true")
    parser.add_argument("--skip-features", action="store_true")

    args = parser.parse_args()

    run_pipeline(
        prefer_format=args.format,
        filter_test=not args.skip_test_filter,
        make_features=not args.skip_features
    )