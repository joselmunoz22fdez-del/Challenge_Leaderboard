
import sys
import argparse
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# ============================================================
# RUTAS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# IMPORTS DEL PROYECTO
# ============================================================

from src.utils.challenge_utils import load_train, load_test

from src.data.preprocessing import (
    filter_outliers_tensor,
    summarize_filter,
    normalize_imu_grouped,
    summarize_normalization
)

from src.data.processed_io import (
    save_results,
    save_features
)

from src.features.feature_generation import generate_features


# ============================================================
# CONFIGURACIÓN DE MODELOS
# ============================================================

def get_model(model_name, random_state=42):

    if model_name == "random_forest":

        return RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        )

    elif model_name == "extra_trees":

        return ExtraTreesClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state
        )

    elif model_name == "svm":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(
                C=1.0,
                kernel="rbf",
                class_weight="balanced",
                probability=True,
                random_state=random_state
            ))
        ])

    elif model_name == "mlp":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                solver="adam",
                alpha=0.001,
                batch_size=64,
                learning_rate_init=0.001,
                max_iter=300,
                early_stopping=True,
                random_state=random_state
            ))
        ])

    elif model_name == "gradient_boosting":

        return HistGradientBoostingClassifier(
            learning_rate=0.1,
            max_iter=200,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            random_state=random_state
        )

    else:
        raise ValueError(f"Modelo desconocido: {model_name}")


# ============================================================
# PREPARACIÓN DE FEATURES
# ============================================================

def prepare_features(X, meta, make_features=True):

    if make_features:

        F, names = generate_features(X, meta)

        F = np.asarray(F)

        if F.ndim != 2:
            raise ValueError(
                "generate_features debe devolver una matriz "
                "(n_samples, n_features)."
            )

    else:

        F = X.reshape(X.shape[0], -1)

        names = [
            f"feature_{i}"
            for i in range(F.shape[1])
        ]

    if not np.isfinite(F).all():

        print(
            "Aviso: se detectan NaN o infinitos. "
            "Se sustituyen por la mediana de cada feature."
        )

        F = np.where(np.isfinite(F), F, np.nan)

        medians = np.nanmedian(F, axis=0)

        medians = np.where(
            np.isfinite(medians),
            medians,
            0.0
        )

        rows, cols = np.where(np.isnan(F))
        F[rows, cols] = medians[cols]

    return F.astype(np.float32), names


# ============================================================
# EVALUACIÓN
# ============================================================

def evaluate_model(model, X_val, y_val, label_encoder):

    predictions = model.predict(X_val)

    print("\n" + "=" * 65)
    print("RESULTADOS DE VALIDACIÓN")
    print("=" * 65)

    accuracy = accuracy_score(y_val, predictions)

    balanced_acc = balanced_accuracy_score(
        y_val,
        predictions
    )

    f1_macro = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    f1_weighted = f1_score(
        y_val,
        predictions,
        average="weighted"
    )

    print(f"Accuracy:          {accuracy:.4f}")
    print(f"Balanced Accuracy: {balanced_acc:.4f}")
    print(f"F1 Macro:          {f1_macro:.4f}")
    print(f"F1 Weighted:       {f1_weighted:.4f}")

    class_names = label_encoder.classes_

    print("\nClassification report:")

    print(
        classification_report(
            y_val,
            predictions,
            labels=np.arange(len(class_names)),
            target_names=class_names,
            zero_division=0
        )
    )

    cm = confusion_matrix(
        y_val,
        predictions,
        labels=np.arange(len(class_names))
    )

    print("\nMatriz de confusión:")
    print(pd.DataFrame(
        cm,
        index=class_names,
        columns=class_names
    ))

    return {
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted)
    }


# ============================================================
# PIPELINE PRINCIPAL
# ============================================================

def run_pipeline(
    prefer_format="auto",
    filter_test=True,
    make_features=True,
    normalize=True,
    model_name="random_forest",
    validation_size=0.20,
    random_state=42
):

    print("\n" + "=" * 70)
    print("TENNIS HAR - PREPROCESSING AND MODEL TRAINING")
    print("=" * 70)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # 1. CARGAR TRAIN
    # ========================================================

    print("\n[1/8] Cargando TRAIN...")

    X_train, y_train, meta_train = load_train(
        data_dir=str(RAW_DIR),
        prefer_format=prefer_format
    )

    y_train = np.asarray(y_train)

    print(f"Train: {X_train.shape}")
    print(f"Etiquetas: {len(y_train)}")
    print(f"Sujetos: {meta_train['subject_id'].nunique()}")

    # ========================================================
    # 2. CARGAR TEST
    # ========================================================

    print("\n[2/8] Cargando TEST...")

    X_test, meta_test = load_test(
        data_dir=str(RAW_DIR),
        labeled=False,
        prefer_format=prefer_format
    )

    print(f"Test: {X_test.shape}")
    print(f"Sujetos: {meta_test['subject_id'].nunique()}")

    # ========================================================
    # 3. FILTRAR OUTLIERS
    # ========================================================

    print("\n[3/8] Filtrando outliers...")

    # Importante: no utilizar las etiquetas para filtrar TRAIN.
    # Así el preprocesamiento no depende de la clase.

    X_train_corr, log_train = filter_outliers_tensor(
        X_train,
        meta_train,
        y=None
    )

    summarize_filter(
        X_train,
        X_train_corr,
        log_train
    )

    if filter_test:

        X_test_corr, log_test = filter_outliers_tensor(
            X_test,
            meta_test,
            y=None
        )

        summarize_filter(
            X_test,
            X_test_corr,
            log_test
        )

    else:

        X_test_corr = X_test.copy()
        log_test = pd.DataFrame()

    save_results(
        X_train_corr,
        meta_train,
        PROCESSED_DIR,
        "train_filtered",
        y=y_train
    )

    save_results(
        X_test_corr,
        meta_test,
        PROCESSED_DIR,
        "test_unlabeled_filtered"
    )

    # ========================================================
    # 4. NORMALIZACIÓN ROBUSTA
    # ========================================================

    print("\n[4/8] Normalización robusta...")

    if normalize:

        X_train_final, stats_train = normalize_imu_grouped(
            X_train_corr,
            meta_train
        )

        X_test_final, stats_test = normalize_imu_grouped(
            X_test_corr,
            meta_test
        )

        summarize_normalization(stats_train)
        summarize_normalization(stats_test)

        stats_train.to_csv(
            PROCESSED_DIR / "normalization_stats_train.csv",
            index=False
        )

        stats_test.to_csv(
            PROCESSED_DIR / "normalization_stats_test.csv",
            index=False
        )

    else:

        print("Normalización desactivada.")

        X_train_final = X_train_corr.copy()
        X_test_final = X_test_corr.copy()

    # ========================================================
    # 5. GENERACIÓN DE FEATURES
    # ========================================================

    print("\n[5/8] Generando features...")

    F_train, feature_names = prepare_features(
        X_train_final,
        meta_train,
        make_features
    )

    F_test, feature_names_test = prepare_features(
        X_test_final,
        meta_test,
        make_features
    )

    if feature_names != feature_names_test:
        raise ValueError(
            "Train y test producen distintas features."
        )

    print(f"F_train: {F_train.shape}")
    print(f"F_test:  {F_test.shape}")

    save_features(
        F_train,
        feature_names,
        meta_train,
        PROCESSED_DIR,
        "train_features",
        y=y_train
    )

    save_features(
        F_test,
        feature_names,
        meta_test,
        PROCESSED_DIR,
        "test_unlabeled_features"
    )

    # ========================================================
    # 6. CODIFICAR ETIQUETAS
    # ========================================================

    print("\n[6/8] Preparando etiquetas...")

    label_encoder = LabelEncoder()

    y_encoded = label_encoder.fit_transform(y_train)

    print("Clases:", list(label_encoder.classes_))

    # ========================================================
    # 7. VALIDACIÓN POR SUJETO
    # ========================================================

    print("\n[7/8] Entrenamiento y validación...")

    groups = meta_train["subject_id"].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size,
        random_state=random_state
    )

    train_idx, val_idx = next(
        splitter.split(
            F_train,
            y_encoded,
            groups=groups
        )
    )

    subjects_train = set(groups[train_idx])
    subjects_val = set(groups[val_idx])

    print("Sujetos de entrenamiento:", sorted(subjects_train))
    print("Sujetos de validación:", sorted(subjects_val))

    if subjects_train.intersection(subjects_val):
        raise RuntimeError(
            "Existe solapamiento de sujetos entre train y validation."
        )

    # Comprobar presencia de clases
    missing_classes = (
        set(np.unique(y_encoded))
        - set(np.unique(y_encoded[train_idx]))
    )

    if missing_classes:
        raise ValueError(
            "La partición de entrenamiento no contiene todas las clases. "
            "Ajusta validation_size o la estrategia de validación."
        )

    model = get_model(
        model_name,
        random_state
    )

    print(f"\nModelo seleccionado: {model_name}")

    model.fit(
        F_train[train_idx],
        y_encoded[train_idx]
    )

    metrics = evaluate_model(
        model,
        F_train[val_idx],
        y_encoded[val_idx],
        label_encoder
    )

    # ========================================================
    # 8. ENTRENAMIENTO FINAL Y PREDICCIÓN
    # ========================================================

    print("\n[8/8] Entrenamiento final con todo TRAIN...")

    final_model = get_model(
        model_name,
        random_state
    )

    final_model.fit(
        F_train,
        y_encoded
    )

    # Guardar modelo y codificador
    model_path = MODELS_DIR / f"{model_name}.joblib"

    joblib.dump(
        {
            "model": final_model,
            "label_encoder": label_encoder,
            "feature_names": feature_names,
            "model_name": model_name,
            "normalized": normalize,
            "generated_features": make_features
        },
        model_path
    )

    print(f"Modelo guardado: {model_path}")

    # Predicciones de TEST
    test_predictions_encoded = final_model.predict(F_test)

    test_predictions = label_encoder.inverse_transform(
        test_predictions_encoded
    )

    df_predictions = meta_test.copy()

    df_predictions["prediction"] = test_predictions

    predictions_path = RESULTS_DIR / f"{model_name}_predictions.csv"

    df_predictions.to_csv(
        predictions_path,
        index=False
    )

    # Guardar métricas
    metrics_path = RESULTS_DIR / f"{model_name}_metrics.json"

    with open(metrics_path, "w", encoding="utf-8") as f:

        json.dump(
            metrics,
            f,
            indent=4
        )

    # Guardar logs de outliers
    if not log_train.empty:
        log_train["dataset"] = "train"

    if not log_test.empty:
        log_test["dataset"] = "test"

    logs = [
        log for log in [log_train, log_test]
        if not log.empty
    ]

    df_log = (
        pd.concat(logs, ignore_index=True)
        if logs else pd.DataFrame()
    )

    df_log.to_csv(
        PROCESSED_DIR / "outlier_log.csv",
        index=False
    )

    # ========================================================
    # RESUMEN FINAL
    # ========================================================

    print("\n" + "=" * 70)
    print("PIPELINE FINALIZADO")
    print("=" * 70)

    print(f"Modelo: {model_name}")
    print(f"Train: {F_train.shape}")
    print(f"Test: {F_test.shape}")

    print(f"Accuracy validación: {metrics['accuracy']:.4f}")
    print(f"F1 Macro validación: {metrics['f1_macro']:.4f}")

    print(f"Modelo: {model_path}")
    print(f"Predicciones: {predictions_path}")
    print(f"Métricas: {metrics_path}")

    print("=" * 70)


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

    parser.add_argument(
        "--model",
        choices=[
            "random_forest",
            "extra_trees",
            "svm",
            "mlp",
            "gradient_boosting"
        ],
        default="random_forest"
    )

    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.20
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=42
    )

    parser.add_argument(
        "--skip-test-filter",
        action="store_true"
    )

    parser.add_argument(
        "--skip-features",
        action="store_true"
    )

    parser.add_argument(
        "--skip-normalization",
        action="store_true"
    )

    args = parser.parse_args()

    run_pipeline(
        prefer_format=args.format,
        filter_test=not args.skip_test_filter,
        make_features=not args.skip_features,
        normalize=not args.skip_normalization,
        model_name=args.model,
        validation_size=args.validation_size,
        random_state=args.random_state
    )
