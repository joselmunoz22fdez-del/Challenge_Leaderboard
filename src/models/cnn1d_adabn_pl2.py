"""
Tennis Gesture HAR – cnn1d_adabn_pl2
=====================================

CNN 1D sobre la señal cruda de los 4 acelerómetros, con adaptación a cada
sesión de test mediante AdaBN y pseudo-etiquetas (dos rondas).

Pasos:
  1. Cargar los datos con las utilidades oficiales del challenge.
  2. Corregir sesiones con sensores intercambiados (se detecta por la gravedad).
  3. Entrenar una CNN 1D sobre P1-P12 con data augmentation.
  4. Para cada sesión de test (sujeto x dispositivo x sesión):
       - AdaBN: recalcular las estadísticas de BatchNorm con las ventanas
         de esa sesión, para compensar las diferencias entre personas y
         dispositivos.
  5. Pseudo-etiquetas: añadir al entrenamiento las ventanas de test en las que
     el modelo está más seguro (60 % en la 1.ª ronda, 80 % en la 2.ª), con la
     clase que él mismo predice, y reentrenar desde cero.
  6. Repetir con 3 semillas, promediar probabilidades y escribir el CSV.

Qué NO se usa: las etiquetas del test (no las tenemos), el sample_id, el orden
de las filas ni el timestamp. Tampoco se fuerza que haya 1/6 de cada clase:
el modelo tiene que funcionar aunque un sujeto solo hiciera drives.

Uso (desde la raíz del repo, tarda ~15 min en una RTX 3060):
    python src/models/cnn1d_adabn_pl2.py --data_dir data/raw
"""
import argparse
import itertools
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "utils"))
from challenge_utils import load_train, load_test, create_submission  # noqa: E402

CLASES = ["BackhandRH", "BackhandTwoH", "Drive", "Lob", "Serve", "Waiting"]
DISPOSITIVO = "cuda" if torch.cuda.is_available() else "cpu"

# Hiperparámetros. Se eligieron con validación LOSO sobre P1-P12.
EPOCAS = 15
BATCH = 128
LR = 2e-3
WEIGHT_DECAY = 1e-2
ANCHO = 64              # canales de la primera capa convolucional
DROPOUT = 0.3
SEMILLAS = [0, 1, 2]
ROTACION_GRADOS = 20    # rotación aleatoria de cada sensor (colocación distinta)
AMPLITUD = 1.5          # escala global de la intensidad del golpe, entre 1/1.5 y 1.5
PROB_APAGAR_SENSOR = 0.05
FRACCION_PSEUDO = [0.6, 0.8]   # ventanas de test más seguras usadas en cada ronda


# ---------------------------------------------------------------------------
# 1. Preprocesado
# ---------------------------------------------------------------------------

# Dirección media de la gravedad en cada sensor (pecho, cintura, muñeca izq.,
# muñeca dcha.), medida en el entrenamiento. Sirve para detectar sensores
# que se colocaron en el sitio equivocado.
GRAVEDAD_TIPICA = np.array([[0.97, -0.08, -0.24],
                            [0.91, -0.02, -0.40],
                            [-0.53, -0.84, 0.11],
                            [-0.69, 0.72, -0.06]])


def id_sesion(meta):
    """Etiqueta 'P13_Commercial_S1' para cada ventana."""
    return (meta.subject_id.astype(str) + "_" + meta.device_type.astype(str)
            + "_" + meta.session.astype(str)).values


def corregir_sensores_intercambiados(X, meta, umbral_grados=60):
    """En alguna sesión los sensores se enchufaron en el hueco equivocado
    (por ejemplo, en P2 Custom S2 están cambiados el pecho y la muñeca izquierda).
    Para cada sesión comparamos la gravedad media de cada sensor con la típica
    y, si otra asignación encaja mucho mejor, reordenamos los sensores."""
    X = X.copy()
    tipica = GRAVEDAD_TIPICA / np.linalg.norm(GRAVEDAD_TIPICA, axis=1, keepdims=True)
    sesiones = id_sesion(meta)

    for sesion in np.unique(sesiones):
        filas = sesiones == sesion
        gravedad = X[filas].mean(axis=(0, 1)).reshape(4, 3)
        gravedad /= np.linalg.norm(gravedad, axis=1, keepdims=True)

        def error_angular(orden):
            coseno = np.clip((gravedad[list(orden)] * tipica).sum(axis=1), -1, 1)
            return np.degrees(np.arccos(coseno)).sum()

        mejor = min(itertools.permutations(range(4)), key=error_angular)
        if error_angular((0, 1, 2, 3)) - error_angular(mejor) > umbral_grados:
            columnas = np.concatenate([np.arange(3 * s, 3 * s + 3) for s in mejor])
            X[filas] = X[filas][:, :, columnas]
            print(f"  {sesion}: sensores reordenados como {mejor}")
    return X


def entradas_red(x):
    """(B, 200, 12) -> (B, 32, 200).
    A los 12 canales x, y, z añadimos el módulo de cada sensor (no depende de
    cómo esté girado) y la derivada de todo (el 'jerk', que marca el impacto)."""
    B = x.shape[0]
    modulos = x.view(B, 200, 4, 3).norm(dim=-1)
    x = torch.cat([x, modulos], dim=2)
    derivada = torch.diff(x, dim=1, prepend=x[:, :1])
    x = torch.cat([x, 5 * derivada], dim=2)
    return x.transpose(1, 2)


# ---------------------------------------------------------------------------
# 2. Data augmentation (solo en entrenamiento)
# ---------------------------------------------------------------------------

def rotaciones_aleatorias(n, grados):
    """n matrices de rotación 3D pequeñas (fórmula de Rodrigues)."""
    eje = F.normalize(torch.randn(n, 3, device=DISPOSITIVO), dim=1)
    angulo = torch.randn(n, 1, 1, device=DISPOSITIVO) * np.radians(grados)
    K = torch.zeros(n, 3, 3, device=DISPOSITIVO)
    K[:, 0, 1], K[:, 0, 2] = -eje[:, 2], eje[:, 1]
    K[:, 1, 0], K[:, 1, 2] = eje[:, 2], -eje[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -eje[:, 1], eje[:, 0]
    identidad = torch.eye(3, device=DISPOSITIVO)
    return identidad + torch.sin(angulo) * K + (1 - torch.cos(angulo)) * (K @ K)


def aumentar(x):
    """Simula lo que cambia de una persona o dispositivo a otro:
    colocación del sensor, ganancia, ruido, un sensor que falla, la fuerza del
    golpe y en qué momento de la ventana cae el golpe."""
    B = x.shape[0]
    s = x.view(B, 200, 4, 3)

    R = rotaciones_aleatorias(B * 4, ROTACION_GRADOS).view(B, 1, 4, 3, 3)
    s = (R @ s.unsqueeze(-1)).squeeze(-1)                                  # colocación
    s = s * (1 + 0.1 * torch.randn(B, 1, 4, 1, device=DISPOSITIVO))       # ganancia por sensor
    s = s + 0.02 * torch.randn_like(s)                                     # ruido
    apagado = torch.rand(B, 1, 4, 1, device=DISPOSITIVO) < PROB_APAGAR_SENSOR
    s = s * (~apagado)                                                     # sensor caído

    # Golpe más fuerte o más suave: escalamos la parte dinámica de los 4
    # sensores a la vez, sin tocar la media (la gravedad).
    factor = torch.exp((torch.rand(B, 1, 1, 1, device=DISPOSITIVO) * 2 - 1) * np.log(AMPLITUD))
    media = s.mean(dim=1, keepdim=True)
    s = media + factor * (s - media)

    x = s.reshape(B, 200, 12)
    desplazamiento = torch.randint(0, 200, (1,)).item()                    # los golpes se repiten
    return torch.roll(x, desplazamiento, dims=1)


# ---------------------------------------------------------------------------
# 3. Modelo
# ---------------------------------------------------------------------------

def bloque_conv(entrada, salida, kernel):
    return nn.Sequential(
        nn.Conv1d(entrada, salida, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm1d(salida),
        nn.ReLU(inplace=True),
    )


class CNN1D(nn.Module):
    """6 capas convolucionales en 3 etapas. Al final se resume la ventana con la
    media y el máximo de cada canal: la media describe el movimiento general y
    el máximo el pico del golpe."""

    def __init__(self, canales_entrada=32, ancho=ANCHO, dropout=DROPOUT):
        super().__init__()
        w = ancho
        self.extractor = nn.Sequential(
            bloque_conv(canales_entrada, w, 7), bloque_conv(w, w, 5), nn.MaxPool1d(2),
            bloque_conv(w, 2 * w, 5), bloque_conv(2 * w, 2 * w, 5), nn.MaxPool1d(2),
            bloque_conv(2 * w, 4 * w, 3), bloque_conv(4 * w, 4 * w, 3),
        )
        self.clasificador = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * w, len(CLASES)))

    def forward(self, x):
        z = self.extractor(x)
        resumen = torch.cat([z.mean(dim=2), z.amax(dim=2)], dim=1)
        return self.clasificador(resumen)


# ---------------------------------------------------------------------------
# 4. Entrenamiento y predicción
# ---------------------------------------------------------------------------

def entrenar(X, y, semilla):
    """Entrena una CNN desde cero. X, y ya están en la GPU."""
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    red = CNN1D().to(DISPOSITIVO)
    pasos_por_epoca = len(X) // BATCH
    optimizador = torch.optim.AdamW(red.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    planificador = torch.optim.lr_scheduler.OneCycleLR(
        optimizador, LR, total_steps=EPOCAS * pasos_por_epoca, pct_start=0.2)

    for _ in range(EPOCAS):
        red.train()
        orden = torch.randperm(len(X), device=DISPOSITIVO)
        for i in range(pasos_por_epoca):
            lote = orden[i * BATCH:(i + 1) * BATCH]
            x = aumentar(X[lote])
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=DISPOSITIVO == "cuda"):
                salida = red(entradas_red(x)).float()
                # label smoothing: evita que la red se confíe en exceso
                perdida = F.cross_entropy(salida, y[lote], label_smoothing=0.1)
            optimizador.zero_grad(set_to_none=True)
            perdida.backward()
            optimizador.step()
            planificador.step()
    return red


@torch.no_grad()
def probabilidades(red, X):
    red.eval()
    trozos = [F.softmax(red(entradas_red(X[i:i + 512])).float(), dim=1) for i in range(0, len(X), 512)]
    return torch.cat(trozos).cpu().numpy()


@torch.no_grad()
def predecir_con_adabn(red, X, sesiones):
    """AdaBN: la red normaliza internamente con la media y la varianza del
    entrenamiento, que no tienen por qué ser las de una persona nueva. Para cada
    sesión de test recalculamos esas estadísticas con sus propias ventanas
    (sin etiquetas) y predecimos. Al acabar restauramos la red original."""
    capas_bn = [m for m in red.modules() if isinstance(m, nn.BatchNorm1d)]
    pesos_originales = {k: v.clone() for k, v in red.state_dict().items()}
    P = np.zeros((len(X), len(CLASES)), np.float32)

    for sesion in np.unique(sesiones):
        filas = np.where(sesiones == sesion)[0]
        Xs = X[torch.tensor(filas, device=DISPOSITIVO)]
        for bn in capas_bn:
            bn.reset_running_stats()
            bn.momentum = None          # media acumulada de toda la sesión
        red.train()                     # en modo train BatchNorm actualiza sus estadísticas
        for i in range(0, len(Xs), 512):
            red(entradas_red(Xs[i:i + 512]))
        P[filas] = probabilidades(red, Xs)
        red.load_state_dict(pesos_originales)

    for bn in capas_bn:
        bn.momentum = 0.1
    return P


def mas_seguras(P, sesiones, fraccion):
    """Índices de las ventanas con mayor confianza dentro de cada sesión.
    Se toma la misma fracción en todas las sesiones, pero sin imponer cuántas
    de cada clase: si una sesión fuera toda de drives, saldrían todo drives."""
    confianza = P.max(axis=1)
    elegidas = []
    for sesion in np.unique(sesiones):
        filas = np.where(sesiones == sesion)[0]
        orden = np.argsort(-confianza[filas])
        elegidas.append(filas[orden[:int(fraccion * len(filas))]])
    return np.concatenate(elegidas)


def modelo_completo(Xtr, ytr, Xte, sesiones_te, semilla):
    """Una semilla: entrenamiento + AdaBN + dos rondas de pseudo-etiquetas."""
    red = entrenar(Xtr, ytr, semilla)
    P = predecir_con_adabn(red, Xte, sesiones_te)

    for ronda, fraccion in enumerate(FRACCION_PSEUDO, start=1):
        elegidas = mas_seguras(P, sesiones_te, fraccion)
        X_ampliado = torch.cat([Xtr, Xte[torch.tensor(elegidas, device=DISPOSITIVO)]])
        pseudo = torch.tensor(P[elegidas].argmax(axis=1), device=DISPOSITIVO)
        y_ampliado = torch.cat([ytr, pseudo])
        red = entrenar(X_ampliado, y_ampliado, semilla + 100 * ronda)   # red nueva desde cero
        P = predecir_con_adabn(red, Xte, sesiones_te)
        print(f"  semilla {semilla}, ronda {ronda}: {len(elegidas)} ventanas de test pseudo-etiquetadas")
    return P


# ---------------------------------------------------------------------------
# 5. Programa principal
# ---------------------------------------------------------------------------

def main(datos, salida):
    print("Cargando datos...")
    Xtr, ytr_texto, meta_tr = load_train(datos, prefer_format="parquet")
    Xte, meta_te = load_test(datos, prefer_format="parquet")
    ytr = np.array([CLASES.index(c) for c in ytr_texto])

    print("Comprobando la colocación de los sensores...")
    Xtr = corregir_sensores_intercambiados(Xtr, meta_tr)
    Xte = corregir_sensores_intercambiados(Xte, meta_te)

    Xtr = torch.tensor(Xtr, device=DISPOSITIVO)
    ytr = torch.tensor(ytr, device=DISPOSITIVO)
    Xte = torch.tensor(Xte, device=DISPOSITIVO)
    sesiones_te = id_sesion(meta_te)

    P = np.zeros((len(Xte), len(CLASES)), np.float32)
    for semilla in SEMILLAS:
        print(f"Semilla {semilla}...")
        P += modelo_completo(Xtr, ytr, Xte, sesiones_te, semilla) / len(SEMILLAS)

    prediccion = np.array(CLASES)[P.argmax(axis=1)]
    create_submission(meta_te["sample_id"].values, prediccion, output_file=salida)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="CNN 1D + AdaBN + pseudo-etiquetas (Tennis HAR).")
    ap.add_argument("--data_dir", default="data/raw")
    ap.add_argument("--output", default="submissions/submission_cnn1d_adabn_pl2.csv")
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = True
    main(args.data_dir, args.output)
