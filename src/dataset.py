"""
Herramientas para crear y revisar el dataset de imágenes de dados (entrenamiento CNN).

Proporciona creación de árbol de carpetas por clase, guardado de recortes PNG y un modo
interactivo opcional para etiquetar detecciones. El flujo principal de captura en laboratorio
está implementado de forma más completa en ``capture.py``; este módulo puede reutilizarse para
scripts auxiliares o integración futura con ``ui.process_command``.

También reúne la lectura del dataset versionado (listado ordenado, partición aleatoria, bloques de
captura y correcciones de etiquetas) que comparten ``train.py``, ``evaluate.py`` y
``train_session_split.py``.
"""

import csv
import json
import os
import re
import time
from typing import TYPE_CHECKING, Dict, List, Tuple

import cv2
import numpy as np

from config import DATASET_DIR, DICE_FACES

if TYPE_CHECKING:
    from robot import NiryoVisionPicker

# Partición aleatoria estratificada 80/20 usada por ``train.py``.
SPLIT_SEED = 42
TRAIN_SPLIT = 0.8

# Pausa entre capturas (segundos) a partir de la cual empieza un nuevo bloque de captura.
CAPTURE_BLOCK_GAP_S = 60.0

# Etiquetas revisadas a mano: columnas ``file`` (relativa a DATASET_DIR), ``label`` y ``corrected_label``.
LABEL_CORRECTIONS_PATH = os.path.join(DATASET_DIR, "label_corrections.csv")


# ============================================================================
# LECTURA DEL DATASET VERSIONADO
# ============================================================================

def list_images(dataset_dir: str = DATASET_DIR) -> Tuple[List[str], np.ndarray]:
    """Lista los ``.png`` por clase en orden alfabético.

    El orden importa: la partición aleatoria depende de él, y ``os.listdir`` no lo garantiza.

    Returns:
        Tupla ``(paths, labels)``; ``labels`` son índices sobre ``DICE_FACES`` según la carpeta.
    """
    paths: List[str] = []
    labels: List[int] = []
    for class_idx, face in enumerate(DICE_FACES):
        class_dir = os.path.join(dataset_dir, face)
        if not os.path.isdir(class_dir):
            continue
        for fname in sorted(os.listdir(class_dir)):
            if fname.lower().endswith(".png"):
                paths.append(os.path.join(class_dir, fname))
                labels.append(class_idx)
    return paths, np.array(labels, dtype=int)


def random_split(labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Partición aleatoria estratificada de ``train.py``.

    Returns:
        Índices ``(train, val)`` sobre el orden de ``list_images``.
    """
    from sklearn.model_selection import train_test_split

    train_idx, val_idx = train_test_split(
        np.arange(len(labels)), test_size=1 - TRAIN_SPLIT, stratify=labels, random_state=SPLIT_SEED
    )
    return train_idx, val_idx


def capture_timestamps(paths: List[str]) -> np.ndarray:
    """Instante de captura en segundos (época Unix), leído del nombre ``<cara>_<ms>.png``."""
    return np.array(
        [int(os.path.splitext(os.path.basename(p))[0].rsplit("_", 1)[1]) for p in paths]
    ) / 1000.0


def capture_blocks(timestamps: np.ndarray, gap_s: float = CAPTURE_BLOCK_GAP_S) -> np.ndarray:
    """Numera los bloques de captura: uno nuevo tras cada pausa mayor que ``gap_s``."""
    order = np.argsort(timestamps, kind="stable")
    starts = np.diff(timestamps[order], prepend=timestamps[order[0]]) > gap_s
    blocks = np.empty(len(timestamps), dtype=int)
    blocks[order] = np.cumsum(starts)
    return blocks


def load_label_corrections(path: str = LABEL_CORRECTIONS_PATH) -> Dict[str, str]:
    """Lee las correcciones como diccionario ``"<carpeta>/<archivo>" -> cara corregida``."""
    with open(path, newline="", encoding="utf-8") as handle:
        return {row["file"]: row["corrected_label"] for row in csv.DictReader(handle)}


def apply_label_corrections(
    paths: List[str], labels: np.ndarray, corrections: Dict[str, str]
) -> np.ndarray:
    """Devuelve una copia de ``labels`` con las correcciones aplicadas; no mueve archivos."""
    corrected = labels.copy()
    for i, path in enumerate(paths):
        key = f"{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}"
        if key in corrections:
            corrected[i] = DICE_FACES.index(corrections[key])
    return corrected


def write_json(path: str, content: dict) -> None:
    """Escribe ``content`` como JSON indentado, con las filas de enteros en una sola línea."""
    text = json.dumps(content, indent=2)
    text = re.sub(r"\[\s+(\d+(?:,\s+\d+)*)\s+\]", lambda m: "[" + " ".join(m[1].split()) + "]", text)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(f"Written {path}")


# ============================================================================
# CAPTURA Y REVISIÓN
# ============================================================================


def ensure_dataset_dirs(dataset_dir: str = DATASET_DIR) -> None:
    """Crea bajo ``dataset_dir`` una subcarpeta por cada etiqueta en ``DICE_FACES``.

    Args:
        dataset_dir: Directorio raíz del dataset (por defecto ``config.DATASET_DIR``).
    """
    for face in DICE_FACES:
        path = os.path.join(dataset_dir, face)
        os.makedirs(path, exist_ok=True)
    print(f"[DATASET] Directorios creados en {dataset_dir}")


def save_crop(crop: np.ndarray, label: str, dataset_dir: str = DATASET_DIR) -> str:
    """Guarda un recorte etiquetado como PNG en ``dataset_dir/<label>/``.

    Args:
        crop: Imagen BGR del dado.
        label: Una de las caras en ``DICE_FACES``.
        dataset_dir: Raíz del dataset.

    Returns:
        Ruta absoluta o relativa del archivo escrito.

    Raises:
        ValueError: Si ``label`` no es una clase válida.
    """
    if label not in DICE_FACES:
        raise ValueError(f"Label '{label}' no valido. Opciones: {DICE_FACES}")

    folder = os.path.join(dataset_dir, label)
    os.makedirs(folder, exist_ok=True)

    timestamp = int(time.time() * 1000)
    filename = f"{label}_{timestamp}.png"
    filepath = os.path.join(folder, filename)

    cv2.imwrite(filepath, crop)
    return filepath


def get_dataset_summary(dataset_dir: str = DATASET_DIR) -> dict:
    """Cuenta imágenes ``.png`` por clase para comprobar balance antes de entrenar.

    Returns:
        Diccionario ``cara -> número de archivos``.
    """
    summary = {}
    for face in DICE_FACES:
        folder = os.path.join(dataset_dir, face)
        if os.path.isdir(folder):
            count = len([f for f in os.listdir(folder) if f.endswith(".png")])
        else:
            count = 0
        summary[face] = count
    return summary


def capture_dataset_mode(picker: "NiryoVisionPicker", detect_fn, workspace_corners: np.ndarray) -> None:
    """Modo mínimo de captura por consola sobre una sola captura de frame.

    Detecta objetos con ``detect_fn`` (típicamente ``vision.detect_objects``), muestra cada
    recorte y pide la etiqueta por teclado. Para salir se usa la letra ``Q`` mayúscula; tener en
    cuenta la colisión con la cara ``Q`` (reina) — en ese caso conviene usar ``capture.py``.

    Args:
        picker: Instancia conectada con ``capture_frame``.
        detect_fn: Función ``(frame, workspace_corners) -> lista de objetos``.
        workspace_corners: Matriz de esquinas del workspace en píxeles.

    Note:
        Flujo simplificado; para captura continua y teclas en ventana preferir ``capture.run_capture``.
    """
    ensure_dataset_dirs()

    print("\n[DATASET] Modo captura activado")
    print(f"  Caras validas: {DICE_FACES}")
    print("  Etiqueta por dado; 'S' skip; 'Q' salir (mayúscula)")

    frame = picker.capture_frame()
    objects = detect_fn(frame, workspace_corners)

    if not objects:
        print("[DATASET] No se detectaron objetos. Asegurate de que hay dados en el workspace.")
        return

    for i, obj in enumerate(objects, start=1):
        x, y, w, h = obj["bounding_rect"]
        crop = frame[y:y+h, x:x+w]

        cv2.imshow("Crop para etiquetar", crop)
        cv2.waitKey(1)

        label = input(f"  [{i}/{len(objects)}] Etiqueta para este dado (cara): ").strip().upper()

        if label == "Q":
            print("[DATASET] Saliendo del modo captura")
            break
        if label == "S":
            print("  Saltado")
            continue
        if label not in DICE_FACES:
            print(f"  Label '{label}' no valido, saltando")
            continue

        filepath = save_crop(crop, label)
        print(f"  Guardado: {filepath}")

    cv2.destroyWindow("Crop para etiquetar")

    summary = get_dataset_summary()
    print("\n[DATASET] Resumen actual:")
    for face, count in summary.items():
        print(f"  {face}: {count} imagenes")
