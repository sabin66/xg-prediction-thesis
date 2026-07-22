from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[2]

DEFAULT_IMAGE_PATH = (
    ROOT_DIR
    / "data"
    / "vision"
    / "images"
    / "shot5.png"
)

MODEL_DIR = ROOT_DIR / "api" / "models"
OUTPUT_DIR = ROOT_DIR / "outputs" / "vision"

MODEL_REPOSITORY = "martinjolif/yolo-football-ball-detection"
MODEL_FILENAME = "yolo-football-ball-detection.pt"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test automatycznej detekcji piłki na obrazie."
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Ścieżka do obrazu wejściowego.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Rozmiar obrazu wejściowego modelu YOLO.",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.15,
        help="Minimalny próg confidence detekcji.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Urządzenie obliczeniowe, np. cpu albo 0 dla GPU.",
    )

    return parser.parse_args()


def download_model() -> Path:
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = hf_hub_download(
        repo_id=MODEL_REPOSITORY,
        filename=MODEL_FILENAME,
        local_dir=MODEL_DIR,
    )

    return Path(model_path)


def load_image(image_path: Path) -> np.ndarray:
    if not image_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono obrazu: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Nie udało się wczytać obrazu: {image_path}"
        )

    return image


def tensor_to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy()


def draw_detection(
    image: np.ndarray,
    detection_index: int,
    bounding_box: np.ndarray,
    confidence: float,
) -> None:
    x1, y1, x2, y2 = bounding_box

    x1_int = int(round(float(x1)))
    y1_int = int(round(float(y1)))
    x2_int = int(round(float(x2)))
    y2_int = int(round(float(y2)))

    center_x = (float(x1) + float(x2)) / 2.0
    center_y = (float(y1) + float(y2)) / 2.0

    ground_x = center_x
    ground_y = float(y2)

    center_point = (
        int(round(center_x)),
        int(round(center_y)),
    )

    ground_point = (
        int(round(ground_x)),
        int(round(ground_y)),
    )

    cv2.rectangle(
        image,
        (x1_int, y1_int),
        (x2_int, y2_int),
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    cv2.circle(
        image,
        center_point,
        5,
        (255, 0, 0),
        -1,
        cv2.LINE_AA,
    )

    cv2.circle(
        image,
        ground_point,
        5,
        (0, 0, 255),
        -1,
        cv2.LINE_AA,
    )

    label = (
        f"ball {detection_index} "
        f"conf={confidence:.3f}"
    )

    label_position = (
        x1_int,
        max(y1_int - 10, 20),
    )

    cv2.putText(
        image,
        label,
        label_position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        4,
        cv2.LINE_AA,
    )

    cv2.putText(
        image,
        label,
        label_position,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    print()
    print(f"Detekcja {detection_index}")
    print(f"Confidence: {confidence:.4f}")

    print(
        "Bounding box: "
        f"x1={x1:.2f}, "
        f"y1={y1:.2f}, "
        f"x2={x2:.2f}, "
        f"y2={y2:.2f}"
    )

    print(
        "Środek bounding boxa: "
        f"x={center_x:.2f}, "
        f"y={center_y:.2f}"
    )

    print(
        "Dolny środek bounding boxa: "
        f"x={ground_x:.2f}, "
        f"y={ground_y:.2f}"
    )


def main() -> None:
    args = parse_arguments()

    image_path = args.image.resolve()
    image = load_image(image_path)

    model_path = download_model()
    model = YOLO(model_path)

    print(f"Model: {model_path}")
    print(f"Obraz: {image_path}")

    print(
        "Rozmiar obrazu: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

    print(f"imgsz: {args.imgsz}")
    print(f"Próg confidence: {args.confidence}")

    prediction_arguments = {
        "source": str(image_path),
        "imgsz": args.imgsz,
        "conf": args.confidence,
        "verbose": False,
    }

    if args.device is not None:
        prediction_arguments["device"] = args.device

    results = model.predict(
        **prediction_arguments
    )

    if not results:
        raise RuntimeError(
            "Model nie zwrócił wyników."
        )

    result = results[0]

    if result.boxes is None or len(result.boxes) == 0:
        print("Nie wykryto piłki.")
        return

    bounding_boxes = tensor_to_numpy(
        result.boxes.xyxy
    )

    confidences = tensor_to_numpy(
        result.boxes.conf
    )

    classes = tensor_to_numpy(
        result.boxes.cls
    ).astype(int)

    print(
        f"Liczba wszystkich detekcji: "
        f"{len(bounding_boxes)}"
    )

    output_image = image.copy()

    for index, (
        bounding_box,
        confidence,
        class_id,
    ) in enumerate(
        zip(
            bounding_boxes,
            confidences,
            classes,
        ),
        start=1,
    ):
        class_name = result.names.get(
            int(class_id),
            str(class_id),
        )

        print(
            f"\nKlasa detekcji {index}: "
            f"{class_name}"
        )

        draw_detection(
            image=output_image,
            detection_index=index,
            bounding_box=bounding_box,
            confidence=float(confidence),
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / (
            f"ball_detection_"
            f"{image_path.stem}_"
            f"{args.imgsz}_"
            f"{args.confidence:.2f}.jpg"
        )
    )

    saved = cv2.imwrite(
        str(output_path),
        output_image,
    )

    if not saved:
        raise RuntimeError(
            f"Nie udało się zapisać obrazu: "
            f"{output_path}"
        )

    print()
    print(f"Obraz wynikowy: {output_path}")


if __name__ == "__main__":
    main()