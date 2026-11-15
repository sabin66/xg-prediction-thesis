from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from huggingface_hub import hf_hub_download
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[2]

MODEL_DIR = ROOT_DIR / "api" / "models"
DEFAULT_IMAGE_PATH = (
    ROOT_DIR / "data" / "vision" / "images" / "shot5.png"
)
OUTPUT_DIR = ROOT_DIR / "outputs" / "vision"

MODEL_REPOSITORY = "Adit-jain/Soccana_Keypoint"
MODEL_FILENAME = "Model/weights/best.pt"
MODEL_TAG = "soccana_yolo11_29"


def download_model() -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = hf_hub_download(
        repo_id=MODEL_REPOSITORY,
        filename=MODEL_FILENAME,
        local_dir=MODEL_DIR,
    )

    return Path(model_path)


def tensor_to_numpy(value) -> np.ndarray | None:
    if value is None:
        return None

    if hasattr(value, "detach"):
        value = value.detach()

    if hasattr(value, "cpu"):
        value = value.cpu()

    if hasattr(value, "numpy"):
        value = value.numpy()

    return np.asarray(value)


def select_best_detection(result) -> int:
    if result.boxes is None:
        return 0

    if result.boxes.conf is None:
        return 0

    confidences = tensor_to_numpy(result.boxes.conf)

    if confidences is None or len(confidences) == 0:
        return 0

    return int(np.argmax(confidences))


def draw_filtered_keypoints(
    image: np.ndarray,
    points: np.ndarray,
    confidences: np.ndarray,
    confidence_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    output = image.copy()

    image_height, image_width = output.shape[:2]

    valid_mask = (
        (confidences >= confidence_threshold)
        & np.isfinite(points).all(axis=1)
        & (points[:, 0] > 0)
        & (points[:, 1] > 0)
        & (points[:, 0] < image_width)
        & (points[:, 1] < image_height)
    )

    for index, ((x, y), confidence) in enumerate(
        zip(points, confidences)
    ):
        if not valid_mask[index]:
            continue

        point = (
            int(round(float(x))),
            int(round(float(y))),
        )

        cv2.circle(
            output,
            point,
            7,
            (0, 255, 0),
            -1,
            cv2.LINE_AA,
        )

        label = f"{index + 1:02d} ({confidence:.2f})"

        cv2.putText(
            output,
            label,
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            label,
            (point[0] + 8, point[1] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

    return output, valid_mask


def save_keypoints_csv(
    output_path: Path,
    points: np.ndarray,
    confidences: np.ndarray,
    valid_mask: np.ndarray,
) -> None:
    with output_path.open(
        mode="w",
        encoding="utf-8",
        newline="",
    ) as file:
        writer = csv.writer(file)

        writer.writerow(
            [
                "keypoint_index",
                "pixel_x",
                "pixel_y",
                "confidence",
                "accepted",
            ]
        )

        for index, ((x, y), confidence) in enumerate(
            zip(points, confidences)
        ):
            writer.writerow(
                [
                    index + 1,
                    float(x),
                    float(y),
                    float(confidence),
                    bool(valid_mask[index]),
                ]
            )


def print_keypoint_statistics(
    points: np.ndarray,
    confidences: np.ndarray,
    valid_mask: np.ndarray,
    threshold: float,
) -> None:
    print()
    print("Punkty kluczowe:")
    print("-" * 65)

    for index, ((x, y), confidence) in enumerate(
        zip(points, confidences)
    ):
        status = "OK" if valid_mask[index] else "ODRZUCONY"

        print(
            f"Punkt {index + 1:02d}: "
            f"x={x:8.2f}, "
            f"y={y:8.2f}, "
            f"confidence={confidence:.3f}, "
            f"{status}"
        )

    print("-" * 65)
    print(f"Liczba wszystkich punktów: {len(points)}")
    print(
        f"Liczba punktów z confidence >= {threshold}: "
        f"{int(valid_mask.sum())}"
    )
    print(f"Średnie confidence: {float(confidences.mean()):.3f}")
    print(f"Mediana confidence: {float(np.median(confidences)):.3f}")
    print(f"Minimalne confidence: {float(confidences.min()):.3f}")
    print(f"Maksymalne confidence: {float(confidences.max()):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test detekcji punktów charakterystycznych boiska."
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Ścieżka do obrazu testowego.",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Rozmiar obrazu wejściowego modelu YOLO.",
    )

    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=0.15,
        help="Próg confidence dla całej detekcji boiska.",
    )

    parser.add_argument(
        "--keypoint-threshold",
        type=float,
        default=0.50,
        help="Próg confidence dla pojedynczych punktów.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Urządzenie, np. 0 dla GPU lub cpu.",
    )

    args = parser.parse_args()

    image_path = args.image.resolve()

    if not image_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono obrazu testowego: {image_path}"
        )

    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(
            f"Nie udało się wczytać obrazu: {image_path}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = download_model()

    print(f"Ładowanie modelu: {model_path}")
    print(f"Obraz wejściowy: {image_path}")
    print(f"Rozmiar obrazu: {image.shape[1]}x{image.shape[0]}")
    print(f"imgsz: {args.imgsz}")

    model = YOLO(model_path)

    prediction_arguments = {
        "source": str(image_path),
        "imgsz": args.imgsz,
        "conf": args.detection_confidence,
        "verbose": False,
    }

    if args.device is not None:
        prediction_arguments["device"] = args.device

    results = model.predict(**prediction_arguments)

    if not results:
        raise RuntimeError("Model nie zwrócił żadnego wyniku.")

    result = results[0]

    if result.keypoints is None:
        raise RuntimeError(
            "Model nie zwrócił punktów kluczowych."
        )

    all_points = tensor_to_numpy(result.keypoints.xy)
    all_confidences = tensor_to_numpy(result.keypoints.conf)

    if all_points is None or len(all_points) == 0:
        raise RuntimeError(
            "Brak współrzędnych punktów kluczowych."
        )

    detection_index = select_best_detection(result)

    if detection_index >= len(all_points):
        raise RuntimeError(
            "Nieprawidłowy indeks najlepszej detekcji."
        )

    points = all_points[detection_index]

    if all_confidences is None:
        confidences = np.ones(
            len(points),
            dtype=np.float32,
        )
    else:
        confidences = all_confidences[detection_index]

    if result.boxes is not None and result.boxes.conf is not None:
        box_confidences = tensor_to_numpy(result.boxes.conf)

        if (
            box_confidences is not None
            and detection_index < len(box_confidences)
        ):
            pitch_confidence = float(
                box_confidences[detection_index]
            )

            print(
                f"Pewność wykrycia boiska: "
                f"{pitch_confidence:.3f}"
            )

    filtered_image, valid_mask = draw_filtered_keypoints(
        image=image,
        points=points,
        confidences=confidences,
        confidence_threshold=args.keypoint_threshold,
    )

    output_image_path = (
        OUTPUT_DIR
        / (
            f"{MODEL_TAG}_"
            f"{args.imgsz}_"
            f"{args.keypoint_threshold:.2f}.jpg"
        )
    )

    output_csv_path = (
        OUTPUT_DIR
        / (
            f"{MODEL_TAG}_"
            f"{args.imgsz}_"
            f"{args.keypoint_threshold:.2f}.csv"
        )
    )

    if not cv2.imwrite(
        str(output_image_path),
        filtered_image,
    ):
        raise RuntimeError(
            f"Nie udało się zapisać obrazu: "
            f"{output_image_path}"
        )

    save_keypoints_csv(
        output_path=output_csv_path,
        points=points,
        confidences=confidences,
        valid_mask=valid_mask,
    )

    print_keypoint_statistics(
        points=points,
        confidences=confidences,
        valid_mask=valid_mask,
        threshold=args.keypoint_threshold,
    )

    print()
    print(f"Obraz wynikowy: {output_image_path}")
    print(f"Dane punktów: {output_csv_path}")

    valid_count = int(valid_mask.sum())

    if valid_count < 4:
        print()
        print(
            "Za mało wiarygodnych punktów do wyznaczenia "
            "homografii."
        )
    else:
        print()
        print(
            "Liczba punktów może wystarczyć do wyznaczenia "
            "homografii, ale trzeba jeszcze sprawdzić, czy "
            "punkty są poprawnie rozmieszczone i nie są "
            "współliniowe."
        )


if __name__ == "__main__":
    main()