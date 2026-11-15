from __future__ import annotations

import argparse
import math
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

DEFAULT_HOMOGRAPHY_PATH = (
    ROOT_DIR
    / "outputs"
    / "vision"
    / "shot5_pnlcalib_image_to_world.npy"
)

MODEL_DIR = ROOT_DIR / "api" / "models"
OUTPUT_DIR = ROOT_DIR / "outputs" / "vision"

MODEL_REPOSITORY = "martinjolif/yolo-football-ball-detection"
MODEL_FILENAME = "yolo-football-ball-detection.pt"

PITCH_HALF_LENGTH_M = 52.5
PITCH_HALF_WIDTH_M = 34.0
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0

STATSBOMB_LENGTH = 120.0
STATSBOMB_WIDTH = 80.0

GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
GOAL_Y_LEFT_POST = 36.0
GOAL_Y_RIGHT_POST = 44.0


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Automatyczna detekcja piłki, transformacja jej położenia "
            "do współrzędnych boiska i walidacja ręczna."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Oryginalny obraz wykorzystany podczas kalibracji.",
    )

    parser.add_argument(
        "--homography",
        type=Path,
        default=DEFAULT_HOMOGRAPHY_PATH,
        help="Macierz image_to_world zapisana przez PnLCalib.",
    )

    parser.add_argument(
        "--goal-side",
        choices=["left", "right"],
        required=True,
        help=(
            "Położenie atakowanej bramki w układzie PnLCalib: "
            "right dla X=+52.5 albo left dla X=-52.5."
        ),
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=1280,
        help="Rozmiar wejścia modelu YOLO.",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.15,
        help="Minimalny próg confidence detekcji piłki.",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Urządzenie: cpu albo 0 dla pierwszego GPU.",
    )

    return parser.parse_args()


def download_model() -> Path:
    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    local_model_path = MODEL_DIR / MODEL_FILENAME

    if local_model_path.exists():
        return local_model_path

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


def load_homography(
    homography_path: Path,
) -> np.ndarray:
    if not homography_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono homografii: {homography_path}"
        )

    homography = np.load(homography_path)

    if homography.shape != (3, 3):
        raise ValueError(
            "Macierz image_to_world powinna mieć rozmiar 3x3, "
            f"otrzymano {homography.shape}."
        )

    if not np.isfinite(homography).all():
        raise ValueError(
            "Macierz image_to_world zawiera nieprawidłowe wartości."
        )

    return homography.astype(np.float64)


def tensor_to_numpy(value) -> np.ndarray:
    return value.detach().cpu().numpy()


def pixel_to_world(
    pixel_x: float,
    pixel_y: float,
    image_to_world: np.ndarray,
) -> tuple[float, float]:
    """
    Przekształca punkt obrazu do współrzędnych murawy.

    Homografia została wyznaczona dla płaszczyzny boiska Z=0.
    Wynik jest zapisany w metrach w układzie PnLCalib:
    X około [-52.5, 52.5], Y około [-34, 34].
    """

    pixel_point = np.array(
        [pixel_x, pixel_y, 1.0],
        dtype=np.float64,
    )

    world_homogeneous = image_to_world @ pixel_point
    scale = float(world_homogeneous[2])

    if abs(scale) < 1e-12:
        raise RuntimeError(
            "Nie można przeliczyć punktu — "
            "współczynnik skali jest bliski zeru."
        )

    world_x = float(world_homogeneous[0] / scale)
    world_y = float(world_homogeneous[1] / scale)

    return world_x, world_y


def world_to_statsbomb(
    world_x: float,
    world_y: float,
    goal_side: str,
) -> tuple[float, float]:
    """
    Przelicza metryczny układ PnLCalib na układ StatsBomb 120 x 80.

    Model xG zakłada, że atakowana bramka znajduje się przy X=120.
    Gdy bramka leży przy X=-52.5, układ jest obracany o 180 stopni,
    dlatego odwracane są zarówno współrzędna X, jak i Y.
    """

    if goal_side == "right":
        statsbomb_x = (
            (world_x + PITCH_HALF_LENGTH_M)
            / PITCH_LENGTH_M
            * STATSBOMB_LENGTH
        )
        statsbomb_y = (
            (world_y + PITCH_HALF_WIDTH_M)
            / PITCH_WIDTH_M
            * STATSBOMB_WIDTH
        )
    elif goal_side == "left":
        statsbomb_x = (
            (PITCH_HALF_LENGTH_M - world_x)
            / PITCH_LENGTH_M
            * STATSBOMB_LENGTH
        )
        statsbomb_y = (
            (PITCH_HALF_WIDTH_M - world_y)
            / PITCH_WIDTH_M
            * STATSBOMB_WIDTH
        )
    else:
        raise ValueError(
            "goal_side musi mieć wartość 'left' albo 'right'."
        )

    return float(statsbomb_x), float(statsbomb_y)


def calculate_distance_to_goal(
    statsbomb_x: float,
    statsbomb_y: float,
) -> float:
    """
    Oblicza odległość od środka bramki w jednostkach StatsBomb.
    """

    return math.hypot(
        GOAL_X - statsbomb_x,
        GOAL_Y_CENTER - statsbomb_y,
    )


def calculate_shot_angle(
    statsbomb_x: float,
    statsbomb_y: float,
) -> float:
    """
    Oblicza kąt widzenia bramki w radianach.

    Kąt jest wyznaczany pomiędzy wektorami prowadzącymi od miejsca
    strzału do słupków (120, 36) i (120, 44). Zastosowanie atan2
    z iloczynem wektorowym i skalarnym jest stabilne numerycznie.
    """

    vector_to_left_post = np.array(
        [
            GOAL_X - statsbomb_x,
            GOAL_Y_LEFT_POST - statsbomb_y,
        ],
        dtype=np.float64,
    )

    vector_to_right_post = np.array(
        [
            GOAL_X - statsbomb_x,
            GOAL_Y_RIGHT_POST - statsbomb_y,
        ],
        dtype=np.float64,
    )

    cross_product = (
        vector_to_left_post[0] * vector_to_right_post[1]
        - vector_to_left_post[1] * vector_to_right_post[0]
    )

    dot_product = float(
        np.dot(
            vector_to_left_post,
            vector_to_right_post,
        )
    )

    return math.atan2(
        abs(float(cross_product)),
        dot_product,
    )


def calculate_point_metrics(
    world_x: float,
    world_y: float,
    goal_side: str,
) -> dict[str, float | tuple[float, float]]:
    """
    Tworzy komplet cech geometrycznych dla wskazanego punktu boiska.
    Ta sama funkcja jest używana dla detekcji YOLO i kliknięcia ręcznego,
    dzięki czemu oba wyniki są liczone identycznym sposobem.
    """

    statsbomb_x, statsbomb_y = world_to_statsbomb(
        world_x=world_x,
        world_y=world_y,
        goal_side=goal_side,
    )

    distance = calculate_distance_to_goal(
        statsbomb_x=statsbomb_x,
        statsbomb_y=statsbomb_y,
    )

    angle = calculate_shot_angle(
        statsbomb_x=statsbomb_x,
        statsbomb_y=statsbomb_y,
    )

    return {
        "statsbomb": (
            statsbomb_x,
            statsbomb_y,
        ),
        "distance": distance,
        "angle": angle,
    }


def warn_if_outside_pitch(
    statsbomb_x: float,
    statsbomb_y: float,
) -> None:
    if not (0.0 <= statsbomb_x <= STATSBOMB_LENGTH):
        print(
            "Ostrzeżenie: współrzędna StatsBomb X "
            "znajduje się poza boiskiem."
        )

    if not (0.0 <= statsbomb_y <= STATSBOMB_WIDTH):
        print(
            "Ostrzeżenie: współrzędna StatsBomb Y "
            "znajduje się poza boiskiem."
        )


def calculate_ball_points(
    bounding_box: np.ndarray,
) -> dict[str, tuple[float, float]]:
    x1, y1, x2, y2 = map(
        float,
        bounding_box,
    )

    center_x = (x1 + x2) / 2.0
    center_y = (y1 + y2) / 2.0

    bottom_center_x = center_x
    bottom_center_y = y2

    return {
        "center": (
            center_x,
            center_y,
        ),
        "bottom_center": (
            bottom_center_x,
            bottom_center_y,
        ),
    }


def draw_detection(
    image: np.ndarray,
    bounding_box: np.ndarray,
    confidence: float,
    detection_index: int,
    is_selected: bool,
) -> dict[str, tuple[float, float]]:
    x1, y1, x2, y2 = map(
        float,
        bounding_box,
    )

    ball_points = calculate_ball_points(
        bounding_box,
    )

    center_x, center_y = ball_points["center"]
    bottom_x, bottom_y = ball_points["bottom_center"]

    rectangle_thickness = 4 if is_selected else 2

    cv2.rectangle(
        image,
        (
            int(round(x1)),
            int(round(y1)),
        ),
        (
            int(round(x2)),
            int(round(y2)),
        ),
        (0, 255, 0),
        rectangle_thickness,
        cv2.LINE_AA,
    )

    # Środek bounding boxa.
    cv2.circle(
        image,
        (
            int(round(center_x)),
            int(round(center_y)),
        ),
        6,
        (255, 0, 0),
        -1,
        cv2.LINE_AA,
    )

    # Dolny środek bounding boxa.
    cv2.circle(
        image,
        (
            int(round(bottom_x)),
            int(round(bottom_y)),
        ),
        6,
        (0, 0, 255),
        -1,
        cv2.LINE_AA,
    )

    label = (
        f"ball {detection_index} "
        f"conf={confidence:.3f}"
    )

    if is_selected:
        label += " SELECTED"

    label_position = (
        int(round(x1)),
        max(int(round(y1)) - 10, 20),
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

    return ball_points


def handle_mouse_click(
    event: int,
    pixel_x: int,
    pixel_y: int,
    flags: int,
    parameters: dict,
) -> None:
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    image_to_world = parameters["image_to_world"]
    automatic_points = parameters["automatic_points"]
    goal_side = parameters["goal_side"]

    manual_world_x, manual_world_y = pixel_to_world(
        pixel_x=pixel_x,
        pixel_y=pixel_y,
        image_to_world=image_to_world,
    )

    manual_metrics = calculate_point_metrics(
        world_x=manual_world_x,
        world_y=manual_world_y,
        goal_side=goal_side,
    )

    manual_statsbomb_x, manual_statsbomb_y = (
        manual_metrics["statsbomb"]
    )
    manual_distance = float(manual_metrics["distance"])
    manual_angle = float(manual_metrics["angle"])

    print()
    print("=" * 68)
    print("RĘCZNA WALIDACJA")
    print("=" * 68)

    print(
        f"Kliknięty piksel: "
        f"x={pixel_x}, y={pixel_y}"
    )

    print(
        f"Pozycja ręczna na boisku: "
        f"X={manual_world_x:.3f}, "
        f"Y={manual_world_y:.3f}"
    )

    print(
        f"Pozycja ręczna StatsBomb: "
        f"X={manual_statsbomb_x:.3f}, "
        f"Y={manual_statsbomb_y:.3f}"
    )

    warn_if_outside_pitch(
        statsbomb_x=manual_statsbomb_x,
        statsbomb_y=manual_statsbomb_y,
    )

    print(
        f"Odległość ręczna: "
        f"{manual_distance:.3f} jednostek StatsBomb"
    )

    print(
        f"Kąt ręczny: "
        f"{manual_angle:.6f} rad "
        f"({math.degrees(manual_angle):.3f}°)"
    )

    for point_name, point_data in automatic_points.items():
        automatic_pixel = point_data["pixel"]
        automatic_world = point_data["world"]

        automatic_statsbomb_x, automatic_statsbomb_y = (
            point_data["statsbomb"]
        )
        automatic_distance = float(
            point_data["distance"]
        )
        automatic_angle = float(
            point_data["angle"]
        )

        pixel_error = math.hypot(
            automatic_pixel[0] - pixel_x,
            automatic_pixel[1] - pixel_y,
        )

        world_error = math.hypot(
            automatic_world[0] - manual_world_x,
            automatic_world[1] - manual_world_y,
        )

        statsbomb_position_error = math.hypot(
            automatic_statsbomb_x - manual_statsbomb_x,
            automatic_statsbomb_y - manual_statsbomb_y,
        )

        distance_error = abs(
            automatic_distance - manual_distance
        )

        angle_error = abs(
            automatic_angle - manual_angle
        )

        print()
        print("-" * 68)
        print(f"AUTOMATYCZNY PUNKT: {point_name}")

        print(
            f"Piksel: "
            f"x={automatic_pixel[0]:.2f}, "
            f"y={automatic_pixel[1]:.2f}"
        )

        print(
            f"Boisko: "
            f"X={automatic_world[0]:.3f}, "
            f"Y={automatic_world[1]:.3f}"
        )

        print(
            f"StatsBomb: "
            f"X={automatic_statsbomb_x:.3f}, "
            f"Y={automatic_statsbomb_y:.3f}"
        )

        warn_if_outside_pitch(
            statsbomb_x=automatic_statsbomb_x,
            statsbomb_y=automatic_statsbomb_y,
        )

        print(
            f"Odległość automatyczna: "
            f"{automatic_distance:.3f} jednostek StatsBomb"
        )

        print(
            f"Kąt automatyczny: "
            f"{automatic_angle:.6f} rad "
            f"({math.degrees(automatic_angle):.3f}°)"
        )

        print(
            f"Błąd pikselowy względem kliknięcia: "
            f"{pixel_error:.3f} px"
        )

        print(
            f"Błąd położenia na boisku: "
            f"{world_error:.3f} m"
        )

        print(
            f"Błąd położenia StatsBomb: "
            f"{statsbomb_position_error:.3f}"
        )

        print(
            f"Błąd odległości: "
            f"{distance_error:.3f} jednostek StatsBomb"
        )

        print(
            f"Błąd kąta: "
            f"{angle_error:.6f} rad "
            f"({math.degrees(angle_error):.3f}°)"
        )


def main() -> None:
    args = parse_arguments()

    image_path = args.image.resolve()
    homography_path = args.homography.resolve()

    image = load_image(image_path)
    image_to_world = load_homography(
        homography_path,
    )

    model_path = download_model()
    model = YOLO(model_path)

    print(f"Model: {model_path}")
    print(f"Obraz: {image_path}")
    print(f"Homografia: {homography_path}")
    print(f"Atakowana bramka PnLCalib: {args.goal_side}")

    print(
        f"Rozmiar obrazu: "
        f"{image.shape[1]}x{image.shape[0]}"
    )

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
            "Model YOLO nie zwrócił wyniku."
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

    # Jako główną detekcję wybieramy box
    # z najwyższym confidence.
    selected_index = int(
        np.argmax(confidences)
    )

    print(
        f"Liczba detekcji piłki: "
        f"{len(bounding_boxes)}"
    )

    print(
        f"Wybrana detekcja: "
        f"{selected_index + 1}"
    )

    output_image = image.copy()
    selected_ball_points = None

    for index, (
        bounding_box,
        confidence,
    ) in enumerate(
        zip(
            bounding_boxes,
            confidences,
        )
    ):
        is_selected = index == selected_index

        ball_points = draw_detection(
            image=output_image,
            bounding_box=bounding_box,
            confidence=float(confidence),
            detection_index=index + 1,
            is_selected=is_selected,
        )

        print()
        print("-" * 68)
        print(f"DETEKCJA {index + 1}")
        print(f"Confidence: {float(confidence):.4f}")

        for point_name, (
            pixel_x,
            pixel_y,
        ) in ball_points.items():
            world_x, world_y = pixel_to_world(
                pixel_x=pixel_x,
                pixel_y=pixel_y,
                image_to_world=image_to_world,
            )

            point_metrics = calculate_point_metrics(
                world_x=world_x,
                world_y=world_y,
                goal_side=args.goal_side,
            )

            statsbomb_x, statsbomb_y = (
                point_metrics["statsbomb"]
            )
            distance = float(
                point_metrics["distance"]
            )
            angle = float(
                point_metrics["angle"]
            )

            print()
            print(f"Punkt: {point_name}")

            print(
                f"Piksel: "
                f"x={pixel_x:.2f}, "
                f"y={pixel_y:.2f}"
            )

            print(
                f"Boisko: "
                f"X={world_x:.3f}, "
                f"Y={world_y:.3f}"
            )

            print(
                f"StatsBomb: "
                f"X={statsbomb_x:.3f}, "
                f"Y={statsbomb_y:.3f}"
            )

            warn_if_outside_pitch(
                statsbomb_x=statsbomb_x,
                statsbomb_y=statsbomb_y,
            )

            print(
                f"Odległość: "
                f"{distance:.3f} jednostek StatsBomb"
            )

            print(
                f"Kąt: "
                f"{angle:.6f} rad "
                f"({math.degrees(angle):.3f}°)"
            )

        if is_selected:
            selected_ball_points = ball_points

    if selected_ball_points is None:
        raise RuntimeError(
            "Nie udało się wybrać głównej detekcji."
        )

    automatic_points = {}

    for point_name, (
        pixel_x,
        pixel_y,
    ) in selected_ball_points.items():
        world_x, world_y = pixel_to_world(
            pixel_x=pixel_x,
            pixel_y=pixel_y,
            image_to_world=image_to_world,
        )

        point_metrics = calculate_point_metrics(
            world_x=world_x,
            world_y=world_y,
            goal_side=args.goal_side,
        )

        automatic_points[point_name] = {
            "pixel": (
                pixel_x,
                pixel_y,
            ),
            "world": (
                world_x,
                world_y,
            ),
            "statsbomb": point_metrics["statsbomb"],
            "distance": point_metrics["distance"],
            "angle": point_metrics["angle"],
        }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / (
            f"ball_position_"
            f"{image_path.stem}_"
            f"{args.imgsz}_"
            f"{args.confidence:.2f}.jpg"
        )
    )

    if not cv2.imwrite(
        str(output_path),
        output_image,
    ):
        raise RuntimeError(
            f"Nie udało się zapisać obrazu: "
            f"{output_path}"
        )

    print()
    print(f"Obraz wynikowy: {output_path}")
    print()
    print("Kliknij ręcznie położenie piłki.")
    print("Niebieski punkt: środek bounding boxa.")
    print("Czerwony punkt: dolny środek bounding boxa.")
    print("Naciśnij ESC, aby zamknąć okno.")

    window_name = "YOLO + image_to_world"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    callback_parameters = {
        "image_to_world": image_to_world,
        "automatic_points": automatic_points,
        "goal_side": args.goal_side,
    }

    cv2.setMouseCallback(
        window_name,
        handle_mouse_click,
        callback_parameters,
    )

    while True:
        cv2.imshow(
            window_name,
            output_image,
        )

        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()