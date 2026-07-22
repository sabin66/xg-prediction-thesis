import argparse
from pathlib import Path

import cv2
import numpy as np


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

DEFAULT_WORLD_TO_IMAGE_PATH = (
    ROOT_DIR
    / "outputs"
    / "vision"
    / "shot5_pnlcalib_world_to_image.npy"
)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Test ręcznego wskazywania punktów obrazu "
            "i transformacji pikseli na współrzędne boiska."
        )
    )

    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE_PATH,
        help="Ścieżka do obrazu wejściowego.",
    )

    parser.add_argument(
        "--homography",
        type=Path,
        default=DEFAULT_HOMOGRAPHY_PATH,
        help="Ścieżka do macierzy image_to_world zapisanej w pliku .npy.",
    )

    parser.add_argument(
        "--goal-side",
        choices=["left", "right"],
        required=True,
        help="Strona obrazu, po której znajduje się atakowana bramka.",
    )

    parser.add_argument(
    "--world-to-image",
    type=Path,
    default=DEFAULT_WORLD_TO_IMAGE_PATH,
    help="Ścieżka do macierzy world_to_image zapisanej w pliku .npy.",
    )

    return parser.parse_args()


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


def load_homography(homography_path: Path) -> np.ndarray:
    if not homography_path.exists():
        raise FileNotFoundError(
            f"Nie znaleziono macierzy homografii: {homography_path}"
        )

    homography = np.load(homography_path)

    if homography.shape != (3, 3):
        raise ValueError(
            "Macierz homografii powinna mieć rozmiar 3x3, "
            f"otrzymano: {homography.shape}"
        )

    if not np.isfinite(homography).all():
        raise ValueError(
            "Macierz homografii zawiera wartości NaN lub nieskończoność."
        )

    determinant = float(np.linalg.det(homography))

    if abs(determinant) < 1e-12:
        raise ValueError(
            "Macierz homografii jest osobliwa."
        )

    return homography.astype(np.float64)


def handle_mouse_click(
    event: int,
    pixel_x: int,
    pixel_y: int,
    flags: int,
    parameters: dict,
) -> None:
    if event != cv2.EVENT_LBUTTONDOWN:
        return

    image = parameters["image"]
    homography = parameters["homography"]
    goal_side = parameters["goal_side"]

    print()
    print(f"Kliknięty piksel: x={pixel_x}, y={pixel_y}")
    print(f"Atakowana bramka: {goal_side}")

    vec = np.array([pixel_x,pixel_y,1],dtype=np.float64)

    world_homogeneous = np.dot(homography,vec)

    scale = world_homogeneous[2]
    if abs(scale) < 1e-12:
        print("Współczynnik bliski zeru - ignoruje.")
        return
    world_x = world_homogeneous[0]/scale
    world_y = world_homogeneous[1]/scale
    statsbomb_x = (world_x+52.5)/105 * 120
    statsbomb_y = (world_y+34)/68 * 80
    print(f"Współrzędne jednorodne: {world_homogeneous}")
    print(f"Współrzędne boiska: X={world_x:.3f}, Y={world_y:.3f}")
    print(f"Współrzędne StatsBomb: X_s={statsbomb_x:.3f}, Y_s={statsbomb_y:.3f}")

    _ = image
    _ = homography

def world_point_to_pixel(
    world_x: float,
    world_y: float,
    world_to_image: np.ndarray,
) -> tuple[int, int]:
    world_point = np.array(
        [world_x, world_y, 1.0],
        dtype=np.float64,
    )

    pixel_homogeneous = world_to_image @ world_point

    scale = pixel_homogeneous[2]

    if abs(scale) < 1e-12:
        raise RuntimeError(
            "Nie można rzutować punktu świata — "
            "współczynnik skali jest bliski zeru."
        )

    pixel_x = pixel_homogeneous[0] / scale
    pixel_y = pixel_homogeneous[1] / scale

    return (
        int(round(pixel_x)),
        int(round(pixel_y)),
    )

def draw_projected_goal_posts(
    image: np.ndarray,
    world_to_image: np.ndarray,
) -> np.ndarray:
    output = image.copy()

    goal_posts = [
        {
            "name": "POST Y=-3.66",
            "world_x": 52.5,
            "world_y": -3.66,
        },
        {
            "name": "POST Y=3.66",
            "world_x": 52.5,
            "world_y": 3.66,
        },
    ]

    for goal_post in goal_posts:
        pixel_x, pixel_y = world_point_to_pixel(
            world_x=goal_post["world_x"],
            world_y=goal_post["world_y"],
            world_to_image=world_to_image,
        )

        print(
            f'{goal_post["name"]}: '
            f"piksel=({pixel_x}, {pixel_y}), "
            f'world=({goal_post["world_x"]}, '
            f'{goal_post["world_y"]})'
        )

        cv2.circle(
            output,
            (pixel_x, pixel_y),
            10,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            goal_post["name"],
            (pixel_x + 12, pixel_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )

        cv2.putText(
            output,
            goal_post["name"],
            (pixel_x + 12, pixel_y - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return output

def main() -> None:
    args = parse_arguments()

    image_path = args.image.resolve()
    homography_path = args.homography.resolve()
    world_to_image_path = args.world_to_image.resolve()

    image = load_image(image_path)
    homography = load_homography(homography_path)
    world_to_image = load_homography(world_to_image_path)

    display_image = draw_projected_goal_posts(
    image=image,
    world_to_image=world_to_image,
)

    print(f"Obraz: {image_path}")
    print(
        f"Rozmiar obrazu: "
        f"{image.shape[1]}x{image.shape[0]}"
    )
    print(f"Homografia: {homography_path}")
    print(f"Rozmiar homografii: {homography.shape}")
    print(f"Atakowana bramka: {args.goal_side}")
    print("Kliknij wybrany punkt na obrazie.")
    print("Naciśnij ESC, aby zakończyć.")

    window_name = "Pixel to pitch test"

    cv2.namedWindow(
        window_name,
        cv2.WINDOW_NORMAL,
    )

    callback_parameters = {
    "image": display_image,
    "homography": homography,
    "goal_side": args.goal_side,
    }

    cv2.setMouseCallback(
        window_name,
        handle_mouse_click,
        callback_parameters,
    )

    while True:
        cv2.imshow(window_name, display_image)

        key = cv2.waitKey(20) & 0xFF

        if key == 27:
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()