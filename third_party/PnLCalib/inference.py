from pathlib import Path

import argparse
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as f
import yaml
from PIL import Image
from tqdm import tqdm

from model.cls_hrnet import get_cls_net
from model.cls_hrnet_l import get_cls_net as get_cls_net_l
from utils.utils_calib import FramebyFrameCalib
from utils.utils_heatmap import (
    complete_keypoints,
    coords_to_dict,
    get_keypoints_from_heatmap_batch_maxpool,
    get_keypoints_from_heatmap_batch_maxpool_l,
)


lines_coords = [
    [[0.0, 54.16, 0.0], [16.5, 54.16, 0.0]],
    [[16.5, 13.84, 0.0], [16.5, 54.16, 0.0]],
    [[16.5, 13.84, 0.0], [0.0, 13.84, 0.0]],
    [[88.5, 54.16, 0.0], [105.0, 54.16, 0.0]],
    [[88.5, 13.84, 0.0], [88.5, 54.16, 0.0]],
    [[88.5, 13.84, 0.0], [105.0, 13.84, 0.0]],
    [[0.0, 37.66, -2.44], [0.0, 30.34, -2.44]],
    [[0.0, 37.66, 0.0], [0.0, 37.66, -2.44]],
    [[0.0, 30.34, 0.0], [0.0, 30.34, -2.44]],
    [[105.0, 37.66, -2.44], [105.0, 30.34, -2.44]],
    [[105.0, 30.34, 0.0], [105.0, 30.34, -2.44]],
    [[105.0, 37.66, 0.0], [105.0, 37.66, -2.44]],
    [[52.5, 0.0, 0.0], [52.5, 68.0, 0.0]],
    [[0.0, 68.0, 0.0], [105.0, 68.0, 0.0]],
    [[0.0, 0.0, 0.0], [0.0, 68.0, 0.0]],
    [[105.0, 0.0, 0.0], [105.0, 68.0, 0.0]],
    [[0.0, 0.0, 0.0], [105.0, 0.0, 0.0]],
    [[0.0, 43.16, 0.0], [5.5, 43.16, 0.0]],
    [[5.5, 43.16, 0.0], [5.5, 24.84, 0.0]],
    [[5.5, 24.84, 0.0], [0.0, 24.84, 0.0]],
    [[99.5, 43.16, 0.0], [105.0, 43.16, 0.0]],
    [[99.5, 43.16, 0.0], [99.5, 24.84, 0.0]],
    [[99.5, 24.84, 0.0], [105.0, 24.84, 0.0]],
]


# -----------------------------------------------------------------------------
# MODYFIKACJA NA POTRZEBY PRACY INŻYNIERSKIEJ
#
# Oryginalny skrypt PnLCalib zapisywał wyłącznie obraz z nałożonym modelem
# boiska. W projekcie xG potrzebna jest również transformacja pozwalająca
# przeliczyć położenie obiektu z pikseli obrazu na współrzędne boiska.
#
# Po estymacji parametrów kamery PnLCalib tworzy macierz projekcji P o wymiarze
# 3x4. Dla punktów leżących na murawie przyjmujemy Z=0. Wtedy z macierzy P można
# wyodrębnić homografię płaszczyzny boiska:
#
#     [u, v, w]^T = P[:, [0, 1, 3]] * [X, Y, 1]^T
#
# Zapisywane są trzy macierze:
#   1. *_projection.npy      - pełna macierz projekcji kamery P (3x4),
#   2. *_world_to_image.npy  - homografia murawa -> obraz (3x3),
#   3. *_image_to_world.npy  - homografia obraz -> murawa (3x3).
#
# Układ świata PnLCalib jest wyśrodkowany na środku boiska:
#   X: od -52.5 m do 52.5 m,
#   Y: od -34.0 m do 34.0 m,
#   Z: 0 m dla powierzchni murawy.
#
# Homografia jest poprawna dla punktów znajdujących się na płaszczyźnie murawy.
# Dla piłki znajdującej się w powietrzu należy użyć jej rzutu pionowego na boisko
# albo uwzględnić wysokość obiektu w pełnym modelu projekcyjnym 3D.
# -----------------------------------------------------------------------------


def projection_from_cam_params(final_params_dict):
    cam_params = final_params_dict["cam_params"]

    x_focal_length = cam_params["x_focal_length"]
    y_focal_length = cam_params["y_focal_length"]
    principal_point = np.array(cam_params["principal_point"])
    position_meters = np.array(cam_params["position_meters"])
    rotation = np.array(cam_params["rotation_matrix"])

    extrinsic_translation = np.eye(4)[:-1]
    extrinsic_translation[:, -1] = -position_meters

    intrinsic_matrix = np.array(
        [
            [x_focal_length, 0.0, principal_point[0]],
            [0.0, y_focal_length, principal_point[1]],
            [0.0, 0.0, 1.0],
        ]
    )

    projection_matrix = intrinsic_matrix @ (
        rotation @ extrinsic_translation
    )

    return projection_matrix


def create_ground_homographies(projection_matrix):
    """Tworzy homografie dla płaszczyzny murawy Z=0."""

    projection_matrix = np.asarray(projection_matrix, dtype=np.float64)

    if projection_matrix.shape != (3, 4):
        raise ValueError(
            "Macierz projekcji musi mieć rozmiar 3x4, "
            f"otrzymano {projection_matrix.shape}."
        )

    # Dla punktu świata [X, Y, Z=0, 1]^T pomijana jest kolumna P[:, 2].
    world_to_image = projection_matrix[:, [0, 1, 3]]

    determinant = float(np.linalg.det(world_to_image))

    if abs(determinant) < 1e-12:
        raise RuntimeError(
            "Homografia murawa -> obraz jest osobliwa i nie można jej odwrócić."
        )

    image_to_world = np.linalg.inv(world_to_image)

    return world_to_image, image_to_world


def save_calibration_matrices(projection_matrix, save_path):
    """Zapisuje macierz projekcji i homografie obok obrazu wynikowego."""

    if not save_path:
        print(
            "Nie zapisano macierzy kalibracji, ponieważ nie podano --save_path."
        )
        return

    world_to_image, image_to_world = create_ground_homographies(
        projection_matrix
    )

    output_path = Path(save_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_prefix = output_path.with_suffix("")

    projection_path = Path(f"{output_prefix}_projection.npy")
    world_to_image_path = Path(f"{output_prefix}_world_to_image.npy")
    image_to_world_path = Path(f"{output_prefix}_image_to_world.npy")

    np.save(projection_path, projection_matrix)
    np.save(world_to_image_path, world_to_image)
    np.save(image_to_world_path, image_to_world)

    print()
    print("Zapisano macierze kalibracji:")
    print(f"  P:              {projection_path}")
    print(f"  świat -> obraz: {world_to_image_path}")
    print(f"  obraz -> świat: {image_to_world_path}")


def inference(
    cam,
    frame,
    model_kp,
    model_line,
    kp_threshold,
    line_threshold,
    pnl_refine,
):
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = Image.fromarray(frame)
    frame = f.to_tensor(frame).float().unsqueeze(0)
    frame = frame if frame.size()[-1] == 960 else transform2(frame)
    frame = frame.to(device)

    _, _, height, width = frame.size()

    with torch.no_grad():
        keypoint_heatmaps = model_kp(frame)
        line_heatmaps = model_line(frame)

    keypoint_coordinates = get_keypoints_from_heatmap_batch_maxpool(
        keypoint_heatmaps[:, :-1, :, :]
    )
    line_coordinates = get_keypoints_from_heatmap_batch_maxpool_l(
        line_heatmaps[:, :-1, :, :]
    )

    keypoint_dict = coords_to_dict(
        keypoint_coordinates,
        threshold=kp_threshold,
    )
    line_dict = coords_to_dict(
        line_coordinates,
        threshold=line_threshold,
    )

    keypoint_dict, line_dict = complete_keypoints(
        keypoint_dict[0],
        line_dict[0],
        w=width,
        h=height,
        normalize=True,
    )

    cam.update(keypoint_dict, line_dict)

    return cam.heuristic_voting(refine_lines=pnl_refine)


def project(frame, projection_matrix):
    for line in lines_coords:
        world_point_1 = line[0]
        world_point_2 = line[1]

        image_point_1 = projection_matrix @ np.array(
            [
                world_point_1[0] - 105.0 / 2.0,
                world_point_1[1] - 68.0 / 2.0,
                world_point_1[2],
                1.0,
            ]
        )
        image_point_2 = projection_matrix @ np.array(
            [
                world_point_2[0] - 105.0 / 2.0,
                world_point_2[1] - 68.0 / 2.0,
                world_point_2[2],
                1.0,
            ]
        )

        image_point_1 /= image_point_1[-1]
        image_point_2 /= image_point_2[-1]

        frame = cv2.line(
            frame,
            (int(image_point_1[0]), int(image_point_1[1])),
            (int(image_point_2[0]), int(image_point_2[1])),
            (255, 0, 0),
            3,
        )

    radius = 9.15
    left_arc_points = []
    right_arc_points = []
    center_circle_points = []

    base_position = np.array([11.0 - 105.0 / 2.0, 0.0, 0.0, 0.0])

    for angle in np.linspace(37, 143, 50):
        angle = np.deg2rad(angle)
        position = base_position + np.array(
            [
                radius * np.sin(angle),
                radius * np.cos(angle),
                0.0,
                1.0,
            ]
        )
        image_position = projection_matrix @ position
        image_position /= image_position[-1]
        left_arc_points.append([image_position[0], image_position[1]])

    base_position = np.array([94.0 - 105.0 / 2.0, 0.0, 0.0, 0.0])

    for angle in np.linspace(217, 323, 200):
        angle = np.deg2rad(angle)
        position = base_position + np.array(
            [
                radius * np.sin(angle),
                radius * np.cos(angle),
                0.0,
                1.0,
            ]
        )
        image_position = projection_matrix @ position
        image_position /= image_position[-1]
        right_arc_points.append([image_position[0], image_position[1]])

    base_position = np.array([0.0, 0.0, 0.0, 0.0])

    for angle in np.linspace(0, 360, 500):
        angle = np.deg2rad(angle)
        position = base_position + np.array(
            [
                radius * np.sin(angle),
                radius * np.cos(angle),
                0.0,
                1.0,
            ]
        )
        image_position = projection_matrix @ position
        image_position /= image_position[-1]
        center_circle_points.append([image_position[0], image_position[1]])

    left_arc = np.array(left_arc_points, np.int32)
    right_arc = np.array(right_arc_points, np.int32)
    center_circle = np.array(center_circle_points, np.int32)

    frame = cv2.polylines(frame, [left_arc], False, (255, 0, 0), 3)
    frame = cv2.polylines(frame, [right_arc], False, (255, 0, 0), 3)
    frame = cv2.polylines(frame, [center_circle], False, (255, 0, 0), 3)

    return frame


def process_video(
    input_path,
    model_kp,
    model_line,
    kp_threshold,
    line_threshold,
    pnl_refine,
    save_path,
    display,
):
    capture = cv2.VideoCapture(input_path)

    if not capture.isOpened():
        raise RuntimeError(f"Nie udało się otworzyć filmu: {input_path}")

    frame_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))

    if fps <= 0.0:
        fps = 25.0

    cam = FramebyFrameCalib(
        iwidth=frame_width,
        iheight=frame_height,
        denormalize=True,
    )

    writer = None

    if save_path:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (frame_width, frame_height),
        )

    progress_bar = tqdm(total=total_frames)

    while capture.isOpened():
        success, frame = capture.read()

        if not success:
            break

        final_params_dict = inference(
            cam,
            frame,
            model_kp,
            model_line,
            kp_threshold,
            line_threshold,
            pnl_refine,
        )

        if final_params_dict is not None:
            projection_matrix = projection_from_cam_params(final_params_dict)
            projected_frame = project(frame.copy(), projection_matrix)
        else:
            projected_frame = frame

        if writer is not None:
            writer.write(projected_frame)

        if display:
            cv2.imshow("Projected Frame", projected_frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        progress_bar.update(1)

    progress_bar.close()
    capture.release()

    if writer is not None:
        writer.release()

    cv2.destroyAllWindows()


def process_image(
    input_path,
    model_kp,
    model_line,
    kp_threshold,
    line_threshold,
    pnl_refine,
    save_path,
):
    # Obraz jest wczytywany bezpośrednio przez imread. Usunięto wcześniejsze
    # otwieranie obrazu przez VideoCapture, które na Windows generowało zbędne
    # komunikaty FFmpeg o braku dekodera mimo poprawnego przetwarzania obrazu.
    frame = cv2.imread(input_path)

    if frame is None:
        raise FileNotFoundError(f"Nie udało się wczytać obrazu: {input_path}")

    frame_height, frame_width = frame.shape[:2]
    cam = FramebyFrameCalib(
        iwidth=frame_width,
        iheight=frame_height,
        denormalize=True,
    )

    final_params_dict = inference(
        cam,
        frame,
        model_kp,
        model_line,
        kp_threshold,
        line_threshold,
        pnl_refine,
    )

    if final_params_dict is not None:
        projection_matrix = projection_from_cam_params(final_params_dict)

        print("Kalibracja zakończona powodzeniem.")
        print(f"Macierz projekcji P ma rozmiar: {projection_matrix.shape}")

        save_calibration_matrices(
            projection_matrix=projection_matrix,
            save_path=save_path,
        )

        projected_frame = project(frame.copy(), projection_matrix)
    else:
        print(
            "Nie udało się wyznaczyć parametrów kamery. "
            "Macierze kalibracji nie zostały zapisane."
        )
        projected_frame = frame

    if save_path:
        output_path = Path(save_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(str(output_path), projected_frame):
            raise RuntimeError(f"Nie udało się zapisać obrazu: {output_path}")
    else:
        plt.imshow(cv2.cvtColor(projected_frame, cv2.COLOR_BGR2RGB))
        plt.axis("off")
        plt.show()


def process_input(
    input_path,
    input_type,
    model_kp,
    model_line,
    kp_threshold,
    line_threshold,
    pnl_refine,
    save_path,
    display,
):
    if input_type == "video":
        process_video(
            input_path=input_path,
            model_kp=model_kp,
            model_line=model_line,
            kp_threshold=kp_threshold,
            line_threshold=line_threshold,
            pnl_refine=pnl_refine,
            save_path=save_path,
            display=display,
        )
    elif input_type == "image":
        process_image(
            input_path=input_path,
            model_kp=model_kp,
            model_line=model_line,
            kp_threshold=kp_threshold,
            line_threshold=line_threshold,
            pnl_refine=pnl_refine,
            save_path=save_path,
        )
    else:
        raise ValueError(f"Nieobsługiwany typ wejścia: {input_type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Process video or image and plot lines on each frame."
    )
    parser.add_argument(
        "--weights_kp",
        type=str,
        required=True,
        help="Path to the model for keypoint inference.",
    )
    parser.add_argument(
        "--weights_line",
        type=str,
        required=True,
        help="Path to the model for line projection.",
    )
    parser.add_argument(
        "--kp_threshold",
        type=float,
        default=0.3434,
        help="Threshold for keypoint detection.",
    )
    parser.add_argument(
        "--line_threshold",
        type=float,
        default=0.7867,
        help="Threshold for line detection.",
    )
    parser.add_argument(
        "--pnl_refine",
        action="store_true",
        help="Enable PnL refinement module.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CPU or CUDA device index.",
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Path to the input video or image file.",
    )
    parser.add_argument(
        "--input_type",
        type=str,
        choices=["video", "image"],
        required=True,
        help="Type of input: 'video' or 'image'.",
    )
    parser.add_argument(
        "--save_path",
        type=str,
        default="",
        help="Path to save the processed video or image.",
    )
    parser.add_argument(
        "--display",
        action="store_true",
        help="Enable real-time display for video input.",
    )

    args = parser.parse_args()

    device = args.device
    transform2 = T.Resize((540, 960))

    keypoint_config = yaml.safe_load(
        open("config/hrnetv2_w48.yaml", "r", encoding="utf-8")
    )
    line_config = yaml.safe_load(
        open("config/hrnetv2_w48_l.yaml", "r", encoding="utf-8")
    )

    keypoint_state = torch.load(args.weights_kp, map_location=device)
    keypoint_model = get_cls_net(keypoint_config)
    keypoint_model.load_state_dict(keypoint_state)
    keypoint_model.to(device)
    keypoint_model.eval()

    line_state = torch.load(args.weights_line, map_location=device)
    line_model = get_cls_net_l(line_config)
    line_model.load_state_dict(line_state)
    line_model.to(device)
    line_model.eval()

    process_input(
        input_path=args.input_path,
        input_type=args.input_type,
        model_kp=keypoint_model,
        model_line=line_model,
        kp_threshold=args.kp_threshold,
        line_threshold=args.line_threshold,
        pnl_refine=args.pnl_refine,
        save_path=args.save_path,
        display=args.display and args.input_type == "video",
    )
