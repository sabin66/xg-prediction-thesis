"""In-process PnLCalib camera calibration for a single shot frame."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from .coordinate_transform import validate_homography
from .errors import AnalysisError, IssueCode


ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_PNLCALIB_DIR = ROOT_DIR / "third_party" / "PnLCalib"
DEFAULT_KEYPOINT_WEIGHTS = (
    ROOT_DIR / "api" / "models" / "pnlcalib" / "SV_kp"
)
DEFAULT_LINE_WEIGHTS = (
    ROOT_DIR / "api" / "models" / "pnlcalib" / "SV_lines"
)
DEFAULT_MATPLOTLIB_CONFIG_DIR = ROOT_DIR / "outputs" / "matplotlib_config"


@dataclass(frozen=True)
class CalibrationResult:
    """Camera matrices required by the image-to-pitch pipeline."""

    image_to_world: np.ndarray
    world_to_image: np.ndarray
    projection: np.ndarray


def _normalize_torch_device(device: str | int | None, torch: Any) -> str:
    if device is None:
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if isinstance(device, int) or str(device).isdigit():
        normalized = f"cuda:{device}"
    else:
        normalized = str(device)
    if normalized.startswith("cuda") and not torch.cuda.is_available():
        raise AnalysisError(
            IssueCode.CALIBRATION_FAILED,
            "A CUDA device was requested for PnLCalib, but CUDA is unavailable.",
            details={"device": normalized},
        )
    return normalized


def _projection_from_camera_parameters(
    final_parameters: dict[str, Any],
) -> np.ndarray:
    try:
        camera = final_parameters["cam_params"]
        x_focal_length = float(camera["x_focal_length"])
        y_focal_length = float(camera["y_focal_length"])
        principal_point = np.asarray(
            camera["principal_point"], dtype=np.float64
        )
        position = np.asarray(camera["position_meters"], dtype=np.float64)
        rotation = np.asarray(camera["rotation_matrix"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("PnLCalib returned incomplete camera parameters.") from exc

    if principal_point.shape != (2,):
        raise ValueError("PnLCalib principal_point must contain two values.")
    if position.shape != (3,) or rotation.shape != (3, 3):
        raise ValueError("PnLCalib returned invalid camera extrinsics.")

    translation = np.eye(4, dtype=np.float64)[:-1]
    translation[:, -1] = -position
    intrinsic = np.array(
        [
            [x_focal_length, 0.0, principal_point[0]],
            [0.0, y_focal_length, principal_point[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    projection = intrinsic @ (rotation @ translation)
    if projection.shape != (3, 4) or not np.isfinite(projection).all():
        raise ValueError("PnLCalib returned an invalid projection matrix.")
    return projection


def _create_ground_homographies(
    projection: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build ground-plane homographies from a 3x4 camera projection."""

    projection = np.asarray(projection, dtype=np.float64)
    if projection.shape != (3, 4):
        raise ValueError("The camera projection must be a 3x4 matrix.")
    world_to_image = projection[:, [0, 1, 3]]
    if abs(float(np.linalg.det(world_to_image))) < 1e-12:
        raise ValueError("The world-to-image homography is singular.")
    image_to_world = np.linalg.inv(world_to_image)
    return world_to_image, validate_homography(image_to_world)


class PnLCalibrator:
    """Load PnLCalib once and estimate a homography for each frame."""

    def __init__(
        self,
        *,
        pnlcalib_dir: Path | str = DEFAULT_PNLCALIB_DIR,
        keypoint_weights: Path | str = DEFAULT_KEYPOINT_WEIGHTS,
        line_weights: Path | str = DEFAULT_LINE_WEIGHTS,
        keypoint_threshold: float = 0.3434,
        line_threshold: float = 0.7867,
        refine_lines: bool = True,
        device: str | int | None = None,
    ) -> None:
        self.pnlcalib_dir = Path(pnlcalib_dir).resolve()
        self.keypoint_weights = Path(keypoint_weights).resolve()
        self.line_weights = Path(line_weights).resolve()
        self.keypoint_threshold = float(keypoint_threshold)
        self.line_threshold = float(line_threshold)
        self.refine_lines = bool(refine_lines)
        self.requested_device = device

        self._torch: Any | None = None
        self._device: str | None = None
        self._keypoint_model: Any | None = None
        self._line_model: Any | None = None
        self._frame_calibration_class: Any | None = None
        self._heatmap_functions: tuple[Any, ...] | None = None

    def _load_models(self) -> None:
        if self._keypoint_model is not None and self._line_model is not None:
            return

        required_paths = (
            self.pnlcalib_dir,
            self.keypoint_weights,
            self.line_weights,
            self.pnlcalib_dir / "config" / "hrnetv2_w48.yaml",
            self.pnlcalib_dir / "config" / "hrnetv2_w48_l.yaml",
        )
        missing = [str(path) for path in required_paths if not path.exists()]
        if missing:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "PnLCalib files or model weights are missing.",
                details={"missing_paths": missing},
            )

        try:
            DEFAULT_MATPLOTLIB_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault(
                "MPLCONFIGDIR",
                str(DEFAULT_MATPLOTLIB_CONFIG_DIR),
            )
            import torch
            import yaml

            pnl_path = str(self.pnlcalib_dir)
            if pnl_path not in sys.path:
                sys.path.insert(0, pnl_path)

            from model.cls_hrnet import get_cls_net
            from model.cls_hrnet_l import get_cls_net as get_cls_net_l
            from utils.utils_calib import FramebyFrameCalib
            from utils.utils_heatmap import (
                complete_keypoints,
                coords_to_dict,
                get_keypoints_from_heatmap_batch_maxpool,
                get_keypoints_from_heatmap_batch_maxpool_l,
            )

            with (self.pnlcalib_dir / "config" / "hrnetv2_w48.yaml").open(
                "r", encoding="utf-8"
            ) as file:
                keypoint_config = yaml.safe_load(file)
            with (
                self.pnlcalib_dir / "config" / "hrnetv2_w48_l.yaml"
            ).open("r", encoding="utf-8") as file:
                line_config = yaml.safe_load(file)

            device = _normalize_torch_device(self.requested_device, torch)
            keypoint_state = torch.load(
                self.keypoint_weights,
                map_location=device,
                weights_only=True,
            )
            line_state = torch.load(
                self.line_weights,
                map_location=device,
                weights_only=True,
            )

            keypoint_model = get_cls_net(keypoint_config)
            keypoint_model.load_state_dict(keypoint_state)
            keypoint_model.to(device)
            keypoint_model.eval()

            line_model = get_cls_net_l(line_config)
            line_model.load_state_dict(line_state)
            line_model.to(device)
            line_model.eval()
        except AnalysisError:
            raise
        except Exception as exc:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "PnLCalib could not be initialized.",
                details={"cause": str(exc)},
            ) from exc

        self._torch = torch
        self._device = device
        self._keypoint_model = keypoint_model
        self._line_model = line_model
        self._frame_calibration_class = FramebyFrameCalib
        self._heatmap_functions = (
            get_keypoints_from_heatmap_batch_maxpool,
            get_keypoints_from_heatmap_batch_maxpool_l,
            coords_to_dict,
            complete_keypoints,
        )

    def calibrate(self, image: np.ndarray) -> CalibrationResult:
        """Estimate ``image_to_world`` directly from an OpenCV image."""

        if not isinstance(image, np.ndarray) or image.ndim != 3:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "Camera calibration requires a colour image array.",
            )
        if image.shape[0] <= 0 or image.shape[1] <= 0:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "The supplied frame is empty.",
            )

        self._load_models()
        assert self._torch is not None
        assert self._device is not None
        assert self._frame_calibration_class is not None
        assert self._heatmap_functions is not None

        try:
            import cv2

            frame_height, frame_width = image.shape[:2]
            resized = cv2.resize(image, (960, 540), interpolation=cv2.INTER_LINEAR)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            tensor = self._torch.from_numpy(rgb).permute(2, 0, 1)
            tensor = tensor.float().div(255.0).unsqueeze(0).to(self._device)

            frame_calibrator = self._frame_calibration_class(
                iwidth=frame_width,
                iheight=frame_height,
                denormalize=True,
            )
            with self._torch.no_grad():
                keypoint_heatmaps = self._keypoint_model(tensor)
                line_heatmaps = self._line_model(tensor)

            (
                get_keypoints,
                get_line_keypoints,
                coords_to_dict,
                complete_keypoints,
            ) = self._heatmap_functions
            keypoint_coordinates = get_keypoints(
                keypoint_heatmaps[:, :-1, :, :]
            )
            line_coordinates = get_line_keypoints(
                line_heatmaps[:, :-1, :, :]
            )
            keypoint_dict = coords_to_dict(
                keypoint_coordinates,
                threshold=self.keypoint_threshold,
            )
            line_dict = coords_to_dict(
                line_coordinates,
                threshold=self.line_threshold,
            )
            keypoint_dict, line_dict = complete_keypoints(
                keypoint_dict[0],
                line_dict[0],
                w=960,
                h=540,
                normalize=True,
            )
            frame_calibrator.update(keypoint_dict, line_dict)
            final_parameters = frame_calibrator.heuristic_voting(
                refine_lines=self.refine_lines
            )
            if final_parameters is None:
                raise AnalysisError(
                    IssueCode.CALIBRATION_FAILED,
                    "PnLCalib could not estimate camera parameters for the frame.",
                )

            projection = _projection_from_camera_parameters(final_parameters)
            world_to_image, image_to_world = _create_ground_homographies(
                projection
            )
            return CalibrationResult(
                image_to_world=image_to_world,
                world_to_image=world_to_image,
                projection=projection,
            )
        except AnalysisError:
            raise
        except Exception as exc:
            raise AnalysisError(
                IssueCode.CALIBRATION_FAILED,
                "PnLCalib failed while calibrating the supplied frame.",
                details={"cause": str(exc)},
            ) from exc


@lru_cache(maxsize=None)
def get_camera_calibrator(
    pnlcalib_dir: str = str(DEFAULT_PNLCALIB_DIR),
    keypoint_weights: str = str(DEFAULT_KEYPOINT_WEIGHTS),
    line_weights: str = str(DEFAULT_LINE_WEIGHTS),
    keypoint_threshold: float = 0.3434,
    line_threshold: float = 0.7867,
    refine_lines: bool = True,
    device: str | int | None = None,
) -> PnLCalibrator:
    """Return one process-wide PnLCalib model pair per configuration."""

    return PnLCalibrator(
        pnlcalib_dir=pnlcalib_dir,
        keypoint_weights=keypoint_weights,
        line_weights=line_weights,
        keypoint_threshold=keypoint_threshold,
        line_threshold=line_threshold,
        refine_lines=refine_lines,
        device=device,
    )
