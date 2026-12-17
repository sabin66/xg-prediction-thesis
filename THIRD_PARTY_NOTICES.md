# Third-party notices

This project is licensed under the GNU General Public License v2.0 (see [LICENSE](LICENSE)).
It includes or relies on the third-party code, models and data listed below. Each keeps
its own licence and copyright.

## Code included in this repository

### PnLCalib

- **Location:** [`third_party/PnLCalib/`](third_party/PnLCalib/)
- **Upstream:** https://github.com/mguti97/PnLCalib (vendored from commit `8c87391`)
- **Authors:** Marc Gutiérrez-Pérez and Antonio Agudo
- **Licence:** GNU General Public License v2.0 ([`third_party/PnLCalib/LICENSE`](third_party/PnLCalib/LICENSE))
- **Changes:** `inference.py` was modified for this project. See
  [`third_party/PnLCalib/MODIFICATIONS.MD`](third_party/PnLCalib/MODIFICATIONS.MD).

Paper: M. Gutiérrez-Pérez and A. Agudo, *PnLCalib: Sports Field Registration via Points and
Lines Optimization*, Computer Vision and Image Understanding (2026). arXiv:
[2404.08401](https://arxiv.org/abs/2404.08401).

## Models used at runtime

Model weights are downloaded separately and are not part of this repository.

### PnLCalib calibration weights (`SV_kp`, `SV_lines`)

- **Source:** [PnLCalib v1.0.0 release](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0)
- **Licence:** distributed with PnLCalib (GPL-2.0)
- Trained by the PnLCalib authors on SoccerNet-Calibration data.

### Ball detection model (`yolo-football-ball-detection.pt`)

- **Source:** https://huggingface.co/martinjolif/yolo-football-ball-detection
- **Licence:** GNU Affero General Public License v3.0
- A YOLO11n model fine-tuned on the
  [martinjolif/football-ball-detection](https://huggingface.co/datasets/martinjolif/football-ball-detection)
  dataset.

### Ultralytics YOLO

- **Source:** https://github.com/ultralytics/ultralytics
- **Licence:** GNU Affero General Public License v3.0

## Data

### StatsBomb Open Data
![StatsBomb Logo](docs/images/hudl-statsbomb-logo-default.png)

The xG model was trained on event data from
[StatsBomb Open Data](https://github.com/statsbomb/open-data), used under the StatsBomb
Public Data User Agreement. The raw data is not redistributed in this repository.

**Data provided by StatsBomb.**
