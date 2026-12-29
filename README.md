# xG Prediction from a Single Match Frame

Upload a broadcast frame of a football shot and get its expected goals (xG): the probability
that the shot ends in a goal. The system finds the ball in the image, maps it onto a real pitch
model using camera calibration, computes shot geometry, and scores it with a model trained on
57,000+ shots from StatsBomb Open Data.

**Live demo:** [xg-predict.dsobieranski.pl](https://xg-predict.dsobieranski.pl). The server is
stopped when not in use to save costs, so the demo may be offline.

<!-- TODO: add a screenshot or GIF of the app, e.g. docs/images/app-demo.png -->

## How it works

```mermaid
flowchart LR
    UI["Streamlit frontend"] -->|"image + shot metadata"| API["FastAPI /analyze"]
    API --> CAL["PnLCalib<br/>camera calibration"]
    API --> BALL["YOLO11n<br/>ball detection"]
    CAL --> PROJ["Pixel → pitch<br/>coordinates"]
    BALL --> PROJ
    PROJ --> GEO["Distance and angle<br/>to goal"]
    GEO --> XG["XGBoost<br/>xG model"]
    XG -->|"xG + diagnostics"| UI
```

1. **Camera calibration.** [PnLCalib](https://github.com/mguti97/PnLCalib) detects pitch
   keypoints and lines and estimates the homography between the image and the pitch.
2. **Ball detection.** A fine-tuned YOLO11n model finds the ball. If detection fails or is
   wrong, the user draws a box around the ball in the UI, and the API recalculates.
3. **Projection.** The ball position is projected from pixels to pitch coordinates and
   converted to the StatsBomb coordinate system (120 × 80), using the selected goal side.
4. **Features.** Distance and angle to goal are computed with the same formulas used in
   training, then combined with the shot metadata entered by the user (body part, shot type,
   technique, play pattern, under pressure, match time).
5. **Prediction.** A scikit-learn pipeline (preprocessing + XGBoost) returns P(goal).

The API validates every input and returns structured errors and warnings, for example when the
projected ball position lies outside the pitch.

## Results

Both models were trained on **57,492 shots** from 33 competition seasons in StatsBomb Open Data
(La Liga, Champions League, FIFA World Cup 2018 and 2022, Premier League, Serie A, Bundesliga,
Ligue 1). Hyperparameters were tuned with 5-fold stratified cross-validation. Scores are on a
held-out test set of 14,373 shots.

| Model | Log loss ↓ | Brier score ↓ | ROC AUC ↑ |
|---|---|---|---|
| Baseline (constant goal rate, 11.1%) | 0.3491 | 0.0989 | — |
| Logistic regression | 0.2832 | 0.0813 | 0.7954 |
| **XGBoost (used in the API)** | **0.2822** | **0.0813** | **0.7975** |

A paired bootstrap (2,000 resamples) shows the two models are practically equivalent: the 95%
confidence intervals of all three metric differences include zero. XGBoost is used because it
scores slightly better on every metric. Full metrics, calibration curves and ROC curves are in
[`data/processed/final_xgboost/`](data/processed/final_xgboost/) and
[`data/processed/final_logistic_regression/`](data/processed/final_logistic_regression/).

## Quickstart

**Requirements:** Docker with Docker Compose, and about 4 GB of free RAM.

### 1. Get the model weights

Place them in `api/models/`:

```
api/models/
├── pnlcalib/
│   ├── SV_kp
│   └── SV_lines
├── yolo-football-ball-detection.pt
└── xg_xgboost.joblib
```

| File | Source |
|---|---|
| `pnlcalib/SV_kp`, `pnlcalib/SV_lines` | [PnLCalib v1.0.0 release](https://github.com/mguti97/PnLCalib/releases/tag/v1.0.0) |
| `yolo-football-ball-detection.pt` | [martinjolif/yolo-football-ball-detection](https://huggingface.co/martinjolif/yolo-football-ball-detection) on Hugging Face |
| `xg_xgboost.joblib` | Built from StatsBomb Open Data with the training pipeline (see [Training the xG model](#training-the-xg-model)) |

### 2. Run

```bash
docker compose up --build
```

- Frontend: http://localhost:8501
- API docs (Swagger UI): http://localhost:8000/docs

The frontend waits until the API health check passes, because loading the models takes a moment
on first start.

### API endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `GET` | `/model-info` | Loaded xG model, feature columns and classes |
| `POST` | `/analyze` | Multipart form: image (PNG/JPEG, max 10 MB) + shot metadata, with an optional manual ball box |

## Training the xG model

The training pipeline lives in [`training/xg/`](training/xg/). Scripts are numbered and run
from the repository root, with experiments tracked in MLflow.

1. Clone [StatsBomb Open Data](https://github.com/statsbomb/open-data) into
   `data/raw/statsbomb/open-data`.
2. Install dependencies: `pip install -r requirements.txt` (Python 3.11+).
3. Build the dataset: `02_load_matches.py` → `03_extract_shots.py` → `04_build_features.py`.
4. Train and evaluate the final models: `07_train_final_logistic_regression.py`, then
   `10_train_final_xgboost.py`. Scripts `05`, `06`, `08` and `09` cover the baseline,
   cross-validation and hyperparameter search.
5. Export the API artifact: `python training/xg/export_xg_pipeline.py --model xgboost`.

The export script rebuilds the exact train/test split, reloads the saved pipeline and checks one
held-out prediction before writing `api/models/xg_xgboost.joblib`. To serve the logistic
regression instead, export it with `--model logistic_regression` and set the `XG_MODEL_PATH`
environment variable for the API.

## Tests

```bash
pip install -r requirements.txt
python -m pytest api/tests
```

Unit tests cover coordinate transforms, shot geometry, metadata validation and the analysis flow
with mocked models. API tests and the predictor integration test load the real models, so the
weights must be in place first.

## Deployment

The app runs on AWS, is provisioned with Terraform ([`infra/`](infra/)) and is published through
a Cloudflare Tunnel.

```mermaid
flowchart LR
    USER["Browser"] -->|HTTPS| CF["Cloudflare"]
    CF <-->|"outbound-only tunnel"| CFD
    subgraph EC2["EC2 instance (Docker Compose)"]
        CFD["cloudflared"] --> FE["Streamlit frontend"]
        FE --> API["FastAPI"]
    end
    S3["S3<br/>model weights"] -->|"at boot"| EC2
    SSM["SSM Parameter Store<br/>tunnel token"] -->|"at boot"| EC2
```

At first boot, the instance installs Docker, clones this repository, downloads the model weights
from S3, reads the tunnel token from Parameter Store and starts the containers.

### Design decisions

- **No inbound ports.** The security group has no ingress rules. `cloudflared` opens an outbound
  connection to Cloudflare, which handles public HTTPS. The URL stays the same when the
  instance's IP address changes.
- **No SSH.** Shell access goes through AWS Systems Manager Session Manager, so there are no key
  pairs to manage.
- **Secrets outside the code.** The tunnel token is an SSM `SecureString` created outside
  Terraform, so it is not stored in Git, the Terraform state or the instance user data.
- **No long-lived AWS credentials.** Local access uses short-lived `aws login` sessions, and the
  instance uses an IAM role.
- **Scoped S3 access.** The instance role can only list and read the model weights bucket. An
  AWS managed policy adds Systems Manager access.
- **Remote state with locking.** Terraform state lives in a versioned, encrypted S3 bucket with
  public access blocked and S3-native locking. A separate
  [`infra/bootstrap/`](infra/bootstrap/) configuration creates the bucket and protects it with
  `prevent_destroy`.
- **Hardened instance.** IMDSv2 is required and the root volume is encrypted.
- **Cost control.** An AWS Budgets alert is sent when forecast EC2 compute costs exceed the
  monthly limit.

### Deploying

The AWS profiles, region and S3 bucket names are set in the Terraform files, so change them to
deploy to your own account.

1. Create the state bucket by applying [`infra/bootstrap/`](infra/bootstrap/).
2. Create a Cloudflare Tunnel with a public hostname that points to `http://frontend:8501`.
3. Save the tunnel token in SSM Parameter Store as a `SecureString` named
   `/xg-prediction/tunnel-token`.
4. Set `repo_url` and `budget_email` in `infra/terraform.tfvars`. Other settings are listed in
   [`infra/variables.tf`](infra/variables.tf).
5. Create the weights bucket and upload the contents of `api/models/` under the `models/` prefix:

   ```bash
   cd infra
   terraform init
   terraform apply -target=aws_s3_bucket.weights
   aws s3 sync ../api/models/ s3://<weights-bucket>/models/
   ```

6. Create everything else:

   ```bash
   terraform plan -out tfplan
   terraform apply tfplan
   ```

The `cloudflared` service is in the `tunnel` Compose profile, so a local `docker compose up` does
not start it.

### Planned

- GitHub Actions pipeline: tests, Terraform checks and Docker builds
- Prebuilt, versioned images instead of building on the instance
- Automatic deployment using GitHub OIDC instead of stored AWS keys

## Tech stack

- **Computer vision:** PyTorch, Ultralytics YOLO11, PnLCalib, OpenCV
- **Machine learning:** scikit-learn, XGBoost, pandas, MLflow
- **Backend:** FastAPI, Uvicorn, Pydantic
- **Frontend:** Streamlit
- **Infrastructure:** Docker, Docker Compose, Terraform, AWS (EC2, S3, IAM, Systems Manager),
  Cloudflare Tunnel

## Repository layout

| Path | Contents |
|---|---|
| [`api/`](api/) | FastAPI service: routers, schemas, analysis services and tests |
| [`frontend/`](frontend/) | Streamlit UI with manual ball selection |
| [`training/xg/`](training/xg/) | xG dataset building, training, evaluation and export |
| [`training/vision/`](training/vision/) | Experiments for ball detection, pitch calibration and projection |
| [`data/processed/`](data/processed/) | Final model metrics, plots and test predictions |
| [`infra/`](infra/) | Terraform configuration and boot script for the AWS deployment |
| [`third_party/PnLCalib/`](third_party/PnLCalib/) | Vendored camera calibration code (modified, see notices) |
| [`docs/`](docs/) | Architecture and shot analysis notes (in Polish) |
| [`tests/`](tests/) | Frames and results from end-to-end test runs of the full pipeline |

## License and attribution

This project is licensed under the [GNU General Public License v2.0](LICENSE). It includes or
uses third-party code, models and data under their own licences, listed in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

Shot data: [StatsBomb Open Data](https://github.com/statsbomb/open-data). **Data provided by
StatsBomb.**
