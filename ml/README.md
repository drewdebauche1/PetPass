# PetPass

PetPass is a student smart pet door project that aims to recognize registered pets, control a servo latch, record confirmed crossings, and provide remote monitoring through a web application.

This repository currently contains the **pet recognition prototype**: training scripts, a saved model, a photo dataset, and development evaluation results. It recognizes **Benny, Emma, Milo, and Murphy**, plus **squirrels, rabbits, raccoons, skunks, and opossums**, from supplied animal crops. Wildlife classes are always denied identity-based access. Camera, door, cloud, and web integration remain planned work.

## Optional Milo-only mode

The default command continues to use the all-pet CNN. To use the separate Milo-specific CNN plus color/pattern classifier:

```powershell
python recognize.py path/to/bird-crop.jpg --bird-only
```

Only a confident Milo identity can be eligible in that mode. It reports crop color fractions and denies dogs, wildlife, and uncertain predictions. See [BIRD_MODE.md](BIRD_MODE.md) for deployment, integration, and measured development results. Bird mode is selected explicitly; copying its weights alone does not activate it in a running door service.

The bird model is trained separately with `python train_bird.py`, using `bird-dataset.json` and the wildlife training subset. `python train.py` continues to train the normal all-pet model using `dataset.json`. Neither command switches modes automatically.

## Current capabilities

- Run local recognition on a photograph using the bundled model.
- Return a pet name, wildlife species, or `Unknown`, with scores for all nine classes.
- Deny identity-based access to wildlife, uncertain results, and labels outside the explicit pet allowlist.
- Apply an optional head crop using normalized bounding-box coordinates.
- Retrain a logistic regression classifier on frozen CNN features.
- Evaluate recognition by holding out one manually grouped scene at a time.

The current program does not capture live camera frames, operate a latch, or connect to Azure. An accepted prediction is a classification result; it does not open a physical door.

## Quick start on Windows

Install Python 3.12, then open PowerShell and run:

```powershell
git clone https://github.com/drewdebauche1/PetPass.git
cd PetPass
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependencies include PyTorch, Torchvision, Pillow, NumPy, and scikit-learn. Their versions currently have minimum bounds rather than exact pins, so installations may resolve different package versions.

### Recognize a pet

Supply a photograph already cropped around the pet's head:

```powershell
.\.venv\Scripts\python.exe recognize.py "C:\path\to\pet-head.jpg"
```

Alternatively, specify a head box within a larger image:

```powershell
.\.venv\Scripts\python.exe recognize.py "C:\path\to\photo.jpg" --box 0.25 0.20 0.75 0.85
```

The four values are `x1 y1 x2 y2`, expressed as fractions of the image width and height after orientation correction. They must satisfy `0 <= x1 < x2 <= 1` and `0 <= y1 < y2 <= 1`. Without `--box`, the entire supplied image is resized; no automatic head detection takes place.

The program prints JSON containing:

| Field | Meaning |
| --- | --- |
| `prediction` | Accepted pet name, or `Unknown` if the acceptance rule fails. |
| `closest_label` | Highest-scoring registered pet, even if the prediction is rejected. |
| `scores` | Softmax scores for each pet and wildlife class. |
| `animal_type` | `registered_pet`, `wildlife`, or `unknown`. |
| `identity_allows_access` | True only for a confidently accepted label on the pet allowlist. Owner permissions and physical interlocks must still pass. |
| `reason` | `recognized_pet`, `wildlife`, `uncertain`, or `unregistered`. |

Acceptance requires a top score of at least **0.65** and a lead of at least **0.20** over the second-highest score. These scores are not calibrated measures of certainty. An unfamiliar animal can still receive a high score for a registered pet.

Recognition runs locally with the bundled model and does not require a cloud connection.

## How the model works

1. Correct image orientation and convert to RGB.
2. Apply the supplied crop, if any.
3. Resize to `224 x 224` and normalize using ImageNet channel statistics.
4. Extract features with a frozen, ImageNet-pretrained **MobileNetV3 Small** CNN.
5. Classify those features with a trained **multinomial logistic regression** head.
6. Apply the score and margin thresholds to return a name or `Unknown`.

The classifier now includes five wildlife classes, trained using a reproducible public dataset subset (see [Wildlife data](WILDLIFE_DATA.md)). Only the logistic regression head is trained on the combined pet and wildlife dataset; the CNN backbone remains frozen. The backbone and classification head are exported together as a TorchScript model in `petpass-cnn.pt` (approximately 4.12 MB).

`model.json` records labels, architecture, input size, and thresholds. Recognition reads acceptance thresholds and allowed pet labels from metadata and verifies the model checksum before loading. Preprocessing is still defined in code. Deploy the model and metadata together.

## Retraining

```powershell
.\.venv\Scripts\python.exe prepare_wildlife.py
.\.venv\Scripts\python.exe train.py
```

Training uses the photographs and annotations listed in `dataset.json`. Each annotation specifies the pet name, photo path, normalized head bounding box, and scene group. Copying a photograph into `photos/` does not add it to training; add its annotation too.

First run `prepare_wildlife.py` to download the 600-image public wildlife subset (cached locally and ignored by Git). The training script downloads official pretrained CNN weights if they are not cached, extracts features, and runs pet leave-one-scene-out evaluation with wildlife training images included in each fold. Wildlife evaluation uses 200 images from camera locations excluded from training. It then fits a final classifier on all annotated photographs and exports the combined model. An assertion checks that the exported model reproduces the trained classifier's probabilities.

Retraining overwrites `evaluation.json`, `petpass-cnn.pt`, and `model.json`. Review and commit them together. The current prediction code assumes at least two registered classes.

## Development evaluation

Model version `v2-wildlife` uses the original 60 pet photographs plus 400 wildlife training images. Pet evaluation holds out one of 47 manually grouped scenes per fold. Wildlife evaluation uses 40 images per species from separate camera locations, with no camera or capture-sequence overlap with wildlife training. Thresholds remain unchanged from the original model.

| Pet development metric | Recorded result |
| --- | --- |
| Correct highest-scoring identity | 57 / 60 (95.0%) |
| Correct identity accepted | 57 / 60 (95.0%) |
| Wrong pet identity accepted | 0 / 60 |
| Returned `Unknown` | 3 / 60 |

Per-pet correct accepted results: Benny 14/14, Emma 20/21, Milo 15/16, Murphy 8/9. These are development observations, not the required 20 independent acceptance observations per pet. Murphy's development result is below 90%; fresh capture sessions and additional training examples are needed.

| Wildlife species | Correctly named | Denied identity-based access | False pet accepts |
| --- | --- | --- | --- |
| Squirrel | 28 / 40 | 40 / 40 | 0 |
| Rabbit | 26 / 40 | 40 / 40 | 0 |
| Raccoon | 17 / 40 | 40 / 40 | 0 |
| Skunk | 31 / 40 | 40 / 40 | 0 |
| Opossum | 18 / 40 | 40 / 40 | 0 |

All 200 wildlife test observations were denied access, including examples returned as `Unknown` or another wildlife species. Species naming is less reliable than rejection. Pet accepted accuracy decreased from 58/60 in the original four-class model to 57/60.

These are saved development results, not full-system acceptance results. Wildlife inputs use annotated whole-animal boxes while household pet inputs use manually selected heads. Crop, camera, background, and lighting differences may bias performance. The public subset does not cover every unfamiliar animal or unfamiliar household pet. Doorway testing is still required; zero false accepts in this set does not guarantee zero false accepts in deployment. This program classifies supplied crops and does not detect every animal in a full scene or prevent tailgating.

## Repository contents

| Path | Purpose |
| --- | --- |
| `recognize.py` | Image preprocessing and command-line recognition. |
| `train.py` | Feature extraction, training, evaluation, and export. |
| `access_policy.py` | Pet allowlist, wildlife denial, and threshold decisions. |
| `prepare_wildlife.py` | Reproducible public wildlife subset download. |
| `wildlife_dataset.json` | Wildlife annotations, source credits, and training/test partitions. |
| `WILDLIFE_DATA.md` | Source, license, split design, and reproduction instructions. |
| `test_access_policy.py` | Policy regression tests. |
| `petpass-cnn.pt` | Exported CNN and classification head. |
| `model.json` | Labels and model settings. |
| `dataset.json` | Photo paths, pet names, crops, and scene groups. |
| `evaluation.json` | Saved development results and per-photo scores. |
| `photos/` | Dataset photographs. |
| `requirements.txt` | Python dependencies. |
| `.gitignore` | Local environment, cache, and test image exclusions. |

`test.jpg`, `test1.jpg`, and `test2.jpg` are ignored local test inputs and are not included when cloning the repository.

## Planned system and remaining work

The Milestone 2 design targets a **Raspberry Pi 5** with two USB cameras, two break-beam pairs, a flap-closed switch, and a servo-controlled latch. Azure IoT Hub and a web application are planned for telemetry, history, permissions, and remote commands. Local recognition and door control are intended to continue during internet outages while powered.

Remaining work includes:

- Live camera capture, automatic cropping, and multi-frame recognition.
- Per-pet permissions, global lock, and the door state machine.
- GPIO integration, passage direction detection, and safe latch engagement.
- Persistent event queuing and synchronization after network recovery.
- Azure integration and an authenticated web application.
- Model versioning, exact dependency versions, and automated checks.

Key recognition acceptance targets from the Milestone 2 report are:

| Area | Target | Current status |
| --- | --- | --- |
| Model file size | No larger than 5 MB | Bundled model is approximately 4.12 MB. |
| Registered pets | At least 18/20 correct per pet on held-out capture sessions | Separate acceptance testing remains. |
| Unfamiliar animals | Zero automatic unlocks in 40 observations | All 200 public wildlife test crops denied identity access; full doorway acceptance remains. |
| Preprocessing and inference | At most 500 ms per frame on Pi 5 | Hardware measurement remains. |
| Capture to decision | At most 5 seconds in at least 18/20 trials | Integrated testing remains. |
| Recognition memory | Below 256 MB peak process memory | Hardware measurement remains. |

## Policy tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_access_policy.py
```

These tests check that wildlife is denied even at high confidence, uncertain pets are denied, a missing allowlist fails closed, and conflicting configuration is rejected. Training also verifies predictions after saving and reloading the exported model.

## Team

- **Drew DeBauche:** recognition model and evaluation.
- **Eduardo Rojas:** web application and cloud integration.
- **Thy Tran:** hardware and GPIO integration.

## References

- [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps): public wildlife data. Source attribution and license are documented in [WILDLIFE_DATA.md](WILDLIFE_DATA.md).

- [MobileNetV3 Small documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html): architecture and pretrained weights used by the training script.
- Team PetPass Milestone 2 report, November 19, 2026: planned system, responsibilities, and acceptance criteria. The report is not currently included in this repository.
