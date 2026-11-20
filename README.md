# PetPass

PetPass is a student smart pet door project that aims to recognize registered pets, control a servo latch, record confirmed crossings, and provide remote monitoring through a web application.

This repository currently contains the **pet recognition prototype**: training scripts, a saved model, a photo dataset, and development evaluation results. It recognizes **Benny, Emma, Milo, and Murphy** from cropped head photographs. Camera, door, cloud, and web integration remain planned work.

## Current capabilities

- Run local recognition on a photograph using the bundled model.
- Return a registered pet's name or `Unknown`, with scores for all four pets.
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
| `scores` | Softmax scores for each registered pet. |

Acceptance requires a top score of at least **0.65** and a lead of at least **0.20** over the second-highest score. These scores are not calibrated measures of certainty. An unfamiliar animal can still receive a high score for a registered pet.

Recognition runs locally with the bundled model and does not require a cloud connection.

## How the model works

1. Correct image orientation and convert to RGB.
2. Apply the supplied crop, if any.
3. Resize to `224 x 224` and normalize using ImageNet channel statistics.
4. Extract features with a frozen, ImageNet-pretrained **MobileNetV3 Small** CNN.
5. Classify those features with a trained **multinomial logistic regression** head.
6. Apply the score and margin thresholds to return a name or `Unknown`.

Only the logistic regression head is trained on the pet dataset; the CNN backbone remains frozen. The backbone and classification head are exported together as a TorchScript model in `petpass-cnn.pt` (approximately 4.12 MB).

`model.json` records labels, architecture, input size, and thresholds. Recognition currently hardcodes preprocessing and threshold values, so changes to those settings must also be reflected in the code until configuration is centralized.

## Retraining

```powershell
.\.venv\Scripts\python.exe train.py
```

Training uses the photographs and annotations listed in `dataset.json`. Each annotation specifies the pet name, photo path, normalized head bounding box, and scene group. Copying a photograph into `photos/` does not add it to training; add its annotation too.

The script downloads official pretrained CNN weights if they are not cached, extracts features, and runs leave-one-scene-out evaluation. It then fits a final classifier on all annotated photographs and exports the combined model. An assertion checks that the exported model reproduces the trained classifier's probabilities.

Retraining overwrites `evaluation.json`, `petpass-cnn.pt`, and `model.json`. Review and commit them together. The current prediction code assumes at least two registered classes.

## Development evaluation

The committed evaluation uses **60 photographs across 47 manually assigned scene groups**. Each fold trains the classification head on other groups and predicts the held-out group.

| Metric | Recorded result |
| --- | --- |
| Correct highest-scoring identity | 59 / 60 (98.3%) |
| Correct identity accepted | 58 / 60 (96.7%) |
| Wrong identity accepted | 0 / 60 |
| Returned `Unknown` | 2 / 60 |

These are saved development results, not full-system acceptance results. Scene grouping reduces overlap between related photographs, but the manually assigned groups may miss related capture sessions. Inputs use manually selected head crops, and the evaluation contains registered pets only.

**Unfamiliar-animal rejection has not been established.** Zero wrong identities accepted in this dataset does not demonstrate that unfamiliar animals will be denied access. Fresh camera observations and separate unfamiliar-animal testing are required.

## Repository contents

| Path | Purpose |
| --- | --- |
| `recognize.py` | Image preprocessing and command-line recognition. |
| `train.py` | Feature extraction, training, evaluation, and export. |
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
| Unfamiliar animals | Zero automatic unlocks in 40 observations | Not yet established. |
| Preprocessing and inference | At most 500 ms per frame on Pi 5 | Hardware measurement remains. |
| Capture to decision | At most 5 seconds in at least 18/20 trials | Integrated testing remains. |
| Recognition memory | Below 256 MB peak process memory | Hardware measurement remains. |

## Team

- **Drew DeBauche:** recognition model and evaluation.
- **Eduardo Rojas:** web application and cloud integration.
- **Thy Tran:** hardware and GPIO integration.

## References

- [MobileNetV3 Small documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html): architecture and pretrained weights used by the training script.
- Team PetPass Milestone 2 report, November 19, 2026: planned system, responsibilities, and acceptance criteria. The report is not currently included in this repository.
