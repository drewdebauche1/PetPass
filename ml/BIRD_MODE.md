# Milo-specific recognition mode

This optional mode combines frozen MobileNetV3 Small visual features with explicit color and texture features. It looks at green, yellow, red, pale, and dark regions, saturation-weighted hue distributions, edge patterns, and color layout. Color fractions describe the supplied crop, including any background; they are not anatomical segmentation or proof of identity.

The classifier learns Milo against the other household pets plus squirrel, rabbit, raccoon, skunk, and opossum examples. Only a confident Milo prediction can be eligible for access in bird mode. All other labels and uncertain results are denied. Owner permissions and physical door interlocks must still pass separately.

## Install and run

Use the existing Python environment for the integrated program:

```powershell
python -m pip install -r requirements.txt
python recognize.py photos/milo_video/IMG_7083_00.jpg --bird-only
python recognize.py path/to/camera-photo.jpg --bird-only --box 0.2 0.2 0.8 0.8
```

Replace the example box with the actual bird crop. The program does not search an entire scene or locate every animal automatically. Without a box, it treats the entire supplied image as the crop.

Bird mode requires PyTorch. The exported backbone was built and tested with PyTorch 2.15.0 on the development computer; versions are recorded in bird-training-environment.json. Raspberry Pi package availability, inference speed, memory, and service integration have not been tested. Model/backbone files total approximately 4.29 MB; file size does not establish runtime memory.

## Deploy to the integrated program

Stop recognition, back up its code, and copy these matching files beside it:

- recognize.py (CLI entry point)
- bird_recognize.py (bird model implementation)
- bird_features.py
- bird_cnn.py
- bird-model.json
- bird-backbone.pt

Install requirements.txt into that program's Python environment. When deploying this GitHub project, keep model.json and petpass-cnn.pt together for normal mode. If adding bird mode to the older V2 application, preserve its existing recognize.py and model.json and use bird_recognize.py --bird-only or the predict_image integration below. Restart using --bird-only, or change the recognition call in the integrated service as shown below. Simply copying bird-model.json will not activate bird mode in an existing service.

```python
import json
from pathlib import Path
from bird_recognize import predict_image

# Load once at service startup. Keep the paired backbone beside bird_recognize.py.
model = json.loads(Path('bird-model.json').read_text())

# Each frame: image may be a path or a PIL RGB image; box is optional.
result = predict_image(model, cropped_bird_image, bird_only=True)
identity_is_allowed = result['identity_allows_access']
# Combine this result with owner permissions and existing door interlocks.
```

For an OpenCV frame, convert BGR to RGB before making a PIL image. Reuse the process and model between frames: the CNN is cached after first use. Catch recognition errors as a denied identity; a corrupt image, missing model, checksum mismatch, or unavailable runtime must not trigger an unlock.

Normal CLI use without --bird-only still reads model.json and petpass-cnn.pt for the existing all-pet CNN. Those weights are unchanged. The new bird model has 673 input features and must be used through predict_image or the new CLI; bird_recognize.features(..., spatial=True) still returns 42 values for legacy V2 models.

## Development evidence

| Check | Previous V2 | New bird mode |
| --- | --- | --- |
| Milo recognized with whole sessions withheld | 14/23 | 19/23 |
| Video crops recognized with whole video withheld | 4/7 | 4/7 |
| Same-video replay after fitting | 7/7 | 7/7 |

All seven IMG_7083 crops stay in one session. Per-session weighting limits duplicate-frame influence. Score and margin thresholds remain 0.65 and 0.20. The 23 observations are not 23 independent sessions. The bird model uses the V2 subset of 32 original pet photos plus seven video crops, recorded in bird-dataset.json; the normal CNN continues to use dataset.json.

The final model denied all 200 wildlife challenge crops, all nine selected solid-color/background checks, and all 16 other-pet observations in grouped development evaluation. Nine policy/compatibility unit tests passed. Development-computer median warm recognition time was about 14 ms per cropped image, excluding startup; this is not a Pi benchmark.

Color-only experiments performed poorly on wildlife; they were replaced with the combined CNN/color model. Development cross-validation and the wildlife challenge were inspected during model selection. These results therefore describe development, not a fresh acceptance test or a guarantee against false accepts. No unfamiliar birds were tested. Collect new Pi-camera sessions, different lighting/views, unfamiliar birds, and negative scenes before judging deployment reliability.

## Training and tests

```powershell
python -m pip install -r requirements.txt
python prepare_wildlife.py
python train_bird.py
python evaluate_bird.py
python -m unittest -v test_bird_mode.py
```

The repository includes the pet photographs required to retrain. Keep the photos directory and run prepare_wildlife.py to download the public wildlife subset. train_bird.py writes bird-model.json and bird-evaluation.json, leaving the all-pet model, dataset, and evaluation unchanged. The 400 wildlife training observations are separate from the 200 challenge observations by camera location. See WILDLIFE_DATA.md for source, license, and limitations. No runtime internet connection is needed once the dependencies and paired model files are installed.

To roll back bird mode, remove --bird-only or resume loading the original model.json. Keep your device backup separately; local development backups are not included in Git.
