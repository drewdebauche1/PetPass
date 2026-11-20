# PetPass CNN prototype

Recognizes Benny, Emma, Milo, and Murphy from manually cropped head photos.

## Run on Windows

Extract the ZIP and open PowerShell inside petpass-cnn. Install Python 3.12 or 3.13 and run the following commands.

```powershell
py -m pip install -r requirements.txt
py recognize.py "C:\Users\sdd11\Downloads\pet-head.jpg"
```

Use the actual path to a new head crop. Alternatively pass --box x1 y1 x2 y2 as fractions of the oriented image dimensions. Output includes the name or Unknown and uncalibrated scores. Acceptance uses a score of at least 0.65 and a lead of at least 0.20. These heuristic thresholds need validation using unfamiliar pets.

## Training

MobileNetV3 Small with official ImageNet pretrained weights extracts image features. A custom multinomial logistic regression layer learns pet identities. The CNN backbone is frozen during training. The trained layer and CNN are exported together in petpass-cnn.pt. model.json records label order. Original images and manually selected head boxes are included with scene groups in dataset.json.

Run python train.py to retrain. First-time training downloads official pretrained weights from PyTorch. Recognition runs locally using the bundled model.

## Evaluation

See evaluation.json for scene-held-out results. Each run trains on other scene groups, then predicts the held-out group. Related stair and deck photos stay together. Scene groups are manually inferred from images and may miss related sessions. This is a small development dataset. Fresh photos from the actual door camera are needed to measure deployment accuracy.

Automatic head detection and camera capture still need implementation. Unknown rejection has not been evaluated using unfamiliar animals. Raspberry Pi 2 runtime compatibility and speed need hardware testing. The included Python setup was verified on the development computer.

## Sources

Architecture and pretrained weights follow official Torchvision documentation.
https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html

PyTorch and Torchvision are open source under BSD-style licenses. The pretrained ImageNet weights are downloaded from the official Torchvision weight URL. Dataset rights and pretrained-weight use terms should be reviewed for uses beyond this class prototype.

In exploratory scene-held-out evaluation on 60 photos, 59 top labels were correct. The acceptance rule returned 58 correct names and two Unknown results. No wrong name passed the acceptance rule in this dataset. This does not estimate unfamiliar-animal rejection.
