# Wildlife dataset

PetPass uses a selected subset of [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps), provided through LILA BC. The source is released under the [Community Data License Agreement - Permissive, Version 1.0](https://cdla.dev/permissive-1-0/).

Dataset citation: Sara Beery, Grant Van Horn, Pietro Perona. *Recognition in Terra Incognita.* European Conference on Computer Vision (ECCV), 2018.

The bounding-box annotations credit Sara Beery and additional annotations collected by Microsoft AI for Earth. Original per-image rights-holder attribution is retained in `wildlife_dataset.json`.

## PetPass subset and modifications

`wildlife_dataset.json` is a derived subset, not the original dataset. PetPass selects single-annotation images, retains one frame per capture sequence, converts pixel boxes to normalized coordinates, capitalizes species labels, and assigns training and test partitions. It records source URLs, source annotation information and checksum, camera locations, sequence identifiers, rights holders, and license information.

The subset contains squirrel, rabbit, raccoon, skunk, and opossum images. Each species has 80 training and 40 test observations. A hash of camera location assigns the partition consistently across species. Test cameras and sequences do not occur in the wildlife training set; locations are sampled round-robin to avoid a single camera dominating a class. The original source's recommended benchmark splits are not used, so these results are not a CCT benchmark score.

Wildlife boxes contain whole animals, whereas the household pet annotations contain heads. This difference, together with camera/background/lighting differences, can bias the classifier. Dataset results must not be treated as doorway performance. These five species do not cover every possible unfamiliar animal.

## Download and reproduce

```powershell
py prepare_wildlife.py
py train.py
```

Use the same Python environment as the other project scripts. The first command downloads the public source annotations and 600 selected images. It requires internet access and several hundred MB of available disk space. Images are cached in ignored `data/wildlife/`; source annotations are cached in ignored `work/`. The manifest, source notices, trained model, and evaluation are versioned; downloaded wildlife photographs are not uploaded to this repository.

The training script uses only the 400 wildlife training images plus the existing pet annotations to fit the final model. It evaluates the 200 wildlife test images separately. Pet development evaluation holds out each manually grouped pet scene while including the wildlife training subset in every fold. The score and margin thresholds remain 0.65 and 0.20 from the previous model; test outcomes are reported without tuning those thresholds against the wildlife test set.

For independent acceptance, collect fresh images from the actual door camera, including unfamiliar pets, wildlife, empty scenes, and partial or multiple animals. Identity eligibility must also be combined with owner permissions and physical door interlocks.
