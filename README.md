# Niryo Poker Vision

[![tests](https://github.com/alanslzrr/niryo-poker-vision/actions/workflows/tests.yml/badge.svg)](https://github.com/alanslzrr/niryo-poker-vision/actions/workflows/tests.yml)

**A robot arm that sees the objects in front of it, recognises them and puts them in order.**

[Project presentation](https://alansalazar.com/projects/niryo-poker-vision/1)

This project comes from the need to handle objects whose position is not known in advance. Poker dice are the test case. Its main value is the complete path from the image to the movement, with the reliability of the recognition measured on images from a different day.

The robot is a Niryo Ned2. The system takes a frame from the arm's camera, locates the workspace and the dice with classical OpenCV operations, classifies the upper face of each die (9, 10, J, Q, K, A) with a convolutional neural network (CNN), evaluates the poker hand and places the dice in one column per face. The CNN was developed in PyTorch with 1,007 labelled crops (805 for training, 202 for validation) and runs with ONNX Runtime. It reaches 98.5% accuracy (199 of 202 images) on the validation split that was also used to select the checkpoint; the repository contains no independent test set for this model. In a separate retraining that holds out all captures from another day, test accuracy averages 90.9% over five seeds, with a range of 85.6% to 98.4%.

**Technologies:** Python, OpenCV, PyTorch, ONNX Runtime, PyNiryo, scikit-learn, pytest, GitHub Actions.

<p align="center">
  <img src="assets/media/robot_workspace.jpg" alt="Niryo arm with its gripper above a white workspace with circular corner markers and five poker dice" height="380">
  <img src="assets/media/3_agrupamiento.gif" alt="Animation of the robot arm picking dice and placing them in columns according to their face" height="380">
</p>
<p align="center"><em>Left: arm, calibrated workspace and five dice before sorting. Right: the arm groups the dice into one column per face.</em></p>

## Results

### Face classification

| Evaluation | Images | Accuracy | Majority-class baseline |
|---|---:|---:|---:|
| Published model, validation split (random 80/20; also selected the checkpoint) | 202 | 98.5% (199/202) | 19.8% |
| Same predictions scored against corrected labels | 202 | 97.5% (197/202) | 20.3% |
| Separate retraining, test set captured on another day | 125 | 90.9% mean, 85.6% to 98.4% over 5 seeds | 39.2% |

The first two rows describe the ONNX model in `assets/models/`. The third row describes other models, trained only to measure how the method generalises to captures from another day; the published model was not replaced.

Per-class figures of the published model on the validation split, with the original labels:

| Face | Precision | Recall | F1 | Images |
|---|---:|---:|---:|---:|
| 9 | 91.2% | 100.0% | 95.4% | 31 |
| 10 | 100.0% | 92.3% | 96.0% | 39 |
| J | 100.0% | 100.0% | 100.0% | 30 |
| Q | 100.0% | 100.0% | 100.0% | 32 |
| K | 100.0% | 100.0% | 100.0% | 40 |
| A | 100.0% | 100.0% | 100.0% | 30 |

<p align="center">
  <img src="results/confusion_matrix_validation.png" alt="Confusion matrix of the published model on 202 validation images; the only errors are three images labelled 10 and predicted as 9" width="460">
</p>

In operation, predictions with a confidence below 0.7 are reported as `UNKNOWN` and those dice are not picked. On the validation split this rule rejects 6 images, including the three errors, and the remaining 196 are correct.

Classifying one crop takes a median of 0.32 ms and a 95th percentile of 0.36 ms on an Apple M4 Pro (ONNX Runtime 1.24.4, CPU provider, one crop per call, resizing and normalisation included). The values are the middle result of three series of 2,000 calls on a computer that was also running other processes; the medians ranged from 0.28 to 0.32 ms.

### How the validation figure should be read

`src/evaluate.py` measures two properties of the dataset that qualify the 98.5% figure.

**Near-duplicate frames.** Crops were saved in bursts, so the random split places frames of the same scene in both parts. Of the 202 validation images, 25 (12.4%) are byte-identical to a training file and 123 (60.9%) have a near-duplicate in the training split. The near-duplicate threshold is the smallest pixel distance found between captures of different days, which cannot show the same scene. As a reference, copying the label of the closest training image by raw pixel distance already gives 88.6% (179/202). The model classifies all 79 validation images without a near-duplicate correctly, but those images still come from the same sessions as the training data.

**Label errors.** All 17 images from 27 March 2026 in folder `9` show the ten-pip face, and 4 images from that day in folder `10` show an ace. Nineteen of these 21 images are in the training split and two in the validation split. The three validation errors are tens from the same day predicted as 9, which is consistent with those labels. The images were not moved, because the published model was trained with them; the corrections are listed in [`label_corrections.csv`](assets/dataset/label_corrections.csv).

<p align="center">
  <img src="results/label_errors.png" alt="Dice crops from folders 9 and 10: the 27 March images show ten red pips in folder 9 and aces in folder 10, while the 9 April images match their folders" width="820">
</p>
<p align="center"><em>Top: mislabelled captures of 27 March. Bottom: correctly labelled captures of 9 April from the same folders.</em></p>

### Session-based retraining

`src/train_session_split.py` trains the same architecture with the same hyperparameters on a partition in which no capture block is shared. A new block starts after a pause of more than 60 seconds.

| Part | Captures | Images |
|---|---|---:|
| Training | Largest block of 9 April 2026 | 558 |
| Validation (selects the checkpoint) | Other blocks of 9 April 2026 | 324 |
| Test | All captures of 27 March 2026, corrected labels | 125 |

Results per seed, with the checkpoint chosen by validation accuracy:

| Seed | Validation accuracy | Test accuracy |
|---:|---:|---:|
| 42 | 100.0% (324/324) | 86.4% (108/125) |
| 43 | 100.0% (324/324) | 97.6% (122/125) |
| 44 | 99.7% (323/324) | 86.4% (108/125) |
| 45 | 99.1% (321/324) | 85.6% (107/125) |
| 46 | 99.1% (321/324) | 98.4% (123/125) |

Mean test accuracy is 90.9%, against a majority-class baseline of 39.2%. Validation accuracy of at least 99.1% on other blocks of the same day therefore does not predict the result on a different day, and the result varies by 12.8 percentage points between seeds. Of the 57 test errors over the five runs, 33 are aces predicted as 9, the two faces printed in black. The per-seed confusion matrices are in [`results/session_split.json`](results/session_split.json).

## Method

```mermaid
flowchart TD
    A["Robot camera frame"] --> B["Workspace detection<br/>Hough circles on four corner markers"]
    B --> C["Dice segmentation<br/>Canny edges, morphology, contour filters"]
    C --> D["Face classification<br/>CNN with ONNX Runtime"]
    D --> E["Poker hand evaluation"]
    B --> F["Homography<br/>pixels to unit square"]
    D --> G["Pick and place<br/>one column per face"]
    F --> G
    G -->|"new scan before each pick"| A
```

1. **Workspace detection** (`src/vision.py`). `HoughCircles` finds the four circular markers. The circle closest to each image corner is taken as a vertex, and a homography maps pixels to normalised coordinates in the unit square. If the markers have never been found, a fixed pixel rectangle is used.
2. **Dice segmentation** (`src/capture.py`). The dice and the board are both light, so segmentation relies on edges rather than colour: Canny inside the workspace polygon, dilation and closing, then contours between 400 and 8,000 px² that lie at least 50 px from a marker. Each crop keeps a 15 px margin.
3. **Classification** (`src/classifier.py`). Crops are resized to 64 x 64, kept in BGR order and scaled to [0, 1]. `DiceCNN` has three blocks of convolution, batch normalisation, ReLU and max pooling (32, 64 and 128 filters), followed by two dense layers, with 2,192,646 parameters in total.
4. **Hand evaluation** (`src/evaluator.py`). From highest to lowest: five of a kind, four of a kind, full house, straight, three of a kind, two pair, pair, nothing.
5. **Pick and place** (`src/robot.py`, `src/poker.py`). Normalised coordinates are converted to robot coordinates by bilinear interpolation between four calibrated corner poses. Before each pick the arm returns to the scanning pose, detects the dice again and selects the closest die with the requested face. Each face is assigned the next free column.

The published model was trained with `src/train.py`: Adam (learning rate 0.001, weight decay 0.0001), cross-entropy loss, batch size 8, 50 epochs, a class-weighted sampler and augmentation by rotation, horizontal flip, colour jitter and translation. The epoch with the highest validation accuracy is exported to ONNX.

<p align="center">
  <img src="assets/media/live_classification.jpg" alt="Application window with five dice inside green boxes labelled J, K, J, Q and K, and the text Doble par: J y K" width="620">
</p>
<p align="center"><em>Live view: detected workspace, predicted faces with confidence, and the evaluated hand (two pair, J and K).</em></p>

Further recordings: [live identification](assets/media/1_2identificacion.gif), [picking a die](assets/media/2_pickeo.gif), [end of the sorting sequence](assets/media/4_final.gif).

## Dataset

The dataset contains 1,007 PNG crops captured with the robot camera: 125 on 27 March 2026 and 882 on 9 April 2026. The capture time in milliseconds is part of each file name. 72 files are byte-identical copies of another file.

| Folder | 9 | 10 | J | Q | K | A | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Images | 154 | 196 | 152 | 160 | 197 | 148 | 1,007 |

## Repository structure

```text
niryo-poker-vision/
├── .github/workflows/tests.yml    pytest on every push to main and pull request
├── assets/
│   ├── dataset/                   crops by face, and label_corrections.csv
│   ├── media/                     photographs and recordings
│   └── models/                    dice_classifier.onnx and its .onnx.data weights
├── results/                       metrics (JSON) and figures written by the evaluation scripts
├── src/
│   ├── poker.py                   main application
│   ├── vision.py                  workspace detection and homography
│   ├── capture.py                 dice segmentation and dataset capture tool
│   ├── classifier.py              preprocessing and ONNX inference
│   ├── evaluator.py               poker hand rules
│   ├── robot.py                   robot connection and coordinate mapping
│   ├── config.py                  calibration and model parameters
│   ├── dataset.py                 dataset listing, splits and label corrections
│   ├── train.py                   training and ONNX export of the published model
│   ├── evaluate.py                evaluation of the published model
│   ├── train_session_split.py     session-based retraining
│   └── main.py, ui.py             earlier laboratory exercise with coloured pieces
├── tests/                         hand evaluator, preprocessing, geometry, configuration, dataset splits
├── requirements.txt               application
├── requirements-dev.txt           application, tests and evaluation
└── requirements-train.txt         all of the above and training
```

## Getting started

Python 3.11 or later is required. The pinned versions were verified with Python 3.12.

```bash
git clone https://github.com/alanslzrr/niryo-poker-vision.git
cd niryo-poker-vision
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

### Without a robot

```bash
python -m pytest           # unit tests
python src/evaluate.py     # evaluation of the published model, writes results/
```

The session-based retraining needs the training dependencies and takes about 15 minutes on a laptop CPU:

```bash
pip install -r requirements-train.txt
python src/train_session_split.py
```

`python src/train.py` repeats the original training procedure and overwrites `assets/models/dice_classifier.onnx`.

### With the robot

The application connects to the address in `NIRYO_ROBOT_IP`. If the variable is not set, it uses the laboratory address stored in `src/config.py`. The scanning pose, the four corner poses and the gripper heights in that file are specific to one workspace and must be measured again for another installation.

```bash
export NIRYO_ROBOT_IP=192.168.1.50
python src/poker.py
```

| Command | Action |
|---|---|
| `scan`, `home`, `open` | Move to the scanning pose, move to the home pose, open the gripper |
| `select N`, `pick` | Select die N, then pick it and place it in its column |
| `pick all` | Sort all classified dice |
| `status`, `reset` | Show the detected dice and hand, clear the column assignment |
| `clear` | Clear a collision after removing the obstacle |
| `help`, `exit` | List the commands, close the application |

New training images are captured with `python src/capture.py`; `--label J` assigns one label to every crop, `--low` lowers the camera and `--raw` saves complete frames. Console messages and most source comments are in Spanish.

## Limitations

- There is no independent test set for the published model. Its 98.5% is a validation figure from the split that selected the checkpoint.
- The split was rebuilt from the seed in `src/train.py` and the alphabetical file order. It reproduces the 199 of 202 correct predictions originally reported, but the file order used at training time was not recorded, so the exact membership cannot be confirmed.
- The dataset used for the published model contains 21 label errors, 19 of them in the training part of the rebuilt split. The model has not been retrained with the corrected labels.
- The test set of the session-based retraining has 125 images and, once its labels are corrected, contains no 9.
- All images show the same type of dice, the same board and one camera.
- Dice detection and pick success were not measured. The recordings show individual runs.

## Context and authorship

Developed by Alan Salazar for the Computer Vision Laboratory, third year of Intelligent Systems Engineering at Universidad Intercontinental de la Empresa (UIE), A Coruña, Spain. The project is also listed on [Niryo Academy](https://academy.niryo.com/mod/data/view.php?d=7&advanced=0&paging&page=1&rid=72&filter=1).

The earlier exercise with coloured pieces, `src/main.py`, was carried out by a team of two, Yago Ramos Sanchez and Alan Ariel Salazar, as credited in the file header. The poker dice application reuses its robot control and workspace detection modules.

The robot is controlled through [PyNiryo](https://github.com/NiryoRobotics/pyniryo), the Python client published by Niryo.

## Licence

Released under the [MIT License](LICENSE).
