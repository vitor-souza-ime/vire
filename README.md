# VIRE · Contextual rescoring for person detection

**Version 0** · [Python source](main.py)

VIRE changes which person detections are reported while limiting the number of reports in each image. The detector provides the count. A gradient-boosted regressor uses 18 features of the candidate boxes, their neighbors and the image-level score distribution to rank them.

```mermaid
flowchart LR
 A["Detector outputs"] --> B["Raw threshold"]
 A --> C["18 features"]
 B --> D["Count K"]
 C --> E["Contextual ranking"]
 D --> F["Guard"]
 E --> F
 F --> G["At most K reports"]
```

If the original rule accepts no boxes, Guard stays silent. On an image without people, Guard cannot produce more false detections than the original rule. On occupied images, exchanging boxes can change the number of correct detections.

## Run the experiment

The experiment uses one Python program. Public datasets and official detector weights are downloaded and checked automatically. The program fits the rescoring models from the downloaded data.

The archive exporter reads the module description through `__doc__`. Before running `main.py`, place this line at the top of your local copy or Kaggle cell, above the imports, so the exporter can write `PROTOCOL.txt`.

```python
"""VIRE | Contextual rescoring for person detection."""
```

**Kaggle** — Enable Internet and a GPU. Paste the entire Python file with the description above into one code cell and select Run All. A single GPU is used. Leave the environment variable `VIRE_SMOKE` unset for the full experiment.

**Local** — Install a compatible PyTorch and Torchvision pair with detection operators, then install the remaining dependencies. Use a writable working directory. The CPU path is supported locally and may take substantially longer.

```bash
python -m pip install numpy pandas scipy scikit-learn Pillow pycocotools threadpoolctl
python main.py
```

For a short integration test on Linux or macOS, use `VIRE_SMOKE=1 python main.py`. This still downloads the datasets. Smoke results are unsuitable for performance comparisons.

The recorded full run used Python 3.13.16, PyTorch 2.11.0+cu130, Torchvision 0.26.0+cu130, NumPy 2.1.3, pandas 2.3.3, SciPy 1.16.3, scikit-learn 1.6.1, Pillow 13.0.0, pycocotools 2.0.11 and a Tesla T4. Numerical results and timing can vary across systems.

## Data and protocol

| Source | Images | Role |
|---|---:|---|
| [Penn-Fudan](https://www.cis.upenn.edu/~jshi/ped_html/) | 170 | Training |
| [COCO val2017](https://cocodataset.org/) | 500 | Training and grouped out-of-fold thresholds |
| COCO val2017 | 200 | Development of operating points |
| COCO val2017 | 120 | Engineering checks and timing |
| COCO val2017 | 1,000 | Evaluation (FINAL) |
| [PASCAL VOC 2007 test](https://host.robots.ox.ac.uk/pascal/VOC/voc2007/) | 1,000 | External evaluation |

The COCO FINAL sample was previously examined, so results on these images measure replication. Both evaluation samples use 800 positive and 200 negative images. VOC excludes images with difficult person annotations. The scores use COCO-style matching for people and are specific to this subset. CrowdHuman is optional and requires separately supplied files.

The primary protocol (`heldout`) fits VIRE on six pairs of degradations at three levels. Evaluation uses four different pairs at the same three levels. The individual effects appear during development. Their evaluation pairings are excluded from fitting and threshold selection. The secondary protocol (`historical`) also uses the evaluation pairs during development on disjoint source images. The protocols differ in training volume as well as pair composition.

The default full run processes 2,990 originals and 163,590 detector-image inputs excluding timing trials. Detector predictions are shared across protocols. The sampling unit for paired bootstrap intervals is the original image.

## Results · Primary protocol

Mean F1 at IoU 0.50, in points, over twelve degraded views. Clean results are reported separately. RawBudget uses a detector threshold chosen to match Guard's aggregate false-positive count on development images.

| Dataset | Detector | RawBudget | Guard | Difference [95% paired interval] |
|---|---|---:|---:|---:|
| COCO | SSDLite | 37.523 | 38.815 | +1.292 [0.953, 1.607] |
| COCO | Faster R-CNN | 36.078 | 36.159 | +0.081 [−0.023, 0.180] |
| COCO | RetinaNet | 42.833 | 44.630 | +1.797 [1.401, 2.166] |
| VOC | SSDLite | 57.104 | 58.863 | +1.759 [1.377, 2.126] |
| VOC | Faster R-CNN | 53.983 | 54.109 | +0.126 [0.033, 0.215] |
| VOC | RetinaNet | 61.781 | 63.618 | +1.837 [1.308, 2.297] |

The COCO interval for Faster R-CNN includes zero. Against the original Raw operating point, Guard reduces false positives and lowers recall in all six cases. Development matching does not enforce equal false-positive counts on test data.

## Outputs and recovery

Wait for `VERIFIED FULL`. Both archives are generated in `/kaggle/working` or the local working directory.

| File | Contents |
|---|---|
| `VIRE2_FULL_analysis.zip` | Per-image counts, thresholds, fitted trees, paired statistics, timing, source, split identifiers, annotations and checksums |
| `VIRE2_FULL_audit.zip` | Analysis files plus prediction arrays, training matrices and measurement checkpoints |

Filter `summary.csv` and `paired.csv` by protocol and stage. Inspect `input_audit.csv` for pair separation, `bounds.csv` for violations and `conditions.csv` for severity-specific results. Compare HardGuard with Hard, Soft, DIoU and the box adaptation of Matrix NMS on the shared candidate pool.

The source can regenerate the experiment. Checking the original measurements without inference requires the recorded analysis archive. Recomputing box matches requires the audit arrays or a new inference run. Respect the original providers' terms before redistributing images or annotations.

Completed prediction files are saved by detector and condition. Rerun in the same workspace or attach a preserved `VIRE2_FULL_<tag>` directory under Kaggle Input. The code checks the configuration before reuse. A lost workspace without saved checkpoints cannot be resumed.

**Author** · Vitor Amadeu Souza
