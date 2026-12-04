# Image-Segementation
# Does decoder dropout improve generalisation? (Madhagoni Pavan Kalyan, 24082699)

Five-class semantic segmentation of the supplied 700-photo dataset: 0 background, 1 person, 2 car, 3 chair, 4 clock.

## Question

With the network, data, update budget, initialisation, batches and evaluation held fixed, does channel dropout at one
fixed decoder location raise held-out accuracy, and does it shrink the gap between training and held-out performance?
The hypothesis and the decision rule are written in the first cell of the notebook, before any training code.

## Arms

| Arm | Dropout2d rate at the decoder site | Seeds |
|---|---|---|
| `none` (control) | 0 | 7021, 8021, 9021 |
| `p20` | 0.2 | 7021, 8021, 9021 |
| `p50` | 0.5 | 7021, 8021, 9021 |

The dropout site is the fused 256-channel stride-4 decoder map, just before the last 3 by 3 convolution and the
classifier. Everything else is shared: ImageNet RegNetY-3.2GF encoder with a pyramid-pooling head and skips from
strides 8 and 4; cross-entropy with square-root inverse image-frequency weights plus Lovasz-softmax; SGD with Nesterov
momentum, warm-up and step decay; 24 epochs of batch 8; scale, crop and flip augmentation only. For a given seed all
three arms start from the same weights and see the same batches. Selection uses the mean validation four-class mIoU over
seeds; the test split is scored once per run. A pretrained BEiT-base ADE20K model is scored on the same test photos as
a comparator.

## Folder contents

| Path | What it is |
|---|---|
| `Madhagoni-dropout.ipynb` | the notebook, self-contained for Colab (sections 0 to 15) |
| `requirements.txt` | packages the notebook imports |
| `gemini/` | the ten Gemini images (`01.jpeg` to `10.jpeg`), `prompts.txt`, `provenance.txt` |
| `Gemini-images.zip` | the same ten images in one flat zip, for uploading to Colab |

## Data placement

The notebook looks for `RMDS_segmentation_dataset_semA_2026.zip` (or its extracted folder) in the working folder and in
`/content`. On Colab, if it is missing, the first code cell opens an upload box. Outside Colab it stops with a message
saying where to put the file. The Gemini images are found as a `gemini` folder or as `Gemini-images.zip` in the same
places; on Colab the first code cell offers a second upload box for the zip, so the run never waits for it later. The
images are only opened in section 14, after selection and test scoring.

## Colab steps

1. Runtime, Change runtime type, T4 GPU.
2. File, Upload notebook: `Madhagoni-dropout.ipynb`.
3. Upload `RMDS_segmentation_dataset_semA_2026.zip` and `Gemini-images.zip` to `/content` (or wait for the upload
   boxes in the first code cell).
4. Leave `CLEAN_START = True` at the top of the first code cell and choose Runtime, Run all.
5. Read the timing line at the end of section 5. If the projected total is above the budget it names, lower
   `train.epochs` in `CONFIG` as the cell suggests and run all again.
6. When the last cell finishes, keep the downloaded `kt_evidence.zip`, save `kt_weights.zip` from the Files pane, and
   download the executed notebook (File, Download, .ipynb).

If the session disconnects during training, set `CLEAN_START = False` and Run all again. A finished run is reloaded
only when the run key stored in its `log.json` matches the hash of the current configuration and split; anything else is
retrained.

## Run order

| Section | What it does |
|---|---|
| 0 | settings, start-clean switch, locating the data and the Gemini images |
| 1 | decodes polygons and both RLE formats into five-class label maps at original size; prints the category mapping |
| 2 | near-duplicate screen, stratified 70/15/15 split, split manifest, per-split class and clock table |
| 3 | exploration of the training split and the design choices it drives |
| 4 | network and the checks that dropout is the only difference between arms |
| 5 | data feed, loss, metrics, hand checks, timing pilot against the session budget |
| 6 | nine training runs with the per-epoch training-probe and validation scores; the gap plot |
| 7 | selection on validation only, checkpoints hashed into `selection.json` |
| 8 | test scoring once per run at original resolution, per-image confusion counts, paired bootstrap |
| 9 | hypothesis check against the pre-stated rule |
| 10 | gap, accuracy and class-wise figures; clock floor table |
| 11 | BEiT-base ADE20K comparator with its own label mapping |
| 12 | photos where dropout helped and hurt |
| 13 | `segment_image` for any new photo |
| 14 | the ten Gemini images through the selected model and its partner |
| 15 | evidence and weights zips |

## Runtime

The timing pilot in section 5 measures milliseconds per update and per evaluated photo on the actual device and
projects the total for nine runs, then compares it with a 60 to 120 minute budget. Projected on a Colab T4: 166 ms per
update and about 8.4 min per run, 75 min for the nine runs, within budget. Measured: training finished in 74.6 min in
the session, 74.5 min summed over the logged runs.

## What the run writes

Everything goes to `kt_outputs/`:

- `config.json`, `system.json`, `timing.json`: settings, package versions and device, timing pilot
- `decoding.json`: category mapping, format counts, crowd and overlap counts
- `split.json`, `split_manifest.csv`: image ids per split, seed, attempts, run key, per-split support
- `eda.json`, `class_weights.json`, `network.json`
- `runs/<arm>-<seed>/log.json` (per-epoch scores and gap), `best.pt` (checkpoint), `confusions.npz` (per-image 5 by 5
  confusion counts for validation, test and the training probe, at original resolution)
- `runs.csv`, `selection.json`, `test_per_run.csv`, `test_summary.csv`, `bootstrap_vs_none.csv`, `verdict.json`,
  `clock_floor.csv`, `comparator.json`, `comparator_confusions.npz`, `overview.csv`, `gemini_label_shares.csv`
- `plots/p01` to `plots/p08`, `inference/`, `gemini/`

`kt_evidence.zip` holds the folder without checkpoints; `kt_weights.zip` holds the nine `best.pt` files.

## Segmenting a new image

After section 13 has run:

```python
rgb, labels = segment_image("photo.jpg")    # uint8 labels 0 to 4 at the photo's own size
# also writes kt_outputs/inference/photo_labels.png and photo_overlay.jpg
```

The deployed model is loaded from the checkpoint frozen in `selection.json` after its SHA-256 is checked. Dropout is
inactive at inference.

## Reproducibility

The split, the training probe, the crops and the batch order are seeded, and the configuration and split are hashed
into a run key stored with every run. Re-running on the same GPU type reproduces the split exactly; training numbers can
differ slightly between GPU types and library versions because of non-deterministic GPU kernels. `system.json` records
the Python, PyTorch, torchvision, NumPy, OpenCV, pandas, matplotlib, Pillow, pycocotools and transformers versions
used, together with the device.
