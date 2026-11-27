# ffdamage-xbd

Footprint-free building damage detection from a single post-event satellite image.

## What it does

The model looks at one post-event RGB image and returns one point per building it finds. No building footprints and no
pre-event image are needed. Each point carries a detection score (how sure the model is that a building is there) and
`p_damaged`, the probability that the building is damaged. Damage is binary: a point is labelled `damaged` when
`p_damaged` reaches the damage threshold (0.5 by default) and `undamaged` otherwise. The output is a GeoJSON
FeatureCollection of Points in EPSG:4326 with the properties `class`, `label`, `score` and `p_damaged`.

The network is a DINOv3 ConvNeXt-L encoder with LoRA adapters (rank 16), a CenterNet-style point head at stride 8 and a
damage head. Large images are processed in overlapping windows, and each point is kept from the core of one window only.
The model code lives in the `ffdamage` package; this directory is a thin fAIr adapter over it. The training image
installs the package from a pinned git tag.

## Imagery

The model was trained on satellite imagery at about 0.5 m ground sampling distance. Chips are resampled internally to
that resolution, so OpenAerialMap chips up to zoom 19 are accepted. Zoom 18 is recommended at mid latitudes, where one
pixel is close to 0.5 m. The base model is not trained on drone imagery; for drone mosaics, fine-tune a local model
with `gsd_m` set to the drone resolution (see Fine-tuning). Georeferenced RGB GeoTIFF chips are mosaicked before
prediction.

### Raw images (drone frames)

Inputs do not have to be GeoTIFFs. A directory of raw JPEG/PNG/TIFF images is read as raw frames when it contains an
`images.json` file:

```json
{"DJI_0002.JPG": {"gsd_m": 0.0186, "split": "train",
                  "corners": [[85.2910, 27.6695], [85.2925, 27.6690], [85.2922, 27.6698], [85.2907, 27.6703]]}}
```

- `gsd_m` (required, or the `input_gsd_m` parameter as fallback): native metres per pixel of the image, e.g. flight
  height above ground divided by the focal length in pixels.
- `split` (optional, training only): `train` or `val`. When every image has one, it replaces the random split, so a
  spatial hold-out can be kept.
- `corners` (optional): lon/lat of the pixel corners (0, 0), (W, 0), (W, H), (0, H). Predictions are then placed on
  the map with a flat-ground homography; without corners their geometry is null and only `px`/`py`
  locate them.

Each image is resampled to the model resolution and cut into 1024 px windows with 128 px overlap. Labels for raw
frames are polygons in image pixel coordinates (x right, y down) with an `image` property naming the file, plus the
optional `damaged` property. Every predicted point carries `image`, `px` and `py` (native pixels).

## Dataset

A dataset for this model carries post-event RGB chips and building polygon labels. To train the damage head, each
polygon needs a `damaged` property (true/false, 1/0 or yes/no). Polygons without it are used for building detection
only. No pre-event imagery and no damage severity levels are used.

## Fine-tuning

The default fine-tune (`lora_rank` 0) keeps the encoder frozen and trains the pyramid projections and heads on the
user's labels; it runs on CPU. With `lora_rank` > 0, LoRA adapters of that rank are added to the frozen encoder and
trained too, which is where most of the gain on a new domain comes from; it needs a GPU. `lora_rank` 16 with
`gsd_m` 0.1 on raw drone frames reproduces the drone model (about 3,000 frames, a few hours on one L40S). The export
merges the adapters, so the ONNX model has the same size and speed as the base. Labels are building polygons; an optional `damaged` property (true/false, 1/0, yes/no) marks damage, and
buildings without it are used for detection but not for the damage head. `gsd_m` (default 0.5) sets the resolution
chips are resampled to during fine-tuning. The local model stores it in its ONNX metadata and predicts at the same
resolution, so a model fine-tuned on drone mosaics with `gsd_m` around 0.1 keeps working at that resolution. Unless `images.json` gives a split, the split is a seeded random split of chips (or images)
with at least one chip on each side, so validation figures are optimistic for a new area when neighbouring chips share
buildings. `evaluate_model` reports building recall, damaged recall, precision, duplicates per building and inspections
per damaged building found, all at the score cutoff that maximises F1 on the validation split. That cutoff is returned
as `score_threshold` and is the suggested value for `confidence_threshold` after fine-tuning. When the validation
labels carry no damaged flag, damaged recall is reported as 0 and says nothing about the model.

## Limits

- Damage is binary. There are no severity levels.
- Recall has a ceiling on some events and building types: buildings the detector does not find cannot be flagged, and no
  cutoff on `p_damaged` recovers them.
- The model was trained on xBD disasters only. Performance on other events, regions, sensors or imagery dates is not
  characterised. Check a sample before relying on the output.
- Post-event only: damage is judged from appearance after the event, without a pre-event reference.
- Duplicate points on large or fragmented buildings and points on parts of buildings occur; the validation metrics
  report duplicates per building so the cost can be judged.
- CPU cost, measured with ONNX Runtime on a 2-4 core budget (int8 model, 245 MB): 3.2 s per 1024 x 1024 window on 2
  threads and 1.7 s on 4, about 12 s per km2 at 0.5 m on 2 cores; peak memory stayed under 3 GB. The int8 model
  matches fp32 on xBD test (building recall .71, precision .78, damage AUROC .98 for both). These numbers come from an
  EPFL cluster node, not the HOT cluster.

## License

The adapter code is AGPL-3.0-only, as is the rest of this repository. The checkpoint is trained on xBD, whose terms
are CC BY-NC-SA 4.0, so the STAC item declares `CC-BY-NC-SA-4.0`, which local models fine-tuned from it inherit. The
encoder is initialised from Meta's DINOv3 ConvNeXt-L weights, which are covered by the DINOv3 License.

## Citation

- DINOv3: Oquab et al., 2025, https://arxiv.org/abs/2508.10104
- xBD: Gupta et al., 2019, https://arxiv.org/abs/1911.09296
