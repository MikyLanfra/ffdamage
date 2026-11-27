# ffdamage

Footprint-free, post-event building damage detection. One RGB image taken after a disaster goes in; one point per
building comes out, with a detection `score` and the probability `p_damaged` that the building is damaged. No building
footprints and no pre-event image are needed.

Model: a DINOv3 ConvNeXt-L encoder with LoRA adapters and a CenterNet-style point head (stride 8). The released
weights are trained on xBD (all events, about 0.5 m per pixel). The package is the model code behind the
`ffdamage-xbd` model in [HOT fAIr](https://github.com/hotosm/fAIr-models); the fAIr adapter is in
`fair/models/ffdamage_xbd/`, with its own README (model card).

## Install

```bash
pip install "ffdamage[serve]"          # ONNX inference only
pip install "ffdamage[train,export]"   # fine-tuning and ONNX export (PyTorch)
```

## Use

Inference on georeferenced GeoTIFFs with the released int8 ONNX model and its `meta.json`:

```bash
ffdamage-predict --model ffdamage_xbd.onnx --meta meta.json --out points.geojson post_event.tif
```

Python API:

- `ffdamage.serve.predict_geotiffs` (georeferenced chips) and `ffdamage.serve.predict_frames` (raw images such as
  drone frames, with per-image ground sampling distance and optional corner coordinates);
- `ffdamage.data.ChipDataset` / `FrameDataset` and `ffdamage.train.train` for fine-tuning; `ffdamage.lora.enable_lora`
  adds LoRA adapters to the frozen encoder;
- `ffdamage.export.export_onnx` and `quantize_int8mm` for the CPU serving model;
- `ffdamage.metrics.building_metrics` for point-to-building matching, recall, precision and inspections per damaged
  building found.

## Tests

```bash
pip install -e ".[train,export,dev]" && pytest
```

The fAIr step tests run inside the fAIr-models repository (`models/ffdamage_xbd/tests`).

## Licence

Code: AGPL-3.0-only (`LICENSE`). Released weights: CC BY-NC-SA 4.0, inherited from the xBD training data; the encoder
is under the DINOv3 License.
