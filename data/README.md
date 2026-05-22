# Data

This folder keeps lightweight ScreenSpot-v2 annotation files and the generated center-point training JSONL.

The original screenshot directory `screenspotv2_image/` is not included because it is about 1.3 GB and is dataset material rather than coursework source code. To rerun API evaluation, place or symlink the images at:

```text
data/screenspotv2_image/
```

Alternatively pass the image directory explicitly:

```bash
python -m src.screen_spot_eval --images-dir /path/to/ScreenSpot-v2/screenspotv2_image
```
