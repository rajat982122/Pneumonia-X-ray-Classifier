# sample_images

This folder is intentionally included for demo images, but the actual NIH ChestX-ray14 images are not bundled in the repo.

After you download the dataset yourself, copy a few demo X-rays here with:

```bash
source .venv/bin/activate
python scripts/copy_sample_images.py \
  --test-csv data/splits/test.csv \
  --images-root /path/to/nih_images \
  --output-dir sample_images \
  --count 3
```

This will also create `sample_labels.csv` so you know the original labels of the copied demo files.
