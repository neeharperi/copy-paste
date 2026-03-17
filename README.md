````markdown
# Copy-Paste Data Augmentation with SAM2 + Flux

This project performs **copy-paste data augmentation** for object detection datasets in COCO format. It uses:

- **SAM2 (Segment Anything 2)** for precise object extraction
- **Random geometric transformations** for diversity
- **Optional Flux (Diffusers)** for photorealistic blending

---

## 🚀 Features

- Extracts object masks using SAM2
- Builds a crop database per category
- Randomly pastes objects into images (same-category only)
- Avoids bounding box overlap
- Applies rotation + scaling transformations
- Optional **Flux harmonization** for realistic composites
- Outputs a fully updated COCO dataset
- Optional visualization of results

---

## 📦 Installation

### 1. Create environment (optional but recommended)

```bash
conda create -y -n copy-paste python=3.12
conda activate copy-paste
````

### 2. Install dependencies

```bash
rm -rf sam2

conda install -y -c conda-forge cmake
conda install -y -c conda-forge cxx-compiler==1.5.2

pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu121

git clone https://github.com/facebookresearch/sam2.git && cd sam2
pip install -e .

cd checkpoints
./download_ckpts.sh
cd ../..

pip install xformers==0.0.28.post3
pip install diffusers[torch] transformers
pip install opencv-python pycocotools matplotlib onnxruntime onnx ipykernel bitsandbytes
```

---

## 📁 Expected Dataset Structure

Input directory should follow:

```
input_dir/
  dataset_name/
    train/
      images...
      _annotations.coco.json
    valid/
    test/
    README.dataset.txt
```

---

## 🧠 How It Works

### Step 1: Object Extraction

* Uses SAM2 with bounding boxes from COCO annotations
* Extracts tight masks and converts them to RGBA crops

### Step 2: Crop Database

* Stores extracted objects grouped by `category_id`

### Step 3: Copy-Paste Augmentation

* Randomly selects objects already present in an image
* Applies:

  * Random scaling
  * Random rotation
* Pastes into non-overlapping regions

### Step 4 (Optional): Flux Harmonization

* Uses diffusion model to blend objects naturally into scenes

### Step 5: Output

* Saves augmented images
* Generates updated COCO annotations

---

## ▶️ Usage

Basic run:

```bash
python main.py \
  --input_dir /path/to/input \
  --output_dir /path/to/output \
  --num_epochs 1
```

### With visualization

```bash
python main.py \
  --input_dir /path/to/input \
  --output_dir /path/to/output \
  --visualize
```

### With Flux (better realism, slower)

```bash
python main.py \
  --input_dir /path/to/input \
  --output_dir /path/to/output \
  --flux
```

---

## ⚙️ Arguments

| Argument       | Description                     |
| -------------- | ------------------------------- |
| `--input_dir`  | Path to input datasets          |
| `--output_dir` | Path to save augmented datasets |
| `--num_epochs` | Number of augmentation passes   |
| `--visualize`  | Save sample visualizations      |
| `--flux`       | Enable diffusion-based blending |

---

## 📤 Output Structure

```
output_dir/
  dataset_name/
    train/
      augmented images
      _annotations.coco.json
    valid/   (copied)
    test/    (copied)
    visualize/ (optional)
```

---

## 📝 Notes

* Only pastes objects **within the same category already present in the image**
* Ensures **no bounding box overlap**
* Flux improves realism but increases runtime significantly
* GPU recommended for SAM2 and Flux

---

## 💡 Tips

* Increase `num_epochs` for more augmented data
* Disable `--flux` for faster dataset generation
* Use `--visualize` to sanity-check results


