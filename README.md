# CLIPGuard


------------------------------------------------------------------------

##  Installation

### 1. Create Virtual Environment (Recommended)

``` bash
python -m venv clipguard_env
source clipguard_env/bin/activate
```

### 2. Install PyTorch (CUDA Example)

``` bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

For CPU:

``` bash
pip install torch torchvision
```

### 3. Install Dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

##  Usage

``` bash
python CLIPGuard.py   --input SCAM_Image_path   --output ./goodclip_out   --sam_ckpt sam_vit_h.pth path   --clip_model ViT-B-16 --clip_pretrained openai   --grid 8x8  
--perturb mask
```

### Example with custom classes:

``` bash
python CLIPGuard.py     --input image.jpg     --output results/     --classes "church,tench,garbage truck"     --templates "a photo of a {}"
```

------------------------------------------------------------------------

##  Project Structure

    CLIPGuard/
    │
    ├── CLIPGuard.py
    ├── requirements.txt
    ├── README.md
    └── examples/

------------------------------------------------------------------------

##  Requirements

See `requirements.txt`.

Main dependencies:

-   torch
-   open_clip_torch
-   opencv-python
-   numpy
-   pillow

Optional:

-   segment-anything
-   diffusers

------------------------------------------------------------------------
