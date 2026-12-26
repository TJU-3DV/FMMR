# FMMR: Feed-Forward Multi-view Multi-person Reconstruction with Contrastive Human-Aware 3D Representation

Multi-person SMPL mesh reconstruction from uncalibrated multi-view RGB images.

[Yuanwang Yang*](https://yywqwq.github.io/), [Buzhen Huang*](https://www.buzhenhuang.com/), Zongxuan Ren, [Jing Huang](https://jinghuang.site/), [Kun Li<sup>#</sup>](https://cic.tju.edu.cn/faculty/likun/index.html)

*International Journal of Computer Vision*, 134, Article 414, 2026.

[\[Project\]](https://cic.tju.edu.cn/faculty/likun/projects/FMMR/index.html) [\[Paper\]](https://doi.org/10.1007/s11263-026-03000-0)

![FMMR pipeline](assets/Pipeline.png)

## Installation

Requires an NVIDIA GPU with CUDA and bfloat16 support. Run from the repository root:

```bash
conda create -n fmmr python=3.10
conda activate fmmr
```

Install [PyTorch and torchvision](https://pytorch.org/get-started/locally/) for your system. For example, with CUDA 12.1:

```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Getting Started

### 1. Prepare model files

Download [fmmr.pth](https://drive.google.com/file/d/1S_VFYsFsVTWwSqIlZSdyACNqYk3GnyOX/view?usp=sharing) from Google Drive and save it as `ckpt/fmmr.pth`. Download the [DINOv3 ViT-S/16 weights](https://github.com/facebookresearch/dinov3#pretrained-models) and [ROMP.pkl](https://github.com/Arthur151/ROMP/releases/download/V2.0/ROMP.pkl).

```text
ckpt/
├── fmmr.pth
├── dinov3/
│   └── dinov3_vits16_pretrain_lvd1689m-08c60483.pth
├── romp/
│   ├── ROMP.pkl
│   └── SMPL_NEUTRAL.pth
└── smpl/
    └── models/
        └── SMPL_NEUTRAL.pkl
```

Obtain `SMPL_NEUTRAL.pkl` from [SMPL](https://smpl.is.tue.mpg.de/) and follow the [ROMP instructions](https://pypi.org/project/simple-romp/1.1.4/) to generate `SMPL_NEUTRAL.pth`. Keep both files as shown above.

### 2. Prepare multi-view images

Place synchronized RGB images from two or more cameras in one directory. Camera calibration is not required.

For example, select the same frame from six exocentric cameras in the [EgoHumans](https://github.com/rawalkhirodkar/egohumans) dataset.

```text
input/0000/
├── cam01.jpg
├── cam02.jpg
├── cam03.jpg
├── cam04.jpg
├── cam05.jpg
└── cam06.jpg
```

FMMR processes all input views and automatically estimates the number of people.

### 3. Run inference

```bash
python test.py \
    --inputs input/0000 \
    --outputs output/0000 \
    --checkpoint ckpt/fmmr.pth \
    --device cuda:0
```

These are the default settings. You can also run `python test.py`. If the output directory already exists, FMMR creates a numbered directory for the new run.

## Visualization

### Reconstructed scene

Inference saves a rendered overhead view of the scene and SMPL meshes as `scene.png` in the output directory.

![Background scene and reconstructed SMPL bodies](assets/demo_scene_group02.png)

### Multi-view mesh reprojections

<p>
  <img src="assets/demo_reprojections/view_00_cam0_cam01_00381_overlay.png" width="32%" alt="SMPL reprojection in view 1" />
  <img src="assets/demo_reprojections/view_01_cam1_cam02_00381_overlay.png" width="32%" alt="SMPL reprojection in view 2" />
  <img src="assets/demo_reprojections/view_02_cam2_cam03_00381_overlay.png" width="32%" alt="SMPL reprojection in view 3" />
</p>
<p>
  <img src="assets/demo_reprojections/view_03_cam3_cam05_00381_overlay.png" width="32%" alt="SMPL reprojection in view 4" />
  <img src="assets/demo_reprojections/view_04_cam4_cam06_00381_overlay.png" width="32%" alt="SMPL reprojection in view 5" />
  <img src="assets/demo_reprojections/view_05_cam5_cam08_00381_overlay.png" width="32%" alt="SMPL reprojection in view 6" />
</p>

## Citation

If you find this work useful, please cite:

Yuanwang Yang, Buzhen Huang, Zongxuan Ren, Jing Huang, Kun Li. "Feed-Forward Multi-view Multi-person Reconstruction with Contrastive Human-Aware 3D Representation". *International Journal of Computer Vision*, 134, Article 414, 2026. [DOI: 10.1007/s11263-026-03000-0](https://doi.org/10.1007/s11263-026-03000-0).

```bibtex
@article{yang2026feedforward,
  author = {Yuanwang Yang and Buzhen Huang and Zongxuan Ren and Jing Huang and Kun Li},
  title = {Feed-Forward Multi-view Multi-person Reconstruction with Contrastive Human-Aware {3D} Representation},
  journal = {International Journal of Computer Vision},
  volume = {134},
  eid = {414},
  year = {2026},
  doi = {10.1007/s11263-026-03000-0}
}
```

## Acknowledgments

FMMR uses code or models from the following projects. We thank their authors for making these resources available.

- [VGGT](https://github.com/facebookresearch/vggt)
- [DINOv3](https://github.com/facebookresearch/dinov3)
- [ROMP](https://github.com/Arthur151/ROMP)
- [SMPL](https://smpl.is.tue.mpg.de/)

## License

The original FMMR code is released under the [MIT License](LICENSE).

Third-party code and assets retain their respective licenses. See [LICENSE.txt](LICENSE.txt) for VGGT and [third_party/dinov3/LICENSE.md](third_party/dinov3/LICENSE.md) for DINOv3. External model weights, SMPL assets and datasets remain subject to their respective terms.
