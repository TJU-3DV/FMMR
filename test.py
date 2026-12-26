"""Run the FMMR demo on arbitrary multi-view images.

Loads the merged FMMR pipeline and its frozen external resources,
then writes the background point cloud, SMPL meshes, camera
parameters and mesh reprojection overlays.
"""

from __future__ import annotations

import argparse
import os
from typing import Any, Dict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inputs", default="input/0000",
        help="Directory of synchronized views (at least two). All images are used.",
    )
    parser.add_argument("--output-dir", default="output/0000")
    parser.add_argument("--checkpoint", default="ckpt/fmmr.pth")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    import torch

    from lib.datasets.images import collect_images
    from lib.network.fmmr import FMMRPipeline
    from lib.utils.checkpoint import REPO_ROOT, repo_path
    from lib.utils.infer import infer_scene

    os.chdir(REPO_ROOT)
    checkpoint = repo_path(cli.checkpoint)
    dino_weights = repo_path("ckpt/dinov3/dinov3_vits16_pretrain_lvd1689m-08c60483.pth")
    smpl_model_path = repo_path("ckpt/smpl/models")
    try:
        FMMRPipeline.check_resources(checkpoint, smpl_model_path, dino_weights)
        paths = collect_images([repo_path(cli.inputs)])
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(str(error)) from None
    if len(paths) < 2:
        raise SystemExit(f"Need at least two synchronized images, found {len(paths)}.")
    device = torch.device(cli.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Inference requires CUDA")
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.set_device(device)
    torch.manual_seed(cli.seed)
    pipeline = FMMRPipeline.from_pretrained(
        checkpoint, smpl_model_path=smpl_model_path,
        dino_weights=dino_weights, device=device,
    )
    args: Dict[str, Any] = {
        "output_dir": str(repo_path(cli.output_dir)),
        "checkpoint": cli.checkpoint,
        "smpl_model_path": str(smpl_model_path),
        "device": cli.device,
        "seed": cli.seed,
        "human_threshold": 0.50,
        "human_opacity_threshold": 0.01,
        "min_view_support": 2,
        "min_pixel_support": 2,
        "semantic_split_eps": 0.35,
        "semantic_min_samples": 15,
        "semantic_split_min_silhouette": 0.15,
        "semantic_score_points": 4096,
        "min_person_points": 100,
        "xyz_cleanup_eps": 0.08,
        "xyz_cleanup_min_samples": 30,
        "refine_semantics": True,
        "merge_instance_fragments": True,
        "recover_semantic_points": True,
        "refine_placement": True,
        "person_point_count": 8192,
        "expanded_human_conf_threshold": 0.15,
        "expanded_opacity_threshold": 0.01,
        "expanded_min_view_support": 1,
        "expanded_min_pixel_support": 1,
        "expansion_max_distance": 0.08,
        "expansion_reference_points": 1024,
        "expansion_query_chunk": 8192,
        "normalized_voxel_size": 0.035,
        "maximum_voxel_tokens": 12000,
        "frame_trim_quantile": 0.95,
        "romp_match_max_distance": 0.25,
        "scene_opacity_threshold": 0.01,
        "reprojection_overlay_alpha": 1.0,
    }
    infer_scene(args, pipeline, paths, device)


if __name__ == "__main__":
    main()
