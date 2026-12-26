"""End-to-end multi-view SMPL inference used by the demo."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch

from lib.datasets.images import load_and_preprocess_images
from lib.network.fmmr import FMMRPipeline
from lib.utils.geometry import colors_from_input_images
from lib.utils.scene import save_scene_preview
from lib.utils.io import (
    save_parameters,
    save_smpl_reprojections,
    write_colored_ply,
    write_combined_obj,
    write_obj,
)


def _new_output_dir(base: Path) -> Path:
    """Reserve a fresh directory without overwriting earlier runs."""
    base.parent.mkdir(parents=True, exist_ok=True)
    candidate = base
    index = 0
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            if not candidate.is_dir():
                raise
            index += 1
            candidate = base.with_name(f"{base.name}_{index:03d}")


def _placement_summary(report: Dict[str, Any]) -> Dict[str, Any]:
    """Keep per-person ROMP reprojection diagnostics without per-view matches."""
    summary = {k: report[k] for k in ("enabled", "accepted_person_count", "reason") if k in report}
    summary["reference"] = "ROMP projected joints (pixels), not ground truth"
    fields = ("person_label", "accepted", "view_count", "before_weighted_pixels",
              "after_weighted_pixels", "reason")
    summary["persons"] = [
        {k: person[k] for k in fields if k in person}
        for person in report.get("persons", [])
    ]
    return summary


@torch.no_grad()
def infer_scene(
    args: Dict[str, Any], pipeline: FMMRPipeline,
    paths: Sequence[Path], device: torch.device,
) -> None:
    if len(paths) < 2:
        raise ValueError(f"Need at least two synchronized images, found {len(paths)}.")
    output_dir = Path(args["output_dir"])
    images = load_and_preprocess_images([str(path) for path in paths]).unsqueeze(0).to(device)
    result = pipeline(images, args)
    encoder, prediction = result["encoder"], result["prediction"]
    placement_summary = None
    if args.get("refine_placement", False):
        from lib.utils.placement import refine_scene_placement
        prediction, placement_summary = refine_scene_placement(pipeline, images, result)
    selections = result["selections"]
    person_labels, retained_labels = result["person_labels"], result["retained_labels"]
    decoder = pipeline.decoder

    output_dir = _new_output_dir(output_dir)
    colors, _ = colors_from_input_images(images.float(), encoder)
    points = encoder.gaussians.means[0].float()
    opacity = encoder.gaussians.opacities[0].reshape(-1).float()
    valid_scene = encoder.infos["valid_point_mask"][0] & (opacity >= args["scene_opacity_threshold"])
    expanded_labels = torch.zeros_like(result["raw_labels"][0])
    for selection, person_label in zip(selections, person_labels):
        expanded_labels[selection["indices"]] = person_label
    human = expanded_labels > 0
    background = valid_scene & ~human
    write_colored_ply(
        output_dir / "scene_without_humans_colored.ply",
        points[background].cpu().numpy(),
        (colors[0, background] * 255.0).cpu().numpy(),
    )

    faces = decoder.body_model.faces
    world_meshes = []
    for person_index, person_label in enumerate(retained_labels):
        vertices = prediction["vertices_world"][person_index, 0].float().cpu().numpy()
        world_meshes.append(vertices)
        write_obj(output_dir / f"person_{person_label - 1:02d}_smpl_world.obj", vertices, faces)
    write_combined_obj(output_dir / "smpl_all_world.obj", world_meshes, faces)
    save_parameters(output_dir / "smpl_parameters.npz", prediction, retained_labels)

    c2w = encoder.pred_context_pose["extrinsic"][0].float().cpu().numpy()
    intrinsic = encoder.pred_context_pose["intrinsic"][0].float().cpu().numpy()
    height, width = images.shape[-2:]
    intrinsic_pixel = intrinsic.copy()
    intrinsic_pixel[:, 0, :] *= width
    intrinsic_pixel[:, 1, :] *= height
    np.savez_compressed(
        output_dir / "cameras.npz", c2w=c2w, w2c=np.linalg.inv(c2w),
        intrinsics_normalized=intrinsic, intrinsics_pixel=intrinsic_pixel,
        image_paths=np.asarray([str(path) for path in paths]),
        image_size=np.asarray([height, width], dtype=np.int32),
    )
    smpl_reprojections = save_smpl_reprojections(
        output_dir, images.float(), paths, prediction, c2w, intrinsic_pixel,
        faces, args["reprojection_overlay_alpha"],
    )
    save_scene_preview(
        output_dir / "scene.png", images[0], encoder.depth_dict,
        result.get("scene_human_masks"), prediction["joints_world"][:, 0],
        np.stack(world_meshes), faces,
    )
    metadata = {
        "images": [path.name for path in paths],
        "image_size": [height, width],
        "checkpoint": Path(args["checkpoint"]).name,
        "person_count": len(retained_labels),
        "person_labels": retained_labels,
        "background_points": int(background.sum()),
        "human_points": int(human.sum()),
        "smpl_reprojections": [
            Path(path).relative_to(output_dir).as_posix() for path in smpl_reprojections
        ],
    }
    if placement_summary is not None:
        metadata["placement_refinement"] = _placement_summary(placement_summary)
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Saved results to {output_dir}")
