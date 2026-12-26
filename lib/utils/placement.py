"""Small multiview placement correction applied before demo exports."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation


def refine_person_placement(vertices, joints, observations, c2w, intrinsic_pixel):
    """Fit a bounded similarity about the pelvis, retaining articulation/shape."""
    zero = np.zeros(7, dtype=np.float64)
    if not np.isfinite(vertices).all() or not np.isfinite(joints).all():
        return vertices, joints, zero, {"accepted": False, "reason": "nonfinite_smpl"}
    if len(observations) < 2:
        return vertices, joints, zero, {"accepted": False, "reason": "insufficient_views"}
    views = np.asarray([item["view"] for item in observations])
    target = np.stack([item["xy"] for item in observations])
    weight = np.stack([item["weight"] for item in observations])
    if not np.isfinite(target).all() or not np.isfinite(weight).all() or (weight < 0).any() or weight.sum() <= 0:
        return vertices, joints, zero, {"accepted": False, "reason": "invalid_observation_weights_or_targets"}
    weight = weight / np.maximum(weight.sum(axis=1, keepdims=True), 1e-8) * weight.max(axis=1, keepdims=True)
    weight /= weight.sum()
    root = joints[0].copy()
    extent = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1e-4)
    extrinsic = np.linalg.inv(c2w[views])

    def transform(points, delta):
        rotation = Rotation.from_rotvec(delta[3:6]).as_matrix()
        return np.exp(delta[6]) * ((points - root) @ rotation.T) + root + delta[:3] * extent

    def evaluate(delta):
        xyz = transform(joints[:22], delta)
        camera = np.einsum("vij,nj->vni", extrinsic[:, :3, :3], xyz) + extrinsic[:, None, :3, 3]
        pixels = np.einsum("vij,vnj->vni", intrinsic_pixel[views], camera)
        diff = pixels[..., :2] / np.maximum(pixels[..., 2:], 1e-6) - target
        distance = np.linalg.norm(diff, axis=-1)
        norm = distance / 10.0
        robust = np.where(norm <= .8, .5 * norm**2, .8 * (norm - .4))
        return diff, camera[..., 2], robust, distance

    def residual(delta):
        diff, depth, robust, distance = evaluate(delta)
        factor = np.sqrt(2 * robust / np.maximum((distance / 10.0)**2, 1e-12))
        reprojection = np.sqrt(weight)[..., None] * factor[..., None] * diff / 10.0
        prior = np.sqrt(.05) * np.r_[delta[:3] / .10, delta[3:6] / .35, delta[6] / .15]
        behind = np.sqrt(weight) * np.maximum(.001 - depth, 0) / extent * 100
        return np.r_[reprojection.ravel(), prior, behind.ravel()]

    before = evaluate(zero)
    if not np.isfinite(residual(zero)).all():
        return vertices, joints, zero, {"accepted": False, "reason": "nonfinite_initial_residual"}
    solution = least_squares(
        residual, zero,
        bounds=(np.r_[[-.2] * 3, [-.45] * 3, np.log(.75)],
                np.r_[[.2] * 3, [.45] * 3, np.log(1.3)]),
        max_nfev=60, ftol=1e-6, xtol=1e-6, gtol=1e-6,
    )
    candidate = evaluate(solution.x)
    before_pixels = float((weight * before[3]).sum())
    candidate_pixels = float((weight * candidate[3]).sum())
    accepted = bool(
        np.isfinite(solution.x).all()
        and (candidate[1][weight > 0] > .001).all()
        and (weight * candidate[2]).sum() < (weight * before[2]).sum()
        and candidate_pixels < before_pixels
        and np.sum(residual(solution.x)**2) < np.sum(residual(zero)**2)
    )
    delta = solution.x if accepted else zero
    summary = {
        "accepted": accepted, "view_count": len(observations),
        "before_weighted_pixels": before_pixels,
        "after_weighted_pixels": candidate_pixels if accepted else before_pixels,
        "scale_multiplier": float(np.exp(delta[6])),
        "rotation_degrees": float(np.rad2deg(np.linalg.norm(delta[3:6]))),
        "translation_delta": (delta[:3] * extent).tolist(),
        "evaluations": int(solution.nfev),
    }
    return transform(vertices, delta), transform(joints, delta), delta, summary


@torch.no_grad()
def _romp_observations(romp, image):
    """Use existing ROMP modules directly on their device, bypassing DataParallel.

    The feature extractor's ROMP object may have been moved away from cuda:0;
    its original tdevice/DataParallel settings are not used here.
    """
    from romp.post_parser import parsing_outputs
    from romp.utils import img_preprocess

    network = romp.model.module if isinstance(romp.model, torch.nn.DataParallel) else romp.model
    device = next(network.parameters()).device
    input_image, _ = img_preprocess(image)
    with torch.amp.autocast(device.type, enabled=False):
        center, params = network(input_image.to(device))
        params[:, 0] = torch.pow(1.1, params[:, 0])
        parsed = parsing_outputs(center, params, romp.centermap_parser)
        if parsed is None:
            return None
        parsed = romp.smpl_parser(parsed, root_align=False)
    return {key: parsed[key].float().cpu().numpy()
            for key in ("cam", "verts", "joints", "center_confs")}


@torch.no_grad()
def refine_scene_placement(pipeline, images, result):
    """Match native ROMP detections and refine decoded placement in memory."""
    encoder, prediction = result["encoder"], result["prediction"]
    retained = result["retained_labels"]
    batch, views, _, height, width = images.shape
    if batch != 1:
        raise ValueError("Placement refinement expects one scene")
    embedding = result.get("semantic_embedding")
    if embedding is None:
        raise ValueError("Original semantic embeddings are required for placement matching")
    xyz = encoder.depth_dict["pts_all"][0].float().reshape(-1, 3)
    if not torch.isfinite(xyz).all():
        return prediction, {"enabled": True, "accepted_person_count": 0, "reason": "invalid_geometry"}
    _, inverse = torch.unique(
        (xyz / pipeline.human.cfg.voxel_size).round().int(), dim=0, return_inverse=True,
    )
    point_count = encoder.gaussians.means.shape[1]
    if int(inverse.max()) + 1 != point_count:
        raise RuntimeError("Source voxel indexing disagrees with the encoder")
    labels = torch.zeros(point_count, dtype=torch.long, device=xyz.device)
    for selection, label in zip(result["selections"], result["person_labels"]):
        labels[selection["indices"]] = label
    core = result["raw_labels"][0]
    embed = embedding[0].float().cpu().numpy()
    prototypes = []
    for label in retained:
        mask = core == label
        if not mask.any():
            mask = labels == label
        value = embed[mask.cpu().numpy()].mean(axis=0)
        prototypes.append(value / max(float(np.linalg.norm(value)), 1e-8))
    prototypes = np.stack(prototypes)
    index = inverse.reshape(views, height, width).cpu().numpy()
    voxel_labels = labels.cpu().numpy()
    result["scene_human_masks"] = voxel_labels[index] > 0
    human = encoder.human_masks[0, :, 0].float().cpu().numpy()
    c2w = encoder.pred_context_pose["extrinsic"][0].float().cpu().numpy()
    intrinsic = encoder.pred_context_pose["intrinsic"][0].float().cpu().numpy().copy()
    intrinsic[:, 0] *= width
    intrinsic[:, 1] *= height
    faces = np.asarray(pipeline.decoder.body_model.faces)
    observations = [[] for _ in retained]
    match_summary = []
    side = max(height, width)
    offset = np.asarray([(side - width) // 2, (side - height) // 2])
    for view in range(views):
        rgb = (images[0, view].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
        native = _romp_observations(pipeline.romp, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if native is None:
            match_summary.append({"view": view, "accepted": []})
            continue
        camera = native["cam"]
        project = lambda pts: (pts[..., :2] * camera[:, None, :1] + camera[:, None, 1:] + 1) * side / 2 - offset
        uv = project(native["verts"])
        joints = project(native["joints"])[:, :22]
        source_index = index[view]
        ids, confidence = voxel_labels[source_index], human[source_index]
        masks = []
        for person in range(len(camera)):
            mask = np.zeros((height, width), dtype=np.uint8)
            triangles = np.rint(uv[person][faces]).clip(-100000, 100000).astype(np.int32)
            for triangle in triangles:
                cv2.fillConvexPoly(mask, triangle, 1)
            masks.append(mask.astype(bool))
        score = np.zeros((len(camera), len(retained)))
        overlap_detail = {}
        for ri, mask in enumerate(masks):
            region = mask & (confidence >= .5)
            mean = embed[source_index[region]].mean(axis=0) if region.any() else np.zeros(embed.shape[-1])
            mean /= max(float(np.linalg.norm(mean)), 1e-8)
            semantic = np.clip((prototypes @ mean + 1) / 2, 0, 1)
            for pi, label in enumerate(retained):
                identity = ids == label
                overlap = float((confidence * mask * identity).sum())
                mask_weight = float((confidence * mask).sum())
                id_weight = float((confidence * identity).sum())
                purity = overlap / max(mask_weight, 1e-8)
                dice = 2 * overlap / max(mask_weight + id_weight, 1e-8)
                score[ri, pi] = .65 * dice + .20 * purity + .15 * semantic[pi]
                overlap_detail[ri, pi] = (purity, dice, overlap)
        rows, columns = linear_sum_assignment(-score)
        matches = []
        for ri, pi in zip(rows, columns):
            purity, dice, overlap = overlap_detail[ri, pi]
            alternatives = np.delete(score[ri], pi)
            margin = score[ri, pi] - (alternatives.max() if len(alternatives) else 0)
            if purity < .35 or dice < .12 or margin < .08 or overlap < 40:
                continue
            xy = joints[ri].astype(np.float64)
            # Match confidence includes truncation across all SMPL joints as before.
            full_joints = project(native["joints"])[ri, :24]
            inside = ((full_joints[:, 0] >= 0) & (full_joints[:, 0] < width)
                      & (full_joints[:, 1] >= 0) & (full_joints[:, 1] < height))
            weight = float(native["center_confs"][ri, 0] * score[ri, pi] * inside.mean())
            support = cv2.dilate(confidence * (ids == retained[pi]), np.ones((11, 11), np.uint8))
            pixel = np.rint(xy).astype(int)
            valid = ((pixel[:, 0] >= 0) & (pixel[:, 0] < width)
                     & (pixel[:, 1] >= 0) & (pixel[:, 1] < height))
            quality = np.zeros(22)
            quality[valid] = support[pixel[valid, 1], pixel[valid, 0]]
            quality[quality < .1] = 0
            if np.count_nonzero(quality) < 6:
                continue
            observations[pi].append({"view": view, "xy": xy, "weight": quality * weight})
            matches.append({"romp_index": int(ri), "person_label": int(retained[pi]), "score": float(score[ri, pi])})
        match_summary.append({"view": view, "accepted": matches})

    updated = dict(prediction)
    # Allocate only mutable fields. Preserve original values exactly on skipped people.
    mutable = ("vertices_world", "joints_world", "vertices_local", "joints_local",
               "rotation_matrices", "pose_axis_angle", "global_orient", "pose_6d",
               "translation", "translation_residual", "scale", "log_scale")
    for key in mutable:
        if key in updated:
            updated[key] = updated[key].float().clone()
    deltas = []
    summaries = []
    for person, label in enumerate(retained):
        vertices = prediction["vertices_world"][person, 0].float().cpu().numpy().astype(np.float64)
        joints = prediction["joints_world"][person, 0].float().cpu().numpy().astype(np.float64)
        new_vertices, new_joints, delta, summary = refine_person_placement(
            vertices, joints, observations[person], c2w, intrinsic,
        )
        summary["person_label"] = int(label)
        summaries.append(summary)
        deltas.append(delta)
        if not summary["accepted"]:
            continue
        def tensor(value):
            return torch.as_tensor(value, device=images.device, dtype=torch.float32)
        old_scale = prediction["scale"][person, 0].float()
        old_translation = prediction["translation"][person, 0].float()
        new_scale = old_scale * float(np.exp(delta[6]))
        local_root = (tensor(joints[0]) - old_translation) / old_scale
        new_translation = tensor(new_joints[0]) - new_scale * local_root
        rotation = tensor(Rotation.from_rotvec(delta[3:6]).as_matrix())
        root_rotation = rotation @ prediction["rotation_matrices"][person, 0, 0].float()
        root_axis_angle = tensor(Rotation.from_matrix(root_rotation.cpu().numpy()).as_rotvec())
        updated["vertices_world"][person, 0] = tensor(new_vertices)
        updated["joints_world"][person, 0] = tensor(new_joints)
        updated["vertices_local"][person, 0] = (tensor(new_vertices) - new_translation) / new_scale
        updated["joints_local"][person, 0] = (tensor(new_joints) - new_translation) / new_scale
        updated["translation"][person, 0] = new_translation
        updated["scale"][person, 0] = new_scale
        updated["rotation_matrices"][person, 0, 0] = root_rotation
        updated["pose_axis_angle"][person, 0, 0] = root_axis_angle
        updated["global_orient"][person, 0] = root_axis_angle[None]
        if "pose_6d" in updated:
            updated["pose_6d"][person, 0, 0] = root_rotation[:2].reshape(6)
        if "log_scale" in updated:
            updated["log_scale"][person, 0] = new_scale.log()
        if "translation_residual" in updated:
            updated["translation_residual"][person, 0] = (
                new_translation - prediction["person_center"][person, 0].float()
            ) / prediction["person_scale"][person, 0].float()
    updated["placement_delta"] = torch.as_tensor(np.stack(deltas), device=images.device, dtype=torch.float32)[:, None]
    return updated, {
        "enabled": True, "method": "romp_joint_placement_v1",
        "accepted_person_count": sum(item["accepted"] for item in summaries),
        "persons": summaries, "matching": match_summary,
        "target": "ROMP projected joints; agreement is not ground-truth accuracy",
    }
