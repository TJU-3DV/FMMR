"""XYZ-first semantic instance clustering for multi-person scenes."""
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score
from torch import Tensor

INSTANCE_COLORS = np.asarray(
    [
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
        [70, 240, 240],
        [240, 50, 230],
        [210, 245, 60],
        [250, 190, 212],
        [0, 128, 128],
        [220, 190, 255],
        [170, 110, 40],
    ],
    dtype=np.uint8,
)


def _dbscan(values: Tensor, eps: float, min_samples: int) -> Tensor:
    labels = DBSCAN(
        eps=eps, min_samples=min_samples, n_jobs=-1
    ).fit_predict(values.detach().float().cpu().numpy())
    return torch.from_numpy(labels).to(values.device, dtype=torch.long)


@torch.no_grad()
def merge_instance_fragments(
    points: Tensor, embedding: Tensor, candidates: List[Tensor], args: Dict[str, Any],
) -> Tuple[List[Tensor], Dict[str, Any]]:
    """Reunite nearby spatial fragments with near-identical identity embeddings.

    Source fragment numbers refer to candidates sorted by size before merging.
    Merging precedes point expansion and SMPL decoding.
    """
    count = len(candidates)
    parent = list(range(count))
    positions = [points[index].float().cpu().numpy() for index in candidates]
    prototypes = [F.normalize(embedding[index].float().mean(0), dim=0).cpu().numpy()
                  for index in candidates]
    trees = [cKDTree(value) for value in positions]
    threshold = args.get("fragment_merge_cosine_threshold", .98)
    near_limit = args.get("fragment_merge_near_factor", 1.5) * args["xyz_cleanup_eps"]
    median_limit = args.get("fragment_merge_median_factor", 3.0) * args["xyz_cleanup_eps"]

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    merges = []
    for first in range(count):
        for second in range(first + 1, count):
            cosine = float(np.dot(prototypes[first], prototypes[second]))
            if cosine < threshold:
                continue
            forward = trees[first].query(positions[second])[0]
            backward = trees[second].query(positions[first])[0]
            near = float(min(forward.min(), backward.min()))
            median = float(max(np.median(forward), np.median(backward)))
            if near > near_limit or median > median_limit:
                continue
            parent[root(second)] = root(first)
            merges.append({
                "source_fragments": [first + 1, second + 1],
                "embedding_cosine": cosine,
                "min_core_distance": near,
                "median_nearest_distance": median,
            })
    groups = {}
    for index in range(count):
        groups.setdefault(root(index), []).append(index)
    combined = [(torch.cat([candidates[index] for index in group]), group)
                for group in groups.values()]
    combined.sort(key=lambda item: int(item[0].numel()), reverse=True)
    return [item[0] for item in combined], {
        "fragment_merge_enabled": True,
        "premerge_instance_count": count,
        "postmerge_instance_count": len(combined),
        "fragment_merges": merges,
        "fragment_groups": [
            {"person_label": label, "source_fragments": [index + 1 for index in group],
             "core_points": int(indices.numel())}
            for label, (indices, group) in enumerate(combined, start=1)
        ],
    }


@torch.no_grad()
def infer_semantic_instances(
    encoder: Any, embedding: Tensor, semantic_visible: Tensor,
    args: Dict[str, Any],
) -> Tuple[Tensor, Tensor, Dict[str, Any]]:
    points = encoder.gaussians.means[0].float()
    confidence = encoder.human_masks[0, :, 0].float()
    opacity = encoder.gaussians.opacities[0].float().reshape(-1)
    valid = encoder.infos["valid_point_mask"][0].bool()
    candidate = (
        valid
        & semantic_visible[0]
        & (confidence >= args["human_threshold"])
        & (opacity >= args["human_opacity_threshold"])
        & (encoder.infos["view_support"][0] >= args["min_view_support"])
        & (encoder.infos["pixel_support"][0] >= args["min_pixel_support"])
    )
    candidate_indices = torch.where(candidate)[0]
    raw_labels = torch.zeros(points.shape[0], device=points.device, dtype=torch.long)
    decoder_labels = torch.zeros_like(raw_labels)
    if candidate_indices.numel() < args["semantic_min_samples"]:
        return decoder_labels[None], raw_labels[None], {
            "candidate_points": int(candidate_indices.numel()),
            "xyz_cluster_count": 0,
            "semantic_cluster_count": 0,
            "decoded_cluster_count": 0,
            "raw_cluster_counts": [],
            "decoder_cluster_counts": [],
        }

    candidate_points = points[candidate_indices]
    candidate_embedding = F.normalize(embedding[0, candidate_indices].float(), dim=-1)
    xyz_labels = _dbscan(
        candidate_points / args["xyz_cleanup_eps"],
        1.0,
        args["xyz_cleanup_min_samples"],
    )
    xyz_ids, xyz_counts = torch.unique(xyz_labels[xyz_labels >= 0], return_counts=True)
    xyz_keep = xyz_counts >= args["min_person_points"]
    xyz_ids, xyz_counts = xyz_ids[xyz_keep], xyz_counts[xyz_keep]

    person_candidates = []
    split_scores: Dict[str, float] = {}
    semantic_subclusters: Dict[str, int] = {}
    for xyz_id, xyz_count in zip(xyz_ids.tolist(), xyz_counts.tolist()):
        local = torch.where(xyz_labels == xyz_id)[0]
        local_semantic = _dbscan(
            candidate_embedding[local],
            args["semantic_split_eps"],
            args["semantic_min_samples"],
        )
        semantic_ids, semantic_counts = torch.unique(
            local_semantic[local_semantic >= 0], return_counts=True
        )
        semantic_keep = semantic_counts >= args["min_person_points"]
        semantic_ids = semantic_ids[semantic_keep]
        semantic_counts = semantic_counts[semantic_keep]
        use_split = False
        score = float("nan")
        if semantic_ids.numel() >= 2:
            labelled = torch.zeros_like(local_semantic, dtype=torch.bool)
            for semantic_id in semantic_ids.tolist():
                labelled |= local_semantic == semantic_id
            metric_index = torch.where(labelled)[0]
            if metric_index.numel() > args["semantic_score_points"]:
                take = torch.linspace(
                    0, metric_index.numel() - 1,
                    args["semantic_score_points"], device=metric_index.device,
                ).long()
                metric_index = metric_index[take]
            score = float(silhouette_score(
                candidate_embedding[local][metric_index].cpu().numpy(),
                local_semantic[metric_index].cpu().numpy(),
                metric="cosine",
            ))
            use_split = score >= args["semantic_split_min_silhouette"]
        split_scores[str(xyz_id)] = score
        semantic_subclusters[str(xyz_id)] = int(semantic_ids.numel())
        if use_split:
            for semantic_id in semantic_ids.tolist():
                sub_local = local[local_semantic == semantic_id]
                person_candidates.append(candidate_indices[sub_local])
        else:
            person_candidates.append(candidate_indices[local])

    person_candidates.sort(key=lambda indices: int(indices.numel()), reverse=True)
    merge_diagnostics = {"fragment_merge_enabled": False}
    if args.get("merge_instance_fragments", False):
        person_candidates, merge_diagnostics = merge_instance_fragments(
            points, embedding[0], person_candidates, args,
        )
    raw_counts = [int(indices.numel()) for indices in person_candidates]
    decoder_counts = []
    generator = torch.Generator(device=points.device)
    generator.manual_seed(args["seed"])
    for person_id, identity_indices in enumerate(person_candidates, start=1):
        raw_labels[identity_indices] = person_id
        selected = identity_indices
        if selected.numel() > args["person_point_count"]:
            permutation = torch.randperm(
                selected.numel(), generator=generator, device=selected.device
            )
            selected = selected[permutation[:args["person_point_count"]]]
        decoder_labels[selected] = person_id
        decoder_counts.append(int(selected.numel()))

    return decoder_labels[None], raw_labels[None], {
        "candidate_points": int(candidate_indices.numel()),
        "xyz_cluster_count": int(xyz_ids.numel()),
        "semantic_cluster_count": len(person_candidates),
        "decoded_cluster_count": len(person_candidates),
        "raw_cluster_counts": raw_counts,
        "decoder_cluster_counts": decoder_counts,
        "xyz_noise_ratio": float((xyz_labels < 0).float().mean()),
        "semantic_split_scores": split_scores,
        "semantic_subclusters_per_xyz": semantic_subclusters,
        **merge_diagnostics,
    }


def colour_instances(base_rgb: Tensor, labels: Tensor) -> np.ndarray:
    colours = (base_rgb.clamp(0, 1) * 255.0).byte().cpu().numpy()
    labels_numpy = labels.cpu().numpy()
    for person_id in torch.unique(labels[labels > 0]).tolist():
        colours[labels_numpy == person_id] = INSTANCE_COLORS[
            (person_id - 1) % len(INSTANCE_COLORS)
        ]
    return colours


@torch.no_grad()
def expand_scene_instances(
    encoder: Any, core_labels: Tensor, semantic_visible: Tensor,
    args: Dict[str, Any],
) -> Tuple[List[Dict[str, Tensor]], List[int], Dict[str, Any]]:
    points = encoder.gaussians.means[0].float()
    confidence = encoder.human_masks[0, :, 0].float()
    opacity = encoder.gaussians.opacities[0].reshape(-1).float()
    valid = encoder.infos["valid_point_mask"][0].bool()
    labels = core_labels[0].long()
    quality = (
        valid & semantic_visible[0]
        & (confidence >= args["expanded_human_conf_threshold"])
        & (opacity >= args["expanded_opacity_threshold"])
        & (encoder.infos["view_support"][0] >= args["expanded_min_view_support"])
        & (encoder.infos["pixel_support"][0] >= args["expanded_min_pixel_support"])
    )
    core = labels > 0
    query = torch.where(quality & ~core)[0]
    reference_parts: List[Tensor] = []
    reference_label_parts: List[Tensor] = []
    person_ids = [int(value) for value in torch.unique(labels[core]).tolist()]
    for person_id in person_ids:
        indices = torch.where(labels == person_id)[0]
        if indices.numel() > args["expansion_reference_points"]:
            take = torch.linspace(
                0, indices.numel() - 1, args["expansion_reference_points"],
                device=indices.device,
            ).long()
            indices = indices[take]
        reference_parts.append(indices)
        reference_label_parts.append(torch.full_like(indices, person_id))

    expanded_labels = labels.clone()
    if reference_parts and query.numel() > 0:
        reference = torch.cat(reference_parts)
        reference_labels = torch.cat(reference_label_parts)
        for start in range(0, query.numel(), args["expansion_query_chunk"]):
            part = query[start:start + args["expansion_query_chunk"]]
            distance = torch.cdist(points[part], points[reference])
            nearest_distance, nearest = distance.min(1)
            accepted = nearest_distance <= args["expansion_max_distance"]
            expanded_labels[part[accepted]] = reference_labels[nearest[accepted]]

    selections: List[Dict[str, Tensor]] = []
    retained_labels: List[int] = []
    counts: Dict[str, Any] = {}
    for person_id in person_ids:
        core_indices = torch.where(labels == person_id)[0]
        recovered = torch.where(
            (expanded_labels == person_id) & (labels != person_id)
        )[0]
        indices = torch.cat([core_indices, recovered])
        if indices.numel() < args["min_person_points"]:
            continue
        selections.append({
            "indices": indices,
            "core_mask": torch.cat([
                torch.ones_like(core_indices, dtype=torch.bool),
                torch.zeros_like(recovered, dtype=torch.bool),
            ]),
        })
        retained_labels.append(person_id)
        counts[str(person_id)] = {
            "core": int(core_indices.numel()),
            "recovered": int(recovered.numel()),
            "expanded": int(indices.numel()),
        }
    return selections, retained_labels, {
        "expanded_instance_counts": counts,
        "expanded_total_points": int((expanded_labels > 0).sum()),
    }


@torch.no_grad()
def recover_scene_instances(
    encoder: Any, core_labels: Tensor, embedding: Tensor, semantic_visible: Tensor,
    selections: List[Dict[str, Tensor]], person_labels: List[int], args: Dict[str, Any],
) -> Tuple[List[Dict[str, Tensor]], Dict[str, Any]]:
    """Recover confident identity-consistent neighbors from expanded surfaces.

    Grow at most four bounded steps instead of measuring every point from the
    original sparse core. Existing assignments/core masks are never changed;
    this operation cannot introduce a new person.
    """
    steps = int(args.get("semantic_recovery_steps", 4))
    radius = float(args.get("semantic_recovery_radius", args["expansion_max_distance"]))
    if steps < 0 or radius <= 0:
        raise ValueError("Invalid semantic recovery steps/radius")
    diagnostics = {"enabled": True, "max_steps": steps, "radius": radius,
                   "added_per_round": [], "added_total": 0}
    if not selections:
        return selections, {"semantic_recovery": diagnostics}
    points = encoder.gaussians.means[0].float().cpu().numpy()
    confidence = encoder.human_masks[0, :, 0].float().cpu().numpy()
    opacity = encoder.gaussians.opacities[0].reshape(-1).float().cpu().numpy()
    valid = encoder.infos["valid_point_mask"][0].cpu().numpy().astype(bool)
    support = encoder.infos["view_support"][0].cpu().numpy()
    pixel_support = encoder.infos["pixel_support"][0].cpu().numpy()
    visible = semantic_visible[0].cpu().numpy().astype(bool)
    core = core_labels[0].cpu().numpy()
    labels = np.zeros(len(points), dtype=np.int64)
    for selection, label in zip(selections, person_labels):
        labels[selection["indices"].cpu().numpy()] = label
    initial = labels.copy()
    features = embedding[0].float().cpu().numpy().copy()
    features /= np.linalg.norm(features, axis=1, keepdims=True).clip(1e-8)
    prototypes = np.stack([features[core == label].mean(0) for label in person_labels])
    prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True).clip(1e-8)
    similarity = features @ prototypes.T
    winner = similarity.argmax(1)
    best_score = similarity.max(1)
    second = (np.partition(similarity, -2, axis=1)[:, -2] if len(person_labels) > 1
              else np.full(len(points), -1.0))
    human_threshold = float(args.get("semantic_recovery_human_threshold", .5))
    low_opacity_threshold = float(args.get("semantic_recovery_low_opacity_human_threshold", .9))
    cosine = float(args.get("semantic_recovery_cosine_threshold", .95))
    margin = float(args.get("semantic_recovery_identity_margin", .2))
    quality = (
        valid & visible & np.isfinite(points).all(axis=1)
        & (confidence >= human_threshold) & (support >= 1) & (pixel_support >= 1)
        & (best_score >= cosine) & ((best_score - second) >= margin)
        & ((opacity >= args["expanded_opacity_threshold"]) | (confidence >= low_opacity_threshold))
    )
    for _ in range(steps):
        added = 0
        for index, label in enumerate(person_labels):
            query = np.flatnonzero(quality & (labels == 0) & (winner == index))
            if not len(query):
                continue
            reference = np.flatnonzero(labels == label)
            if not len(reference):
                continue
            distance = cKDTree(points[reference]).query(points[query])[0]
            accepted = query[distance <= radius]
            labels[accepted] = label
            added += len(accepted)
        diagnostics["added_per_round"].append(added)
        if not added:
            break
    diagnostics.update({
        "added_total": int(((labels > 0) & (initial == 0)).sum()),
        "high_confidence": human_threshold, "low_opacity_human_confidence": low_opacity_threshold,
        "embedding_cosine": cosine, "embedding_margin": margin,
        "initial_expanded_total_points": int((initial > 0).sum()),
        "per_person": [
            {"person_label": int(label), "initial_points": int((initial == label).sum()),
             "final_points": int((labels == label).sum()),
             "added_points": int(((labels == label) & (initial == 0)).sum())}
            for label in person_labels
        ],
    })
    recovered_selections = []
    counts = {}
    device = core_labels.device
    for label in person_labels:
        core_index = np.flatnonzero(core == label)
        other_index = np.flatnonzero((labels == label) & (core != label))
        indices = np.r_[core_index, other_index]
        recovered_selections.append({
            "indices": torch.as_tensor(indices, device=device, dtype=torch.long),
            "core_mask": torch.as_tensor(np.r_[np.ones(len(core_index), dtype=bool),
                                                np.zeros(len(other_index), dtype=bool)], device=device),
        })
        counts[str(label)] = {"core": len(core_index), "recovered": len(other_index), "expanded": len(indices)}
    return recovered_selections, {
        "expanded_instance_counts": counts, "expanded_total_points": int((labels > 0).sum()),
        "semantic_recovery": diagnostics,
    }
