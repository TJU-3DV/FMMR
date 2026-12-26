"""Refine 3D human semantics using fine-grained source-view feature sampling."""
import torch
import torch.nn.functional as F
from torch_scatter import scatter_add, scatter_max

from lib.utils.features import extract_dino_features, extract_romp_features, pixel_to_feature_grid


def _sample_pixels(feature, indices, hw, input_size):
    height, width = hw
    grid = pixel_to_feature_grid(
        (indices % width).float()[None], (indices // width).float()[None],
        (height, width), input_size, feature.shape[-2:])
    return F.grid_sample(feature.float(), grid[:, :, None], align_corners=True,
                         padding_mode="zeros").squeeze(0).squeeze(-1).T


@torch.no_grad()
def refine_scene_semantics(pipeline, images, args):
    """Fuse predictions from the source-view observations of each 3D voxel.

    Geometry, learned weights and decoder inputs are unchanged. Each dense
    image feature is paired with bilinearly sampled appearance features at its
    source projection; confidence-weighted fusion returns 3D probabilities and
    identity embeddings rather than independent 2D instances.
    """
    chunk = int(args.get("refinement_chunk_size", 16384))
    if chunk < 1:
        raise ValueError("refinement_chunk_size must be positive")
    captured = []
    hook = pipeline.human.depth_head.register_forward_hook(
        lambda module, inputs, output: captured.append(output[2]))
    try:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            encoder, _ = pipeline.human(
                images.float(), global_step=pipeline.pipeline_step, render_output=False)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("Expected one dense depth-head feature map")
    features = captured.pop()[0]
    views, channels, height, width = features.shape
    if (views, height, width) != (images.shape[1], *images.shape[-2:]):
        raise RuntimeError("Source features must match image pixels")
    settings = pipeline.semantic_args
    romp = extract_romp_features(pipeline.romp, images, settings.romp_input_size,
                                 settings.romp_feature_dim)
    dino = extract_dino_features(pipeline.dino, images, settings.dino_input_size,
                                 settings.dino_feature_dim)
    xyz = encoder.depth_dict["pts_all"][0].float().reshape(-1, 3)
    confidence = encoder.depth_dict["depth_conf"][0].float().reshape(-1)
    if not torch.isfinite(xyz).all() or not torch.isfinite(confidence).all():
        raise RuntimeError("Non-finite source geometry/confidence")
    count = encoder.gaussians.means.shape[1]
    _, inverse = torch.unique((xyz / pipeline.human.cfg.voxel_size).round().int(),
                              dim=0, return_inverse=True)
    if int(inverse.max()) + 1 != count:
        raise RuntimeError("Source voxel indexing disagrees with encoder")
    maximum, _ = scatter_max(confidence, inverse, dim=0, dim_size=count)
    weights = torch.exp(confidence - maximum[inverse])
    weights /= scatter_add(weights, inverse, dim=0, dim_size=count)[inverse].clamp_min(1e-6)
    fused_xyz = scatter_add(xyz * weights[:, None], inverse, dim=0, dim_size=count)
    torch.testing.assert_close(fused_xyz, encoder.gaussians.means[0].float(),
                               atol=1e-5, rtol=1e-4)
    human_sum = torch.zeros((count, 1), device=images.device)
    semantic_sum = head_sum = None
    for view in range(views):
        flat = features[view].permute(1, 2, 0).reshape(-1, channels)
        for start in range(0, height * width, chunk):
            end = min(start + chunk, height * width)
            indices = torch.arange(start, end, device=images.device)
            feat = flat[start:end].float()
            with torch.amp.autocast("cuda", enabled=False):
                _, logits, head = pipeline.human.gaussian_head(feat[None])
                probability = logits[0].float().sigmoid()
                semantic = pipeline.semantic_fusion(
                    feat,
                    _sample_pixels(romp[view:view+1], indices, (height, width), settings.romp_input_size),
                    _sample_pixels(dino[view:view+1], indices, (height, width), settings.dino_input_size))
            if head_sum is None:
                head_sum = torch.zeros((count, head.shape[-1]), device=images.device)
                semantic_sum = torch.zeros((count, semantic.shape[-1]), device=images.device)
            source = slice(view * height * width + start, view * height * width + end)
            index, weight = inverse[source], weights[source, None]
            human_sum.index_add_(0, index, probability * weight)
            semantic_sum.index_add_(0, index, semantic.float() * weight)
            head_sum.index_add_(0, index, head[0].float() * weight)
    encoder.human_masks = human_sum[None]
    encoder.infos["human_logits"] = torch.logit(human_sum.clamp(1e-6, 1-1e-6))[None]
    encoder.infos["inst_embed"] = F.normalize(head_sum, dim=-1)[None]
    embedding = F.normalize(semantic_sum, dim=-1)[None]
    visible = encoder.infos["valid_point_mask"]
    projection = {
        "semantic_refinement": "source_view_reprojection_sampling",
        "voxel_prediction_fusion": "depth_confidence_weighted_average",
    }
    return encoder, embedding, visible, romp, dino, projection
