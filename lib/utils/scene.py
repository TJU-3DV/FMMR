"""White-background overview from pixel-aligned surface Gaussians."""
import cv2
import numpy as np
import torch
from gsplat import rasterization
from scipy.spatial.transform import Rotation

from .io import _render_smpl_meshes


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-10)


def _surface(points, rgb, confidence, human, keep, height):
    """Fit a thin, oriented footprint to each continuous depth sample."""
    dy, dx = np.gradient(points, axis=(0, 1))
    lx = np.linalg.norm(dx, axis=-1)
    ly = np.linalg.norm(dy, axis=-1)
    normal = np.cross(dx, dy)
    valid = np.isfinite(points).all(-1) & np.isfinite(lx + ly + confidence)
    if not valid.any():
        return None
    limit = 5 * np.median(np.concatenate([lx[valid], ly[valid]]))
    valid &= (lx < limit) & (ly < limit) & (np.minimum(lx, ly) > 1e-7)
    valid &= np.linalg.norm(normal, axis=-1) > 1e-10
    if human is not None:
        valid &= cv2.dilate(human.astype(np.uint8), np.ones((3, 3), np.uint8)) == 0
    valid &= keep
    if not valid.any():
        return None

    x, z = _unit(dx[valid]), _unit(normal[valid])
    frame = np.stack([x, np.cross(z, x), z], axis=-1)
    quat = Rotation.from_matrix(frame).as_quat()[:, [3, 0, 1, 2]]
    a, b = lx[valid], ly[valid]
    scales = np.stack([0.65 * a, 0.65 * b, 0.06 * np.minimum(a, b)], axis=-1)
    low, high = np.quantile(confidence[np.isfinite(confidence)], [0.05, 0.95])
    alpha = 0.35 + 0.6 * np.sqrt(np.clip((confidence[valid] - low) / max(high - low, 1e-6), 0, 1))
    return points[valid], quat, scales.clip(1e-7, 0.02 * height), alpha, rgb[valid]


def _camera(joints, meshes, width, height):
    # SMPL head and toes define the vertical even for a tilted first camera.
    feet = joints[:, [10, 11]].mean(1)
    axes = joints[:, 15] - feet
    size = max(float(np.median(np.linalg.norm(axes, axis=1))), 1e-6)
    up = _unit(axes.mean(0))
    if np.linalg.norm(up) < 0.9:
        up = np.array([0., -1., 0.])
    origin = joints[:, 0].mean(0)
    x = _unit(np.cross(up, [0, 0, 1] if abs(up[2]) < 0.95 else [1, 0, 0]))
    azimuth, elevation = np.deg2rad([-40, 39])
    right = x * np.cos(azimuth) + np.cross(up, x) * np.sin(azimuth)
    back = np.cross(right, up) * np.cos(elevation) + up * np.sin(elevation)
    rotation = np.stack([right, np.cross(right, back), -back])
    local = (meshes.reshape(-1, 3) - origin) @ rotation.T
    distance = 14 * size + np.max(np.abs(local[:, 2]))
    projected = local[:, :2] / (distance + local[:, 2:])
    center = (projected.max(0) + projected.min(0)) / 2
    span = np.maximum(np.ptp(projected, axis=0), 1e-8)
    focal = min(width * distance / (4.23 * size), 0.82 * min([width, height] / span))
    cx, cy = np.array([width, height]) / 2 - focal * center
    intrinsic = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])
    view = np.eye(4)
    view[:3, :3] = rotation
    view[:3, 3] = -rotation @ (origin + distance * back)
    return view, intrinsic, up, np.median(feet @ up), size


@torch.no_grad()
def save_scene_preview(path, images, depth, masks, joints, meshes, faces):
    width, height = 1600, 992
    view, intrinsic, up, floor, size = _camera(joints.float().cpu().numpy(), meshes, width, height)
    surfaces = []
    for i, image in enumerate(images):
        points = depth["pts_all"][0, i].float().cpu().numpy()
        conf = depth["depth_conf"][0, i].float().cpu().numpy().reshape(points.shape[:2])
        rgb = image.float().permute(1, 2, 0).cpu().numpy()
        level = (points @ up - floor) / size
        keep = (level > -0.30) & (level < 1.15)
        surface = _surface(points, rgb, conf, None if masks is None else masks[i], keep, size)
        if surface is not None:
            surfaces.append(surface)

    def gpu(array):
        return torch.as_tensor(array, dtype=torch.float32, device=images.device).contiguous()

    canvas = np.full((height, width, 3), 255, np.uint8)
    if surfaces:
        params = [gpu(np.concatenate(values)) for values in zip(*surfaces)]
        rendered, _, _ = rasterization(
            *params, gpu(view)[None], gpu(intrinsic)[None], width, height,
            packed=True, near_plane=0.01 * size, backgrounds=gpu(np.ones((1, 3))),
        )
        canvas = rendered[0].clamp(0, 1).mul(255).round().byte().cpu().numpy()
    pixels, mask = _render_smpl_meshes(meshes, faces, np.linalg.inv(view), intrinsic, (height, width))
    canvas[mask] = pixels[mask]
    if not cv2.imwrite(str(path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")
