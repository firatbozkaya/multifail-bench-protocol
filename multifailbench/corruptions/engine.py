"""
MultiFail-Bench v1.0 — Deterministic 40-Profile Corruption Engine
Covers:
  - Group A (R01–R10): 10 RGB Camera Corruptions
  - Group B (T01–T08): 8 Thermal (LWIR) Sensor Artifact Approximations
  - Group C (S01–S08): 8 Sensor Dropout & Cross-Modal Spatial Misalignments
  - Group D (M01–M14): 14 Compound Cross-Modal Sensor Failures
Total Evaluation Conditions: 117 (1 Clean + 2 Binary Dropouts [S01, S02] + 38 Profiles x 3 Severities)
"""

import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import cv2
import numpy as np
import yaml


def get_deterministic_seed(image_id: str, code: str, severity: int) -> int:
    """Computes a reproducible 32-bit unsigned integer seed for any (image_id, profile_code, severity)."""
    payload = f"{image_id}_{code}_{severity}".encode("utf-8")
    return zlib.crc32(payload) & 0xFFFFFFFF


@dataclass
class CorruptionOutput:
    rgb: np.ndarray
    thermal: np.ndarray
    boxes_xyxy: np.ndarray  # Canonical RGB reference frame [N, 4]
    labels: np.ndarray      # Class indices [N]
    rgb_valid_flag: int = 1
    thermal_valid_flag: int = 1
    code: str = "CLEAN"
    severity: int = 0
    seed: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


class MultiFailCorruptionEngine:
    """
    Model-agnostic, deterministic corruption engine for RGB-Thermal object detection.
    """

    def __init__(self, spec_path: Optional[str] = None, sensor_id: str = "virtual_sensor_0", replicate_id: int = 0):
        if isinstance(replicate_id, bool) or not isinstance(replicate_id, int) or replicate_id < 0:
            raise ValueError("replicate_id must be a nonnegative integer")
        self.replicate_id = replicate_id
        self.sensor_id = sensor_id
        if spec_path is None:
            default_path = Path(__file__).resolve().parent.parent.parent / "configs" / "corruption_spec_v1.yaml"
            if not default_path.exists():
                from importlib.metadata import distribution
                dist=distribution("multifailbench")
                candidates=[dist.locate_file(f) for f in dist.files or [] if str(f).endswith("share/multifailbench/configs/corruption_spec_v1.yaml")]
                default_path=next((p for p in candidates if p.is_file()),default_path)
            spec_path = str(default_path)
        with open(spec_path, "r", encoding="utf-8") as f:
            self.spec = yaml.safe_load(f)

        self.profiles: Dict[str, Dict[str, Any]] = {}
        for group_key, group_val in self.spec["groups"].items():
            for code, p_info in group_val["profiles"].items():
                p_copy = dict(p_info)
                p_copy["group"] = group_key
                self.profiles[code] = p_copy

    def get_profile_spec(self, code: str) -> Dict[str, Any]:
        """Returns the YAML specification dictionary for a given profile code (e.g., 'M01', 'R01')."""
        return self.profiles.get(code, {})

    def list_all_conditions(self) -> List[Tuple[str, int]]:
        """Returns all 117 evaluation conditions: [('CLEAN', 0), ('R01', 1), ..., ('M14', 3)]."""
        conditions = [("CLEAN", 0)]
        for code in sorted(self.profiles.keys(), key=lambda x: ({"R": 0, "T": 1, "S": 2, "M": 3}[x[0]], int(x[1:]))):
            prof = self.profiles[code]
            if prof.get("binary_only", False):
                conditions.append((code, 1))
            else:
                for sev in (1, 2, 3):
                    conditions.append((code, sev))
        return conditions

    # =========================================================================
    # GROUP A: RGB CAMERA CORRUPTIONS (R01 - R10)
    # =========================================================================
    @staticmethod
    def rgb_underexposure(img: np.ndarray, rng: np.random.Generator, gamma: float, alpha: float) -> np.ndarray:
        norm = img.astype(np.float32) / 255.0
        out = np.power(norm, gamma) * alpha * 255.0
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_overexposure(img: np.ndarray, rng: np.random.Generator, gamma: float, gain: float, clip_thresh: int) -> np.ndarray:
        norm = img.astype(np.float32) / 255.0
        out = np.power(norm, gamma) * gain * 255.0
        out = np.where(out >= clip_thresh, 255.0, out)
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_gaussian_noise(img: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
        noise = rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_shot_noise(img: np.ndarray, rng: np.random.Generator, scale: float) -> np.ndarray:
        norm = np.clip(img.astype(np.float32) / 255.0, 0.0, 1.0)
        noisy = rng.poisson(norm * scale) / float(scale)
        return np.clip(noisy * 255.0, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_impulse_noise(img: np.ndarray, rng: np.random.Generator, prob: float) -> np.ndarray:
        out = img.copy()
        u = rng.random(size=img.shape[:2])
        salt = u < (prob / 2.0)
        pepper = (u >= (prob / 2.0)) & (u < prob)
        out[salt] = 255
        out[pepper] = 0
        return out

    @staticmethod
    def rgb_defocus_blur(img: np.ndarray, rng: np.random.Generator, radius: int) -> np.ndarray:
        ksize = 2 * radius + 1
        y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
        disk = (x ** 2 + y ** 2 <= radius ** 2).astype(np.float32)
        disk /= disk.sum()
        return cv2.filter2D(img, -1, disk, borderType=cv2.BORDER_REFLECT_101)

    @staticmethod
    def rgb_motion_blur(img: np.ndarray, rng: np.random.Generator, kernel_size: int, angle_deg: float) -> np.ndarray:
        kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
        center = kernel_size // 2
        rad = np.deg2rad(angle_deg)
        dx, dy = np.cos(rad), np.sin(rad)
        for i in range(kernel_size):
            offset = i - center
            x = int(round(center + offset * dx))
            y = int(round(center + offset * dy))
            if 0 <= x < kernel_size and 0 <= y < kernel_size:
                kernel[y, x] = 1.0
        kernel /= max(kernel.sum(), 1e-6)
        return cv2.filter2D(img, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    @staticmethod
    def rgb_fog(img: np.ndarray, rng: np.random.Generator, fog_density: float, atmospheric_light: float) -> np.ndarray:
        h, w = img.shape[:2]
        # Koschmieder vertical depth transmission approximation + spatially smooth turbulence
        y_grad = np.linspace(0.25, 1.0, h, dtype=np.float32)[:, None]
        low_res = rng.uniform(0.75, 1.0, size=(max(4, h // 32), max(4, w // 32))).astype(np.float32)
        turbulence = cv2.resize(low_res, (w, h), interpolation=cv2.INTER_CUBIC)
        transmission = np.clip(1.0 - fog_density * y_grad * turbulence, 0.12, 1.0)[..., None]
        out = img.astype(np.float32) * transmission + atmospheric_light * (1.0 - transmission)
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_rain(img: np.ndarray, rng: np.random.Generator, num_streaks: int, length: int, alpha: float, darken: float) -> np.ndarray:
        h, w = img.shape[:2]
        rain_layer = np.zeros((h, w), dtype=np.float32)
        xs = rng.integers(0, w, size=num_streaks)
        ys = rng.integers(0, h, size=num_streaks)
        dx = int(round(length * 0.18))
        for x0, y0 in zip(xs, ys):
            x1 = min(w - 1, max(0, x0 + dx))
            y1 = min(h - 1, y0 + length)
            cv2.line(rain_layer, (int(x0), int(y0)), (int(x1), int(y1)), 220.0, 1, lineType=cv2.LINE_AA)
        rain_layer = cv2.GaussianBlur(rain_layer, (3, 3), 0.8)
        base = img.astype(np.float32) * darken
        out = base + alpha * rain_layer[..., None]
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def rgb_jpeg_compression(img: np.ndarray, rng: np.random.Generator, quality: int) -> np.ndarray:
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
        ok, enc = cv2.imencode(".jpg", img, encode_param)
        if not ok:
            return img.copy()
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        return dec if dec is not None else img.copy()

    # =========================================================================
    # GROUP B: THERMAL SENSOR CORRUPTIONS (T01 - T08)
    # =========================================================================
    @staticmethod
    def thermal_contrast_compression(img: np.ndarray, rng: np.random.Generator, alpha: float, center: float) -> np.ndarray:
        out = center + alpha * (img.astype(np.float32) - center)
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def thermal_gaussian_noise(img: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
        # Microbolometer thermal noise is monochromatic across the single-channel FPA
        h, w = img.shape[:2]
        noise_2d = rng.normal(0.0, sigma, size=(h, w)).astype(np.float32)
        if img.ndim == 3:
            noise_2d = noise_2d[..., None]
        return np.clip(img.astype(np.float32) + noise_2d, 0, 255).astype(np.uint8)

    @staticmethod
    def thermal_fpn(img: np.ndarray, rng: np.random.Generator, gain_std: float, offset_std: float) -> np.ndarray:
        h, w = img.shape[:2]
        gain = (1.0 + rng.normal(0.0, gain_std, size=(h, w))).astype(np.float32)
        offset = rng.normal(0.0, offset_std, size=(h, w)).astype(np.float32)
        if img.ndim == 3:
            gain = gain[..., None]
            offset = offset[..., None]
        out = img.astype(np.float32) * gain + offset
        return np.clip(out, 0, 255).astype(np.uint8)

    @staticmethod
    def thermal_striping(img: np.ndarray, rng: np.random.Generator, col_std: float, row_std: float, periodic_amp: float) -> np.ndarray:
        h, w = img.shape[:2]
        col_bias = rng.normal(0.0, col_std, size=(1, w)).astype(np.float32)
        row_bias = rng.normal(0.0, row_std, size=(h, 1)).astype(np.float32)
        freq = rng.uniform(0.08, 0.22)
        phase = rng.uniform(0, 2 * np.pi)
        periodic = (periodic_amp * np.sin(2 * np.pi * freq * np.arange(w, dtype=np.float32) + phase))[None, :]
        stripe_2d = col_bias + row_bias + periodic
        if img.ndim == 3:
            stripe_2d = stripe_2d[..., None]
        return np.clip(img.astype(np.float32) + stripe_2d, 0, 255).astype(np.uint8)

    @staticmethod
    def _apply_pixel_defects(img: np.ndarray, rng: np.random.Generator, isolated_prob: float, num_clusters: int, cluster_size: int, stuck_val: int) -> np.ndarray:
        out = img.copy()
        h, w = out.shape[:2]
        mask = rng.random(size=(h, w)) < isolated_prob
        for _ in range(num_clusters):
            cy = int(rng.integers(0, h))
            cx = int(rng.integers(0, w))
            r = cluster_size // 2
            y0, y1 = max(0, cy - r), min(h, cy + r + 1)
            x0, x1 = max(0, cx - r), min(w, cx + r + 1)
            mask[y0:y1, x0:x1] = True
        out[mask] = stuck_val
        return out

    @classmethod
    def thermal_dead_pixels(cls, img: np.ndarray, rng: np.random.Generator, isolated_prob: float, num_clusters: int, cluster_size: int) -> np.ndarray:
        return cls._apply_pixel_defects(img, rng, isolated_prob, num_clusters, cluster_size, stuck_val=0)

    @classmethod
    def thermal_hot_pixels(cls, img: np.ndarray, rng: np.random.Generator, isolated_prob: float, num_clusters: int, cluster_size: int) -> np.ndarray:
        return cls._apply_pixel_defects(img, rng, isolated_prob, num_clusters, cluster_size, stuck_val=255)

    @staticmethod
    def thermal_clipping(img: np.ndarray, rng: np.random.Generator, low_pct: float, high_pct: float) -> np.ndarray:
        f = img.astype(np.float32)
        lo = float(np.percentile(f, low_pct))
        hi = float(np.percentile(f, high_pct))
        if hi <= lo + 1.0:
            return img.copy()
        clipped = np.clip(f, lo, hi)
        rescaled = (clipped - lo) / (hi - lo) * 255.0
        return np.clip(rescaled, 0, 255).astype(np.uint8)

    @staticmethod
    def thermal_blur(img: np.ndarray, rng: np.random.Generator, sigma: float, kernel_size: int) -> np.ndarray:
        k = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        return cv2.GaussianBlur(img, (k, k), sigmaX=sigma, sigmaY=sigma)

    # =========================================================================
    # GROUP C: SENSOR DROPOUT & SPATIAL MISALIGNMENT (S01 - S08)
    # =========================================================================
    @staticmethod
    def sensor_complete_dropout(img: np.ndarray, fill_value: int = 0) -> np.ndarray:
        return np.full_like(img, fill_value, dtype=np.uint8)

    @staticmethod
    def sensor_partial_dropout(img: np.ndarray, rng: np.random.Generator, area_ratio: float, num_blocks: int) -> Tuple[np.ndarray, float]:
        out = img.copy()
        h, w = out.shape[:2]
        total_pixels = h * w
        per_block_area = (total_pixels * area_ratio) / max(1, num_blocks)
        mask = np.zeros((h, w), dtype=bool)
        for _ in range(num_blocks):
            aspect = rng.uniform(0.5, 2.0)
            bh = max(4, int(round(np.sqrt(per_block_area * aspect))))
            bw = max(4, int(round(np.sqrt(per_block_area / aspect))))
            y0 = int(rng.integers(0, max(1, h - bh + 1)))
            x0 = int(rng.integers(0, max(1, w - bw + 1)))
            out[y0:y0 + bh, x0:x0 + bw] = 0
            mask[y0:y0 + bh, x0:x0 + bw] = True
        actual_dropped_ratio = float(mask.mean())
        return out, actual_dropped_ratio

    @staticmethod
    def sensor_spatial_translation(img: np.ndarray, rng: np.random.Generator, shift_pct_x: float, shift_pct_y: float) -> Tuple[np.ndarray, Dict[str, float]]:
        h, w = img.shape[:2]
        sign_x = 1.0 if rng.random() < 0.5 else -1.0
        sign_y = 1.0 if rng.random() < 0.5 else -1.0
        dx = round(w * shift_pct_x * sign_x)
        dy = round(h * shift_pct_y * sign_y)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid_ratio = max(0.0, (w - abs(dx)) * (h - abs(dy)) / float(w * h))
        return warped, {"dx_px": float(dx), "dy_px": float(dy), "valid_fov_ratio": float(valid_ratio)}

    @staticmethod
    def sensor_spatial_rotation(img: np.ndarray, rng: np.random.Generator, angle_deg: float) -> Tuple[np.ndarray, Dict[str, float]]:
        h, w = img.shape[:2]
        sign = 1.0 if rng.random() < 0.5 else -1.0
        theta = angle_deg * sign
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), theta, 1.0)
        warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        mask = cv2.warpAffine(np.ones((h, w), dtype=np.uint8) * 255, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        return warped, {"angle_deg": float(theta), "valid_fov_ratio": float((mask > 0).mean())}

    @staticmethod
    def sensor_scale_mismatch(img: np.ndarray, rng: np.random.Generator, scale_factor: float) -> Tuple[np.ndarray, Dict[str, float]]:
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale_factor)
        warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return warped, {"scale_factor": float(scale_factor), "valid_fov_ratio": float(min(1.0, scale_factor ** 2))}

    @staticmethod
    def sensor_fov_mismatch(img: np.ndarray, rng: np.random.Generator, margin_pct: float) -> Tuple[np.ndarray, Dict[str, float]]:
        out = img.copy()
        h, w = out.shape[:2]
        my = int(round(h * margin_pct))
        mx = int(round(w * margin_pct))
        if my > 0:
            out[:my, :] = 0
            out[h - my:, :] = 0
        if mx > 0:
            out[:, :mx] = 0
            out[:, w - mx:] = 0
        valid_ratio = max(0.0, (h - 2 * my) * (w - 2 * mx) / float(h * w))
        return out, {"margin_pct": float(margin_pct), "valid_fov_ratio": float(valid_ratio)}

    # =========================================================================
    # CORE EXECUTION ENGINE
    # =========================================================================
    def _apply_single_profile(
        self,
        rgb: np.ndarray,
        thermal: np.ndarray,
        code: str,
        severity: int,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray, int, int, Dict[str, Any]]:
        prof = self.profiles[code]
        eff_sev = 1 if prof.get("binary_only", False) else severity
        params = prof["severities"][eff_sev]
        op = prof["operator"]
        rgb_valid, th_valid = 1, 1
        meta: Dict[str, Any] = {"applied_ops": [(code, eff_sev, params)]}

        # Group A
        if op == "rgb_underexposure":
            rgb = self.rgb_underexposure(rgb, rng, **params)
        elif op == "rgb_overexposure":
            rgb = self.rgb_overexposure(rgb, rng, **params)
        elif op == "rgb_gaussian_noise":
            rgb = self.rgb_gaussian_noise(rgb, rng, **params)
        elif op == "rgb_shot_noise":
            rgb = self.rgb_shot_noise(rgb, rng, **params)
        elif op == "rgb_impulse_noise":
            rgb = self.rgb_impulse_noise(rgb, rng, **params)
        elif op == "rgb_defocus_blur":
            rgb = self.rgb_defocus_blur(rgb, rng, **params)
        elif op == "rgb_motion_blur":
            rgb = self.rgb_motion_blur(rgb, rng, **params)
        elif op == "rgb_fog":
            rgb = self.rgb_fog(rgb, rng, **params)
        elif op == "rgb_rain":
            rgb = self.rgb_rain(rgb, rng, **params)
        elif op == "rgb_jpeg_compression":
            rgb = self.rgb_jpeg_compression(rgb, rng, **params)

        # Group B
        elif op == "thermal_contrast_compression":
            thermal = self.thermal_contrast_compression(thermal, rng, **params)
        elif op == "thermal_gaussian_noise":
            thermal = self.thermal_gaussian_noise(thermal, rng, **params)
        elif op == "thermal_fpn":
            thermal = self.thermal_fpn(thermal, rng, **params)
        elif op == "thermal_striping":
            thermal = self.thermal_striping(thermal, rng, **params)
        elif op == "thermal_dead_pixels":
            thermal = self.thermal_dead_pixels(thermal, rng, **params)
        elif op == "thermal_hot_pixels":
            thermal = self.thermal_hot_pixels(thermal, rng, **params)
        elif op == "thermal_clipping":
            thermal = self.thermal_clipping(thermal, rng, **params)
        elif op == "thermal_blur":
            thermal = self.thermal_blur(thermal, rng, **params)

        # Group C
        elif op == "sensor_complete_rgb_dropout":
            rgb = self.sensor_complete_dropout(rgb, fill_value=params.get("fill_value", 0))
            rgb_valid = int(params.get("rgb_valid_flag", 0))
        elif op == "sensor_complete_thermal_dropout":
            thermal = self.sensor_complete_dropout(thermal, fill_value=params.get("fill_value", 0))
            th_valid = int(params.get("thermal_valid_flag", 0))
        elif op == "sensor_partial_rgb_dropout":
            rgb, dropped = self.sensor_partial_dropout(rgb, rng, **params)
            meta["rgb_dropped_area_ratio"] = dropped
        elif op == "sensor_partial_thermal_dropout":
            thermal, dropped = self.sensor_partial_dropout(thermal, rng, **params)
            meta["thermal_dropped_area_ratio"] = dropped
        elif op == "sensor_spatial_translation":
            thermal, align_meta = self.sensor_spatial_translation(thermal, rng, **params)
            meta.update(align_meta)
        elif op == "sensor_spatial_rotation":
            thermal, align_meta = self.sensor_spatial_rotation(thermal, rng, **params)
            meta.update(align_meta)
        elif op == "sensor_scale_mismatch":
            thermal, align_meta = self.sensor_scale_mismatch(thermal, rng, **params)
            meta.update(align_meta)
        elif op == "sensor_fov_mismatch":
            thermal, align_meta = self.sensor_fov_mismatch(thermal, rng, **params)
            meta.update(align_meta)
        else:
            raise ValueError(f"Unknown operator: {op}")

        return rgb, thermal, rgb_valid, th_valid, meta

    def apply(
        self,
        rgb: np.ndarray,
        thermal: np.ndarray,
        code: str = "CLEAN",
        severity: int = 1,
        image_id: str = "00000",
        boxes_xyxy: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
    ) -> CorruptionOutput:
        """
        Applies any of the 40 corruption profiles (or 'CLEAN') deterministically.
        Boxes and labels remain in the canonical RGB coordinate frame.
        """
        rgb_out = rgb.copy()
        th_out = thermal.copy()
        b_out = np.zeros((0, 4), dtype=np.float32) if boxes_xyxy is None else boxes_xyxy.copy()
        l_out = np.zeros((0,), dtype=np.int64) if labels is None else labels.copy()

        if code == "CLEAN" or severity == 0:
            return CorruptionOutput(
                rgb=rgb_out,
                thermal=th_out,
                boxes_xyxy=b_out,
                labels=l_out,
                rgb_valid_flag=1,
                thermal_valid_flag=1,
                code="CLEAN",
                severity=0,
                seed=0,
                metadata={"condition": "CLEAN"},
            )

        if code not in self.profiles:
            raise KeyError(f"Unknown corruption profile code: {code}")

        prof = self.profiles[code]
        eff_sev = 1 if prof.get("binary_only", False) else int(severity)
        if eff_sev not in (1, 2, 3):
            raise ValueError(f"Severity must be 1, 2, or 3 (got {severity})")

        def profile_seed(component, level):
            identity = f"{self.sensor_id}:{thermal.shape}" if component in ("T03", "T04", "T05", "T06") else image_id
            if self.replicate_id:
                identity = f"replicate:{self.replicate_id}:{identity}"
            return get_deterministic_seed(identity, component, level)
        master_seed = profile_seed(code, eff_sev)

        if "components" in prof:
            # Group D — Compound Failure: compose sub-profiles deterministically
            rgb_valid_total, th_valid_total = 1, 1
            combined_meta: Dict[str, Any] = {"components": prof["components"], "sub_ops": []}
            for sub_code in prof["components"]:
                sub_seed = profile_seed(sub_code, 1 if self.profiles[sub_code].get("binary_only", False) else eff_sev)
                sub_rng = np.random.default_rng(sub_seed)
                rgb_out, th_out, rv, tv, sub_m = self._apply_single_profile(
                    rgb_out, th_out, sub_code, eff_sev, sub_rng
                )
                rgb_valid_total = min(rgb_valid_total, rv)
                th_valid_total = min(th_valid_total, tv)
                combined_meta["sub_ops"].append(sub_m)
            return CorruptionOutput(
                rgb=rgb_out,
                thermal=th_out,
                boxes_xyxy=b_out,
                labels=l_out,
                rgb_valid_flag=rgb_valid_total,
                thermal_valid_flag=th_valid_total,
                code=code,
                severity=eff_sev,
                seed=master_seed,
                metadata=combined_meta,
            )
        else:
            rng = np.random.default_rng(master_seed)
            rgb_out, th_out, rv, tv, meta = self._apply_single_profile(
                rgb_out, th_out, code, eff_sev, rng
            )
            return CorruptionOutput(
                rgb=rgb_out,
                thermal=th_out,
                boxes_xyxy=b_out,
                labels=l_out,
                rgb_valid_flag=rv,
                thermal_valid_flag=tv,
                code=code,
                severity=eff_sev,
                seed=master_seed,
                metadata=meta,
            )
