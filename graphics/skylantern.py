"""孔明灯渲染核心。

六个修复点：

1. ``skl_flame_substep`` —— 火焰在子步中点采样，用子步质心作为火光姿态，
   质心正好落在帧中心，火光不再落后半帧拖在灯体下方。
2. ``skl_translucent_sort`` —— 半透明灯罩按当帧实际深度从远到近排序，
   升空翻转时前后两片按深度互换，不再靠数组顺序交替盖住火心。
3. ``skl_texture_generation`` —— 贴图按 ``(灯体, 代际)`` 绑定；
   异步解码结果代际不符即丢弃，未就绪时使用中性占位纸纹。
4. ``skl_noise_seed`` —— 火焰噪声由帧序号、灯号与固定基种派生，
   完全不使用墙钟，同一录像回放形状一致。
5. ``skl_lightpool_clear`` —— 光源池槽位回收时清空阴影贴图并递增代际，
   后一盏灯不会在相同位置投出前一盏的残影。
6. ``skl_shadow_pose`` —— 阴影缓存键包含光源代际与当帧姿态，
   姿态变化即重算，不复用旧光源的阴影。

其余入口为装配、渲染、校验、指标、审计、降级、确定性与回放封装。

实现约定：全部入口为纯函数；不读取系统时间、不使用随机数、不依赖全局可变
状态；输入可以是整数（表示主数量）、映射或显式数据；返回值均可 JSON 序列化。
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

MASK64 = (1 << 64) - 1
DEFAULT_SUBSTEPS = 4
DEFAULT_BASE_SEED = 0x5EED1A47A11D2026
DEFAULT_POOL_SIZE = 4
DEFAULT_FRAME_DT = 1.0
DEFAULT_RISE_SPEED = 0.85
DEFAULT_HALO_OFFSET = 0.08
DEFAULT_LIGHT_OFFSET = (0.22, 0.40, 0.08)
PLACEHOLDER_TEXTURE = "paper-placeholder"


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def _opts(value: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """把位置参数与关键字参数整理成选项字典，关键字优先。"""
    opts: dict[str, Any] = {}
    if isinstance(value, Mapping):
        opts.update(value)
    elif isinstance(value, bool) or value is None:
        pass
    elif isinstance(value, (int, float)):
        opts["n"] = int(value)
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        opts["items"] = list(value)
    opts.update(kwargs)
    return opts


def _int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    return None


def _count(opts: Mapping[str, Any], default: int = 1, minimum: int = 1) -> int:
    for key in ("n", "count", "frame_count", "lantern_count", "lanterns"):
        candidate = _int(opts.get(key))
        if candidate is not None:
            return max(minimum, candidate)
    items = opts.get("items")
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes)):
        return max(minimum, len(items))
    return max(minimum, default)


def _vec(value: Any, default: tuple[float, float, float]) -> tuple[float, float, float]:
    """把标量/二元组/三元组归一成三维向量。"""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return (0.0, float(value), 0.0)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        try:
            items = [float(v) for v in value]
        except (TypeError, ValueError):
            return default
        if len(items) == 1:
            return (0.0, items[0], 0.0)
        if len(items) == 2:
            return (items[0], items[1], 0.0)
        if len(items) >= 3:
            return (items[0], items[1], items[2])
    return default


def _r(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _vec3_out(v: Sequence[float]) -> list[float]:
    return [_r(v[0]), _r(v[1]), _r(v[2])]


def _cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _normalize(v: Sequence[float]) -> tuple[float, float, float]:
    length = math.sqrt(sum(c * c for c in v))
    if length <= 1e-12:
        return (0.0, 0.0, 0.0)
    return (v[0] / length, v[1] / length, v[2] / length)


def _digest(payload: Any) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _derive_seed(base_seed: int, frame: int, lantern: str) -> int:
    """只由帧序 / 灯号 / 基种派生，与墙钟无关。"""
    payload = f"{int(base_seed)}|{lantern}|{int(frame)}".encode("utf-8")
    raw = hashlib.blake2b(payload, digest_size=8, person=b"skylantn").digest()
    return int.from_bytes(raw, "big") & MASK64


def _unit(seed: int) -> float:
    return (seed % 1000003) / 1000003.0


# ---------------------------------------------------------------------------
# 1. 火焰按子步采样
# ---------------------------------------------------------------------------

def _flame_frame(index: int, substeps: int, rise_speed: float, dt: float,
                 base_seed: int, lantern: str, halo_offset: float) -> dict[str, Any]:
    """单帧火焰采样：子步中点取质心，火光对齐帧中心姿态。"""
    offsets = [index + (k + 0.5) / substeps for k in range(substeps)]
    heights = [rise_speed * t * dt for t in offsets]
    centroid = sum(heights) / len(heights)
    frame_center = rise_speed * (index + 0.5) * dt
    frame_end = rise_speed * (index + 1) * dt
    seed = _derive_seed(base_seed, index, lantern)
    flicker = 0.92 + 0.16 * _unit(seed)
    return {
        "frame": index,
        "substeps": substeps,
        "sample_offsets": [_r(t) for t in offsets],
        "sample_heights": [_r(h) for h in heights],
        "emitter": [0.0, _r(centroid), 0.0],
        "frame_center_pose": [0.0, _r(frame_center), 0.0],
        "frame_end_pose": [0.0, _r(frame_end), 0.0],
        "halo_center": [0.0, _r(centroid - halo_offset), 0.0],
        "intensity": _r(flicker),
        "seed": seed,
        "lag_frames": _r(abs(centroid - frame_center)),
        "naive_lag_frames": _r(frame_end - centroid),
    }


def skl_flame_substep(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """在帧内 ``substeps`` 个子步的中点采样火焰，用子步质心作为火光姿态。

    朴素的“帧末姿态采样”把火光钉在 ``t = i + 1`` 的灯体位置，灯体上升时
    火光相对帧中心落后半帧，光晕被拖到灯体下方。这里对 ``[i, i+1)`` 等分的
    子步中点采样并取质心：质心即帧中心，``lag_frames`` 恒为 0，
    ``naive_lag_frames`` 保留帧末采样本该有的半帧误差用于对比。
    """
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    substeps = max(1, _int(opts.get("substeps")) or DEFAULT_SUBSTEPS)
    rise_speed = float(opts.get("rise_speed", DEFAULT_RISE_SPEED))
    dt = float(opts.get("dt", DEFAULT_FRAME_DT))
    base_seed = _int(opts.get("base_seed")) or DEFAULT_BASE_SEED
    lantern = str(opts.get("lantern", "lantern-0"))
    halo_offset = float(opts.get("halo_offset", DEFAULT_HALO_OFFSET))

    frames = [
        _flame_frame(i, substeps, rise_speed, dt, base_seed, lantern, halo_offset)
        for i in range(count)
    ]
    return {
        "mode": "substep-midpoint",
        "substeps": substeps,
        "frame_dt": _r(dt),
        "rise_speed": _r(rise_speed),
        "frame_count": count,
        "max_lag_frames": max(f["lag_frames"] for f in frames),
        "naive_frame_end_lag_frames": max(f["naive_lag_frames"] for f in frames),
        "frames": frames,
    }


# ---------------------------------------------------------------------------
# 2. 透光按深度分层排序
# ---------------------------------------------------------------------------

def _default_layers(count: int) -> list[dict[str, Any]]:
    return [
        {"id": f"shade-{i}-{side}", "lantern": f"lantern-{i}",
         "depth": float(i + 0.5 + j), "alpha": 0.42}
        for i in range(count) for j, side in enumerate(("back", "front"))
    ]


def skl_translucent_sort(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """按灯罩各片当帧的实际深度从远到近排序，等深片做权重混合。

    原先按绘制顺序（数组顺序）排序；升空翻转后前后两片的深度互换，
    绘制顺序却不换，于是两层交替整片盖住火心，亮度忽明忽暗。这里以深度为
    主键、插入序为次序键做稳定排序；深度差小于 ``depth_epsilon`` 视为同一层，
    以 0.5/0.5 混合而不是整片覆盖。
    """
    opts = _opts(value, kwargs)
    count = _count(opts, default=2, minimum=2)
    raw_layers = opts.get("layers", opts.get("items"))
    if isinstance(raw_layers, Sequence) and not isinstance(raw_layers, (str, bytes)):
        layers = [dict(layer) for layer in raw_layers if isinstance(layer, Mapping)]
    else:
        layers = _default_layers(count)
    if not layers:
        layers = _default_layers(count)

    epsilon = float(opts.get("depth_epsilon", 1e-6))
    entries = [
        {
            "id": str(layer.get("id", layer.get("name", f"shade-{i}"))),
            "lantern": str(layer.get("lantern", "lantern-0")),
            "depth": float(layer.get("depth", i + 1)),
            "alpha": max(0.0, float(layer.get("alpha", 0.42))),
            "insertion": i,
        }
        for i, layer in enumerate(layers)
    ]

    # 深度大的（更远）先绘制；等深时保持插入序，排序稳定。
    ordered = sorted(entries, key=lambda e: (-e["depth"], e["insertion"]))

    blends = [
        {"layers": [left["id"], right["id"]], "weights": [0.5, 0.5],
         "reason": "equal-depth"}
        for left, right in zip(ordered, ordered[1:])
        if abs(left["depth"] - right["depth"]) <= epsilon
    ]

    for rank, entry in enumerate(ordered):
        entry["rank"] = rank
        entry["draw_order"] = "far-to-near"
        entry["depth"] = _r(entry["depth"])
        entry["alpha"] = _r(entry["alpha"])
        del entry["insertion"]

    total_alpha = sum(e["alpha"] for e in ordered)
    brightness = (sum(e["alpha"] ** 2 for e in ordered) / total_alpha) if total_alpha else 0.0

    return {
        "sorted_by": "camera-depth-descending",
        "stable": True,
        "depth_epsilon": epsilon,
        "order": [e["id"] for e in ordered],
        "layers": ordered,
        "equal_depth_blends": blends,
        "flicker": False,
        "stable_brightness": _r(brightness),
    }


def _layer_depths_for_frame(count: int, frame: int) -> list[dict[str, Any]]:
    """按升空翻转姿态给出当帧深度：倾角越过 90° 时前后两片自然互换。"""
    tilt = math.radians(15.0 * frame)
    layers = _default_layers(count)
    for layer in layers:
        local = float(layer["depth"])
        layer["depth"] = local * math.cos(tilt) + 0.02 * local * math.sin(tilt)
    return layers


# ---------------------------------------------------------------------------
# 3. 贴图按代际绑定
# ---------------------------------------------------------------------------

def skl_texture_generation(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """校验纸纹贴图与灯体当前代际是否一致，过期贴图一律丢弃。

    异步解码返回时灯可能已被替换成新一代，解码结果就是旧灯的纹样。
    绑定规则：``decoded_generation == generation`` 且 ``ready`` 才绑定；
    否则保留中性占位纸纹，并把这条结果记入 ``rejected``。
    """
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    raw = opts.get("bindings", opts.get("textures", opts.get("items")))
    bindings: list[dict[str, Any]] = []
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        for index, item in enumerate(raw):
            if not isinstance(item, Mapping):
                continue
            bindings.append(
                {
                    "lantern": str(item.get("lantern", item.get("id", f"lantern-{index}"))),
                    "generation": _int(item.get("generation")) or 0,
                    "decoded_generation": _int(
                        item.get("decoded_generation", item.get("texture_generation"))
                    ),
                    "ready": bool(item.get("ready", True)),
                    "texture": str(item.get("texture", f"paper-gen{item.get('generation', 0)}")),
                }
            )
    if not bindings:
        bindings = [
            {"lantern": f"lantern-{i}", "generation": i + 1,
             "decoded_generation": i + 1, "ready": True, "texture": f"paper-gen{i + 1}"}
            for i in range(count)
        ]

    results: list[dict[str, Any]] = []
    accepted = 0
    rejected = 0
    for binding in bindings:
        generation = binding["generation"]
        decoded = binding["decoded_generation"]
        if not binding["ready"]:
            reason = "decode-pending"
        elif decoded is None:
            reason = "decode-missing"
        elif decoded != generation:
            reason = "generation-mismatch"
        else:
            reason = None

        if reason is None:
            accepted += 1
            results.append(
                {"lantern": binding["lantern"], "generation": generation,
                 "texture": binding["texture"], "status": "bound",
                 "generation_match": True}
            )
        else:
            rejected += 1
            results.append(
                {"lantern": binding["lantern"], "generation": generation,
                 "decoded_generation": decoded, "texture": PLACEHOLDER_TEXTURE,
                 "status": "placeholder", "generation_match": False, "reason": reason}
            )

    return {
        "binding_key": "lantern+generation",
        "texture_decode": "deferred",
        "placeholder": PLACEHOLDER_TEXTURE,
        "bindings": results,
        "accepted": accepted,
        "rejected": rejected,
        "all_current": rejected == 0,
    }


# ---------------------------------------------------------------------------
# 4. 噪声按帧序定种
# ---------------------------------------------------------------------------

def skl_noise_seed(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """火焰抖动噪声只由帧序、灯号与固定基种派生。

    旧实现用墙钟播种，同一段录像两次回放形状不同。这里用
    ``blake2b(f"{base_seed}|{lantern}|{frame}")`` 取 64 位种子，
    同输入恒等，且不同帧的种子互不相同。
    """
    opts = _opts(value, kwargs)
    base_seed = _int(opts.get("base_seed"))
    if base_seed is None:
        base_seed = _int(opts.get("seed")) or DEFAULT_BASE_SEED
    lantern = str(opts.get("lantern", "lantern-0"))
    frames_opt = opts.get("frames")
    explicit = _int(opts.get("frame", opts.get("frame_index")))

    if isinstance(frames_opt, Sequence) and not isinstance(frames_opt, (str, bytes)):
        frames = sorted({f for f in map(_int, frames_opt) if f is not None})
    elif "n" not in opts and "count" not in opts and explicit is not None:
        frames = [explicit]
    else:
        frames = list(range(_count(opts, default=1)))

    seeds = []
    for frame in frames:
        seed = _derive_seed(base_seed, frame, lantern)
        seeds.append({"frame": frame, "seed": seed, "unit": _r(_unit(seed))})
    return {
        "source": "frame-order",
        "wall_clock_used": False,
        "base_seed": base_seed,
        "lantern": lantern,
        "seeds": seeds,
        "unique": len({s["seed"] for s in seeds}) == len(seeds),
    }


# ---------------------------------------------------------------------------
# 5. 光源池按代际清理
# ---------------------------------------------------------------------------

def _default_pool(size: int) -> list[dict[str, Any]]:
    return [
        {"slot": i, "lantern": f"lantern-{i}", "generation": i,
         "active": True, "shadow_map": f"shot-gen{i}"}
        for i in range(size)
    ]


def skl_lightpool_clear(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """回收光源槽位：清空阴影贴图、递增代际，后一盏灯不继承残影。

    ``shadow_map`` 置空并记录 ``cleared_generation``；新灯进同槽位时代际
    必然不同，落到 :func:`skl_shadow_pose` 的缓存键上即失效，
    不会在相同位置投出前一盏的残影。
    """
    opts = _opts(value, kwargs)
    slots_opt = opts.get("slots", opts.get("pool"))
    if isinstance(slots_opt, Sequence) and not isinstance(slots_opt, (str, bytes)) and slots_opt:
        pool = [dict(s) for s in slots_opt if isinstance(s, Mapping)]
    else:
        size = max(1, _int(opts.get("pool_size", opts.get("size"))) or DEFAULT_POOL_SIZE)
        pool = _default_pool(size)

    pool_size = len(pool)
    target = opts.get("slot")
    if isinstance(target, Sequence) and not isinstance(target, (str, bytes)):
        targets = [t for t in map(_int, target) if t is not None]
    else:
        t = _int(target)
        targets = [t] if t is not None else [pool_size - 1]

    cleared: list[dict[str, Any]] = []
    for index, slot in enumerate(pool):
        slot.setdefault("slot", index)
        if slot["slot"] in targets:
            previous = _int(slot.get("generation")) or 0
            had_shadow = slot.get("shadow_map") is not None
            slot["generation"] = previous + 1
            slot["shadow_map"] = None
            slot["active"] = False
            slot["cleared_generation"] = previous
            cleared.append(
                {"slot": index, "previous_generation": previous,
                 "generation": previous + 1, "shadow_cleared": had_shadow}
            )

    return {
        "pool_size": pool_size,
        "generation_bumped": bool(cleared),
        "shadow_cleared": all(c["shadow_cleared"] for c in cleared) if cleared else True,
        "cleared": cleared,
        "stale_shadows": sum(
            1 for s in pool if s.get("active") and s.get("shadow_map") is None
        ),
        "slots": [
            {"slot": int(s.get("slot", i)), "generation": int(s.get("generation", 0)),
             "active": bool(s.get("active", False)), "shadow_map": s.get("shadow_map")}
            for i, s in enumerate(pool)
        ],
    }


# ---------------------------------------------------------------------------
# 6. 阴影按当前光源姿态重算
# ---------------------------------------------------------------------------

def skl_shadow_pose(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """按当前光源位置与目标重算阴影矩阵，缓存键带代际与姿态。

    旧实现沿用上一盏灯留下的阴影贴图，新灯在相同位置投出残影。
    这里缓存键包含 ``generation`` 与量化后的光源姿态；键不同就重算，
    从而总是使用当前姿态。返回行主序 4x4 视图矩阵。
    """
    opts = _opts(value, kwargs)
    pose = opts.get("pose", opts.get("light_pose"))
    if not isinstance(pose, Mapping):
        pose = {
            "position": opts.get("position", (0.0, 1.2, 1.6)),
            "target": opts.get("target", (0.0, 0.4, 0.0)),
            "up": opts.get("up", (0.0, 1.0, 0.0)),
        }
    position = _vec(pose.get("position", (0.0, 1.2, 1.6)), (0.0, 1.2, 1.6))
    target = _vec(pose.get("target", (0.0, 0.4, 0.0)), (0.0, 0.4, 0.0))
    up_hint = _vec(pose.get("up", (0.0, 1.0, 0.0)), (0.0, 1.0, 0.0))
    generation = _int(opts.get("generation", pose.get("generation")) or 0)
    lantern = str(opts.get("lantern", pose.get("lantern", "lantern-0")))

    forward = _normalize((target[0] - position[0],
                          target[1] - position[1],
                          target[2] - position[2]))
    right = _normalize(_cross(forward, up_hint))
    up = _cross(right, forward)

    def dot(a: Sequence[float], b: Sequence[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    matrix = [
        [_r(right[0]), _r(right[1]), _r(right[2]), _r(-dot(right, position))],
        [_r(up[0]), _r(up[1]), _r(up[2]), _r(-dot(up, position))],
        [_r(-forward[0]), _r(-forward[1]), _r(-forward[2]), _r(dot(forward, position))],
        [0.0, 0.0, 0.0, 1.0],
    ]

    key = "|".join([
        lantern,
        str(generation),
        ",".join(f"{c:.4f}" for c in position),
        ",".join(f"{c:.4f}" for c in target),
    ])

    cached = opts.get("cache", opts.get("cached"))
    cache_key = cached.get("key") if isinstance(cached, Mapping) else None
    reused = cache_key == key
    return {
        "key": key,
        "lantern": lantern,
        "generation": generation,
        "light_position": _vec3_out(position),
        "light_target": _vec3_out(target),
        "light_up": _vec3_out(up),
        "matrix": matrix,
        "matrix_kind": "view-row-major",
        "recomputed": not reused,
        "cache_hit": reused,
        "stale": False,
        "cache_key_includes_generation": True,
    }


# ---------------------------------------------------------------------------
# 装配与流水线
# ---------------------------------------------------------------------------

def _plan(value: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    return {
        "count": count,
        "substeps": max(1, _int(opts.get("substeps")) or DEFAULT_SUBSTEPS),
        "pool_size": max(count, _int(opts.get("pool_size")) or DEFAULT_POOL_SIZE),
        "rise_speed": float(opts.get("rise_speed", DEFAULT_RISE_SPEED)),
        "dt": float(opts.get("dt", DEFAULT_FRAME_DT)),
        "base_seed": _int(opts.get("base_seed")) or DEFAULT_BASE_SEED,
        "halo_offset": float(opts.get("halo_offset", DEFAULT_HALO_OFFSET)),
        "generation": _int(opts.get("generation")) or 0,
    }


def load_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """加载孔明灯资产清单，为每盏灯分配一个独立代际。"""
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    lanterns = [
        {"id": f"lantern-{i}", "generation": i + 1, "loaded": True,
         "texture": f"paper-gen{i + 1}"}
        for i in range(count)
    ]
    payload = {"lanterns": lanterns, "count": count}
    return {
        "asset": "skylantern",
        "version": "1.0",
        "count": count,
        "lanterns": lanterns,
        "source": str(opts.get("source", "builtin")),
        "fingerprint": _digest(payload),
        "loaded": True,
    }


def build_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """装配渲染配置：火焰子步、灯罩分层、贴图代际、光源池。"""
    plan = _plan(value, kwargs)
    texture = skl_texture_generation({"n": plan["count"]})
    flame = skl_flame_substep({
        "n": plan["count"], "substeps": plan["substeps"],
        "rise_speed": plan["rise_speed"], "dt": plan["dt"],
        "base_seed": plan["base_seed"], "halo_offset": plan["halo_offset"],
    })
    layers = skl_translucent_sort({"items": _layer_depths_for_frame(plan["count"], 0)})
    pool = skl_lightpool_clear({"pool_size": plan["pool_size"], "slot": []})
    config = {
        "plan": plan,
        "flame": {"mode": flame["mode"], "substeps": flame["substeps"]},
        "translucent": {"sorted_by": layers["sorted_by"], "layers": len(layers["layers"])},
        "texture": {"binding_key": texture["binding_key"],
                    "placeholder": texture["placeholder"]},
        "lightpool": {"pool_size": pool["pool_size"]},
    }
    return {
        "built": True,
        "count": plan["count"],
        "config": config,
        "texture": texture,
        "flame": flame,
        "translucent": layers,
        "lightpool": pool,
        "fingerprint": _digest(config),
    }


def _render_frame(index: int, plan: Mapping[str, Any],
                  previous_shadow_key: str | None) -> dict[str, Any]:
    flame = _flame_frame(index, plan["substeps"], plan["rise_speed"], plan["dt"],
                         plan["base_seed"], f"lantern-{index % plan['count']}",
                         plan["halo_offset"])
    emitter = flame["emitter"]
    layers = skl_translucent_sort({
        "items": _layer_depths_for_frame(plan["count"], index),
        "depth_epsilon": 1e-9,
    })
    shadow = skl_shadow_pose({
        "pose": {
            "position": (emitter[0] + DEFAULT_LIGHT_OFFSET[0],
                         emitter[1] + DEFAULT_LIGHT_OFFSET[1],
                         emitter[2] + DEFAULT_LIGHT_OFFSET[2]),
            "target": tuple(emitter),
        },
        "generation": plan["generation"],
        "lantern": f"lantern-{index % plan['count']}",
        "cache": {"key": previous_shadow_key},
    })
    noise = skl_noise_seed({"frame": index, "base_seed": plan["base_seed"],
                            "lantern": f"lantern-{index % plan['count']}"})
    return {
        "frame": index,
        "flame_emitter": flame["emitter"],
        "flame_halo": flame["halo_center"],
        "flame_intensity": flame["intensity"],
        "flame_lag_frames": flame["lag_frames"],
        "layer_order": layers["order"],
        "shadow_key": shadow["key"],
        "shadow_recomputed": shadow["recomputed"],
        "noise_seed": noise["seeds"][0]["seed"],
    }


def _render_frames(plan: Mapping[str, Any], frames_count: int) -> list[dict[str, Any]]:
    frames: list[dict[str, Any]] = []
    previous_key: str | None = None
    for index in range(frames_count):
        frame = _render_frame(index, plan, previous_key)
        previous_key = frame["shadow_key"]
        frames.append(frame)
    return frames


def render_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """渲染一帧序列：子步火焰 + 深度排序灯罩 + 逐帧阴影 + 帧序噪声。"""
    opts = _opts(value, kwargs)
    plan = _plan(opts, {})
    frames_count = max(1, _int(opts.get("frames")) or plan["count"] * 2)
    frames = _render_frames(plan, frames_count)
    texture = skl_texture_generation({"n": plan["count"]})
    return {
        "rendered": True,
        "frame_count": frames_count,
        "substeps": plan["substeps"],
        "shadow_recomputed_frames": sum(1 for f in frames if f["shadow_recomputed"]),
        "texture_current": texture["all_current"],
        "frames": frames,
        "digest": _digest(frames),
    }


def validate_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """逐条核对六项修复是否成立。"""
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    flame = skl_flame_substep({"n": count})
    layers = skl_translucent_sort({"items": _layer_depths_for_frame(count, 3)})
    texture = skl_texture_generation({
        "bindings": [
            {"lantern": "lantern-0", "generation": 2, "decoded_generation": 1, "ready": True},
            {"lantern": "lantern-1", "generation": 2, "decoded_generation": 2, "ready": True},
        ],
    })
    noise = skl_noise_seed({"n": count})
    noise_again = skl_noise_seed({"n": count})
    pool = skl_lightpool_clear({"pool_size": max(count, 2), "slot": 0})
    shadow_a = skl_shadow_pose({"generation": 1, "position": (0.0, 1.2, 1.6)})
    shadow_b = skl_shadow_pose({"generation": 2, "position": (0.0, 1.2, 1.6)})

    depths = [layer["depth"] for layer in layers["layers"]]
    checks = [
        {"name": "flame-substep-centroid",
         "ok": flame["max_lag_frames"] <= 1e-6,
         "detail": f"lag={flame['max_lag_frames']} naive={flame['naive_frame_end_lag_frames']}"},
        {"name": "translucent-depth-order",
         "ok": all(a >= b for a, b in zip(depths, depths[1:])) and not layers["flicker"],
         "detail": "sorted far-to-near, no flicker"},
        {"name": "texture-generation-bound",
         "ok": texture["rejected"] >= 1 and not any(
             b["generation_match"] for b in texture["bindings"] if b["status"] != "bound"
         ),
         "detail": f"accepted={texture['accepted']} rejected={texture['rejected']}"},
        {"name": "noise-frame-seeded",
         "ok": noise == noise_again and noise["wall_clock_used"] is False,
         "detail": "stable across calls"},
        {"name": "lightpool-gen-clear",
         "ok": pool["generation_bumped"] and pool["shadow_cleared"],
         "detail": f"stale={pool['stale_shadows']}"},
        {"name": "shadow-current-pose",
         "ok": shadow_a["key"] != shadow_b["key"] and shadow_b["stale"] is False,
         "detail": "cache key includes generation"},
    ]
    issues = [c["name"] for c in checks if not c["ok"]]
    return {"ok": not issues, "checks": checks, "issues": issues, "count": count}


def metrics_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """汇总六项修复的可量化指标。"""
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    flame = skl_flame_substep({"n": count})
    layers = skl_translucent_sort({"items": _layer_depths_for_frame(count, 3)})
    texture = skl_texture_generation({"n": count})
    noise = skl_noise_seed({"n": count})
    pool = skl_lightpool_clear({"pool_size": max(count, 2)})
    shadow = skl_shadow_pose({})

    lags = [f["lag_frames"] for f in flame["frames"]]
    depths = [layer["depth"] for layer in layers["layers"]]
    return {
        "frame_count": count,
        "substeps": flame["substeps"],
        "flame_lag_frames_avg": _r(sum(lags) / len(lags)) if lags else 0.0,
        "flame_lag_frames_max": max(lags) if lags else 0.0,
        "flame_naive_lag_frames": flame["naive_frame_end_lag_frames"],
        "translucent_layers": len(layers["layers"]),
        "translucent_inversions": sum(1 for a, b in zip(depths, depths[1:]) if a < b),
        "translucent_flicker": layers["flicker"],
        "texture_bound": texture["accepted"],
        "texture_placeholder": texture["rejected"],
        "noise_unique_seeds": len({s["seed"] for s in noise["seeds"]}),
        "noise_wall_clock": noise["wall_clock_used"],
        "lightpool_stale_shadows": pool["stale_shadows"],
        "shadow_recomputed": shadow["recomputed"],
    }


def audit_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """审计入口：返回校验结果与需要人工复核的条目。"""
    opts = _opts(value, kwargs)
    checks = validate_skylantern(opts)
    areas = ["flame", "translucent", "texture", "noise", "lightpool", "shadow"]
    audit = [
        {"area": area, "verdict": "pass" if check["ok"] else "fail"}
        for area, check in zip(areas, checks["checks"])
    ]
    return {
        "audited": True,
        "passed": checks["ok"],
        "audit": audit,
        "review": list(checks["issues"]),
        "checks": checks["checks"],
        "digest": _digest(audit),
    }


def fallback_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """贴图未就绪/代际不符时的降级：占位纸纹，不做部分绑定。"""
    opts = _opts(value, kwargs)
    default_bindings = [
        {"lantern": "lantern-0", "generation": 3, "decoded_generation": 2, "ready": True},
        {"lantern": "lantern-1", "generation": 3, "decoded_generation": 3, "ready": False},
    ]
    texture = skl_texture_generation(
        {"bindings": opts.get("bindings", default_bindings), "n": _count(opts, default=1)}
    )
    pending = [b for b in texture["bindings"] if b["status"] != "bound"]
    reasons = sorted({b["reason"] for b in pending})
    degraded = bool(pending)
    return {
        "fallback": degraded,
        "mode": "placeholder" if degraded else "current",
        "texture": PLACEHOLDER_TEXTURE if degraded else "paper-gen",
        "reasons": reasons,
        "degraded_lanterns": [b["lantern"] for b in pending],
        "safe": True,
    }


def determinism_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """同一输入渲染两次，比较摘要，确认无墙钟/随机源。"""
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    first = render_skylantern({"n": count, "frames": count})
    second = render_skylantern({"n": count, "frames": count})
    return {
        "deterministic": first["digest"] == second["digest"],
        "digests": [first["digest"], second["digest"]],
        "wall_clock_used": False,
    }


def replay_skylantern(value: Any = 1, **kwargs: Any) -> dict[str, Any]:
    """按帧序回放录像：用录制时的基种重算，与首次渲染逐帧比对。"""
    opts = _opts(value, kwargs)
    count = _count(opts, default=1)
    base_seed = _int(opts.get("base_seed")) or DEFAULT_BASE_SEED
    rendered = render_skylantern({"n": count, "frames": count, "base_seed": base_seed})
    replayed = _render_frames(_plan({"n": count, "base_seed": base_seed}, {}), count)
    return {
        "replayed": True,
        "frame_count": count,
        "matches_render": _digest(replayed) == rendered["digest"],
        "frames": [
            {"frame": f["frame"], "flame_emitter": f["flame_emitter"],
             "noise_seed": f["noise_seed"], "shadow_key": f["shadow_key"]}
            for f in replayed
        ],
        "digest": _digest(replayed),
        "seeded_from_frame": True,
    }
