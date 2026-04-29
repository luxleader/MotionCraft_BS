import os
import numpy as np
import torch
import torch.nn.functional as F
import PIL.Image as Image

from .base_flow import BaseFlow


# ============================================================
# 1. 默认输入文件路径
# ============================================================

DEFAULT_IMAGE_PATH = "/home/yangdonglin/MotionCraft_original/MotionCraft-main/src/flowsrepo/data/water/water_scene.png"
DEFAULT_WATER_MASK_PATH = "/home/yangdonglin/MotionCraft_original/MotionCraft-main/src/flowsrepo/data/water/water_2.png"
DEFAULT_REGION_MASK_PATH = "/home/yangdonglin/MotionCraft_original/MotionCraft-main/src/flowsrepo/data/water/water_region_0.png"
DEFAULT_SOLID_MASK_PATH = "/home/yangdonglin/MotionCraft/src/flowsrepo/data/water/solid_mask.png"


# ============================================================
# 2. 用户可调参数区
# 以后主要改这里即可
# ============================================================

USER_FLOOD_CONTROL = {
    # --------------------------------------------------------
    # A. 洪水起始边界条件
    # --------------------------------------------------------
    # breach_xy: 决口位置，坐标格式为 (x, y)
    # 注意：这里的坐标是 N x N 尺度，不是原图 512 x 512 尺度。
    #
    # 图像坐标：
    # x 向右为正，y 向下为正。
    #
    # 例子：
    #   河道上方外溢：breach_xy=(72, 32)
    #   河道中部外溢：breach_xy=(58, 72)
    #   河道下方外溢：breach_xy=(45, 95)
    "breach_xy": (58, 72),

    # breach_radius: 决口半径 / 漫溢口宽度
    # 推荐范围：4 ~ 20
    #   4~6   : 小破口，点状渗漏
    #   8~12  : 中等决口，较自然
    #   14~20 : 大范围漫堤
    "breach_radius": 8.0,

    # --------------------------------------------------------
    # B. 洪水动力学控制
    # --------------------------------------------------------
    # inflow_rate: 入流强度 / 水量大小
    # 推荐范围：0.2 ~ 1.0
    #
    # 本版本中：
    #   1. 控制洪水覆盖强度
    #   2. 控制横向扩散宽度
    #   3. 轻微影响前沿推进距离
    #
    #   0.2~0.4 : 水量较小，范围较窄
    #   0.5~0.8 : 中等洪水，推荐
    #   0.9~1.0 : 强洪水，水面更宽，范围更完整
    "inflow_rate": 0.75,

    # spread_rate: 传播速率 / 蔓延速度
    # 推荐范围：0.3 ~ 1.1
    #   0.3~0.5 : 推进较慢
    #   0.6~0.8 : 自然扩散，推荐
    #   0.9~1.1 : 快速扩张
    "spread_rate": 1.3,

    # --------------------------------------------------------
    # C. 淹没判定与显示强度
    # --------------------------------------------------------
    # water_threshold: 淹没判定阈值
    # 推荐范围：0.02 ~ 0.15
    #   越小：浅水也会被判定为淹没，淹没范围更大
    #   越大：只有覆盖强度较高的位置才显示为淹没，范围更小
    "water_threshold": 0.02,

    # terrain_strength: 本方向前沿版本中保留接口，但不再参与传播计算。
    # 保留它是为了兼容原来的调用方式。
    "terrain_strength": 0.75,

    # --------------------------------------------------------
    # D. 方向引导控制
    # --------------------------------------------------------
    # flow_dir_xy: 主扩散方向向量
    # 图像坐标中：x 向右为正，y 向下为正。
    #
    #   (1.0, 1.0)    : 向右下扩散
    #   (-1.0, 1.0)   : 向左下扩散
    #   (1.0, 0.0)    : 向右扩散
    #   (0.0, 1.0)    : 向下扩散
    #   (0.0, -1.0)   : 向上扩散
    #   (1.0, -1.0)   : 向右上扩散
    #   (-1.0, -1.0)  : 向左上扩散
    "flow_dir_xy": (1.0, 0.3),

    # direction_strength: 主方向引导强度
    # 推荐范围：0.0 ~ 1.2
    #   0.0 : 不额外增强方向运动
    #   0.4~0.8 : 推荐，方向可控但不过度
    #   >1.0 : 方向性很强，可能不自然
    "direction_strength": 0.75,
}


# ============================================================
# 3. 内部稳定性参数区
# 通常不建议频繁改
# ============================================================

INTERNAL_STABILITY_CONFIG = {
    # deep_water_threshold: 深水阈值
    "deep_water_threshold": 0.28,

    # eta_band: 视觉过渡带宽度
    # 越小边界越明显，越大边界越柔和。
    "eta_band": 0.14,

    # front_width: 洪水前沿宽度
    "front_width": 4,

    # wet_width: 湿润过渡带宽度
    "wet_width": 10,

    # max_disp_px: 每帧最大位移
    # 太大容易导致背景扭曲。
    "max_disp_px": 2.4,

    # front_motion_gain: 洪水前沿运动强度
    "front_motion_gain": 2.0,

    # inner_motion_gain: 已淹没区域内部运动强度
    "inner_motion_gain": 0.30,

    # downhill_strength: 保留接口，不参与传播计算
    "downhill_strength": 1.6,

    # background_freeze: 是否冻结背景
    # 建议保持 True，防止农田、道路、树林被不必要重绘。
    "background_freeze": True,

    # noise_strength: 水面不规则扰动强度
    "noise_strength": 0.10,

    # noise_smooth: 噪声平滑范围
    "noise_smooth": 9,

    # seed: 随机种子
    "seed": 1234,

    # region_blur: 可淹没区域边界平滑
    # 为了减少硬接缝，这里建议比原来稍大。
    "region_blur": 5,

    # solid_damping: 固体区域运动抑制
    "solid_damping": 1.0,

    # direction_back_buffer: 决口反方向允许保留的缓冲距离
    # 如果你想更严格限制反方向蔓延，可以设为 0~2。
    "direction_back_buffer": 3.0,

    # lateral_width_gain: 横向扩散宽度增益
    "lateral_width_gain": 2.2,

    # ========================================================
    # 新增：河道边缘融合参数
    # 这几个参数专门用于消除“原水域与新增洪水之间的绿色过渡带”
    # ========================================================

    # river_edge_width: 原水域外侧允许轻微重绘的边缘宽度
    # 越大，河岸与新洪水融合越充分，但过大可能影响原河道边界。
    # 推荐范围：3 ~ 10
    "river_edge_width": 6,

    # river_edge_inner: 原水域内侧轻微重绘宽度
    # 允许原水域边缘也参与一点重绘，使新旧水面颜色更统一。
    # 推荐范围：1 ~ 4
    "river_edge_inner": 2,

    # river_edge_eta: 河岸过渡带重绘强度
    # 越大，绿色接缝越少；过大可能改变原河道。
    # 推荐范围：0.20 ~ 0.80
    "river_edge_eta": 0.50,

    # river_edge_near_flood_width: 只在靠近新增洪水的河道边缘启用融合
    # 避免整条河道边缘都被重绘。
    # 推荐范围：6 ~ 20
    "river_edge_near_flood_width": 12,
}


# ============================================================
# 4. 参数范围限制
# 防止用户输入过大导致画面崩坏
# ============================================================

PARAM_RANGES = {
    "breach_radius": (2.0, 24.0),
    "inflow_rate": (0.05, 1.20),
    "spread_rate": (0.10, 1.30),
    "water_threshold": (0.02, 0.20),
    "terrain_strength": (0.20, 1.80),
    "direction_strength": (0.00, 1.50),
    "deep_water_threshold": (0.10, 0.60),
    "eta_band": (0.06, 0.35),
    "front_width": (1, 10),
    "wet_width": (2, 18),
    "max_disp_px": (0.5, 4.0),
    "front_motion_gain": (0.2, 3.0),
    "inner_motion_gain": (0.0, 0.8),
    "downhill_strength": (0.2, 3.5),
    "noise_strength": (0.0, 0.30),
    "noise_smooth": (3, 21),
    "region_blur": (1, 11),
    "solid_damping": (0.0, 1.0),
    "direction_back_buffer": (0.0, 20.0),
    "lateral_width_gain": (0.5, 6.0),

    # 新增河岸融合参数
    "river_edge_width": (1, 14),
    "river_edge_inner": (0, 6),
    "river_edge_eta": (0.0, 1.0),
    "river_edge_near_flood_width": (2, 28),
}


def _clamp_param(name, value):
    if name not in PARAM_RANGES:
        return value

    lo, hi = PARAM_RANGES[name]

    if isinstance(value, int):
        return int(max(lo, min(hi, value)))

    return float(max(lo, min(hi, float(value))))


def _load_mask_png(path: str, N: int):
    m = Image.open(path).convert("L").resize((N, N))
    m = torch.from_numpy(np.array(m)).float() / 255.0
    return (m > 0.5).float()[None, None, ...]


def _load_rgb_tensor(path: str, N: int):
    img = Image.open(path).convert("RGB").resize((N, N))
    arr = torch.from_numpy(np.array(img)).float() / 255.0
    return arr.permute(2, 0, 1)[None, ...]


def _dilate(x: torch.Tensor, r: int):
    if r <= 0:
        return x
    k = 2 * r + 1
    return F.max_pool2d(x, kernel_size=k, stride=1, padding=r)


def _erode(x: torch.Tensor, r: int):
    if r <= 0:
        return x
    return 1.0 - _dilate(1.0 - x, r)


def _blur(x: torch.Tensor, k: int = 5, iters: int = 1):
    if k <= 1:
        return x

    if k % 2 == 0:
        k += 1

    for _ in range(iters):
        x = F.avg_pool2d(x, kernel_size=k, stride=1, padding=k // 2)
    return x


def _smoothstep01(x: torch.Tensor):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _normalize01(x: torch.Tensor):
    mn = x.min()
    mx = x.max()
    return (x - mn) / (mx - mn + 1e-6)


def _make_breach_mask(N: int, cx: float, cy: float, radius: float, device):
    yy, xx = torch.meshgrid(
        torch.arange(N, device=device, dtype=torch.float32),
        torch.arange(N, device=device, dtype=torch.float32),
        indexing="ij",
    )
    d = torch.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    return (d <= radius).float()


def _validate_breach_xy(breach_xy, N: int):
    """
    保证 breach_xy 不会越界。
    """
    if breach_xy is None:
        return None

    x, y = float(breach_xy[0]), float(breach_xy[1])
    x = max(0.0, min(float(N - 1), x))
    y = max(0.0, min(float(N - 1), y))
    return (x, y)


class FloodFlow(BaseFlow):
    def __init__(
        self,
        N: int,
        image_path: str = None,
        water_mask_path: str = None,
        region_mask_path: str = None,
        solid_mask_path: str = None,
        T: int = 32,

        # ====================================================
        # 用户可调参数
        # 如果不传入，就自动读取 USER_FLOOD_CONTROL 中的值
        # ====================================================
        breach_xy: tuple[float, float] | None = None,
        breach_radius: float | None = None,
        inflow_rate: float | None = None,
        spread_rate: float | None = None,
        water_threshold: float | None = None,
        terrain_strength: float | None = None,
        flow_dir_xy: tuple[float, float] | None = None,
        direction_strength: float | None = None,

        # ====================================================
        # 内部稳定性参数
        # 通常不用改
        # ====================================================
        deep_water_threshold: float | None = None,
        eta_band: float | None = None,
        front_width: int | None = None,
        wet_width: int | None = None,

        max_disp_px: float | None = None,
        front_motion_gain: float | None = None,
        inner_motion_gain: float | None = None,
        background_freeze: bool | None = None,

        downhill_strength: float | None = None,

        noise_strength: float | None = None,
        noise_smooth: int | None = None,
        seed: int | None = None,

        region_blur: int | None = None,
        solid_damping: float | None = None,

        # ====================================================
        # 方向前沿控制参数
        # ====================================================
        direction_back_buffer: float | None = None,
        lateral_width_gain: float | None = None,

        # ====================================================
        # 新增：河道边缘融合参数
        # ====================================================
        river_edge_width: int | None = None,
        river_edge_inner: int | None = None,
        river_edge_eta: float | None = None,
        river_edge_near_flood_width: int | None = None,

        # ====================================================
        # 是否限制决口必须贴近河道
        # 建议保持 True，这样 breach_xy 只有靠近河道才会生效
        # 如果你希望任意位置都可以作为水源，可以设为 False。
        # ====================================================
        require_breach_near_river: bool = True,
    ):
        super().__init__(N=N)

        # ----------------------------------------------------
        # 路径设置
        # ----------------------------------------------------
        self.image_path = image_path or DEFAULT_IMAGE_PATH
        self.water_mask_path = water_mask_path or DEFAULT_WATER_MASK_PATH
        self.region_mask_path = region_mask_path or DEFAULT_REGION_MASK_PATH
        self.solid_mask_path = solid_mask_path

        for p in [self.image_path, self.water_mask_path, self.region_mask_path]:
            assert os.path.exists(p), f"Missing file: {p}"

        if self.solid_mask_path is not None and os.path.exists(self.solid_mask_path):
            self.solid = _load_mask_png(self.solid_mask_path, N)
        else:
            self.solid = None

        self.T = int(T)
        self.N = int(N)
        self.require_breach_near_river = bool(require_breach_near_river)

        # ----------------------------------------------------
        # 读取用户可调参数
        # ----------------------------------------------------
        if breach_xy is None:
            breach_xy = USER_FLOOD_CONTROL["breach_xy"]
        if breach_radius is None:
            breach_radius = USER_FLOOD_CONTROL["breach_radius"]
        if inflow_rate is None:
            inflow_rate = USER_FLOOD_CONTROL["inflow_rate"]
        if spread_rate is None:
            spread_rate = USER_FLOOD_CONTROL["spread_rate"]
        if water_threshold is None:
            water_threshold = USER_FLOOD_CONTROL["water_threshold"]
        if terrain_strength is None:
            terrain_strength = USER_FLOOD_CONTROL["terrain_strength"]
        if flow_dir_xy is None:
            flow_dir_xy = USER_FLOOD_CONTROL["flow_dir_xy"]
        if direction_strength is None:
            direction_strength = USER_FLOOD_CONTROL["direction_strength"]

        # ----------------------------------------------------
        # 读取内部稳定性参数
        # ----------------------------------------------------
        if deep_water_threshold is None:
            deep_water_threshold = INTERNAL_STABILITY_CONFIG["deep_water_threshold"]
        if eta_band is None:
            eta_band = INTERNAL_STABILITY_CONFIG["eta_band"]
        if front_width is None:
            front_width = INTERNAL_STABILITY_CONFIG["front_width"]
        if wet_width is None:
            wet_width = INTERNAL_STABILITY_CONFIG["wet_width"]

        if max_disp_px is None:
            max_disp_px = INTERNAL_STABILITY_CONFIG["max_disp_px"]
        if front_motion_gain is None:
            front_motion_gain = INTERNAL_STABILITY_CONFIG["front_motion_gain"]
        if inner_motion_gain is None:
            inner_motion_gain = INTERNAL_STABILITY_CONFIG["inner_motion_gain"]
        if background_freeze is None:
            background_freeze = INTERNAL_STABILITY_CONFIG["background_freeze"]

        if downhill_strength is None:
            downhill_strength = INTERNAL_STABILITY_CONFIG["downhill_strength"]

        if noise_strength is None:
            noise_strength = INTERNAL_STABILITY_CONFIG["noise_strength"]
        if noise_smooth is None:
            noise_smooth = INTERNAL_STABILITY_CONFIG["noise_smooth"]
        if seed is None:
            seed = INTERNAL_STABILITY_CONFIG["seed"]

        if region_blur is None:
            region_blur = INTERNAL_STABILITY_CONFIG["region_blur"]
        if solid_damping is None:
            solid_damping = INTERNAL_STABILITY_CONFIG["solid_damping"]

        if direction_back_buffer is None:
            direction_back_buffer = INTERNAL_STABILITY_CONFIG["direction_back_buffer"]
        if lateral_width_gain is None:
            lateral_width_gain = INTERNAL_STABILITY_CONFIG["lateral_width_gain"]

        if river_edge_width is None:
            river_edge_width = INTERNAL_STABILITY_CONFIG["river_edge_width"]
        if river_edge_inner is None:
            river_edge_inner = INTERNAL_STABILITY_CONFIG["river_edge_inner"]
        if river_edge_eta is None:
            river_edge_eta = INTERNAL_STABILITY_CONFIG["river_edge_eta"]
        if river_edge_near_flood_width is None:
            river_edge_near_flood_width = INTERNAL_STABILITY_CONFIG["river_edge_near_flood_width"]

        # ----------------------------------------------------
        # 参数范围保护
        # ----------------------------------------------------
        breach_xy = _validate_breach_xy(breach_xy, self.N)

        self.breach_xy = breach_xy
        self.breach_radius = _clamp_param("breach_radius", breach_radius)
        self.inflow_rate = _clamp_param("inflow_rate", inflow_rate)
        self.spread_rate = _clamp_param("spread_rate", spread_rate)
        self.water_threshold = _clamp_param("water_threshold", water_threshold)

        # terrain_strength / downhill_strength 在本版本中不参与传播，保留只是为了兼容原接口。
        self.terrain_strength = _clamp_param("terrain_strength", terrain_strength)
        self.downhill_strength = _clamp_param("downhill_strength", downhill_strength)

        self.direction_strength = _clamp_param("direction_strength", direction_strength)

        self.deep_water_threshold = _clamp_param("deep_water_threshold", deep_water_threshold)
        self.eta_band = _clamp_param("eta_band", eta_band)
        self.front_width = int(_clamp_param("front_width", front_width))
        self.wet_width = int(_clamp_param("wet_width", wet_width))

        self.max_disp_px = _clamp_param("max_disp_px", max_disp_px)
        self.front_motion_gain = _clamp_param("front_motion_gain", front_motion_gain)
        self.inner_motion_gain = _clamp_param("inner_motion_gain", inner_motion_gain)
        self.background_freeze = bool(background_freeze)

        self.noise_strength = _clamp_param("noise_strength", noise_strength)
        self.noise_smooth = int(_clamp_param("noise_smooth", noise_smooth))
        self.seed = int(seed)

        self.region_blur = int(_clamp_param("region_blur", region_blur))
        self.solid_damping = _clamp_param("solid_damping", solid_damping)

        self.direction_back_buffer = _clamp_param("direction_back_buffer", direction_back_buffer)
        self.lateral_width_gain = _clamp_param("lateral_width_gain", lateral_width_gain)

        self.river_edge_width = int(_clamp_param("river_edge_width", river_edge_width))
        self.river_edge_inner = int(_clamp_param("river_edge_inner", river_edge_inner))
        self.river_edge_eta = _clamp_param("river_edge_eta", river_edge_eta)
        self.river_edge_near_flood_width = int(
            _clamp_param("river_edge_near_flood_width", river_edge_near_flood_width)
        )

        # ----------------------------------------------------
        # 读取图像和 mask
        # ----------------------------------------------------
        self.rgb0 = _load_rgb_tensor(self.image_path, N)
        self.water0 = _load_mask_png(self.water_mask_path, N)
        self.region = _load_mask_png(self.region_mask_path, N)

        # land 是非原始水域区域
        # 注意：现在不再简单地用 land 完全排除河岸边缘，
        # 后面会单独构造 river_edge 过渡区。
        self.land = (1.0 - self.water0).clamp(0.0, 1.0)

        if self.region_blur > 1:
            self.region_soft = _blur(self.region, self.region_blur, 1).clamp(0.0, 1.0)
        else:
            self.region_soft = self.region.clone()

        # ----------------------------------------------------
        # 决口位置
        # ----------------------------------------------------
        if self.breach_xy is None:
            ys, xs = torch.where(self.water0[0, 0] > 0.5)
            if xs.numel() > 0:
                cx = xs.float().mean().item()
                cy = ys.float().mean().item()
            else:
                cx = 0.5 * (N - 1)
                cy = 0.5 * (N - 1)
        else:
            cx, cy = float(self.breach_xy[0]), float(self.breach_xy[1])

        self.breach_cx = cx
        self.breach_cy = cy

        # ----------------------------------------------------
        # 主方向向量
        # ----------------------------------------------------
        fx, fy = flow_dir_xy
        v = torch.tensor([fx, fy], dtype=torch.float32)

        if torch.norm(v) < 1e-6:
            v = torch.tensor([1.0, 1.0], dtype=torch.float32)

        v = v / v.norm().clamp_min(1e-6)
        self.flow_dir = v

        # ----------------------------------------------------
        # 预计算方向前沿强度场和 warp 网格
        # ----------------------------------------------------
        self.depth_seq, self.front_seq, self.wet_seq, self.vel_seq = self._simulate_flood_depth()
        self.precomputed_grids = self._precompute_grids()

        # ----------------------------------------------------
        # 文本提示
        # ----------------------------------------------------
        self.pos_prompt = (
            "aerial view of realistic river flooding, muddy floodwater overflowing from river into farmland, "
            "partially submerged crops and vegetation, wet soil, irregular flood boundary, realistic shallow water, "
            "muddy water connected naturally with the river, wet riverbank, smooth water transition"
        )

        self.neg_prompt = (
            "cartoon, 2d, blurry, unrealistic texture, green paint, smooth blob, plastic water, "
            "deformed farmland, distorted road, changed background, artificial pattern, "
            "green strip between river and floodwater, isolated water patch, hard seam"
        )

    def get_default_image(self):
        return Image.open(self.image_path).convert("RGB")

    def get_default_framesteps(self):
        return list(range(self.T))

    def _make_river_edge_blend(self, t: int, device):
        """
        生成河道边缘融合 mask。

        目的：
        - 原代码中 eta 乘了 land，导致原水域边缘完全不重绘；
        - 新洪水区域和原始河道之间容易残留绿色河岸；
        - 这里允许靠近新增洪水的河道边缘参与轻微重绘，
          从而把原水域和新增洪水自然连接起来。
        """
        t = max(0, min(int(t), self.T - 1))

        water = self.water0.to(device)

        # 原水域外扩区域
        outer = _dilate(water, self.river_edge_width)

        # 原水域内缩区域
        inner = _erode(water, self.river_edge_inner)

        # 河道边缘带：包含水体边缘内侧 + 河岸外侧
        river_edge = (outer - inner).clamp(0.0, 1.0)

        # 只在靠近当前新增洪水的位置启用，不让整条河都被改
        depth = self.depth_seq[t].to(device)[None, None, ...]
        near_flood = (depth > self.water_threshold).float()
        near_flood = _dilate(near_flood, self.river_edge_near_flood_width)

        river_edge = river_edge * near_flood

        # 轻微模糊，避免硬边界
        river_edge = _blur(river_edge, 3, 1).clamp(0.0, 1.0)

        return river_edge

    def get_spatial_eta(self, t: int):
        """
        返回当前帧的局部重绘强度 eta。

        改进点：
        - 原来 eta 只作用在 region_soft * land 上；
        - 现在额外加入 river_edge_blend；
        - 这样河道边缘、河岸、浅水过渡区也会被少量重绘，
          可以减少原水域和新增洪水之间的绿色接缝。
        """
        t = max(0, min(int(t), self.T - 1))
        device = self.XY.device

        depth = self.depth_seq[t].to(device)

        shallow = (depth - self.water_threshold) / max(1e-6, self.eta_band)
        eta = _smoothstep01(shallow)[None, None, ...]

        region = self.region_soft.to(device)
        land = self.land.to(device)

        # 原来的陆地区域重绘 mask
        land_edit = region * land

        # 新增：河道边缘融合区
        river_edge_blend = self._make_river_edge_blend(t, device)

        # 陆地区域 + 河道边缘融合区
        # river_edge_eta 控制原河道边缘参与重绘的强度
        edit_mask = (land_edit + self.river_edge_eta * river_edge_blend).clamp(0.0, 1.0)

        eta = eta * edit_mask

        # 前沿区域增强
        front = self.front_seq[t].to(device)[None, None, ...]

        # 河道边缘单独补一点 eta，避免连接处残留绿色植被
        eta = (
            0.80 * eta
            + 0.65 * front
            + self.river_edge_eta * river_edge_blend
        ).clamp(0.0, 1.0)

        return eta

    def get_flow(self, t: int):
        t = max(0, min(int(t), self.T - 1))
        return self.precomputed_grids[t]

    def _make_source_mask(self, device):
        """
        生成决口源项 source。

        require_breach_near_river=True 时：
        - 只有决口靠近河道时才会产生有效入流；
        - 避免 breach_xy=(0,0) 这种远离河流的位置也产生异常注水。

        如果你希望任意位置都可以作为水源，可以把 require_breach_near_river=False。
        """
        N = self.N

        breach = _make_breach_mask(
            N,
            self.breach_cx,
            self.breach_cy,
            self.breach_radius,
            device,
        )

        region = self.region[0, 0].to(device)
        river_near = _dilate(self.water0, 5)[0, 0].to(device)

        if self.require_breach_near_river:
            source = breach * river_near * torch.maximum(region, self.water0[0, 0].to(device))
        else:
            source = breach * torch.maximum(region, self.water0[0, 0].to(device))

        # 如果用户给的 breach_xy 不贴近河道，source 可能全为 0。
        # 这里做一个安全兜底：退回到 breach 区域与 region/water 的交集。
        if source.sum() < 1e-6:
            source = breach * torch.maximum(region, self.water0[0, 0].to(device))

        # 如果仍然为空，则直接使用 breach，避免完全没有水源。
        if source.sum() < 1e-6:
            source = breach

        if source.sum() > 1e-6:
            source = source / source.max().clamp_min(1e-6)

        return source.clamp(0.0, 1.0)

    def _simulate_flood_depth(self):
        """
        方向前沿版本。

        主要逻辑：
            breach_xy -> flow_dir_xy 方向前沿 -> 覆盖强度 depth -> front/wet/velocity

        改进点：
        - 原来基础可淹没区域只允许 region * land；
        - 现在额外加入 river_bank_connect；
        - 这样原水域边缘附近的河岸也可以作为过渡区，
          避免新洪水和原河道中间残留一条绿色带。
        """
        N = self.N
        device = torch.device("cpu")

        torch.manual_seed(self.seed)

        region = self.region[0, 0].to(device)
        land = self.land[0, 0].to(device)
        water0 = self.water0[0, 0].to(device)
        source = self._make_source_mask(device)

        depth_seq = []
        front_seq = []
        wet_seq = []
        vel_seq = []

        yy, xx = torch.meshgrid(
            torch.arange(N, device=device, dtype=torch.float32),
            torch.arange(N, device=device, dtype=torch.float32),
            indexing="ij",
        )

        cx = float(self.breach_cx)
        cy = float(self.breach_cy)

        rel_x = xx - cx
        rel_y = yy - cy

        dir_x = float(self.flow_dir[0])
        dir_y = float(self.flow_dir[1])

        # 沿主传播方向的距离
        forward_dist = rel_x * dir_x + rel_y * dir_y

        # 到主传播轴线的垂直距离
        side_dist = torch.abs(-rel_x * dir_y + rel_y * dir_x)

        # 方向门控：只允许向 flow_dir_xy 前方传播
        direction_gate = (forward_dist >= -float(self.direction_back_buffer)).float()

        source_buffer = _dilate(
            source[None, None, ...],
            int(max(1.0, self.breach_radius + 3.0)),
        )[0, 0]
        direction_gate = torch.maximum(direction_gate, source_buffer)

        # ====================================================
        # 新增：河岸连接区域
        # ====================================================
        # 原始河道向外扩一圈，在 land 上形成河岸过渡区域。
        # 这一区域不一定完全在 region_mask 内，但应该允许它参与少量淹没/重绘，
        # 否则很容易在原河道和新增洪水之间留下绿色植被带。
        river_bank_connect = _dilate(
            self.water0.to(device),
            self.river_edge_width,
        )[0, 0] * land * direction_gate

        # 基础可淹没区域：
        # 1. region 内的陆地
        # 2. 原河道边缘的一圈河岸连接区域
        allow = region * land * direction_gate
        allow = torch.maximum(allow, river_bank_connect).clamp(0.0, 1.0)

        # 决口附近允许连接原始河道，防止 source 与陆地传播区域断开
        source_near = _dilate(source[None, None, ...], 4)[0, 0]
        allow = torch.maximum(allow, source_near * water0).clamp(0.0, 1.0)

        # 如果存在固体 mask，则固体区域不参与淹没
        if self.solid is not None:
            solid = self.solid[0, 0].to(device)
            allow = allow * (1.0 - self.solid_damping * solid).clamp(0.0, 1.0)

        # 横向扩散宽度：inflow_rate 越大，水面越宽
        base_width = self.breach_radius * (1.2 + self.lateral_width_gain * self.inflow_rate)

        # 前沿最大推进距离：
        # spread_rate 是主控，inflow_rate 增加一点辅助影响，
        # 这样水量增大时，推进距离也会稍微更明显。
        max_reach = N * (
            0.15
            + 0.62 * self.spread_rate
            + 0.18 * self.inflow_rate
        )

        # 水面不规则扰动
        noise = torch.randn(1, 1, N, N, device=device)
        noise = _blur(noise, self.noise_smooth, 3)[0, 0]
        noise = noise / noise.abs().max().clamp_min(1e-6)

        boundary_noise = _blur(noise[None, None, ...], max(3, self.noise_smooth), 1)[0, 0]

        # flood_area_mask 用于判断新增洪水和前沿范围。
        # 注意：这里加入 river_bank_connect，使河岸连接处也可以成为浅水/湿润过渡区。
        flood_area_mask = torch.maximum(region, river_bank_connect).clamp(0.0, 1.0)

        for t in range(self.T):
            s = float(t) / float(max(1, self.T - 1))

            # 缓动
            s_eased = s * s * (3.0 - 2.0 * s)

            # 当前传播距离
            reach = max_reach * s_eased

            # 当前横向宽度
            width = base_width * (0.65 + 0.65 * s_eased)

            # 噪声修正后的局部前沿位置
            local_reach = reach * (1.0 + 0.20 * self.noise_strength * boundary_noise)

            # 沿传播方向的前沿强度
            front_progress = (local_reach - forward_dist) / max(1.0, float(self.front_width))
            forward_profile = _smoothstep01(front_progress)

            # 横向剖面
            side_profile = torch.exp(-(side_dist ** 2) / (2.0 * width ** 2 + 1e-6))

            # 决口附近随时间保持较强覆盖
            source_strength = source * min(1.0, 0.35 + self.inflow_rate + 0.5 * s_eased)

            # 覆盖强度场
            depth = forward_profile * side_profile

            # 入流强度影响整体覆盖强度
            depth = depth * (0.45 + 0.75 * self.inflow_rate)

            # 加入轻微纹理扰动
            if self.noise_strength > 0:
                depth = depth + self.noise_strength * noise * depth

            # 限制到允许区域
            depth = depth.clamp(0.0, 1.0) * allow

            # 保证 source 处始终有水
            depth = torch.maximum(depth, source_strength)
            depth = depth.clamp(0.0, 1.0)

            # 淹没判定
            flooded = (depth > self.water_threshold).float() * flood_area_mask * land

            if self.solid is not None:
                solid = self.solid[0, 0].to(device)
                flooded = flooded * (1.0 - solid).clamp(0.0, 1.0)

            # 前沿和湿润过渡区
            outer = _dilate(flooded[None, None, ...], self.front_width)[0, 0]
            inner = _erode(flooded[None, None, ...], self.front_width)[0, 0]
            front = (outer - inner).clamp(0.0, 1.0) * flood_area_mask * land * direction_gate

            wet_outer = _dilate(flooded[None, None, ...], self.wet_width)[0, 0]
            wet = (wet_outer - flooded).clamp(0.0, 1.0) * flood_area_mask * land * direction_gate

            # 速度场：直接沿 flow_dir_xy 方向
            move_strength = (
                self.front_motion_gain * front
                + self.inner_motion_gain * flooded
                + 0.15 * wet
            ).clamp(0.0, 1.0)

            speed = self.max_disp_px * (0.35 + self.direction_strength) * move_strength

            # 给前沿加入一点横向扰动
            perp_x = -dir_y
            perp_y = dir_x
            swirl = 0.20 * self.noise_strength * noise * move_strength

            vx = dir_x * speed + perp_x * speed * swirl
            vy = dir_y * speed + perp_y * speed * swirl

            # 只在允许区域运动
            vx = vx * allow
            vy = vy * allow

            depth_seq.append(depth.clone())
            front_seq.append(front.clone())
            wet_seq.append(wet.clone())
            vel_seq.append(torch.stack([vx, vy], dim=-1).clone())

        return depth_seq, front_seq, wet_seq, vel_seq

    def _precompute_grids(self):
        N = self.N
        XY = self.XY.float()
        device = XY.device

        grids = []

        for t in range(self.T):
            depth = self.depth_seq[t].to(device)
            front = self.front_seq[t].to(device)
            wet = self.wet_seq[t].to(device)
            vel = self.vel_seq[t].to(device)

            vx = vel[..., 0]
            vy = vel[..., 1]

            flooded = (depth > self.water_threshold).float()
            deep = _smoothstep01(
                (depth - self.deep_water_threshold) /
                max(1e-6, self.deep_water_threshold)
            )

            # 运动集中在洪水前沿，内部深水轻微运动，背景冻结
            move_mask = (
                self.front_motion_gain * front
                + self.inner_motion_gain * flooded * (1.0 - deep)
                + 0.15 * wet
            ).clamp(0.0, 1.0)

            if self.background_freeze:
                # 原来的冻结逻辑只允许 region * land 运动。
                # 这里额外允许河道边缘附近少量运动，避免新旧水面连接处完全静止。
                river_edge_blend = self._make_river_edge_blend(t, device)[0, 0]
                motion_allowed = (
                    self.region[0, 0].to(device) * self.land[0, 0].to(device)
                    + 0.35 * river_edge_blend
                ).clamp(0.0, 1.0)
                move_mask = move_mask * motion_allowed

            if self.solid is not None:
                solid = self.solid[0, 0].to(device)
                move_mask = move_mask * (1.0 - self.solid_damping * solid).clamp(0.0, 1.0)

            dx = vx * move_mask
            dy = vy * move_mask

            flow = torch.stack([dx, dy], dim=-1)

            # 限制最大位移，避免 warp 过强导致背景扭曲
            speed = torch.norm(flow, dim=-1, keepdim=True).clamp_min(1e-6)
            scale = (self.max_disp_px / speed).clamp(max=1.0)
            flow = flow * scale

            coords = XY - flow

            if self.background_freeze:
                valid = move_mask[..., None]
                coords = coords * valid + XY * (1.0 - valid)

            grid = coords.clone()
            grid[..., 0] = 2.0 * (grid[..., 0] / (N - 1)) - 1.0
            grid[..., 1] = 2.0 * (grid[..., 1] / (N - 1)) - 1.0

            grids.append(grid)

        return grids