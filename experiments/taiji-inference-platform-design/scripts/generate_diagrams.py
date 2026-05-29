from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "assets"
OUT.mkdir(parents=True, exist_ok=True)

FONT_CANDIDATES = [
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/System/Library/Fonts/Supplemental/Songti.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    for candidate in FONT_CANDIDATES:
        path = Path(candidate)
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


F_TITLE = font(48, True)
F_H2 = font(32, True)
F_BODY = font(25)
F_SMALL = font(21)
F_TINY = font(19)

BG = "#f7f8fb"
INK = "#172033"
MUTED = "#596579"
LINE = "#334155"
BLUE = "#d9e9ff"
BLUE_D = "#2563eb"
GREEN = "#dcfce7"
GREEN_D = "#16a34a"
ORANGE = "#ffedd5"
ORANGE_D = "#ea580c"
PURPLE = "#ede9fe"
PURPLE_D = "#7c3aed"
CYAN = "#cffafe"
CYAN_D = "#0891b2"
YELLOW = "#fef9c3"
YELLOW_D = "#ca8a04"
PINK = "#fce7f3"
PINK_D = "#db2777"
GRAY = "#e5e7eb"


def canvas(w: int, h: int, title: str, subtitle: Optional[str] = None):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((56, 40), title, fill=INK, font=F_TITLE)
    if subtitle:
        d.text((58, 103), subtitle, fill=MUTED, font=F_SMALL)
    return img, d


def wrap_text(d: ImageDraw.ImageDraw, text: str, fnt, max_width: int) -> list[str]:
    def tokenize(raw: str) -> list[str]:
        tokens: list[str] = []
        i = 0
        while i < len(raw):
            ch = raw[i]
            if ch.isspace():
                tokens.append(" ")
                i += 1
            elif ch.isascii() and (ch.isalnum() or ch in "_-./:?=+"):
                j = i + 1
                while j < len(raw) and raw[j].isascii() and (
                    raw[j].isalnum() or raw[j] in "_-./:?=+"
                ):
                    j += 1
                tokens.append(raw[i:j])
                i = j
            else:
                tokens.append(ch)
                i += 1
        return tokens

    lines: list[str] = []
    for raw in text.split("\n"):
        line = ""
        for token in tokenize(raw):
            test = (line + token).strip() if not line.strip() else line + token
            if d.textlength(test, font=fnt) <= max_width or not line.strip():
                line = test
            else:
                lines.append(line.strip())
                line = token.strip()
        if line.strip():
            lines.append(line.strip())
    return lines or [""]


def rounded_box(
    d: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    title: str,
    body: str = "",
    fill: str = BLUE,
    outline: str = BLUE_D,
    title_font=F_H2,
    body_font=F_BODY,
    radius: int = 18,
):
    x1, y1, x2, y2 = xy
    d.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=3)
    inner_w = x2 - x1 - 44
    title_lines = wrap_text(d, title, title_font, inner_w)
    body_lines = wrap_text(d, body, body_font, inner_w) if body else []
    total_h = len(title_lines) * (title_font.size + 8)
    if body_lines:
        total_h += 8 + len(body_lines) * (body_font.size + 7)
    y = y1 + max(12, ((y2 - y1) - total_h) // 2)
    for line in title_lines:
        tw = d.textlength(line, font=title_font)
        d.text((x1 + (x2 - x1 - tw) / 2, y), line, fill=INK, font=title_font)
        y += title_font.size + 8
    if body_lines:
        y += 3
        for line in body_lines:
            tw = d.textlength(line, font=body_font)
            d.text((x1 + (x2 - x1 - tw) / 2, y), line, fill=MUTED, font=body_font)
            y += body_font.size + 7


def group_box(
    d: ImageDraw.ImageDraw,
    xy: Tuple[int, int, int, int],
    label: str,
    fill: str = "#ffffff",
    outline: str = "#cbd5e1",
):
    d.rounded_rectangle(xy, radius=26, fill=fill, outline=outline, width=3)
    d.text((xy[0] + 24, xy[1] + 18), label, fill=MUTED, font=F_SMALL)


def arrow(
    d: ImageDraw.ImageDraw,
    start: Tuple[int, int],
    end: Tuple[int, int],
    color: str = LINE,
    width: int = 6,
    label: Optional[str] = None,
    label_offset: Tuple[int, int] = (0, -35),
    dashed: bool = False,
):
    x1, y1 = start
    x2, y2 = end
    if dashed:
        draw_dashed_line(d, start, end, fill=color, width=width, dash=18)
    else:
        d.line([start, end], fill=color, width=width)
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 20
    p1 = (x2, y2)
    p2 = (x2 - size * math.cos(angle - math.pi / 6), y2 - size * math.sin(angle - math.pi / 6))
    p3 = (x2 - size * math.cos(angle + math.pi / 6), y2 - size * math.sin(angle + math.pi / 6))
    d.polygon([p1, p2, p3], fill=color)
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        bbox = d.textbbox((0, 0), label, font=F_TINY)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.rounded_rectangle((mx - 10, my - 7, mx + tw + 10, my + th + 9), radius=8, fill=BG)
        d.text((mx, my), label, fill=color, font=F_TINY)


def poly_arrow(
    d: ImageDraw.ImageDraw,
    points: Sequence[Tuple[int, int]],
    color: str = LINE,
    width: int = 6,
    label: Optional[str] = None,
    label_at: int = 0,
    label_offset: Tuple[int, int] = (0, -35),
    dashed: bool = False,
):
    if len(points) < 2:
        return
    for start, end in zip(points, points[1:]):
        if dashed:
            draw_dashed_line(d, start, end, fill=color, width=width, dash=18)
        else:
            d.line([start, end], fill=color, width=width)
    x1, y1 = points[-2]
    x2, y2 = points[-1]
    angle = math.atan2(y2 - y1, x2 - x1)
    size = 20
    p1 = (x2, y2)
    p2 = (x2 - size * math.cos(angle - math.pi / 6), y2 - size * math.sin(angle - math.pi / 6))
    p3 = (x2 - size * math.cos(angle + math.pi / 6), y2 - size * math.sin(angle + math.pi / 6))
    d.polygon([p1, p2, p3], fill=color)
    if label:
        idx = min(max(label_at, 0), len(points) - 2)
        sx, sy = points[idx]
        ex, ey = points[idx + 1]
        mx = (sx + ex) / 2 + label_offset[0]
        my = (sy + ey) / 2 + label_offset[1]
        bbox = d.textbbox((0, 0), label, font=F_TINY)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        d.rounded_rectangle((mx - 10, my - 7, mx + tw + 10, my + th + 9), radius=8, fill=BG)
        d.text((mx, my), label, fill=color, font=F_TINY)


def draw_dashed_line(
    d: ImageDraw.ImageDraw,
    start: Tuple[int, int],
    end: Tuple[int, int],
    fill: str,
    width: int,
    dash: int = 12,
):
    x1, y1 = start
    x2, y2 = end
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist == 0:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    n = int(dist // dash)
    for i in range(0, n, 2):
        sx = x1 + dx * dash * i
        sy = y1 + dy * dash * i
        ex = x1 + dx * dash * min(i + 1, n)
        ey = y1 + dy * dash * min(i + 1, n)
        d.line([(sx, sy), (ex, ey)], fill=fill, width=width)


def save(img: Image.Image, name: str):
    path = OUT / name
    img.save(path, "JPEG", quality=98, optimize=True, subsampling=0)


def overall_architecture():
    img, d = canvas(
        2700,
        1650,
        "推理平台总体架构",
        "业务方统一访问 WWKE 域名；WWFS 作为模型库和 profiler trace 共享存储",
    )

    rounded_box(d, (80, 650, 330, 790), "业务方", "OpenAI Client\nSDK / HTTP", BLUE, BLUE_D)
    rounded_box(d, (430, 630, 730, 810), "统一域名", "https://llm-infer.ww.com/v1\n鉴权 / 限流 / model 路由", CYAN, CYAN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (810, 635, 1030, 805), "WWKE\nService / Ingress", "域名映射\n健康检查", GRAY, "#64748b", title_font=F_BODY, body_font=F_SMALL)

    group_box(d, (1085, 220, 1815, 1165), "WWKE CPU 容器")
    rounded_box(
        d,
        (1190, 285, 1660, 455),
        "SMG Router x N",
        "多模型路由\nmodel -> deployment\nregular / PD",
        PURPLE,
        PURPLE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(d, (1125, 560, 1395, 725), "Endpoint Store", "实时状态\nendpoint / smg id", YELLOW, YELLOW_D, title_font=F_SMALL, body_font=F_TINY)
    rounded_box(d, (1450, 560, 1725, 725), "平台控制器", "发现 endpoint\n注册 /workers", CYAN, CYAN_D, title_font=F_SMALL, body_font=F_TINY)
    rounded_box(d, (1125, 830, 1395, 1005), "Prometheus\nService", "独立部署\nscrape + TSDB\nUI / API", GREEN, GREEN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (1450, 830, 1725, 1005), "Profile API", "session\nstart / stop\ntrace 下载", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (1125, 1040, 1395, 1145), "前端", "Prometheus 面板\nProfile + Perfetto", CYAN, CYAN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (1450, 1040, 1725, 1145), "Trace 下载", "Profile API 内置\n本地打开", GREEN, GREEN_D, title_font=F_BODY, body_font=F_TINY)

    group_box(d, (1900, 220, 2605, 820), "太极 GPU 容器: H20")
    rounded_box(d, (1945, 330, 2195, 480), "Regular Task", "SGLang / vLLM\n单机或多机", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (2275, 330, 2525, 480), "Prefill Task", "SGLang PD\nH20 优先", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (2275, 600, 2525, 750), "Decode Task", "SGLang PD\nH20 优先", PINK, PINK_D, title_font=F_BODY, body_font=F_SMALL)

    group_box(d, (1900, 900, 2605, 1165), "太极 GPU 容器: P800")
    rounded_box(d, (1945, 985, 2195, 1105), "Regular Task", "百度镜像\nSGLang / vLLM", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (2275, 985, 2525, 1105), "PD 模板", "首期隐藏\n待镜像能力验证", GRAY, "#64748b", title_font=F_BODY, body_font=F_SMALL)

    rounded_box(
        d,
        (1085, 1190, 2605, 1345),
        "WWFS 共享存储",
        "模型库 model_registry/...    |    Torch profiler inference_profiles/...    |    Profile API 下载 trace",
        GREEN,
        GREEN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    group_box(d, (80, 1390, 2605, 1625), "平台控制面")
    rounded_box(d, (150, 1450, 455, 1590), "平台控制器", "Desired State\n提交任务 / 生命周期", BLUE, BLUE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (620, 1450, 860, 1590), "Taiji API", "GPU TASK_CREATE\nGPU 扩缩容", CYAN, CYAN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1025, 1450, 1265, 1590), "WWKE API", "CPU 容器\n域名映射 / 扩缩容", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1430, 1450, 1745, 1590), "Runtime Profile", "框架启动参数\n按模型和硬件沉淀", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)

    arrow(d, (330, 720), (430, 720))
    arrow(d, (730, 720), (810, 720))
    poly_arrow(d, [(1030, 720), (1060, 720), (1060, 370), (1190, 370)], label="service LB", label_at=1, label_offset=(-35, -30))
    arrow(d, (1660, 365), (1900, 380), label="model -> H20 regular/PD", label_offset=(-55, -55))
    poly_arrow(d, [(1660, 420), (1845, 420), (1845, 1040), (1945, 1040)], label="model -> P800", label_at=1, label_offset=(15, -160))
    arrow(d, (2400, 480), (2400, 600), ORANGE_D, label="KV / RDMA", dashed=True)
    poly_arrow(d, [(1725, 642), (1845, 642), (1845, 610), (1900, 610)], "#64748b", label="查询 / 探测", label_at=1, label_offset=(-10, -38), dashed=True)
    arrow(d, (1450, 642), (1395, 642), label="写入 / 读取", label_offset=(-35, -45))
    poly_arrow(d, [(1588, 560), (1588, 455)], label="/workers", label_offset=(20, -10))
    poly_arrow(d, [(1125, 918), (1105, 918), (1105, 430), (1190, 430)], GREEN_D, dashed=True)
    arrow(d, (1260, 1005), (1260, 1040), GREEN_D, label="query", label_offset=(18, -15))
    poly_arrow(d, [(1588, 830), (1588, 775), (1370, 775), (1370, 725)], ORANGE_D, dashed=True)
    arrow(d, (1588, 1005), (1588, 1040), ORANGE_D, label="下载 trace", label_offset=(18, -16))
    arrow(d, (1395, 1115), (1450, 1115), ORANGE_D)
    arrow(d, (1588, 1145), (1588, 1190), PURPLE_D)
    poly_arrow(d, [(1900, 705), (1850, 705), (1850, 1190)], ORANGE_D, label="写 profiler trace", label_at=1, label_offset=(-88, 20), dashed=True)
    poly_arrow(d, [(2535, 1190), (2535, 820)], CYAN_D, label="模型挂载", label_at=0, label_offset=(-110, -35), dashed=True)
    poly_arrow(d, [(2180, 1190), (2180, 1110), (2070, 1110)], CYAN_D, dashed=True)
    arrow(d, (455, 1505), (620, 1505))
    poly_arrow(d, [(455, 1540), (540, 1540), (540, 1610), (1145, 1610), (1145, 1590)])
    save(img, "taiji_overall_architecture.jpg")
    save(img, "taiji_overall_architecture_v3.jpg")


def router_access():
    img, d = canvas(
        2500,
        1380,
        "Router 接入与多模型路由",
        "平台级域名统一入口；WWKE Service/Ingress 负载均衡到 SMG Router 多副本；平台控制器同步 worker 视图",
    )

    rounded_box(
        d,
        (80, 490, 375, 680),
        "业务方\nOpenAI Client",
        "base_url:\nhttps://llm-infer.oa.com/v1\nmodel=qwen35b-h20-pd",
        BLUE,
        BLUE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (505, 470, 835, 700),
        "WWKE\nService / Ingress",
        "平台级统一域名\n鉴权 / 限流 / 审计\n健康检查 / 负载均衡",
        CYAN,
        CYAN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    group_box(d, (980, 190, 1535, 910), "WWKE CPU 容器: SMG Router 多副本")
    router_boxes = [
        ((1055, 275, 1460, 410), "Router 副本 0"),
        ((1055, 500, 1460, 635), "Router 副本 1"),
        ((1055, 725, 1460, 860), "Router 副本 N"),
    ]
    for xy, title in router_boxes:
        rounded_box(
            d,
            xy,
            title,
            "model -> deployment\nregular / PD routing\n/metrics + /engine_metrics",
            PURPLE,
            PURPLE_D,
            title_font=F_BODY,
            body_font=F_TINY,
        )

    rounded_box(
        d,
        (1625, 505, 1795, 635),
        "路由决策",
        "按 model\n字段",
        YELLOW,
        YELLOW_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    group_box(d, (1885, 190, 2385, 1120), "太极 GPU Worker Pools")
    rounded_box(
        d,
        (1945, 275, 2215, 425),
        "H20 Regular",
        "SGLang / vLLM\n单机或多机",
        GREEN,
        GREEN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    group_box(d, (1930, 500, 2230, 840), "H20 PD")
    rounded_box(
        d,
        (1970, 570, 2190, 700),
        "Prefill Pool",
        "SGLang PD",
        ORANGE,
        ORANGE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (1970, 730, 2190, 820),
        "Decode Pool",
        "SGLang PD",
        PINK,
        PINK_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (1945, 930, 2215, 1080),
        "P800 Regular",
        "百度镜像\nSGLang / vLLM",
        GREEN,
        GREEN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    group_box(d, (80, 1000, 1535, 1290), "平台控制面")
    rounded_box(
        d,
        (150, 1080, 440, 1225),
        "平台控制器",
        "发现 endpoint\n健康检查\n写入每个 Router 的 /workers",
        BLUE,
        BLUE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (605, 1080, 895, 1225),
        "Endpoint Store",
        "worker 实时状态\nrole / model / deployment",
        YELLOW,
        YELLOW_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (1045, 1070, 1470, 1235),
        "model 路由表",
        "qwen35b-h20 -> H20 regular\nqwen35b-h20-pd -> H20 PD\nqwen7b-p800 -> P800 regular",
        ORANGE,
        ORANGE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    arrow(d, (375, 585), (505, 585), label="OpenAI API")
    poly_arrow(d, [(835, 585), (945, 585), (945, 342), (1055, 342)], label="负载均衡", label_at=0, label_offset=(-8, -42))
    poly_arrow(d, [(835, 585), (945, 585), (945, 568), (1055, 568)])
    poly_arrow(d, [(835, 585), (945, 585), (945, 792), (1055, 792)])

    poly_arrow(d, [(1460, 342), (1565, 342), (1565, 570), (1625, 570)])
    arrow(d, (1460, 568), (1625, 570), label="任意健康副本", label_offset=(-70, -42))
    poly_arrow(d, [(1460, 792), (1565, 792), (1565, 570), (1625, 570)])

    poly_arrow(d, [(1795, 545), (1850, 545), (1850, 350), (1945, 350)], GREEN_D, label="model=qwen35b-h20", label_at=1, label_offset=(-118, -35))
    arrow(d, (1795, 570), (1930, 670), ORANGE_D)
    poly_arrow(d, [(1795, 610), (1850, 610), (1850, 1005), (1945, 1005)], GREEN_D, label="model=qwen7b-p800", label_at=1, label_offset=(-110, 95))
    arrow(d, (2080, 700), (2080, 730), ORANGE_D, label="KV / RDMA", dashed=True, label_offset=(18, -18))

    arrow(d, (440, 1152), (605, 1152), label="写入")
    arrow(d, (895, 1152), (1045, 1152), label="读取")
    poly_arrow(
        d,
        [(1258, 1070), (1258, 960), (1010, 960), (1010, 500), (1055, 500)],
        PURPLE_D,
        label="写入每个 Router 的 /workers",
        dashed=True,
        label_at=1,
        label_offset=(-35, -38),
    )
    poly_arrow(d, [(1930, 1120), (1930, 1260), (895, 1260), (895, 1225)], "#64748b", label="查询 / 探测 endpoint", dashed=True, label_at=1, label_offset=(-285, 14))

    save(img, "taiji_router_access.jpg")


def endpoint_registration():
    img, d = canvas(
        2500,
        1360,
        "Endpoint 获取、登记与注册",
        "平台控制器从太极任务详情获取 endpoint；Endpoint Store 保存实时状态；SMG /workers 保存各 Router 副本的运行时视图",
    )

    group_box(d, (70, 170, 2430, 735), "主链路: 以太极任务详情为 endpoint 来源")
    rounded_box(
        d,
        (120, 345, 390, 535),
        "平台控制器",
        "TASK_CREATE\n记录 role / ports\n轮询任务详情",
        BLUE,
        BLUE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (515, 345, 765, 535),
        "Taiji API",
        "创建 GPU Task\n返回 task id\n查询任务详情",
        CYAN,
        CYAN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (890, 265, 1185, 455),
        "GPU Worker",
        "SGLang / vLLM\nrank0 HTTP endpoint\n/health /metrics",
        GREEN,
        GREEN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (1300, 345, 1575, 535),
        "健康探测",
        "端口可连\n/health\n/server_info\n/metrics",
        ORANGE,
        ORANGE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (1700, 345, 2005, 535),
        "Endpoint Store",
        "实时状态\nready / draining / offline\nmetrics / profile URL",
        YELLOW,
        YELLOW_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )

    group_box(d, (2120, 235, 2390, 640), "SMG Router 多副本")
    for i, (y1, y2, title) in enumerate([(300, 390, "Router 0"), (430, 520, "Router 1"), (560, 650, "Router N")]):
        rounded_box(
            d,
            (2160, y1, 2355, y2),
            title,
            "worker registry",
            PURPLE,
            PURPLE_D,
            title_font=F_SMALL,
            body_font=F_TINY,
            radius=14,
        )

    arrow(d, (390, 440), (515, 440), label="1 创建 / 查询")
    arrow(d, (765, 440), (890, 360), label="2 拉起容器", label_offset=(-25, -45))
    poly_arrow(
        d,
        [(765, 500), (820, 500), (820, 690), (1438, 690), (1438, 535)],
        CYAN_D,
        label="3 任务详情返回 IP / port",
        label_at=2,
        label_offset=(55, -34),
    )
    arrow(d, (1185, 360), (1300, 440), label="4 探测", label_offset=(-28, -45))
    arrow(d, (1575, 440), (1700, 440), label="5 upsert ready")
    poly_arrow(
        d,
        [(2005, 440), (2070, 440), (2070, 345), (2160, 345)],
        PURPLE_D,
        label="6 控制器 POST /workers",
        label_offset=(-110, -42),
    )
    poly_arrow(d, [(2005, 440), (2070, 440), (2070, 475), (2160, 475)], PURPLE_D)
    poly_arrow(d, [(2005, 440), (2070, 440), (2070, 605), (2160, 605)], PURPLE_D)

    group_box(d, (70, 805, 1600, 1230), "Endpoint 状态流转")
    status_items = [
        ((130, 930, 330, 1070), "pending", "Task 已创建\n等待容器启动", GRAY, "#64748b"),
        ((430, 930, 630, 1070), "probing", "探测端口\n检查 health", ORANGE, ORANGE_D),
        ((730, 930, 930, 1070), "ready", "写入 Store\n可注册", YELLOW, YELLOW_D),
        ((1030, 930, 1230, 1070), "registered", "进入每个\nRouter /workers", GREEN, GREEN_D),
        ((1330, 850, 1530, 990), "draining", "先摘流\n等待请求结束", PINK, PINK_D),
        ((1330, 1080, 1530, 1210), "offline", "清理 registry\n保留审计记录", GRAY, "#64748b"),
    ]
    for xy, title, body, fill, outline in status_items:
        rounded_box(d, xy, title, body, fill, outline, title_font=F_BODY, body_font=F_TINY)
    arrow(d, (330, 1000), (430, 1000))
    arrow(d, (630, 1000), (730, 1000))
    arrow(d, (930, 1000), (1030, 1000))
    poly_arrow(d, [(1230, 1000), (1280, 1000), (1280, 920), (1330, 920)], PINK_D, label="缩容 / 故障")
    arrow(d, (1430, 990), (1430, 1080), "#64748b", label="完成")

    group_box(d, (1690, 805, 2430, 1230), "消费方视角")
    rounded_box(
        d,
        (1745, 895, 1965, 1065),
        "Profile API",
        "从 Store 找目标\n直连 worker\n/start_profile",
        ORANGE,
        ORANGE_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    rounded_box(
        d,
        (2055, 895, 2275, 1065),
        "Prometheus",
        "抓 SMG /metrics\n和 /engine_metrics",
        GREEN,
        GREEN_D,
        title_font=F_BODY,
        body_font=F_TINY,
    )
    arrow(d, (2005, 535), (1855, 895), ORANGE_D, label="查询目标", dashed=True, label_offset=(-88, 25))
    poly_arrow(d, [(2260, 805), (2260, 650), (2355, 650)], GREEN_D, label="SMG 聚合指标", dashed=True, label_offset=(-145, -18))

    save(img, "taiji_endpoint_registration.jpg")


def multinode_launch():
    img, d = canvas(1700, 940, "普通多机分布式推理启动", "一个太极 Task 占多台机器；master 根据 NODE_IP_LIST 通过 SSH 拉起各 node-rank")
    rounded_box(d, (80, 390, 330, 520), "Taiji Master", "start_cmd\nrun_role.sh", BLUE, BLUE_D)
    rounded_box(d, (445, 210, 760, 350), "Node 0 / rank0", "HTTP endpoint\ndist-init head", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (445, 420, 760, 560), "Node 1 / rank1", "join rank0", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (445, 630, 760, 770), "Node N / rankN", "join rank0", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (930, 420, 1225, 560), "SGLang Server", "TP = hosts * GPUs\nrank0 serving", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1370, 305, 1635, 445), "Endpoint Store", "http://node0:port\nmetrics / profile", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1370, 585, 1635, 725), "SMG\n/engine_metrics", "聚合 worker\nengine 指标", CYAN, CYAN_D, title_font=F_BODY, body_font=F_SMALL)

    arrow(d, (330, 430), (445, 280), label="ssh launch")
    arrow(d, (330, 455), (445, 490), label="ssh launch")
    arrow(d, (330, 490), (445, 700), label="ssh launch")
    arrow(d, (760, 280), (930, 460), label="dist init")
    arrow(d, (760, 490), (930, 490))
    arrow(d, (760, 700), (930, 520))
    arrow(d, (1225, 455), (1370, 375), label="上报")
    arrow(d, (1225, 520), (1370, 655), label="worker /metrics")
    save(img, "taiji_multinode_launch.jpg")


def pd_topology():
    img, d = canvas(
        1800,
        1100,
        "H20 PD 分离角色串联",
        "Prefill/Decode 是太极 H20 GPU Task；SMG 是 WWKE CPU 容器；平台控制器注册 /workers",
    )
    rounded_box(d, (80, 415, 300, 545), "Client", "OpenAI API\nstreaming", BLUE, BLUE_D)
    rounded_box(d, (410, 395, 710, 565), "WWKE SMG", "PD routing\nCPU only", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (680, 830, 1220, 990), "平台控制器 + Endpoint Store", "发现 P/D endpoint\n写入 Store -> SMG /workers", YELLOW, YELLOW_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (910, 225, 1235, 395), "Taiji H20\nPrefill Task", "SGLang\nHTTP + experiments", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (910, 590, 1235, 760), "Taiji H20\nDecode Task", "SGLang\nHTTP + experiments", PINK, PINK_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1410, 390, 1660, 565), "KV Transfer", "Mooncake / NIXL\nRDMA", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)

    arrow(d, (300, 480), (430, 480), label="请求")
    arrow(d, (710, 445), (910, 315), label="prompt")
    arrow(d, (710, 515), (910, 675), label="decode request")
    arrow(d, (1235, 310), (1410, 445), ORANGE_D, label="expose KV", dashed=True)
    arrow(d, (1410, 520), (1235, 675), GREEN_D, label="pull KV", dashed=True)
    arrow(d, (910, 710), (710, 530), PINK_D, label="tokens", label_offset=(-30, 25))
    arrow(d, (410, 520), (300, 520), label="stream")
    poly_arrow(d, [(1235, 345), (1300, 345), (1300, 875), (1220, 875)], dashed=True)
    poly_arrow(d, [(1235, 675), (1300, 675), (1300, 930), (1220, 930)], dashed=True)
    poly_arrow(d, [(680, 875), (585, 565)], label="/workers", dashed=True)
    save(img, "taiji_pd_topology.jpg")


def pd_launch_sequence():
    img, d = canvas(
        2200,
        1040,
        "PD 分离创建顺序",
        "平台校验后并行创建 H20 Prefill/Decode GPU Task；两侧 ready 后启动 SMG 并注册 worker",
    )
    rounded_box(d, (80, 410, 380, 590), "1. 平台校验", "PD deployment\nH20 / 资源 / 镜像", BLUE, BLUE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (610, 260, 910, 440), "2a. 创建 Prefill", "太极 H20 GPU Task\nrole=prefill", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (610, 590, 910, 770), "2b. 创建 Decode", "太极 H20 GPU Task\nrole=decode", PINK, PINK_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1135, 410, 1435, 590), "3. 等待 P/D Ready", "太极返回 IP\n/health /metrics OK", CYAN, CYAN_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1600, 410, 1900, 590), "4. 启动 SMG + 注册", "WWKE CPU 容器\n控制器调 /workers", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1600, 720, 1900, 880), "5. 域名接入", "平台级 base URL\n监控 target 生效", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)

    arrow(d, (380, 500), (610, 350), label="并行")
    arrow(d, (380, 500), (610, 680), label="并行", label_offset=(-10, 18))
    arrow(d, (910, 350), (1135, 470), label="ready")
    arrow(d, (910, 680), (1135, 530), label="ready", label_offset=(-20, 18))
    arrow(d, (1435, 500), (1600, 500), label="注册依赖")
    arrow(d, (1750, 590), (1750, 720), label="Service/Ingress")

    rounded_box(d, (250, 850, 650, 970), "失败处理", "任一角色健康失败\n本次部署失败，人工重建 Task", YELLOW, YELLOW_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (760, 850, 1220, 970), "最小健康检查", "端口可连 /health /server_info /metrics\nPD 可加 /v1/loads?include=disagg", BLUE, BLUE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1240, 820, 1560, 990), "输出", "Router endpoint\n压测命令\nSMG metrics targets", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)
    save(img, "taiji_pd_launch_sequence.jpg")


def monitoring_architecture():
    img, d = canvas(
        1700,
        1080,
        "Prometheus 监控架构",
        "独立 Prometheus 服务负责真实监控面板；SMG 提供网关指标和 worker engine 聚合指标",
    )
    group_box(d, (80, 180, 1540, 960), "Prometheus 监控板块")
    rounded_box(d, (155, 300, 455, 455), "SMG Metrics", "/metrics: gateway\n/engine_metrics: worker", GREEN, GREEN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (155, 555, 455, 710), "Worker\n/metrics", "engine 指标\n由 SMG fan-out", BLUE, BLUE_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (155, 805, 455, 935), "GPU / Host", "已有系统\nDCGM / NVML\nnode exporter", GRAY, "#64748b", title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (660, 455, 1000, 665), "Prometheus\nService", "独立部署\nscrape manager\nTSDB + query API", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (660, 780, 1000, 920), "Prometheus\nUI / API", "/api/v1/query\n/api/v1/query_range", CYAN, CYAN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (1200, 585, 1415, 785), "前端\nPrometheus 面板", "真实指标看板\n跳转或嵌入", CYAN, CYAN_D, title_font=F_SMALL, body_font=F_TINY)

    arrow(d, (455, 630), (660, 560), label="fan-out", label_offset=(-35, -42), dashed=True)
    arrow(d, (455, 380), (660, 500), GREEN_D, label="scrape SMG", label_offset=(-60, -35))
    arrow(d, (455, 870), (660, 620), label="scrape GPU", label_offset=(-60, 10))
    arrow(d, (830, 665), (830, 780), label="query")
    arrow(d, (1000, 850), (1200, 690), label="dashboard")
    save(img, "taiji_monitoring_architecture.jpg")


def profile_architecture():
    img, d = canvas(
        1800,
        1120,
        "Profile + Perfetto 架构",
        "Profile API 直连 worker 触发 profile；trace 落 WWFS；前端下载 trace 后用 Perfetto 本地打开",
    )
    group_box(d, (80, 180, 1700, 980), "Profile + Perfetto 板块")
    rounded_box(d, (160, 300, 455, 455), "前端\nProfile 面板", "session\n参数 / 结果", CYAN, CYAN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (160, 570, 455, 725), "Profile API", "start / stop\ntrace index\n下载 trace", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (160, 835, 455, 960), "Endpoint Store", "查 worker\nprofile target", YELLOW, YELLOW_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (715, 570, 1035, 725), "Worker\nprofile endpoint", "/start_profile\n/stop_profile", BLUE, BLUE_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (715, 825, 1035, 990), "WWFS Profile\n目录", "trace 文件\nmetadata\nbench result", GREEN, GREEN_D, title_font=F_BODY, body_font=F_TINY)
    rounded_box(d, (1295, 650, 1505, 830), "Perfetto\nUI", "Open trace file\n本地文件分析", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_TINY)

    arrow(d, (307, 455), (307, 570), label="创建 session")
    arrow(d, (455, 650), (715, 650), label="trigger")
    arrow(d, (307, 725), (307, 835), label="查目标", dashed=True)
    arrow(d, (875, 725), (875, 825), ORANGE_D, label="写 trace", dashed=True)
    arrow(d, (455, 700), (715, 885), ORANGE_D, label="读取并下载", dashed=True, label_offset=(-30, 12))
    poly_arrow(d, [(455, 377), (615, 377), (615, 255), (1400, 255), (1400, 650)], PURPLE_D, label="下载后本地打开", label_at=2, label_offset=(90, -34), dashed=True)
    save(img, "taiji_profile_architecture.jpg")


def scaling_flow():
    img, d = canvas(
        2100,
        1120,
        "扩缩容闭环",
        "扩缩容不是调度器状态机；平台负责先改资源，再由控制器注册/摘除 SMG 流量",
    )
    rounded_box(d, (80, 245, 340, 425), "触发", "人工操作\nSLA 告警\n容量计划", BLUE, BLUE_D)
    rounded_box(d, (485, 245, 785, 425), "平台控制器", "选择 GPU/CPU 接口\n生成扩缩容请求", CYAN, CYAN_D)

    group_box(d, (925, 170, 1990, 520), "扩容")
    rounded_box(d, (990, 245, 1215, 405), "太极 / WWKE", "创建新容器\n或增加副本", PURPLE, PURPLE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1350, 245, 1575, 405), "Endpoint\nStore", "新 endpoint\nready", YELLOW, YELLOW_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1710, 245, 1935, 405), "平台控制器\nSMG metrics", "注册 backend\n指标自动出现", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)

    group_box(d, (925, 575, 1990, 945), "缩容")
    rounded_box(d, (990, 665, 1215, 825), "Draining", "停止新流量\n等待请求归零", ORANGE, ORANGE_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1350, 665, 1575, 825), "太极 / WWKE", "停止容器\n释放资源", PINK, PINK_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (1710, 665, 1935, 825), "Endpoint Store\nPrometheus", "offline\nSMG 聚合消失", GRAY, "#64748b", title_font=F_BODY, body_font=F_SMALL)

    rounded_box(d, (80, 610, 340, 790), "PD 判定", "TTFT 高扩 Prefill\nTPOT 高扩 Decode\nRouter CPU 高扩 WWKE", YELLOW, YELLOW_D, title_font=F_BODY, body_font=F_SMALL)
    rounded_box(d, (485, 610, 785, 790), "Regular 判定", "业务只走 Router\n扩 worker 或 router", GREEN, GREEN_D, title_font=F_BODY, body_font=F_SMALL)

    arrow(d, (340, 335), (485, 335))
    arrow(d, (785, 320), (990, 320), label="scale out")
    arrow(d, (1215, 325), (1350, 325))
    arrow(d, (1575, 325), (1710, 325))
    arrow(d, (785, 710), (990, 710), label="scale in")
    arrow(d, (1215, 745), (1350, 745), label="requests=0")
    arrow(d, (1575, 745), (1710, 745))
    arrow(d, (210, 610), (210, 425), label="指标")
    arrow(d, (340, 675), (485, 675))
    arrow(d, (635, 610), (635, 425), label="策略")
    save(img, "taiji_scaling_flow.jpg")


def main():
    overall_architecture()
    router_access()
    endpoint_registration()
    multinode_launch()
    pd_topology()
    pd_launch_sequence()
    monitoring_architecture()
    profile_architecture()
    scaling_flow()


if __name__ == "__main__":
    main()
