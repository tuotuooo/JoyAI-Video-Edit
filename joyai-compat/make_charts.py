"""Generate a single overview chart comparing quality and FPS across rounds.

Data sources: README.md (round 1-25 measurements), frame_metrics.py A/B runs.
No external plotting dependency -- Pillow + Windows YaHei font only.
"""
from PIL import Image, ImageDraw, ImageFont

W, H = 1920, 1420
BG = (247, 249, 252)
CARD = (255, 255, 255)
INK = (28, 38, 56)
SUB = (105, 118, 140)
GRID = (226, 232, 241)
BLUE = (47, 108, 214)
BLUE_L = (174, 203, 246)
ORANGE = (232, 126, 42)
GREEN = (34, 158, 112)
RED = (214, 68, 68)
GRAY = (155, 165, 180)

FONT_REG = "C:/Windows/Fonts/msyh.ttc"
FONT_BOLD = "C:/Windows/Fonts/msyhbd.ttc"


def f(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


F_TITLE = f(38, True)
F_SUB = f(19)
F_PANEL = f(24, True)
F_LABEL = f(17)
F_SMALL = f(15)
F_NUM = f(18, True)
F_BIG = f(34, True)

img = Image.new("RGB", (W, H), BG)
d = ImageDraw.Draw(img)


def text(x, y, s, font=F_LABEL, fill=INK, anchor=None):
    d.text((x, y), s, font=font, fill=fill, anchor=anchor)


def panel(box, title, subtitle=""):
    d.rounded_rectangle(box, radius=16, fill=CARD, outline=(224, 230, 240), width=2)
    x0, y0, x1, y1 = box
    text(x0 + 26, y0 + 20, title, F_PANEL)
    if subtitle:
        text(x0 + 26, y0 + 54, subtitle, F_SMALL, SUB)
    return x0 + 26, y0 + (88 if subtitle else 68), x1 - 26, y1 - 24


# ---- Header ----------------------------------------------------------------
text(44, 34, "JoyAI 画质 × 帧率 对比总览", F_TITLE)
text(46, 86, "从最初可用快照到当前默认：帧率约 4.1×，同帧显示锐度 +181%，平坦区噪声反而更低", F_SUB, SUB)
d.rounded_rectangle((1450, 40, 1876, 106), radius=12, fill=(232, 243, 239), outline=(190, 226, 210), width=2)
text(1468, 52, "当前：360×192 / 2 步 / 26.29 fps", f(19, True), GREEN)
text(1468, 79, "输出 720×384 · CAS 门控 + 分块自适应 USM", F_SMALL, SUB)

# ---- Panel A: display-side quality -----------------------------------------
a = panel((40, 132, 950, 620),
          "A. 显示端画质演进（同批 33 帧确定性 A/B）",
          "q60 同帧对比；柱=lap_var 锐度（左轴），折线=平坦区局部噪声（右轴，越低越干净）")
ax0, ay0, ax1, ay1 = a[0] + 56, a[1] + 34, a[2] - 60, a[3] - 46
ra = [0, 70, 140, 210, 280]
def ya(v):
    return ay1 - (v / 280.0) * (ay1 - ay0)
def yn(v):
    return ay1 - ((v - 0.96) / 0.10) * (ay1 - ay0)
for v in ra:
    y = ya(v)
    d.line((ax0, y, ax1, y), fill=GRID, width=1)
    text(ax0 - 12, y, str(v), F_SMALL, SUB, "rm")
text(ax0 - 12, ay0 - 24, "lap_var", F_SMALL, SUB, "rm")
for v in [0.98, 1.00, 1.02, 1.04, 1.06]:
    text(ax1 + 12, yn(v), f"{v:.2f}", F_SMALL, ORANGE, "lm")
text(ax1 + 12, ay0 - 24, "噪声", F_SMALL, ORANGE, "lm")

qa = [
    ("全局 70/35 USM", 73.5, 1.033, GRAY, "起点"),
    ("12×12 分块增益", 111.3, 1.026, BLUE, "+51%"),
    ("CAS 门控 + 分块", 206.5, 1.007, GREEN, "+181% 采纳"),
]
bw = 130
xs = [ax0 + 100 + i * 225 for i in range(3)]
for x, (name, lv, nz, col, tag) in zip(xs, qa):
    y = ya(lv)
    d.rounded_rectangle((x - bw / 2, y, x + bw / 2, ay1), radius=7, fill=col)
    text(x, y - 34, f"{lv:g}", f(22, True), col, "mb")
    text(x, y - 12, tag, F_SMALL, SUB, "mb")
    text(x, ay1 + 12, name, F_LABEL, INK, "mt")
for i in range(len(qa) - 1):
    d.line((xs[i], yn(qa[i][2]), xs[i + 1], yn(qa[i + 1][2])), fill=ORANGE, width=3)
for x, (_, _, nz, _, _) in zip(xs, qa):
    y = yn(nz)
    d.ellipse((x - 6, y - 6, x + 6, y + 6), fill=ORANGE, outline=CARD, width=2)
    lbl = f"{nz:.3f}"
    bb = d.textbbox((0, 0), lbl, font=F_SMALL)
    tw = bb[2] - bb[0]
    d.rounded_rectangle((x - tw / 2 - 6, y - 35, x + tw / 2 + 6, y - 13), radius=5, fill=CARD)
    text(x, y - 16, lbl, F_SMALL, ORANGE, "mb")
text(a[0] + 10, a[3] - 6, "可选更锐档 c10_hi10：lap_var 463.3 / 噪声 1.034（PSNR 33.1 dB，未采纳）", F_SMALL, SUB)

# ---- Panel B: FPS evolution ------------------------------------------------
b = panel((980, 132, 1880, 620),
          "B. 实测 live 帧率演进",
          "全部为本机 RTX Spark N1X websocket 持续推帧实测；虚线 = 25 fps 目标")
bx0, by0, bx1, by1 = b[0] + 56, b[1] + 34, b[2] - 22, b[3] - 52
def yb(v):
    return by1 - (v / 32.0) * (by1 - by0)
for v in [0, 8, 16, 24, 32]:
    y = yb(v)
    d.line((bx0, y, bx1, y), fill=GRID, width=1)
    text(bx0 - 12, y, str(v), F_SMALL, SUB, "rm")
y25 = yb(25)
for x in range(int(bx0), int(bx1), 14):
    d.line((x, y25, min(x + 8, bx1), y25), fill=RED, width=2)
text(bx0 + 6, y25 - 10, "25 fps 目标线", F_SMALL, RED, "lb")

fb = [
    ("4.2", "最初基线", "624×360\nbf16+shim", GRAY),
    ("6.4", "原生算子\n+FP8+Graph", "624×360", GRAY),
    ("10.4", "融合 VAE/KV", "576×336/3步", BLUE_L),
    ("28.41", "336×192/2步", "第18轮", BLUE_L),
    ("26.60", "360×192\n+分块增益", "第23轮", BLUE),
    ("26.29", "360×192\n+CAS 门控", "当前默认", GREEN),
]
step = (bx1 - bx0) / len(fb)
for i, (val, name, note, col) in enumerate(fb):
    cx = bx0 + step * (i + 0.5)
    v = float(val)
    y = yb(v)
    w = 76
    d.rounded_rectangle((cx - w / 2, y, cx + w / 2, by1), radius=7, fill=col)
    text(cx, y - 10, val, f(20, True), col if i < 5 else GREEN, "mb")
    lines = name.split("\n")
    for j, ln in enumerate(lines):
        text(cx, by1 + 10 + j * 20, ln, F_SMALL, INK, "mt")
    text(cx, by1 + 56, note.replace("\n", " "), f(13), SUB, "mt")

# ---- Panel C: Pareto frontier ----------------------------------------------
c = panel((40, 648, 950, 1170),
          "C. 生成分辨率 × 帧率：硬帕累托前沿",
          "横轴=生成像素（MP），纵轴=实测帧率；红色为当前工作点，灰点为早期不同优化栈，仅供参照")
cx0, cy0, cx1, cy1 = c[0] + 64, c[1] + 28, c[2] - 32, c[3] - 52
def xp(mp):
    return cx0 + (mp - 0.02) / 0.24 * (cx1 - cx0)
def yp(fps):
    return cy1 - (fps - 4.0) / 32.0 * (cy1 - cy0)
for fps in [8, 16, 24, 32]:
    y = yp(fps)
    d.line((cx0, y, cx1, y), fill=GRID, width=1)
    text(cx0 - 12, y, str(fps), F_SMALL, SUB, "rm")
for mp in [0.05, 0.10, 0.15, 0.20]:
    x = xp(mp)
    d.line((x, cy0, x, cy1), fill=GRID, width=1)
    text(x, cy1 + 10, f"{mp:.2f}", F_SMALL, SUB, "mt")
text(cx0 - 12, cy0 - 22, "fps", F_SMALL, SUB, "rm")
text(cx1, cy1 + 32, "生成像素 MP", F_SMALL, SUB, "rb")
y25c = yp(25)
for x in range(int(cx0), int(cx1), 14):
    d.line((x, y25c, min(x + 8, cx1), y25c), fill=(236, 160, 160), width=2)

pts = [
    (0.2246, 6.4, "624×360/2 最初基线", GRAY, "rm", -14, -10),
    (0.1935, 10.4, "576×336/3", GRAY, "rm", -14, -10),
    (0.1037, 14.95, "432×240/3", GRAY, "lm", 14, 0),
    (0.0829, 21.39, "384×216/2", BLUE_L, "lm", 14, 0),
    (0.0484, 28.41, "336×192/2", BLUE, "rb", -12, -6),
    (0.0726, 25.32, "336×216/2 (sweep)", ORANGE, "lb", 14, -12),
    (0.0737, 25.06, "384×192/2 (sweep)", ORANGE, "lt", 14, 10),
    (0.0691, 26.29, "360×192/2 当前", RED, "rt", -12, 12),
]
for mp, fps, lab, col, anch, dx, dy in pts:
    x, y = xp(mp), yp(fps)
    r = 10 if "当前" in lab else 7
    d.ellipse((x - r, y - r, x + r, y + r), fill=col, outline=CARD, width=2)
    lbl = f"{lab} · {fps:g}"
    if "当前" in lab:
        fnt = f(15, True)
        bb = d.textbbox((0, 0), lbl, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.rounded_rectangle((x + dx - tw - 8, y + dy - 2, x + dx + 6, y + dy + th + 4),
                            radius=5, fill=CARD, outline=(245, 200, 200), width=1)
    text(x + dx, y + dy, lbl, f(15, "当前" in lab), col, anch)
text(c[0] + 10, c[3] - 4, "结论：360×192 是守住 ≥25 fps 的最高像素档；再往上必须牺牲帧率来换真实细节", F_SMALL, SUB)

# ---- Panel D: original vs now ----------------------------------------------
e = panel((980, 648, 1880, 1170),
          "D. 最初项目 vs 现在",
          "最初可用快照 f0f6361（2026-12-21）与当前默认 296cf08 对照")
tx, ty = e[0] + 4, e[1] + 4
col1, col2, col3 = tx + 214, tx + 446, tx + 480
d.rounded_rectangle((tx, ty, e[2], ty + 44), radius=8, fill=(235, 241, 250))
text(tx + 16, ty + 10, "维度", f(17, True), INK)
text(col1, ty + 10, "最初项目", f(17, True), SUB)
text(col3, ty + 10, "现在", f(17, True), GREEN)
rows = [
    ("默认生成规格", "624×360 / 2 步 / 24 fps", "360×192 / 2 步 / 30 fps"),
    ("实测 live 帧率", "6.4 fps（纯 shim 4.2）", "26.29 fps（约 4.1×）"),
    ("输出画面", "624×360 · H.264 crf20", "720×384 · MJPEG q92"),
    ("显示端锐度", "73.5（同帧 A/B 起点）", "206.5（+181%，无光晕）"),
    ("平坦区噪声", "1.033（全局 USM）", "1.007（CAS 门控，更低）"),
    ("VAE 精度", "bf16（59.4 dB）", "fp16（68.4 dB，同速）"),
    ("“对焦”提示", "24 帧稳定 / 600 帧重置", "12 帧稳定 / 1800 帧重置"),
    ("GPU 显存", "37.8 GiB", "64 GB 专用 / 109.7 GiB"),
]
yy = ty + 52
for i, (k, old, new) in enumerate(rows):
    if i % 2 == 0:
        d.rectangle((tx, yy - 4, e[2], yy + 46), fill=(249, 251, 254))
    text(tx + 16, yy + 8, k, F_LABEL, INK)
    text(col1, yy + 8, old, F_LABEL, SUB)
    text(col2, yy + 8, "→", F_LABEL, GRAY)
    text(col3, yy + 8, new, f(17, True), GREEN if i in (1, 3, 4, 5) else INK)
    yy += 50
text(tx + 16, yy + 12, "底层：NVRTC 融合内核 / 静态 FP8 / CUDA Graph / 静态文本 KV / 融合 KV，均 env-gated 可回滚", F_SMALL, SUB)

# ---- Footer ----------------------------------------------------------------
d.rounded_rectangle((40, 1200, 1880, 1378), radius=14, fill=(255, 251, 240), outline=(238, 222, 186), width=2)
text(66, 1218, "读图要点", f(20, True), ORANGE)
notes = [
    "1. 真实细节上限由「生成分辨率 × 步数」决定：360×192/2 是当前 ≥25 fps 下最高像素档，576×336/3（约 10 fps）才明显增加真实纹理。",
    "2. 显示端后处理（2× 双三次 + 12×12 分块增益 + 3×3 CAS 门控）只治「越锐越糊/塑料感」，把同帧锐度拉高 181% 且平坦区噪声反而下降，不凭空造细节。",
    "3. 已验证的负结果：sigma 往均匀挪（掉色掉纹理）、3 步 + 近似 KV（2 步蒸馏模型走出训练分布，约 15 fps）、384×216/2（live 21.4 fps，nvJPEG 周期抖动）。",
    "4. 一键回退：JOYOMNI_POST_CAS=0 退回纯分块增益；再叠加 JOYOMNI_POST_TILE_HI=0 退回全局 USM。所有官方代码改动均由 JOYOMNI_* 开关控制。",
]
for i, s in enumerate(notes):
    text(66, 1252 + i * 29, s, F_SMALL, INK)

img.save("quality_fps_overview.png")
print("saved quality_fps_overview.png", img.size)
