# DanmuRenderLab

一个面向本地视频播放场景的弹幕多特征定制渲染实验原型。项目仅使用 Python 3.10+ 标准库实现，核心逻辑与测试均可离线运行，不依赖任何第三方库。

## 功能概览

- **标准弹幕 JSON 解析**：兼容 `time`、`mode`、`color`、`user`、`text` 字段，支持顶层数组或 `comments` 对象包装，并对异常条目给出跳过警告。
- **多维特征提取**：计算滑动时间窗内的弹幕密度曲线与峰值，结合关键词/热词权重生成热度分数，并匹配帧级亮度与显著性区域。
- **动态样式映射**：根据热度缩放字号、按密度与热度调整透明度，并根据画面亮度、文本对比度和显著性补偿描边宽度与描边颜色。
- **自适应布局**：对滚动、顶部固定、底部固定三类弹幕进行碰撞检测与轨道分配，在无碰撞轨道中优先避开画面显著性区域。
- **ASS 导出**：生成包含 `[Script Info]`、`[V4+ Styles]`、`[Events]` 的合法 `.ass` 字幕文件，支持 `\move`、`\pos`、字号、透明度、颜色和描边覆盖标签。
- **CLI 与统计报告**：一条命令完成解析、特征提取、样式映射、布局和导出，输出耗时、密度峰值、碰撞、显著性避让和轨道使用统计。

## 目录结构

```text
DanmuRenderLab/
├── README.md
├── LICENSE
├── .gitignore
├── config/
│   └── default_profile.json
├── samples/
│   ├── sample_comments.json
│   └── frame_saliency.json
├── src/
│   └── danmu_lab/
│       ├── __init__.py
│       ├── schema.py
│       ├── ingest.py
│       ├── features.py
│       ├── style_mapper.py
│       ├── layout.py
│       ├── ass_exporter.py
│       └── cli.py
└── tests/
    └── test_pipeline.py
```

## 快速开始

在项目根目录执行可编辑安装（零第三方运行时依赖）：

```bash
python -m pip install -e .

# 安装后直接运行 CLI，默认输出 out/preview.ass 和 out/report.json
danmu-render-lab

# 指定输入输出路径
danmu-render-lab \
  --comments samples/sample_comments.json \
  --frames samples/frame_saliency.json \
  --profile config/default_profile.json \
  --output out/preview.ass \
  --report out/report.json
```

也可以不安装，直接通过模块或脚本入口运行：

```bash
# 通过模块入口运行
PYTHONPATH=src python -m danmu_lab.cli

# 或直接运行脚本入口
python src/danmu_lab/cli.py
```

运行单元测试：

```bash
python -m unittest discover -s tests -v
```

测试不依赖 `PYTHONPATH`，测试文件会自动把 `src/` 加入模块搜索路径。

## 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--comments` | `samples/sample_comments.json` | 标准弹幕 JSON 路径 |
| `--frames` | 仅未指定 `--comments` 时默认 `samples/frame_saliency.json`，否则不加载帧数据 | 帧级亮度/显著性 JSON 路径 |
| `--no-frames` | `false` | 显式禁用帧级亮度/显著性数据，使用中性默认值 |
| `--profile` | `config/default_profile.json` | 渲染策略配置路径 |
| `--output` | `out/preview.ass` | 输出的 ASS 字幕文件路径 |
| `--report` | `out/report.json` | 输出的 JSON 统计报告路径 |
| `--allow-empty` | `false` | 当所有输入弹幕均被跳过时仍返回退出码 `0`（默认返回 `2`） |

## 输入数据格式

### 弹幕样本

标准弹幕 JSON 为对象数组，每个对象包含：

```json
{
  "time": 8.0,
  "mode": 1,
  "color": 16776960,
  "user": "viewer_01",
  "text": "高能"
}
```

- `time`：出现时间（秒，非负）。
- `mode`：`1`/`2`/`3` 为滚动弹幕，`5` 为顶部固定弹幕，`4` 为底部固定弹幕；其他模式会被跳过并记录警告。
- `color`：RGB 整数（`0..0xFFFFFF`，兼容整数值浮点数），也兼容 `#RGB`、`#RRGGBB` 或 `0xRRGGBB` 字符串；缺省或 `null` 时默认为 `0xFFFFFF`。
- `user`：可选，缺省为空字符串。
- `text`：弹幕文本，必填且不能为空。

### 帧级亮度与显著性

```json
{
  "video": {
    "duration": 24.0,
    "width": 1920,
    "height": 1080
  },
  "frames": [
    {
      "time": 8.0,
      "brightness": 0.55,
      "saliency": 0.78,
      "regions": [
        {
          "x": 0.15,
          "y": 0.05,
          "width": 0.7,
          "height": 0.28,
          "score": 0.78
        }
      ]
    }
  ]
}
```

- `brightness` 与 `saliency` 取值范围为 `0..1`。
- `regions` 使用归一化坐标，要求矩形完整落在 `0..1` 画面范围内。
- 弹幕按出现时间匹配最近的一帧样本。

### 渲染策略配置

`config/default_profile.json` 分为以下部分：

- `screen`：输出分辨率。
- `font`：字体名称、基础/最小/最大字号与行高比例。
- `margins`：画面边距。
- `layout`：滚动速度、滚动间距、固定弹幕时长、显著性避让惩罚与阈值。
- `features`：密度窗口、采样步长、密度饱和值、热度权重与关键词表。
- `style`：透明度衰减参数与描边补偿参数。

## 管线说明

1. **解析与校验**（`ingest.py`）：加载弹幕、帧特征和配置，按时间排序并重新编号。
2. **特征提取**（`features.py`）：
   - 以每个时间点为中心统计窗口内弹幕数量，得到密度曲线与峰值；
   - 对文本做大小写折叠后的关键词匹配并累加权重；
   - 将密度比例与关键词权重加权为 `hot_score`；
   - 匹配最近帧的亮度、显著性和区域列表。
3. **样式映射**（`style_mapper.py`）：
   - 字号随 `hot_score` 在基础字号与最大字号之间缩放；
   - 透明度随密度升高而衰减，但高热度弹幕保持清晰；
   - 根据背景亮度与文本相对亮度选择黑色或白色描边，并按亮度、对比度差距和显著性增加描边宽度。
4. **自适应布局**（`layout.py`）：
   - 按最大字号与行高比例划分轨道；
   - 滚动弹幕按恒定速度计算文本宽度与占用时间，检测同轨前后重叠；
   - 固定弹幕按时间区间检测同轨重叠；
   - 在所有无碰撞轨道中选择显著性代价最低的一条；当轨道全部被占用时选择冲突与显著性综合代价最低的轨道，并记录冲突数量；
   - 输出每条弹幕的轨道、坐标、起止时间、冲突数和显著性代价。
5. **ASS 导出**（`ass_exporter.py`）：把布局结果转换为带动态覆盖标签的 `Dialogue` 行，并对文本中的花括号、反斜杠和换行进行转义。
6. **CLI 报告**（`cli.py`）：写出 `.ass` 与 JSON 报告，并在终端打印密度峰值、轨道数、碰撞数、显著性避让数和耗时。

## 输出报告字段

`report.json` 包含：

- `inputs`：弹幕数量、帧数量与解析警告。
- `features`：密度峰值、峰值时间、平均密度、平均热度。
- `styles`：字号、透明度、描边宽度的最小/最大值。
- `layout`：轨道数量、碰撞总数、存在冲突的弹幕数、避开显著性的弹幕数、平均显著性代价、各类型各轨道使用次数、时间线结束时间。
- `output`：ASS 文件路径与事件数量。
- `elapsed_ms`：整条管线耗时（毫秒）。

## 许可证

本项目采用 MIT License，详见 [LICENSE](LICENSE)。
