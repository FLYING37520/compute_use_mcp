# GUI_MCP

GUI_MCP 是一个 Windows 优先的本地 MCP stdio 服务，为大模型提供屏幕截图、GPA 图标检测、RapidOCR 文本识别、透明识别叠加层，以及真实鼠标键盘操作。

[在哔哩哔哩观看项目介绍与操作实录](https://www.bilibili.com/video/BV11RSMz3EJj/)

## 环境与启动

项目按 Python 3.12 和当前验证依赖版本配置。使用本机指定环境：

```powershell
& 'C:\ProgramData\Miniconda3\envs\py312\python.exe' -m pip install -e .
& 'C:\ProgramData\Miniconda3\envs\py312\python.exe' -m gui_mcp
```

`stdout` 只传输 MCP 协议，日志写入 `stderr`。MCP 客户端可使用如下本机进程配置；字段外壳按客户端自己的配置格式放置：

```json
{
  "command": "C:\\ProgramData\\Miniconda3\\envs\\py312\\python.exe",
  "args": ["-m", "gui_mcp"],
  "env": {
    "GUI_MCP_MODEL_DIR": "C:\\Users\\1\\Desktop\\workspace\\GUI_MCP\\GPA_GUI_model"
  }
}
```

无需安装项目也可在仓库中测试：

```powershell
$env:PYTHONPATH = 'C:\Users\1\Desktop\workspace\GUI_MCP\src'
& 'C:\ProgramData\Miniconda3\envs\py312\python.exe' -m gui_mcp
```

## MCP 工具

- `get_gui_status`：显示器、DPI、实际 ONNX Provider、模型和叠加层状态。
- `observe_screen`：返回保持原分辨率的 JPEG quality 40 截图与统一元素列表。
- `find_text`：按 `exact`、`contains` 或 `regex` 查询 OCR 文本。
- `set_detection_overlay`：开关低透明度、鼠标穿透的识别框。
- `draw_overlay`：只绘制短暂的操作意图或用户指引，不执行任何真实输入。
- `mouse_click`、`mouse_move`、`mouse_drag`：真实鼠标操作。
- `type_text`：使用 Win32 Unicode 输入，不占用剪贴板。
- `press_keys`：执行组合键或按键序列。

坐标目标格式为 `{"x": 100, "y": 200}`。元素目标格式为：

```json
{
  "observation_id": "observe_screen 返回的 ID",
  "element_id": "t1",
  "offset_x": 0,
  "offset_y": 0
}
```

元素目标在实际操作前一定会重新截屏识别。文字按内容和几何位置匹配；图标按新检测框、几何位置与局部图像相似度验证。目标消失或存在歧义时返回错误，不进行输入。

### 独立绘制操作意图

`draw_overlay` 支持 `click`、`double_click`、`hover`、`drag`、`keyboard` 和 `text` 六种样式，默认显示 0.5 秒，然后恢复之前的识别叠加层。该工具绝不会调用 Win32 `SendInput`。

点击位置指引示例：

```json
{
  "kind": "click",
  "target": {"x": 800, "y": 500},
  "text": "点击这里打开设置",
  "duration": 0.5
}
```

拖动路径指引使用 `start` 和 `end`；键盘说明可省略目标并显示在当前鼠标位置；无法归类的指引使用 `kind="text"`，未给目标时显示在屏幕中央。元素引用会在绘制前重新识别，但只用于确定绘制位置。

## 配置

以下环境变量均为可选：

| 变量 | 默认值 | 说明 |
|---|---:|---|
| `GUI_MCP_MODEL_DIR` | 仓库的 `GPA_GUI_model` | GPA ONNX 模型目录 |
| `GUI_MCP_DETECTOR_SIZE` | `960` | `640`、`960` 或 `1280` |
| `GUI_MCP_CONFIDENCE` | `0.05` | GPA 置信度阈值 |
| `GUI_MCP_IOU` | `0.7` | NMS IoU 阈值 |
| `GUI_MCP_JPEG_QUALITY` | `40` | 返回截图质量，保持原始分辨率 |
| `GUI_MCP_SNAPSHOT_LIMIT` | `8` | 内存快照数量 |
| `GUI_MCP_OVERLAY_OPACITY` | `0.25` | 识别叠加层透明度 |
| `GUI_MCP_PREVIEW_DELAY` | `0.5` | 文档默认预演延迟；工具参数可覆盖 |

当前环境只提供 `CPUExecutionProvider`。服务会在 `get_gui_status` 中报告真实 Provider，不会静默更换包版本。

## 安全边界

所有真实输入工具默认 `preview=true`、`preview_delay=0.5`，并在 MCP schema 中标记为 destructive/open-world。点击、双击、悬浮、拖动和键盘操作会使用对应意图样式进行操作前宣告；只有调用方显式设置 `preview=false` 才会关闭宣告。原始坐标只做虚拟桌面边界检查，无法验证坐标所指对象，优先使用 `observation_id + element_id`。

错误码包括：`OBSERVATION_NOT_FOUND`、`STALE_TARGET`、`AMBIGUOUS_TARGET`、`OUT_OF_BOUNDS`、`VISION_FAILED`、`OVERLAY_UNAVAILABLE` 和 `INPUT_FAILED`。

## 测试

```powershell
$env:PYTHONPATH = 'C:\Users\1\Desktop\workspace\GUI_MCP\src'
& 'C:\ProgramData\Miniconda3\envs\py312\python.exe' -m pytest -q
```

真实输入只应对专用验收窗口执行：

```powershell
& 'C:\ProgramData\Miniconda3\envs\py312\python.exe' tests\manual_acceptance.py
```

当前机器只有一个 2560×1440 屏幕。代码和单元测试覆盖虚拟桌面绝对坐标，但真实多屏、负坐标和混合 DPI 仍需在相应硬件上验收。

### 当前机器性能记录

960 档通过真实 MCP stdio 调用测得：普通屏幕完整观察约 1.289 秒、JPEG 约 150 KB；文字密集屏幕约 285 个元素时，连续五次为 3.278–4.183 秒，去除冷次后的最慢样本为 3.719 秒。性能随 OCR 文本数量变化，因此原定 3.5 秒目标在普通界面达到，但在极密集文本界面不能保证。项目保留 RapidOCR 默认 2000 像素最大边长；实测降低分辨率虽更快，但会改变文字识别结果，未以牺牲准确率的方式强行达标。

## 许可提示

模型目录 README 声明 MIT，但现有 ONNX 文件元数据包含 Ultralytics AGPL-3.0 标记。当前实现直接使用 ONNX Runtime，不依赖 Ultralytics Python 运行时；对外分发模型或程序前仍需确认权重的实际许可。详见 `THIRD_PARTY_NOTICES.md`。
