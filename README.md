# Active Stereo Grasping

**主动双目视觉引导的 Franka Panda 抓取实验** · Python 3.12 · CoppeliaSim 4.11 · YOLO26n-seg · OpenCV

当固定视角看不清苹果时，机器人能否通过调整图像尺度、放大局部区域和改变视角完成抓取？在相同的 30 个仿真摆位上，单次检测完成 9 次跨桌放置，逐级复检完成 27 次。可选的 DeepSeek 接口将中文任务路由到预定义技能。

![室内场景的 Blender 渲染](docs/room.png)

| 第二次换位后的定位 | 物理夹持抬升 | 右桌放置 |
|---|---|---|
| ![定位](docs/locate.png) | ![抬升](docs/lift.png) | ![放置](docs/place.png) |

## 先看实验

无需安装模拟器或联网，在仓库根目录运行 `python check_results.py` 即可核对配对位置、推理次数、成功数和平均放置误差。查看 [基线](results/baseline.csv)、[主动复检](results/active.csv)、[103 次推理](results/attempts.csv) 和 [预设位置](results/plan.json)。

| 指标 | 固定视角首检 | 主动复检 |
|---|---:|---:|
| 任务成功 | 9/30 | 27/30 |
| 出手后完成放置 | 9/9 | 27/27 |
| 有效估计的平均三维误差 | 3.83 mm（14 次） | 3.47 mm（30 次） |
| 成功组平均放置误差 | 3.12 mm | 2.99 mm |
| 成功组平均墙钟时间 | 11.12 s | 11.46 s |

主动组按首次通过阶段计数，首检 9 次、多尺度 14 次、局部放大 1 次、第一次换位 1 次、第二次换位 2 次。第 10、20、21 轮低于 0.40 门槛，未出手。每轮最多 12 次推理和一次机械抓取。成功要求完成动作、苹果在右桌、水平偏差小于 30 mm、中心高度 785–810 mm、末速度低于 10 mm/s。

两组使用同一批位置和同一场景。局部裁剪针对红色果体，光照和物体外观固定。结果仅代表这组配对实验。仿真直接切换相机架位姿，未计真实设备运动时间。语言模型未参与这两组基准实验。

## Windows 快速开始

使用带图形桌面的 Windows、Python 3.12 和 [CoppeliaSim](https://www.coppeliarobotics.com/) 4.11.0 rev. 2。需保留软件自带的 ZeroMQ 服务器、Python 客户端、FrankaEmikaPanda 和 Franka gripper。关闭其他占用 23000 端口的实例。以下为 PowerShell 命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 仅当安装目录不同才需要修改
$env:COPPELIASIM_ROOT = 'C:\Program Files\CoppeliaRobotics\CoppeliaSimEdu'
.\.venv\Scripts\python.exe indoor\build_scene.py
```

重建脚本从本地模型库和仓库中的房间网格生成 `indoor/IndoorStereo.ttt`，不会覆盖已有场景。若模拟器提示找不到 Python，在 CoppeliaSim 用户设置中把 defaultInterpreters.python 指向虚拟环境的 python.exe。

从 Ultralytics 官方发布页[下载 yolo26n-seg.pt](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n-seg.pt)，将文件放到 `indoor/models/yolo26n-seg.pt`。本次实验文件的 SHA-256 为 `361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f`。权重、二进制场景和本地密钥均不在 Git 中。

```powershell
# 离线定位，或运行一次双目抓取
.\.venv\Scripts\python.exe indoor\deepseek_robot.py --demo locate
.\.venv\Scripts\python.exe indoor\deepseek_robot.py --demo transfer
```

每次运行会新建仿真实例，执行后退出。图像、动作和结果写入 `indoor/deepseek_runs/`。仅适用于仿真。默认使用 CPU。

## 可选中文指令

通过 DEEPSEEK_API_KEY 环境变量提供密钥，或在本机控制台按提示隐藏输入。DEEPSEEK_MODEL 默认值为 deepseek-flash。在线模式将任务文本和工具定义发送至 DeepSeek 并产生 API 费用。图像与点云在本地处理。任务文字会写入本机运行记录。

```powershell
.\.venv\Scripts\python.exe indoor\deepseek_robot.py --plan-only "定位杯子"
.\.venv\Scripts\python.exe indoor\deepseek_robot.py "把苹果搬到右桌"
```

工具支持定位苹果、杯子、香蕉和蓝笔。搬运技能只处理苹果到右桌。DeepSeek 选择技能，视觉和运动控制由本地算法执行。该架构属于模块化具身智能系统，尚未训练端到端 VLA 策略。

## 复现实验

按顺序执行。每组会自动启动和退出仿真。预留数 GB 的输出空间。计算结果受渲染器、软件版本和物理求解器影响。

```powershell
.\.venv\Scripts\python.exe indoor\random30.py
.\.venv\Scripts\python.exe indoor\analyze30.py
.\.venv\Scripts\python.exe indoor\active30.py
.\.venv\Scripts\python.exe indoor\active_report.py
```

结果位于 `indoor/apple30/` 和 `indoor/active30/report.html`。脚本跳过已有 record.json 的轮次。重新开始前请另存这两个目录。报告会核对同轮两组初始左图是否一致。

- [视觉搜索](indoor/active_search.py) 使用 800 → 512 → 640 → 512 像素方形裁剪放大至 640，最多切换两个额外视角。
- [双目匹配](indoor/bench_match.py) 通过 StereoSGBM 和左右一致性检查重建点云。相机基线 120 mm，分辨率 1280 × 960。
- [三维定位](indoor/bench_vision.py) 使用已知桌面高度和球面拟合。坐标为世界系下的米，结果表以毫米计。
- [机械控制](indoor/bench_motion.py) 使用数值逆运动学和带托边的夹爪。苹果位姿真值仅用于摆位和事后评估。
- [Blender 脚本](indoor/studio.py) 可在场景重建生成 robot.json 后用 Blender 4.4 重新渲染。重建器读取已压缩的 meshes.json.gz。

## 发布说明

这是我的个人研究项目，记录我在双目视觉、主动感知和机械臂抓取方面的仿真实验。公开代码和实验数据是为了方便学习与交流，欢迎通过 Issues 分享复现结果或提出建议。
