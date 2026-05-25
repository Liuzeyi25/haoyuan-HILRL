
# 开发环境配置指南

# 软件安装与环境配置

## 1. 安装 Anaconda

前往官网下载并安装 Anaconda：

https://www.anaconda.com/download#

安装完成后，打开终端（macOS/Linux）或 Anaconda Prompt（Windows），验证安装：

```bash
conda --version
```

---

## 2. 安装 VS Code

前往官网下载并安装 Visual Studio Code：

https://code.visualstudio.com/

---

## 3. 在 VS Code 中安装扩展

打开 VS Code，点击左侧活动栏的「扩展」图标（或按 `Ctrl+Shift+X` / `Cmd+Shift+X`），搜索并安装以下扩展：

| 扩展名 | 说明 |
|--------|------|
| **Python**（Microsoft） | Python 语言支持、调试、IntelliSense |
| **GitHub Copilot**（GitHub） | AI 代码补全助手 |
| **GitHub Copilot Chat**（GitHub） | AI 对话式编程助手（推荐一并安装） |

安装 Copilot 后需要登录 GitHub 账号并完成授权。

---

## 4. 用 environment_general.yml 创建 conda 环境

将本仓库克隆到本地后，在终端中进入项目根目录，执行：

```bash
conda env create -f environment_general.yml
```

该命令会自动创建名为 `general` 的 conda 环境并安装所有依赖，等待完成后激活：

```bash
conda activate general
```

如果环境已存在需要更新，使用：

```bash
conda env update -f environment_general.yml --prune
```

---

## 5. 在 VS Code 中选择 conda 解释器

1. 打开 VS Code，按 `Ctrl+Shift+P`（macOS 为 `Cmd+Shift+P`）打开命令面板
2. 输入并选择 **Python: Select Interpreter**
3. 在列表中找到 `general` 环境，路径形如：
   ```
   ~/miniconda3/envs/general/bin/python
   ```
   或
   ```
   ~/anaconda3/envs/general/bin/python
   ```
4. 点击选中，VS Code 右下角状态栏会显示当前 Python 版本和环境名

此后在 VS Code 内打开终端（ `Ctrl+`` ` ），终端会自动激活 `general` 环境。



#  运行视频转化脚本

1. 用已经保存模型的critic网络推理轨迹，并将视觉观察与Q value可视化为视频  (部分已完成)
保存路径为：
Insert Block：figure_script/output/insert_block_videos
Pick banana：figure_script/output/pick_banana_videos
Press Button：figure_script/output/press_button_videos
Pick and Place：figure_script/output/pick_and_place_videos
Assembly：figure_script/output/assembly_videos

2. 选择推理效果比较好的曲线，记录在对应视频路径下的log中，判断原则如下：
a. 我们的方法推理出的Q值基本与回退/犹豫相吻合
b. 我们的方法Q值低于MC，且回退过程更加明显，return而对比方法的Q值高于MC return，这个判断条件可能存在部分区间高于MC return而部分区间高于MC return，这种时情况可以优先判断曲线中间部分的情况，中间部分的吻合优先级高于两端
c. 我们的曲线不要存在太大的低估情况

# 运行task 20 trajectory plot绘制脚本
1. 脚本路径为：figure_script/q_overestimation_bc_figure.py

2. 修改脚本配置文件
# =============================================================================
# CONFIG - Insert Block
# =============================================================================

修改模型信息：
模型路径：
CHECKPOINT_BASELINE = "figure_script/exp_data/insert_block/ckpt_baseline/checkpoint_16000"
CHECKPOINT_OURS = "figure_script/exp_data/insert_block/ckpt_ours/checkpoint_12000"
# 重点可视化的轨迹 ID
# TRAJ_DETAIL_ID = 9445
TRAJ_DETAIL_ID = 8334
# 目标轨迹 ID - Insert Block
TARGET_IDS = [
    3576,
    3737,
    4028,
    4668,
    4943,
    5199,
    6137,
    8334,
    8624,
    8793,
    8928,
    9515,
    9809,
    10512,
    10088,
    3093,
    8450,
    11518,
    9231,
    11325,
]

修改setup_mode:
insertion和press button 修改为：SETUP_MODE = "single-arm-fixed-gripper"
其他三个修改为：SETUP_MODE = "single-arm-learned-gripper"

3. 运行脚本查看结果，记录两个方法与MC return相比的平均差值





