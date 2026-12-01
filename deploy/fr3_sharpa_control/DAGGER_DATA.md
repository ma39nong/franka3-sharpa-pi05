# DAgger 数据闭环（通用规范 v0.5）

本仓库将控制事实、人工标注、质量等级和离线训练用途分开保存。原始 MCAP 保留，不根据策略成功率删包。
当前实现不修改机器人控制参数、不启动设备、不自动训练或更新模型。

## 录制结束后的结构化标注（M1）

DAgger 录制收尾后的评级弹窗填写任务结果、结束类型、轮次、场景、任务卡版本、操作员及逐次接管原因。
接管编号从实际写入录制的 `human_start` 收集，不能手工增加或猜测。
“填写／修改任务结果与接管原因”可以重新打开最近一条录制；每次保存检查 run_id/revision，留下修改历史并重算 MCAP 校验和。
自由批注独立保存，不解析批注首行。

任务卡 YAML 由任务负责人准备。可复制 `task-card.example.yaml` 后修改成功判据、阶段、最长时长和失败登记表；示例不是实际任务授权。
弹窗填工作机上的 YAML 路径和对应 `task_card_ref`。失败编码必须已在卡内登记，不明原因使用登记过的 `F99_other`。
任务卡按内容哈希复制到保存父目录 `_shared/task-cards/<sha256>/configs/task_card.yaml`，episode 的 `assets.task_card_ref` 引用该副本。
原始任务卡移动后，清空弹窗路径可使用归档副本继续修改。

字段原样遵循 v0.5：

```json
{
  "task_result": "failure",
  "end_reason": "abort_unrecoverable",
  "dagger": {
    "round": 1,
    "scenario_tag": "ID",
    "operator_id": "op03",
    "task_card_ref": "tomato_harvest@3",
    "segments": [{"intervention_id": 1, "failure_code": "F01_left_pick_offset"}],
    "end_failure_code": "F02_left_pick_damage"
  }
}
```

任务结果只能由人确认。执行报错不再自动改写 `task_result`；原始停止原因保存在 `execution_stop_reason` 和 quality.execution。
success 必须对应 completed，abort_* / timeout 必须对应 failure，invalid 必须对应 unknown。
任务失败可评 A；运行/录制报错即使人工评 A，也不能绕过训练准入检查。
新录制的 DAgger 需要完整标注后才能开始下一条；旧包不自动迁移，不强行补上结果、轮次或失败原因。
旧包没有接管索引时仍能评级，结构化回填需先核对原始事件。

## 模型来源（M2）

MCAP 的 `source_id` 是本次执行计划中的绝对 checkpoint 路径；`recording_id` 单独保存 run_id。
`policy_identity` 保存 checkpoint、model_type 和模型元数据摘要；摘要不是权重文件哈希，不能用它判断同路径权重是否被覆盖。
新 DAgger 使用 `source_type=hg_dagger`，普通部署使用 eval；历史 dagger → hg_dagger、deployment → eval。
模式事件里的 model_version 继续保留，不能以此替代 episode 的 checkpoint 来源。

## 离线验收（M3）

先使用原有 `check_mcap` 完成格式检查。成功后额外生成绑定 episode_uid 和 manifest 哈希的 `dagger-format-validation.json`。
标注修改会改变 manifest，应重新运行格式检查，不复用过期报告。

```bash
python -m deploy.fr3_sharpa_control.check_mcap /data/A/episode10 --out /reports/episode10-format
python -m deploy.fr3_sharpa_control.check_dagger /data/A/episode10 \
  --task-card /configs/task_card.yaml --out /reports/episode10-dagger.json \
  --round-root /data
```

DAgger 验收检查标注完整/一致、接管连续配对、失败编码登记及任务卡副本、控制归属/模式、动作/状态命名与时间、校验和、来源、质量和运行错误。
最后一段仅中途停止允许缺少 human_end。completed 不允许未完成接管。
逐条告警包括时长、RESUMING 超过5秒、缺作废事件、目标速度/加速度尖峰和人工跟随低速比例。
`--round-root` 额外统计轮次内缺号、无效比例及操作员异常比例；未传时报告明确列出未检查项。
诊断阈值（3rad/s、50rad/s²、低速0.01rad/s）只用于离线提示，不是硬件安全限值或成功判据。
人工回放抽检和物理任务结果仍由人确认。

## MCAP→BC / RECAP（M4）

独立工具在本仓库实现，不依赖 subtask 转换分支。建议创建独立 Python 3.11 环境，安装 `dagger-export-requirements.txt`；不向运行中的机器人环境安装。

```bash
python -m deploy.fr3_sharpa_control.export_dagger_mcap /data/A/episode10 \
  --purpose bc --task-card /configs/task_card.yaml --out /datasets/episode10-bc \
  --format-report /reports/episode10-format/dagger-format-validation.json \
  --camera head=/devices/rig/cameras/head/color/image_h264 \
  --camera left_wrist=/devices/rig/cameras/left_wrist/color/image_h264 \
  --camera right_wrist=/devices/rig/cameras/right_wrist/color/image_h264
```

相机键与话题必须按实际设备配置填写，上述是示意。`--purpose recap` 生成另一份用途包。
输出为单源 episode 的 LeRobot v2.1 Parquet/MP4 目录，含任务索引、统计、逐组 excluded 子段、源文件哈希、原任务卡、验收报告及 `meta/platform_protocol.json`。
使用源 MCAP H.264 图像，因果取最近历史帧重采样到30Hz，并回读验证帧数。不会读取部署预览MP4，不会伪造人工阶段的第四路ROI。
四路模型须显式提供真实录制的第四路图像；缺少时先按既有定位器离线重建并另行验收，不能直接将三路包当成四路训练包。
当前导出 RGB 和58D本体/动作；触觉/深度仍在原 MCAP 中保留，本工具不将其作为模型训练特征导出。

默认按每个部位的原生样本切分：示教优先；RESUMING、hold 和每次重新开始跟随的前0.3秒排除；人工纠偏保留；接管前1秒 BC 排除、RECAP保留；其他策略帧 BC 默认排除、RECAP保留。
可用 `--follow-trim-s`、`--pre-takeover-s` 调整，参数随包保存。
BC 只有显式给出 `--latest-round N` 时才保留该轮成功轨迹的正常自主段，权重默认0.3；调用者须确认该值确实是最新轮次。
unknown 结果可导出人工 BC，不可导出 RECAP；C/D、运行或录制报错、评测数据、验收不通过的轨迹拒绝训练导出。
RECAP 输出 task_success 和 steps_to_end；steps_to_end 仅数未来未排除的策略时钟帧，advantage 不在采集端生成。

### 训练读取约定，必须执行

`dagger.is_intervention` 表示处于接管区间（包括区间内保持/恢复等待），`dagger.control_state` 为 auto/hold/intervening/resuming，非接管 segment_id=-1。
单侧纠偏不能训练另一侧保持，必须使用58D `dagger.action_mask` 与 `dagger.action_weight`。
`dagger.max_horizon` 在原生时间轴上计算，接管、保持、阶段/代际变化、时间断档都截断；不能将起点掩码直接复制50次。

```python
from deploy.fr3_sharpa_control.export_dagger_mcap import load_action_chunk
sample = load_action_chunk('/datasets/episode10-bc', frame_index=30, horizon=50)
# 用 sample['action_mask']、sample['action_weight'] 计算逐动作维度损失。
# RECAP 的价值/advantage 计算还需使用 excluded、steps_to_end、task_success。
```

包保留完整时序，并用 excluded/mask 控制训练用途。普通忽略额外字段的 LeRobot 训练读取器不能直接用于这些包。
本次未修改 π0.5 或 RECAP 训练代码，不声称现有训练入口已经执行这些掩码。
无 RGB 或无格式认证时可用 `--numeric-only` 生成纯数值验证产物；它不是完整的 RGB 训练数据。
输出必须是新的目录，失败保留 `.partial` 诊断目录；不会覆盖源 MCAP 或旧训练包。
