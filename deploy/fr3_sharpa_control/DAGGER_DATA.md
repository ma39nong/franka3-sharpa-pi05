# DAgger 数据闭环（通用规范 v0.5）

本仓库将控制事实、人工标注、质量等级和离线训练用途分开保存。原始 MCAP 保留，不根据策略成功率删包。
当前实现不修改机器人控制参数、不启动设备、不自动训练或更新模型。

## 录制结束后的结构化标注（M1）

DAgger 录制收尾后的弹窗只要求操作员选择每次接管原因和质量等级，备注可不填；不再选择任务结果或整段未完成原因。
接管原因只有四项：`early → F01_early`、`retry → F02_retry`、`roll → F03_roll`、`other → F04_other`。
不让操作员输入编码、任务卡版本、YAML 路径、轮次或场景标签。
“查看／修改最近一次评价”可重新打开最近一条录制；保存仍检查 run_id/revision，留下历史并重算 MCAP 校验和。
接管编号来自实际写入录制的事件，不手工增加；没有接管时不会显示接管原因。
弹窗按实际记录动态显示全部接管及总次数，不设两次或其他固定上限；示例截图里的两次只是模拟样本。
一次接管从策略切换到人工开始，到策略恢复生效结束。期间 A/C 多次开始跟随、保持仍属于同一次接管，
不会把脚踏板次数或采摘颗数误当成接管次数；再次从策略接管才新增一段。各次接管原因可以相同。

### 新采集的批次与任务设置

在 GUI 的“DAgger 数据保存设置”中填写采集轮次、采集场景（ID/OOD/replay）；任务约定时限（秒）和任务完成条件可选。
首次不假定这些事实，填写后保存在本机界面偏好中，下次启动恢复；更换训练轮次、场景或任务时需重新核对。
时限和完成条件留空时，在共享任务卡中分别保存为 `max_duration_s: null` 和 `success_criteria: null`，不阻止采集、评价或数据验收。
填写时限时仍须为有限正数；没有约定请清空输入框，不用 0 表示空值。没有时限则离线验收不作超时对比。
轮次不是 episode 序号或接管次数；任务时限仅作为数据定义保存，不改变机器人控制时限。
启用 DAgger 后，轮次或场景缺失、填写值无效会在执行配置核对时阻止启动，检查发生在启动设备之前；纯部署和推理预热不要求这些采集字段。
执行期间控件不可编辑。任务定义生成稳定的版本引用，和本轮的批次信息一起纳入执行配置核对凭据。
新回合在创建时保存独立快照，评级时将轮次、场景和任务卡写入 episode，并通过既有逻辑保存共享任务卡及更新校验和。
之后修改界面偏好或任务卡文件不会改变已开始的回合，也不会补写以前采集的样本。

### 兼容已有后台任务配置

工程人员可在部署仓库 `.deployment/dagger_review.json` 配置批次信息和正式任务卡。配置在新录制创建时快照，事后修改配置不会改变旧包的轮次或场景。

```json
{
  "round": 1,
  "scenario_tag": "ID",
  "operator_id": "op03",
  "task_card_path": "/configs/actual_task_card.yaml"
}
```

正式任务卡包含实际成功判据、阶段、最长时长、失败编码登记表，供工程人员配置和下游验收。
`task-card.example.yaml` 仅供编写时参考，不能当作已经确认的任务定义。新评价统一使用上述四项编码；旧任务卡的其他定义保留，原因表变更会生成新的版本引用。
任务卡按内容哈希复制到 `_shared/task-cards/<sha256>/configs/task_card.yaml`；episode 的 `assets.task_card_ref` 引用副本。

历史录制没有后台配置时，界面使用内置的常见原因选项，操作员仍可完成评价。
缺失的轮次、场景保留为空，标为 `annotation_status=NEEDS_TASK_SETUP`，不会自动假定第一轮或 ID 场景。任务时限可为 null。
内置表只是原因分类，不冒充正式任务卡；这些历史包在工程人员补齐真实配置之前不能通过严格训练导出验收。
这条兼容路径不用于新的 GUI DAgger 采集；新采集必须具有已确认的轮次和场景，时限与完成条件可留空。
旧包也不使用今天的批次配置冒充其历史事实。

新评价保留任务结果相关字段，以显式 null 表示未采集该标注；不以执行成败或质量等级推断：

```json
{
  "task_result": null,
  "end_reason": null,
  "dagger": {
    "round": 1,
    "scenario_tag": "ID",
    "operator_id": "op03",
    "task_card_ref": "tomato_harvest@3",
    "segments": [{"intervention_id": 1, "failure_code": "F01_early"}],
    "end_failure_code": null
  }
}
```

新 MCAP DAgger 回合从录制收尾起就将 `task_result`、`end_reason` 保存为 null，评级后 `dagger.end_failure_code` 同样为 null；原始停止原因保存在 `execution_stop_reason` 和 quality.execution。
质量等级不推导任务结果，D 也不要求另选“无效采集”；运行/录制报错即使人工评 A，也不能绕过训练准入检查。
历史非空任务结果仍按原一致性规则校验；旧包不会自动清空或改码。重新评价时不猜测旧码对应的新原因，需要人工重新选择。
RECAP 导出仍要求明确的 success/failure，null 不会被转换为失败标签；人工纠正片段的 BC 导出不凭空补任务结果。
新录制的 DAgger 完成现场评价后即可开始下一条；旧包不自动迁移，不强行补上结果、轮次或失败原因。
旧包没有接管索引时可先保存评级，逐段原因保留为缺失，补齐前不能通过训练验收。
工程人员只有掌握真实批次信息时才通过原结构化标注接口回填历史包，不将今天的配置套到旧包。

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
