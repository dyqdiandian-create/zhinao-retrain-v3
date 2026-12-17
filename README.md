# 智脑重训 v3 包（wdd，2026-12-17）

目标：验证靶向数据对齐后弱四类是否涨分。v2 权重 183/200（客服 12/20、文案 25/30、变现 12/15、小说 24/25），基座裸分同为 183；14B 裸评 175 已证明换大基座不自动涨分，先在 8B 上只换数据做干净对照。

## 与 v2 的唯一变量
- 旧靶向 3600 条（文案核心词引号明列/客服模板重复/变现双门槛为主/小说 0 条）全部移出训练，只作对照。
- 换入 targeted-v3 2956 条：文案 1200（核心词藏场景、不带引号）、客服 557（20 种场景、过滤胡话组合）、变现 800（8 种计算题型、最终答案行）、小说 399（元素+长度门）。
- 基础数据 18000 条、valid 500 条、配置（BF16 LoRA r16 alpha16 lr3e-5、1 epoch、seq1024、batch16、seed42、每 350 步快照）与 v2 完全一致。
- train 合计 20956 条，约 1310 步。

## 校验（2026-12-17 本机实测）
- 与评测 200 题题面重叠 0；新靶向与 valid 题面重叠 0；坏行 0。
- train.jsonl sha256 8ca3b183130c3813fc18d00db6b5e4f0950a87398513a72a2de0697755d640c5
- targeted.jsonl sha256 b41481084cbee303091d1d293c4a4934c32e075589549e751709facf18c7fd4c
- 敏感样式扫描 5 处均为基础数据代码示例中的 password 字段名/短占位，非真实凭证；新靶向 0 处。

## 魔搭执行（原窗口，不新开）
上传 zhinao-retrain-v3-package.zip 解压 → base_model 改工作区 Qwen3-8B 路径（warmup_ratio 不兼容时改 warmup_steps=40）→ python retrain-v3/train_qlora.py --config retrain-v3/config.json → 解压 zhinao-eval-small.zip，run_eval.py --mode adapter 显式指定新 adapter 评终版，不过再依次评 350/700/1050 快照 → 下载 adapter 与评测结果回本地存档后停机。未付费未绑卡；顺带取回 v2 adapter 与报告。

## 门槛（不变）
>183 且弱四类较 v2 提升才称进化、才发表（补 LICENSE、署名 wdd）；持平或退步不跳级，下一步降 lr 2e-5 或只训垂直弱项，并记错误台账。没跑出分数前不称 1.0 完成。
