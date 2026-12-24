# 全量数据审计流程（只读）
 
本工具只生成报告与人工审核队列，不修改 train.jsonl、targeted.jsonl 或 valid.jsonl。
 
## Kaggle 免费 Notebook 执行
 
将训练仓库克隆到 Notebook 后，先安装仅需标准库的环境（无需 pip 安装）：
 
```bash
python tools/audit_dataset.py \
  --train train.jsonl \
  --targeted targeted.jsonl \
  --valid valid.jsonl \
  --max-seq-len 1024 \
  --out-dir audit-output
```
 
如果文件位于子目录，请将参数改为实际路径。将生成：
- `summary.json`：类别、来源、重复、近重复候选、风险标记和跨集合重叠摘要。
- `*-report.json`：每个集合的详细统计。
- `*-human-review.jsonl`：全量人工双盲审核队列，H1–H8、质量分、解决度和仲裁字段留空。
 
## 判定规则
 
- 完全重复、近似重复、占位符、疑似隐私和执行承诺只生成待审标记，不自动删除或判错。
- train 与 targeted 可能是设计上的包含关系；该重叠只作核验，不作为泄漏失败。
- train/valid 与 targeted/valid 的精确题面重叠应为 0；语义相似仍需人工复核。
- H1–H8、质量分至少 8/10、解决度至少 2，必须由双盲人工审核确认；校准 30 条一致率至少 90%，不一致仲裁，返修重审。
- 原始文件只读保留。审核通过后另行生成版本化 cleaned 数据集，并记录来源行号与 SHA-256。
 
## 已知限制
 
- SimHash 只产生候选对，不等价于 0.85 的精确语义相似度；正式相似度聚类需用固定版本 embedding 模型计算并记录模型哈希。
- 正则敏感信息检测会有漏报和误报；任何匹配都必须人工复核，报告不输出命中的原始敏感值。
- 本工具不自动判断事实正确性、数值推理、客服流程完整性或版权风险。
