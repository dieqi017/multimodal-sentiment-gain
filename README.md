# multimodal-sentiment-gain

多模态情感分析研究代码仓库。首阶段为 S0：比较文本单模态与三模态模型，分析音频、视觉的补充收益。

## 本机真实样本试跑

在仓库根目录执行。数据根目录须包含 CH-SIMS v2(s) 的 `meta.csv` 和 `Raw/`。本机配置固定 seed 42、8 条训练和 4 条验证样本，冻结真实骨干，每个模型训练 1 个 epoch。

项目使用名为 `msa` 的 Conda 环境，依赖定义在 `environment.yml`。环境使用 Python 3.10 和 PyTorch 2.7.1 CUDA 11.8。Conda 创建环境时会安装文件中列出的 PyTorch 官方 wheel 和其余 Python 包。

```powershell
conda env create --file environment.yml
conda activate msa
$root = 'runs/s0-smoke'
$manifest = "$root/data/manifest.csv"
python -m s0 prepare --profile smoke --data-root ch-sims2s/ch-simsv2s --output-dir "$root/data"

foreach ($model in @('t_only', 'tav')) {
    python -m s0 train --profile smoke --manifest $manifest --model $model --run-dir "$root/$model"
    if ($LASTEXITCODE -ne 0) { throw "Training failed: $model" }
    python -m s0 predict --checkpoint "$root/$model/best.pt" --manifest $manifest --split valid --output "$root/$model/valid.csv"
    if ($LASTEXITCODE -ne 0) { throw "Prediction failed: $model" }
}
python -m s0 compare --manifest $manifest --text "$root/t_only/valid.csv" --tav "$root/tav/valid.csv" --output-dir "$root/comparison"
```

环境创建一次后，用 `conda env list` 查看。后续终端可以用 `conda activate msa` 激活，也可以用 `conda run --name msa python -m s0 --help` 直接调用。更新依赖时运行 `conda env update --name msa --file environment.yml --prune`。

首次加载会获取配置中锁定版本的 RoBERTa、WavLM 和 ViT。默认 Hugging Face 缓存位于 `cache/hf/`。权重已缓存后可设置 `HF_HUB_OFFLINE=1`。重跑时选择新的输出目录，继续训练则向原命令添加 `--resume`。检查点保存可训练参数，重载时需要相同版本的预训练权重。

| 位置 | 产物 |
|---|---|
| `runs/s0-smoke/data/` | `audit.json`、`manifest.csv`、解码缓存 |
| `runs/s0-smoke/t_only/` 和 `runs/s0-smoke/tav/` | 最佳权重 `best.pt`、续训状态 `last.pt`、训练记录 `run.json`、验证预测 `valid.csv` |
| `runs/s0-smoke/comparison/` | `paired.csv` 和 `summary.json` |

## HPC 正式配置

将数据根目录和缓存路径设为集群上已核验的位置。确认计算节点支持 CUDA 11.8 版 PyTorch wheel 后，使用 `environment.yml` 创建 Conda 环境。先在计算节点确认可加载锁定权重并测量显存，再确定 micro-batch。正式预处理会检查完整官方划分和跨划分的媒体文件哈希。媒体审核失败时先看 `audit.json`，仅在确认保留共同有效子集后才使用 `--allow-invalid`。

```bash
conda env create --file environment.yml
conda activate msa
python -m s0 prepare --profile hpc --data-root "$S0_DATA_ROOT" --output-dir runs/hpc/data
manifest=runs/hpc/data/manifest.csv
python -m s0 train --profile hpc --manifest "$manifest" --model tav --seed 42 \
  --micro-batch 1 --encoder-lr 1e-5 --head-lr 1e-4 --run-dir runs/hpc/tav/seed42/e1-h1
python -m s0 predict --manifest "$manifest" --checkpoint runs/hpc/tav/seed42/e1-h1/best.pt \
  --split valid --output runs/hpc/tav/seed42/e1-h1/valid.csv
```

T-only 和 TAV 分别在 seed 42 的验证集比较编码器学习率 `1e-5 / 2e-5` 与头部学习率 `1e-4 / 3e-4` 的四种组合。分别固定验证 MAE 最优配置，再补 seed 2024、3407。固定协议后，使用各组 `best.pt` 和 `predict --split test --final-eval` 导出测试预测。比较多个 seed 时，`--text` 和 `--tav` 各接受多个预测 CSV，并用 `--manifest` 核验完整覆盖。

数据、权重、环境和运行产物由 Git 忽略。自动检查运行命令为 `python -m unittest discover -s tests -v`。

## S0 收益口径

对同一样本、同一个多模态情感标签，计算 `delta_add = abs(pred_T - y) - abs(pred_TAV - y)`。正值表示三模态误差更小，负值表示文本单模态误差更小。

该值用于诊断信息补充，后续主导路径切换收益需要另行定义和验证。
