# multimodal-sentiment-gain

多模态情感分析研究代码仓库。S0 比较文本单模态与三模态，官方测试与三 seed 分析已完成。中文 seed 42 的 V1 S1–S3 已复核。B 的 32 个视频四折选择收益头、门槛、温度与主方法，C 只做锁参评价与排序诊断。V1 的 M5 未超过均值，进入 V2-C 路径对照。

## S1 V2-C

在独立检出的代码目录运行 `bash scripts/submit_s1.sh "$BASE" full --v2c --micro-batch 2`。脚本从 3339855 复制固定划分，传入原始 inputs.json 核对配置、缓存和元数据指纹。在 `runs/s1-v2c-full-<作业号>/` 中单独训练 paths。恢复时追加 `--resume 原作业号`。只训练原版路径可在下文 Python 训练命令追加 `--paths-only`。本地调试使用 `--profile pilot --v2c --micro-batch 2`，取 A 拟合 8 条与早停 4 条。

V2-C 使用独立辅助瓶颈、逐样本辅助丢弃及无仿射 RMSNorm。选轮后重载，在 A 早停组输出 early_predictions.csv 和 paths_reload.json。后者记录三路 MAE、权重哈希、逐模态置零与等强度扰动的预测变化和误差增量，行列均按 T/A/V，行是路径。辅助源顺序按 T/A/V 去掉本路径主模态。ρ 是合并辅助 RMS 除以归一后主序列 RMS，零分母单列计数。

以下 S2、S3 命令对应 V1 固定工件。原版完整重放请独立检出 `cbe237c6657bc187bbf29b3c5a0898de2d00f6ee`，导出时会校验 S1 源文件。V2-C 需用新的路径权重、导出和 B 锁参记录，配对比较以 3343756 原预测表为参照。当前 V2-C 已实现 S1 训练与诊断、路由复核和配对评价计算，正式下游命令待接入新工件。

## GitHub 与 HPC 同步

本地运行测试后提交并推送 GitHub，核对远端 main 的完整提交号。HPC 登录节点执行 `git fetch origin main`，从更新后的仓库用 `git clone --local --no-checkout` 创建独立副本，再用 `git checkout --detach` 固定到指定提交。核对 HEAD 和干净工作区后，从副本启动提交脚本。数据、缓存和运行目录仍由工作根目录提供。记录提交号与作业 ID，排队及运行期间保持副本不变。后续代码交付统一走 GitHub。

## S2 首轮冻结导出

在独立代码副本根目录运行以下脚本。工作根目录下应已有 multimodal-sentiment-gain、S0 缓存和 S1 原始作业目录。两个 SHA-256 按 paths、concat 顺序传入。

```bash
bash scripts/submit_s2_export.sh "$BASE" "$PATHS_SHA" "$CONCAT_SHA"
```

该入口锁定 S1 作业 3339855。先核验源文件、配置、清单和权重，再比对完整 C 的四列预测。成功后在 `runs/s2-export-<作业号>/` 保存 B 和 C 各自的 CSV、NPZ、汇总、校验文件和结果包。按 sample_id 对齐 384 维表征与预测。B 用于收益学习，C 仅评价。

## S2 收益头与残差对照

本地使用 `python -m scripts.s2_audit <3342210原包> <split_manifest.csv> <meta.csv> <S1归档run目录>`，在原包目录生成 audit.json 和 folds.csv。仅使用本项目可信归档。

从已核验的 Git 副本提交 `bash scripts/submit_s2_fit.sh "$BASE" "$REV"`。训练入口只读取 3342210 的 B.csv 和 B.npz，检查数据及视频四折哈希。锁定折外选轮、门槛、温度与 M5/M6 主方法后在全 B 重拟合。M7_mse 仅供敏感性分析。结果包包含折外预测、锁参记录、标准化参数和四份权重。折外分数用于选参，独立的 C 评价需另行运行。

## S3 锁参开发评价

本地核对 3343699 时，把日志恢复的 lock-from-log.json 与原包放在同一目录，运行 `python -m scripts.s2_verify <3342210目录> <3343699原包>`。在 HPC 独立副本执行 `bash scripts/submit_s3.sh "$BASE" "$REV"`。仅适用已冻结的这两次作业。评价前验证文件和 B 选参，C 不参与拟合。

主结果取 report.json 的 main，M2 为均值，R 为 M5，minus_R 为各方法 MAE 减 R。预测表中动作 0/1/2 表示 T/A/V，收益头列 0/1 表示 A/V。曲线中 M4、M5 在覆盖范围内强制选辅助路，故全覆盖可不同于门槛决策。后缀 _A、_V 为逐辅助路排序。空分母记 N/A 或 null。冲突阈值 0.6 使用 1e-9 浮点容差。头部计时仅涵盖缓存上的计算。正式测试另行冻结。

## S1 训练与开发诊断

补充诊断使用 `python scripts/s1_null_check.py <paired.csv> <meta.csv>`，依赖 NumPy 与 pandas。

在计算节点的 msa 环境中，从代码根目录运行。设置离线骨干缓存和数据路径后，先用下列入口核验 S0 的 hpc 缓存。每次独立运行选择新输出目录。

```bash
python -m scripts.s1_prepare_split --meta "$DATA/meta.csv" --output-dir "$OUT/split"
python -u -m s1 --profile pilot --meta "$DATA/meta.csv" \
    --split "$OUT/split/split_manifest.csv" --cache-manifest "$AUDIT/manifest.csv" \
    --run-dir "$OUT/run"
```

`pilot` 取各组清单前 8/4/4/2 条（拟合、早停、主开发、与 B 同源开发），有效批量 4，训练 2 轮。`full` 使用 1802/405/509/138 条和 configs/s1.json 中的预算。两者均要求原生 CUDA BF16。断点恢复时用原目录、原参数和 `--resume` 再运行第二条命令，从最后完整轮次接续。作业提交脚本接收工作根目录及 pilot 或 full，可追加 `--micro-batch 2`。Slurm 续跑需传 `--resume 原作业ID` 并保留其他参数。正式首轮用 BF16、微批量 2、有效批量 32。

每个模型的 curve.csv 记录学习曲线和资源，selection.json 记录 A 早停选模，best.pt 保存最优可训练参数，last.pt 用于恢复。paired.csv 保存完整 C 的逐片段预测和同源标记。c_main 和 c_all 分别输出六行 MAE 和 Pearson 矩阵。收益为 A 早停选出的最佳固定路径误差减各方法误差，95% 区间按源视频成组重采样 2,000 次。Oracle 并列保留全部赢家，预测列按 T、A、V 顺序取首个。推理计时含缓存读取与前向，排除模型加载和原始媒体解码。

### 离线复核

在已安装 NumPy、pandas 和 Matplotlib 的环境中运行 `python scripts/s1_analysis.py <结果包.tar.gz> <独立输出目录>`。使用本项目可信的 seed 42 full 包，要求 A 早停组预选 T。解包后生成 clips.csv、videos.csv、bands.csv 和 diagnostics.png。原包不含权重，后续导出 B 监督需保留对应的 paths/best.pt 及锁定骨干。

## S0

现有实现位于 `s0/`，配置为 `configs/s0.json`，测试位于 `tests/`。`scripts/s0_test_analysis.py` 可复算冻结测试协议的分层、收益尾部、跨 seed 重合、源视频分组区间与图表。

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

S0 实际执行时，T-only 和 TAV 分别在 seed 42 的验证集比较编码器学习率 `1e-5 / 2e-5` 与头部学习率 `1e-4 / 3e-4` 的四种组合。胜出学习率为 T-only `1e-5 / 1e-4`、TAV `2e-5 / 3e-4`。补跑 seed 2024、3407 后，六个验证最佳模型已用 `predict --split test --final-eval` 导出测试预测。比较多个 seed 时，`--text` 和 `--tav` 各接受多个预测 CSV，并用 `--manifest` 核验完整覆盖。

数据、权重、环境和运行产物由 Git 忽略。自动检查运行命令为 `python -m unittest discover -s tests -v`。

## S0 收益口径

对同一样本、同一个多模态情感标签，计算 `delta_add = abs(pred_T - y) - abs(pred_TAV - y)`。正值表示三模态误差更小，负值表示文本单模态误差更小。

该值用于诊断信息补充，后续主导路径切换收益需要另行定义和验证。

## 最终测试产物分析

输入目录包含 `paired.csv`、`summary.json`、`test_video_ids.csv`。脚本核对 1,034 条测试片段和三组 seed 的完整覆盖及汇总一致性，输出 JSON、分层 CSV 和图表。运行时需要 NumPy 与 Matplotlib。本地 msa 已安装 Matplotlib，environment.yml 的训练依赖未单独声明该分析依赖。

```bash
python -m scripts.s0_test_analysis /path/to/test_exports /path/to/analysis_output
```

本地项目工作区的实际输入为外层 `部分数据/S0测试集_3197955/`，结果与导师稿在外层 `报告/`。这些文件独立于此代码仓库管理。默认数据目录和示例运行目录可按部署位置修改。
