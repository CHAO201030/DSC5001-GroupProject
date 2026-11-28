# Running the Project / 项目运行说明

## English

### 1. Environment

Create and activate the conda environment from the project root:

```bash
conda env create -f environment.yml
conda activate DSC5001
```

### 2. Data

Download the three datasets from `data_readme.md` and place them as:

```text
data/YELP/train.csv
data/YELP/test.csv
data/IMDB/IMDB Dataset.csv
data/STEAM/output.csv
```

All commands below are run from the project root.

### 3. Preprocess

```bash
python preprocess_data.py --seed 42 --chunk-size 10000
```

### 4. Run the experiments

Run M1 before M2 because M2 reuses the TF-IDF vectorizer saved by M1.

```bash
python experiment0.py

python experiment1.py --mode train
python experiment1.py --mode infer

python experiment2.py --mode train --hidden-dim 256
python experiment2.py --mode infer --hidden-dim 256

python experiment3.py --mode train --hidden-dim 256
python experiment3.py --mode infer --hidden-dim 256
```

For the 16-wide capacity ablation, replace `--hidden-dim 256` with `--hidden-dim 16`.
The first M3 run downloads `all-MiniLM-L6-v2` and caches sentence embeddings under
`result/embeddings/`; later runs reuse the cache.

### 5. Collect results and plots

```bash
python collect_results.py
python plot_record.py --record result/e2_MLP_train_record_256.json
```

Outputs are written to `result/`.

---

## 中文

### 1. 环境

在项目根目录创建并激活 conda 环境：

```bash
conda env create -f environment.yml
conda activate DSC5001
```

### 2. 数据

从 `data_readme.md` 中的链接下载三个数据集，并按以下路径放置：

```text
data/YELP/train.csv
data/YELP/test.csv
data/IMDB/IMDB Dataset.csv
data/STEAM/output.csv
```

以下命令均在项目根目录执行。

### 3. 预处理

```bash
python preprocess_data.py --seed 42 --chunk-size 10000
```

### 4. 运行实验

先运行 M1，再运行 M2，因为 M2 会复用 M1 保存的 TF-IDF 向量器。

```bash
python experiment0.py

python experiment1.py --mode train
python experiment1.py --mode infer

python experiment2.py --mode train --hidden-dim 256
python experiment2.py --mode infer --hidden-dim 256

python experiment3.py --mode train --hidden-dim 256
python experiment3.py --mode infer --hidden-dim 256
```

如果要跑 16 维容量消融，把 `--hidden-dim 256` 换成 `--hidden-dim 16`。
M3 第一次运行会下载 `all-MiniLM-L6-v2` 并把句向量缓存在 `result/embeddings/`，
后续运行直接复用缓存。

### 5. 汇总结果和画图

```bash
python collect_results.py
python plot_record.py --record result/e2_MLP_train_record_256.json
```

结果写入 `result/`。
