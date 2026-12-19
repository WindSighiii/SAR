# Data processing

数据处理脚本放在这里；处理后的 parquet、JSONL、统计文件和 SID cache 统一输出到项目并行目录 `../data/`。

原始 Qilin 数据默认读取 `/data/WindSigh/qilin/Qilin`，也可以通过环境变量切换：

```bash
export QILIN_RAW_ROOT=/path/to/raw/Qilin
export QILIN_DATA_ROOT=/path/to/SAR/data
```

建议从 `SAR/` 根目录以模块方式运行：

```bash
python -m data_process.build_sid_alignment
python -m data_process.build_search_alignment
python -m data_process.build_recommendation_alignment
python -m data_process.build_search_sid_ranking
python -m data_process.build_behavioral_datasets
```
