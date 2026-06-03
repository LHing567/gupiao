# code/src/ - 核心代码

| 文件 | 说明 |
|------|------|
| config.py | 原始baseline配置参数 |
| model.py | StockTransformer模型定义 |
| utils.py | 特征工程(39/158/197维) + 排序数据集构建 |
| train.py | 原始baseline训练脚本 |
| predict.py | 原始baseline预测脚本 |
| ensemble_*.py | ★ 集成学习全套（训练/预测/模型/配置） |
| predict_smart.py | 智能权重分配预测 |
| local_predict.py | 本地V1模型预测 |
| backtest_*.py | 历史回测脚本 |
| update_data.py | Baostock数据下载更新 |
| stock_names.py | 股票编码→名称映射 |
