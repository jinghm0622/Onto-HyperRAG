# 从用户意图到网络需求

[English](README.md) · [项目首页](../README.md) · [样例文件](../tests/fixtures/README.md)

[100 条测试意图](../datatest/intents.json)仅包含原始编号 `id` 和意图原文 `question`，不含难度、参考答案或实验分数。[知识库](../knowledge/contexts.json)、[本体](../knowledge/ontology.json)和[规则](../knowledge/schema.json)单独存放。

在项目根目录可用 Conda 创建 Python 3.10 环境。环境文件会自动读取根目录的 `requirements.txt`。

```sh
conda env create -f environment.yml
conda activate onto-hyperrag
```

主流程通过接口调用模型，不需要本地 GPU 或 PyTorch。使用历史脚本中的额外模型适配器或部署服务时，可执行 `python -m pip install -r reproduction/requirements.txt`。

如果已有独立的 Python 3.10 环境，也可以直接使用 pip 安装主项目依赖。

```sh
python -m pip install -r requirements.txt
```

## 使用 V3.5 知识库

```sh
python -m hyperrag --data knowledge build
python -m hyperrag --data knowledge retrieve "Which protection policies apply to factory control traffic?"
```

配置模型服务后，以下命令会将 100 条意图发送到指定服务，可能产生费用。它只保存预测和运行开销，不进行 F1 统计。

```sh
python -m experiments --data knowledge run --online --intents datatest/intents.json --output ../intent-run
```


## 离线回放已有模型输出

如果已有包含原始模型回复和证据的 `onto_hyperrag.json`，将下方输入路径换成该文件的实际位置。输出路径需位于项目外，且文件尚不存在。命令会逐条核对问题和 ID，只保存 ID 和修正后的结构化需求，不会生成分数。

```sh
python -m experiments --data knowledge replay --raw ../private/onto_hyperrag.json --output ../refined.json
```

## 用一条虚构意图看懂证据检索

```sh
python -m hyperrag --data tests/fixtures retrieve "Apply the documented delay and throughput limits to the Lumen stream."
```

这条意图要求对 Lumen 流应用文档规定的时延和吞吐量限制。用户只提到了指标，具体数值需要从知识库中找。

1. 在 `source_chunks` 中找到来源为 `demo-limits` 的文本。它给出了时延小于 17 ms、吞吐量至少为 8 Mbps 两项要求。
2. 在 `reranked_hyperedges` 中找到同时包含 `lumen_service`、`delay` 和 `throughput` 的超边。查看 `retrieval_channels` 可以知道哪些通道找到了它。
3. 对照[参考标注](../tests/fixtures/reference/questions.json)中 `demo-medium` 的 `constraints` 字段，查看指标如何与业务、运算符、数值和单位绑定。

```json
{
  "lumen_service.delay": {"op": "<", "value": 17, "unit": "ms"},
  "lumen_service.throughput": {"op": ">=", "value": 8, "unit": "Mbps"}
}
```


## 使用模型转译

在环境变量中配置 `EMB_API_KEY`、`EMB_BASE_URL`、`LLM_API_KEY` 和 `LLM_BASE_URL`。核对 [config.json](../config.json) 中的模型名称和向量维度，必要时通过 `EMB_MODEL`、`LLM_MODEL` 和 `EMB_DIM` 覆盖。在线运行会向配置的服务发送文本，可能产生费用。

```sh
python -m hyperrag --data tests/fixtures --online translate "Apply the documented delay and throughput limits to the Lumen stream."
```


## 论文方法与代码位置

| 环节 | 代码入口 |
| --- | --- |
| 本体与超图构建 | [概念对齐](../onto-hyperrag/ontology.py)、[模式校验](../onto-hyperrag/ontology_schema.py)、[抽取提示词](../onto-hyperrag/prompt.py)、[建图与索引](../onto-hyperrag/index.py) |
| 双通道检索与融合 | [operate.py](../onto-hyperrag/operate.py) 从超节点扩展至关联超边，从超边恢复成员节点。融合时先处理超边通道结果，再补充超节点通道结果，去重并保留来源通道。 |
| 证据筛选与重排序 | [evidence.py](../onto-hyperrag/evidence.py) 的 `prepare_translation_evidence` 组织超边和文本。[配置](../config.json)中的四项权重用于融合后的超边重排序。 |
| 意图转译 | [translate](../onto-hyperrag/evidence.py) 结合[任务指令](../onto-hyperrag/vocabulary.py)、意图和证据生成结构化需求，再[核验输出](../onto-hyperrag/requirement_alignment.py)。 |
| 实验与评估 | [五种方法](../experiments/baselines.py)、[槽位匹配](../experiments/slots.py)、[指标与 Bootstrap](../experiments/metrics.py)、[运行与开销统计](../experiments/runner.py) |

Easy、Medium 和 Hard 来自参考标注中的 `complexity`，由数据准备者指定。评估按难度和槽位类型分别汇总。五类计分槽位为业务、约束概念、约束值、动作和资源。网络状态作为上下文。约束值匹配会规范数字格式，保留比较符和单位，因此 `< 17 ms` 与 `<= 17 ms` 按不同要求处理。

使用自己的知识库运行五种方法时，可在 `run` 后添加 `--intents datatest/intents.json` 读取这 100 条意图。私有知识库、预测和实验输出请保存在项目外。五种方法的运行与评分命令见[项目首页](../README.md)。

## 消融实验


```sh
python -m experiments.ablation --help
python -m experiments.ablation --panel A --k10
python -m experiments.ablation --panel B
python -m experiments.ablation --variant no-edge-rerank --limit 3
```

- A 组比较仅超节点检索并扩展、仅超边检索、合并索引和双通道检索。历史 `--k10` 设置统一使用 10 个初始候选名额，双通道各 5 个，每个节点最多扩展 2 条超边。各方法按原始顺序选取合格证据。
- B 组分别关闭文本业务过滤、文本重排序、超边重排序，以及同时关闭三项。完整版每个通道最多检索 20 个候选，最终保留至多 6 段文本和 10 条超边。
- 不指定组别时以常规设置运行全部 8 种不同变体。常规 A 组的单通道与合并索引各取最多 20 个初始候选，可用 `--matched` 将上限提高到 40。各协议的完整版配置不同，比较时应使用同一协议下的完整版。

如果本机保留了原项目的 V3.5 索引、查询向量和分词器缓存，可以分别回放原来的两组检索。第二组的 `--filter term_gain` 对最终文本按新增查询词筛选，去掉失去来源支持的超边。如需查看筛选前的候选记录，去掉这个参数。

```sh
python -m experiments.ablation --archive ../Hyper-RAG --panel A --k10 --output ../ablation-A
python -m experiments.ablation --archive ../Hyper-RAG --panel B --filter term_gain --output ../ablation-B
```

