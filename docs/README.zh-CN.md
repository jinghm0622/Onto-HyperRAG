# Onto-HyperRAG 意图转译

[English](README.md) · [项目首页](../README.md) · [运行命令](commands.md)

## 方法概述

1. **网络领域本体设计（III-A）**。[本体](../knowledge/ontology.json)定义业务、约束、资源、指标、状态和动作六类概念。[本体模式](../knowledge/schema.json)规定有向关系的定义域和值域。
2. **超图构建（III-B）**。自动抽取时，大语言模型从文本块中提取概念、事实块和显式有向关系。[本体对齐](../onto-hyperrag/ontology.py)将别名映射到规范概念。每条主超边至少包含三个不同的超节点。系统合并成员集合相同的超边，并保留来源信息。
3. **双通道超图检索（III-C）**。超节点通道扩展至关联超边，超边通道恢复成员超节点，两个通道均检索对应的源文本。[证据融合](../onto-hyperrag/operate.py)优先保留超边通道的结果，补充超节点通道的非重复项，并保留各项的来源通道，不对两个通道的分数加权。
4. **超图引导的证据生成（III-D）**。系统对候选超边进行重排序，筛选支持文本，将相关概念、高阶关系及来源信息组织成[结构化证据包](../onto-hyperrag/evidence.py)，供大语言模型将用户意图转译为结构化网络需求。

## 运行方法

双通道检索的余弦相似度阈值默认为 0.40，每个通道最多返回 20 个初始候选项。编码器与超边重排序权重见[配置说明](../reproduction/README.md)。

在项目根目录可用 Conda 创建 Python 3.10 环境。环境文件会自动读取根目录的 `requirements.txt`。

```sh
conda env create -f environment.yml
conda activate onto-hyperrag
```

主流程通过接口调用模型，不需要本地 GPU 或 PyTorch。

如果已有独立的 Python 3.10 环境，也可以直接使用 pip 安装主项目依赖。

```sh
python -m pip install -r requirements.txt
```

## 自动构建意图超图与意图转译

系统在网络领域本体的引导下，使用大语言模型从原始网络文本中抽取概念、事实块及显式有向关系。经概念归一化和本体模式校验后，系统构建意图超图，并分别建立超节点和超边向量索引。

在环境变量中配置 `EMB_API_KEY`、`EMB_BASE_URL`、`LLM_API_KEY` 和 `LLM_BASE_URL`。以下命令会将文本发送至配置的模型服务，可能产生费用。

```sh
python -m hyperrag --data knowledge --online --construction llm build
python -m hyperrag --data knowledge --online --construction llm retrieve "Which protection policies apply to factory control traffic?"
python -m hyperrag --data knowledge --online --construction llm translate "Which protection policies apply to factory control traffic?"
```

三个命令依次完成自动建图、双通道证据检索和意图转译。检索和转译沿用建图时的配置，复用已生成的索引。

## 离线检索示例

以下示例使用预标注的虚构数据与本地哈希向量，无需调用模型。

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

## 评估

[100 条开发集意图](../datatest/intents.json)仅包含编号和意图原文。计算评估指标需要另行提供参考标注。详见[评估命令](commands.md#evaluation)和[消融实验](../experiments/ablation/README.md)。
