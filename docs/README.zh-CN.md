# Onto-HyperRAG 意图转译

[English](README.md) · [项目首页](../README.md) · [运行命令](commands.md)

在项目根目录安装[运行环境](../README.md)，配置 `EMB_API_KEY`、`EMB_BASE_URL`、`LLM_API_KEY` 和 `LLM_BASE_URL`。以下命令会向模型服务发送文本，可能产生费用。

## 离线知识构建

### 网络领域本体设计（III-A）

[本体](../knowledge/ontology.json)定义业务、约束、资源、指标、状态和动作六类概念。[本体模式](../knowledge/schema.json)规定有向关系的定义域和值域。

### 超图构建（III-B）

自动抽取时，大语言模型从文本块中提取概念、事实块和显式有向关系。[本体对齐](../onto-hyperrag/ontology.py)将别名映射到规范概念。每条主超边至少包含三个不同的超节点。系统合并成员集合相同的超边，并保留来源信息。

在处理用户意图之前，系统预先构建意图超图及独立的超节点、超边向量索引。命令中的 `--online` 表示允许调用模型服务。

```sh
python -m hyperrag --data knowledge --online --construction llm build
```

## 在线意图转译

### 双通道超图检索（III-C）

系统在本体约束下规范化查询，分别提取实体关键词和关系关键词。两个通道均采用余弦相似度检索，阈值为 0.40，每个通道最多返回 20 个初始候选项。超节点通道扩展至关联超边，超边通道恢复成员超节点，两个通道均检索对应的源文本。[证据融合](../onto-hyperrag/operate.py)优先保留超边通道的结果，补充超节点通道的非重复项，并保留各项的来源通道，不对两个通道的分数加权。

以图 1 中的意图为例，用户要求在发生拥塞时优先保障应急流量，并对视频流量进行重路由。执行以下命令可查看检索到的证据。

```sh
python -m hyperrag --data knowledge --online --construction llm retrieve "Prioritize emergency traffic and reroute video under congestion."
```

### 超图引导的证据生成（III-D）

系统对候选超边进行重排序，筛选支持文本，将相关概念、高阶关系及来源信息组织成[结构化证据包](../onto-hyperrag/evidence.py)，供大语言模型将用户意图转译为结构化网络需求。

超边重排序综合考虑 Jaccard 概念重叠度、本体类别覆盖率、归一化超边权重及初始排名得分，权重依次为 0.40、0.30、0.20 和 0.10。

以下命令自动完成检索、证据筛选和意图转译，可直接复用已有索引。

```sh
python -m hyperrag --data knowledge --online --construction llm translate "Prioritize emergency traffic and reroute video under congestion."
```

## 评估

[100 条开发集意图](../datatest/intents.json)仅包含编号和意图原文。计算评估指标需要另行提供参考标注。详见[评估命令](commands.md#evaluation)和[消融实验](../experiments/ablation/README.md)。
