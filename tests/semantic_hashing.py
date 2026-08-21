"""测试夹具：带语义别名的 HashingEmbedder。

`SEMANTIC_CONCEPTS` 是从评测难例反推的同义词表——它"教了答案"，只应服务离线测试，
不该放进生产代码。生产 `HashingEmbedder` 是纯哈希；需要"语义相关"匹配行为的离线测试，
用这里的 `SemanticHashingEmbedder` 注入别名。
"""

from __future__ import annotations

from src.services.corpus import tokenize
from src.services.embeddings import HashingEmbedder

SEMANTIC_CONCEPTS: dict[str, list[str]] = {
    "SEM_LIQUIDITY_TIGHT": [
        "缺钱",
        "钱紧",
        "资金紧张",
        "借钱难",
        "流动性边际收敛",
        "资金面收敛",
        "融入难度抬升",
        "中性偏紧",
    ],
    "SEM_RATE_CUT": [
        "降息预期",
        "降息",
        "调降空间",
        "政策利率进一步调降",
        "政策利率调降",
        "下移短端政策锚",
        "报价端让利",
    ],
    "SEM_BOND_BULL": [
        "债行情",
        "还能冲",
        "债市走牛",
        "看多债券",
        "收益率中枢下行",
        "配置价值提升",
        "中长久期资产",
        "提高高流动性券种",
    ],
    "SEM_FOREIGN_BID": [
        "海外买盘",
        "外资流入",
        "托底",
        "境外机构增持",
        "人民币债券的增持",
        "增持行为延续",
        "稳定账户",
    ],
}


class SemanticHashingEmbedder(HashingEmbedder):
    """在纯哈希基础上注入语义别名，让离线测试能模拟"语义相关"召回（仅测试用）。"""

    def __init__(self, dim: int = 256, concepts: dict[str, list[str]] | None = None):
        super().__init__(dim)
        self.concepts = concepts or SEMANTIC_CONCEPTS
        self.model_id = f"semantic-hashing-{dim}"

    def _tokens(self, text: str) -> list[str]:
        tokens = tokenize(text)
        for concept, phrases in self.concepts.items():
            hit_count = sum(1 for phrase in phrases if phrase in text)
            if hit_count:
                tokens.extend([concept] * hit_count * 6)
        return tokens
