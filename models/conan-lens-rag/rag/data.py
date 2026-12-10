"""data/ 폴더의 카드·캐릭터·상품·규칙·실습 컬렉션을 읽는다.

모든 데이터는 Conan Lens 앱에서 scripts/export-coursework-data.mts로 내보낸 사본이다.
카드 이미지와 카드 효과 원문은 포함하지 않는다(재배포 범위 밖).
"""

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def _load(name):
    with open(DATA / name, encoding="utf-8") as file:
        return json.load(file)


@dataclass
class Knowledge:
    cards: list
    characters: list
    products: list
    rules: list
    owned: dict = field(default_factory=dict)  # card_id -> 보유 수량 (실습용 가상 컬렉션)
    card_by_id: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def load():
    cards = _load("cards.json")["cards"]
    owned = {row["card_id"]: row["quantity"] for row in _load("sample_collection.json")["owned"]}
    return Knowledge(
        cards=cards,
        characters=_load("characters.json"),
        products=_load("products.json")["products"],
        rules=_load("rules.json"),
        owned=owned,
        card_by_id={card["id"]: card for card in cards},
    )


def documents(knowledge):
    """검색 대상 문서: 공식 규칙 요약 12개 + 상품 사양 문서(상품마다 1개).

    상품 문서는 products.json의 숫자를 그대로 문장으로 옮긴 것이다(모델이 숫자를 만들지 않도록).
    """
    docs = [
        {"id": rule["id"], "kind": rule["kind"], "title": rule["title"], "text": rule["text"],
         "keywords": rule["keywords"], "required_terms": rule.get("required_terms") or [], "source_url": rule["source_url"],
         "product": None}
        for rule in knowledge.rules
    ]
    for product in knowledge.products:
        parts = [f"{product['code']} {product.get('title_jp') or product['name']}"]
        if product.get("release_on"):
            parts.append(f"일본 공식 발매일 {product['release_on']}")
        if product.get("pack_yen"):
            pack = f"{product['pack_cards']}장 1팩" if product.get("pack_cards") else "1팩"
            parts.append(f"{pack} {product['pack_yen']}엔")
        if product.get("box_yen"):
            parts.append(f"{product['box_packs']}팩 1박스 {product['box_yen']}엔")
        docs.append({
            "id": "product-" + product["code"], "kind": "product", "title": product["code"] + " 상품 사양",
            "text": ". ".join(parts) + ".", "keywords": f"{product['code']} {product['name']} 발매 출시 가격 박스 팩",
            "required_terms": [product["code"]], "source_url": product.get("official_url"), "product": product["code"],
        })
    return docs
