"""구조화 조회(Structured Query): 개수·목록·보유 여부는 LLM이 아니라 데이터에서 계산한다.

LLM은 '하이바라 미보유 카드 27종' 같은 숫자를 추측할 수 있다. 숫자가 필요한 질문은
조건(캐릭터, 상품, 레어도, 패러렐, 보유 상태)으로 카드 목록을 거른 뒤 그 결과를 그대로 답한다.
"""

from datetime import date


def filter_cards(knowledge, query):
    rows = []
    for card in knowledge.cards:
        if query.character and query.character not in card["characters"]:
            continue
        if query.product and card["product"] != query.product:
            continue
        if query.rarity and card["rarity"].upper() != query.rarity:
            continue
        if query.parallel is not None and card["parallel"] != query.parallel:
            continue
        quantity = knowledge.owned.get(card["id"], 0)
        if query.ownership == "owned" and quantity < 1:
            continue
        if query.ownership == "missing" and quantity > 0:
            continue
        if query.ownership == "duplicate" and quantity < 2:
            continue
        rows.append(card)
    return sorted(rows, key=lambda card: card["number"])


def describe(query, knowledge):
    parts = []
    if query.character:
        parts.append(next(c["name"] for c in knowledge.characters if c["id"] == query.character))
    if query.product:
        parts.append(query.product)
    if query.rarity:
        parts.append(query.rarity)
    if query.parallel is True:
        parts.append("패러렐")
    if query.parallel is False:
        parts.append("일반판")
    return " · ".join(parts) or "전체 도감"


def collection_answer(knowledge, query):
    label = describe(query, knowledge)
    scope = type(query)(**{**query.__dict__, "ownership": None})
    all_rows = filter_cards(knowledge, scope)
    rows = filter_cards(knowledge, query)
    owned_rows = [card for card in all_rows if knowledge.owned.get(card["id"], 0) > 0]
    word = {"owned": "보유한", "missing": "아직 모으지 못한", "duplicate": "중복(2장 이상)인"}.get(query.ownership)
    if word:
        text = f"{label} 카드 중 {word} 카드는 {len(rows)}종이에요. (전체 {len(all_rows)}종 · 보유 {len(owned_rows)}종)"
    else:
        text = f"{label} 카드는 도감에서 {len(rows)}종이에요. 그중 실습 컬렉션에 {len(owned_rows)}종을 보유하고 있어요."
    copies = sum(knowledge.owned.get(card["id"], 0) for card in rows)
    return {
        "route": "structured", "text": text, "count": len(rows), "total_in_scope": len(all_rows), "owned_in_scope": len(owned_rows),
        "copies": copies, "card_ids": [card["id"] for card in rows], "filters": query.filters(),
        "sources": [{"title": "Conan Lens 카드 카탈로그 + 실습용 가상 컬렉션", "url": None}],
    }


def card_answer(knowledge, query):
    wanted = set(query.numbers)
    rows = [card for card in knowledge.cards if card["number"].upper() in wanted]
    if not rows:
        return {"route": "structured", "text": "그 번호와 일치하는 인쇄판을 찾지 못했어요. 번호 끝의 P(패러렐) 같은 변형 문자를 확인해 주세요.",
                "count": 0, "card_ids": [], "sources": []}
    lines = [f"{card['number']} · {card['name']} · {card['rarity']}{' · 패러렐' if card['parallel'] else ' · 일반판'} · {card['product']}"
             f" · 보유 {knowledge.owned.get(card['id'], 0)}장" for card in rows]
    note = ""
    if len(rows) > 1 and len({card["parallel"] for card in rows}) > 1:
        note = "\n같은 카드의 일반판과 패러렐(번호 끝 P) 인쇄판이에요. 레어도 표기와 인쇄 처리가 달라요."
    return {"route": "structured", "text": "\n".join(lines) + note, "count": len(rows), "card_ids": [card["id"] for card in rows],
            "sources": [{"title": "Conan Lens 카드 카탈로그", "url": None}]}


def release_answer(knowledge, query, today=None):
    """발매 일정은 오늘 날짜와 비교해 '출시 예정'과 '이미 발매'를 나눈다 (LLM에게 맡기지 않는다)."""
    today = (today or date.today()).isoformat()
    dated = [p for p in knowledge.products if p.get("release_on")]
    if query.product:
        rows = [p for p in dated if p["code"] == query.product]
    else:
        upcoming = sorted((p for p in dated if p["release_on"] > today), key=lambda p: p["release_on"])
        rows = upcoming[:1] if upcoming else sorted(dated, key=lambda p: p["release_on"], reverse=True)[:1]
    if not rows:
        return {"route": "structured", "text": "확인된 발매 일정이 없어요.", "count": 0, "sources": []}
    product = rows[0]
    state = "출시 예정" if product["release_on"] > today else "발매됨"
    price = f" · 1팩 {product['pack_yen']}엔" if product.get("pack_yen") else ""
    box = f" · {product['box_packs']}팩 1박스 {product['box_yen']}엔" if product.get("box_yen") else ""
    text = f"{product['code']} {product.get('title_jp') or product['name']} — 일본 공식 발매일 {product['release_on']} ({state}){price}{box} (세금 포함, 확인일 {product.get('checked_on')})"
    return {"route": "structured", "text": text, "count": 1, "product": product["code"], "release_state": state,
            "sources": [{"title": "타카라토미 공식 상품 페이지", "url": product.get("official_url")}]}
