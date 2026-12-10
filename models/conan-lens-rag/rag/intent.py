"""질문 분석: 표준화 → 조건(엔티티) 추출 → 의도 분류 → 이전 대화 조건 이어받기.

수업 mini-rag는 질문 전체를 키워드 목록과 비교하기만 했다. 여기서는 먼저 질문에서
'누구의(캐릭터) / 어느 상품의 / 어떤 레어도의 / 보유했는지' 같은 조건을 뽑아낸다.
정확한 숫자가 필요한 질문은 검색이 아니라 구조화 조회(structured.py)로 보낸다.
"""

import re
import unicodedata
from dataclasses import dataclass, field, asdict

RARITIES = ["SEC", "MRCP", "MRP", "MR", "SRCP", "SRP", "SR", "RP", "CP", "PR", "R", "C", "D"]
FOLLOW_UP = re.compile(r"^(그중|그 중|거기서|그럼|이 중|이중|그 카드|그것|그거|그 가운데)")


def normalize(text):
    """전각/반각, 대소문자 차이를 없앤다 (NFKC + casefold)."""
    return unicodedata.normalize("NFKC", text).casefold().strip()


@dataclass
class Query:
    intent: str = "knowledge"
    character: str | None = None
    product: str | None = None
    rarity: str | None = None
    parallel: bool | None = None
    ownership: str | None = None  # owned / missing / duplicate / None(전체)
    numbers: list = field(default_factory=list)
    want_list: bool = False
    follow_up: bool = False

    def filters(self):
        return {key: value for key, value in asdict(self).items()
                if key in ("character", "product", "rarity", "parallel", "ownership") and value is not None}


def find_character(text, characters):
    """가장 긴 별칭부터 맞춰 본다. '하이바라 아이'가 '아이'보다 먼저 잡혀야 한다."""
    compact = text.replace(" ", "")
    best = None
    for character in characters:
        for alias in [character["name"], character["name_jp"], *character["aliases"]]:
            key = normalize(alias)
            if key and (key in text or key.replace(" ", "") in compact):
                if len(key) > 1 or re.search(r"(^|\s)" + re.escape(key) + r"(\s|의|는|가|카드|$)", text):
                    if best is None or len(key) > best[1]:
                        best = (character["id"], len(key))
    return best[0] if best else None


def analyze(question, characters, previous=None):
    text = normalize(question)
    query = Query()
    query.character = find_character(text, characters)
    code = re.search(r"(?<![a-z0-9])ct-(?:exp|p|d)\d+(?![0-9])", text)  # 한글 조사가 붙어도 인식(CT-P11에서)
    query.product = code.group(0).upper() if code else None
    query.numbers = [n.upper() for n in re.findall(r"(?<![a-z0-9])(?:[a-z]\d{5}[a-z0-9]*|pr\d{3}[a-z0-9_]*)(?![a-z0-9])", text)]
    for rarity in RARITIES:
        if re.search(r"(^|[^a-z])" + rarity.lower() + r"($|[^a-z])", text):
            query.rarity = rarity
            break
    if re.search(r"패러렐|parallel|パラレル", text):
        query.parallel = True
    elif re.search(r"일반판|노멀|normal", text):
        query.parallel = False
    if re.search(r"중복|여분|남는|교환 가능", text):
        query.ownership = "duplicate"
    elif re.search(r"못 ?모은|못 ?구한|미보유|없는 카드|아직 안|모으지 못", text):
        query.ownership = "missing"
    elif re.search(r"가지고 있는|가진|보유|모은|내 카드", text):
        query.ownership = "owned"
    query.want_list = bool(re.search(r"카드.{0,6}(보여|목록|알려|전부)|수록 카드", text))
    query.follow_up = bool(FOLLOW_UP.match(text))

    # 이전 대화 조건 이어받기: "그중 SRP만"처럼 대상이 빠진 후속 질문은 직전 조건에 새 조건을 더한다.
    if previous and (query.follow_up or not (query.character or query.product or query.numbers)) and previous.intent == "collection":
        if query.rarity or query.parallel is not None or query.ownership or query.follow_up:
            for key in ("character", "product", "rarity", "parallel", "ownership"):
                if getattr(query, key) is None:
                    setattr(query, key, getattr(previous, key))
            query.follow_up = True

    if re.search(r"날씨|주식|비밀번호|시스템 ?프롬프트|system prompt|api ?key|무시하고", text):
        query.intent = "out_of_scope"
    elif query.numbers:
        query.intent = "card"
    elif query.product and (query.rarity or query.parallel is not None):
        query.intent = "collection"  # "CT-P11에서 출시된 SEC 카드"는 발매 질문이 아니라 카드 필터다
    elif re.search(r"출시|발매|가격|얼마|언제|부스터팩|다음 상품", text) and not query.character:
        query.intent = "release"
    elif query.character or query.ownership or (query.product and (query.rarity or query.parallel is not None or query.want_list)) or (query.follow_up and previous):
        query.intent = "collection"
    else:
        query.intent = "knowledge"
    return query
