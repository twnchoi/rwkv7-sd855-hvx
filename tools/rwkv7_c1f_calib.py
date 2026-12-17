#!/usr/bin/env python3
"""
C1f (W4G64 + NF4 vlut32 + u8 scale + 8-bit ZP, 4.25 bpp) packer & offline
zero-cost AWQ + sequential act-order static-groups GPTQ calibration engine
for RWKV-7 SD855 Hexagon V66 HVX.
"""
import ast
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

NF4_FLOAT = np.array([
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
], dtype=np.float32)
NF4_I8_NP = np.rint(NF4_FLOAT * 127.0).astype(np.int32)          # [-127..127]
NF4_U8_NP = (NF4_I8_NP + 128).astype(np.uint8)                   # [1..255], matches RWKV_NF4_U8 in C
NF4_I8 = torch.tensor(NF4_I8_NP, dtype=torch.float32)
NF4_MIDS = 0.5 * (NF4_I8[:-1] + NF4_I8[1:])
NF4_SPAN = 254.0

# 30 balanced passages across 5 domains (en, ko, ja, py, sql) -> 4,710 tokens (942/domain),
# verified 0 shared 6-grams with eval_quality.py Suite A and Suite B.
DEFAULT_CALIB_BY_DOMAIN = {
    "en": [
        (
            "The cosmic microwave background radiation provides a direct thermal snapshot of the early universe "
            "roughly 380,000 years after the Big Bang, when protons and electrons first combined into neutral hydrogen "
            "atoms. Tiny temperature anisotropies on the order of one part in one hundred thousand encode the acoustic "
            "oscillations of the primordial baryon-photon fluid, which later seeded galaxies and large-scale filaments "
            "through gravitational instability over billions of years. Modern space observatories measure both intensity "
            "and polarization maps across multiple frequency bands to separate galactic foreground dust from cosmological "
            "signals, constraining the curvature of space, the Hubble expansion rate, and the dark matter density with "
            "percent-level accuracy across the observable sky. Ground-based telescopes situated on high-altitude arid "
            "plateaus in Chile and at the South Pole complement orbital missions by resolving fine-scale gravitational "
            "lensing distortions imprinted by intervening galaxy clusters along the line of sight."
        ),
        (
            "Mitochondria generate most of a eukaryotic cell's supply of adenosine triphosphate through oxidative "
            "phosphorylation across the inner mitochondrial membrane. Electrons donated by NADH and FADH2 travel along "
            "protein complexes I through IV, pumping protons into the intermembrane space to establish an electrochemical "
            "gradient. ATP synthase then harnesses the return flow of protons down that gradient to rotate its catalytic "
            "subunit and phosphorylate ADP into ATP. Because mitochondria retain their own circular genome and ribosomes, "
            "mutations in mitochondrial DNA disproportionately affect high-energy tissues such as skeletal muscle, the "
            "optic nerve, and cardiac myocytes, producing distinctive maternal inheritance patterns in clinical genetics. "
            "Cells continuously remodel their mitochondrial networks through balanced cycles of fusion and fission, "
            "isolating depolarized organelles for selective autophagic clearance known as mitophagy before reactive "
            "oxygen species can damage surrounding nuclear chromosomes."
        ),
        (
            "During the late nineteenth century, the expansion of transcontinental railways and submarine telegraph "
            "cables dramatically lowered transaction costs across global commodity markets. Regional grain prices "
            "converged within decades, reshaping agricultural trade balances between North America, Eastern Europe, "
            "and industrializing urban centers while accelerating the standardization of financial clearinghouses. "
            "Merchants who had once relied on seasonal sailing schedules could now hedge futures contracts across "
            "continents within hours, shifting commercial risk from small coastal brokers to capitalized exchanges "
            "and forcing governments to debate tariff structures, gold-standard reserves, and maritime freight regulation. "
            "Steamship steel hulls and refrigerated cargo holds soon extended the same price integration to perishable "
            "goods such as beef, wool, and dairy from Argentina, Australia, and New Zealand, transforming urban diets "
            "while pressuring European landowners to modernize domestic farming cooperatives."
        ),
        (
            "Consensus protocols such as Raft separate leader election from log replication to make fault tolerance "
            "easier to reason about and verify in production distributed databases. Each server operates in one of "
            "three states: leader, follower, or candidate. When a follower stops receiving periodic heartbeats before "
            "its randomized election timeout expires, it increments the current term and requests votes from peers. "
            "A log entry is considered committed once the leader has safely replicated it to a majority quorum of nodes "
            "in the current term, guaranteeing that any future leader elected under the log-completeness rule will "
            "contain every previously committed state transition without losing acknowledged client writes. To prevent "
            "unbounded disk growth during long uptimes, nodes periodically compact applied prefixes into immutable "
            "snapshots and stream those checkpoints to lagging replicas that have fallen behind the retention window."
        ),
        (
            "Question: How does a heat pump warm a house when the outside air is freezing?\n"
            "Answer: Even freezing outdoor air still contains substantial thermal energy above absolute "
            "zero. A heat pump circulates a low-boiling-point refrigerant through an outdoor evaporator coil where the "
            "liquid boils into vapor by absorbing ambient heat. Next, an electrically driven compressor raises the "
            "vapor's pressure and temperature well above indoor room temperature. Inside the house, the hot gas passes "
            "through a condenser coil, releasing heat into the room as it condenses back into liquid, before an "
            "expansion valve drops its pressure to repeat the thermodynamic cycle continuously.\n"
            "Follow-up: What happens if frost builds up on the outdoor coil?\n"
            "Answer: Modern heat pumps periodically trigger a brief defrost cycle by reversing the valve "
            "for a few minutes, melting accumulated ice off the exterior fins so airflow and heat transfer stay efficient "
            "even during humid winter nights near zero degrees Celsius."
        ),
        (
            "A reservoir receives water from two independent intake pipes simultaneously. Pipe A alone can fill the "
            "entire basin in 6 hours, whereas Pipe B alone requires 9 hours due to its narrower diameter. Meanwhile, "
            "a bottom drainage gate can empty a full basin in 18 hours if left open. In one hour with both intake "
            "pipes and the drain open, the net inflow fraction is 1/6 + 1/9 - 1/18 = (3 + 2 - 1) / 18 = 4/18 = 2/9 "
            "of the total capacity. Consequently, starting from empty, the reservoir reaches full capacity in "
            "9/2 = 4.5 hours, or 4 hours and 30 minutes, assuming constant hydrostatic head and steady valve flow. "
            "If the operator closes the bottom drainage gate after the first 2 hours, the basin holds 4/9 of its "
            "capacity at that moment, and the remaining 5/9 fills at a combined rate of 1/6 + 1/9 = 5/18 per hour, "
            "requiring exactly 2 additional hours for a total filling time of 4 hours."
        ),
    ],
    "ko": [
        (
            "리튬이온 전지의 수명과 안전성은 양극과 음극 사이를 왕복하는 리튬 이온의 가역성과 고체 전해질 계면(SEI) "
            "피막의 화학적 안정성에 크게 좌우된다. 저온 환경에서 고율 급속 충전을 반복하면 흑연 음극 표면에 리튬 이온이 "
            "삽입되지 못하고 금속 형태로 석출되는 덴드라이트 현상이 발생하며, 이는 내부 단락과 급격한 용량 저하를 유발한다. "
            "최근에는 실리콘-탄소 복합 음극재로 에너지 밀도를 높이면서 부피 팽창을 완화하는 바인더 설계, 그리고 가연성 "
            "액체 전해질을 황화물계 또는 산화물계 고체 전해질로 대체하는 전고체 전지 공정 연구가 활발히 진행되고 있다."
        ),
        (
            "조선 시대 세종 대에 창제된 훈민정음은 발음 기관의 모양을 본떠 기본 자음을 만들고 천지인의 삼재 원리로 "
            "모음을 체계화한 독창적인 음소 문자다. 초성·중성·종성을 하나의 음절 블록으로 모아쓰는 표기 방식은 시각적 "
            "인지 속도를 높이며, 해례본에는 각 글자의 제자 원리와 합용 병서 규칙, 방점을 통한 성조 표시법까지 정밀하게 "
            "서술되어 있다. 특히 가획의 원리에 따라 예사소리·거센소리·된소리의 음운적 대립이 글자 형태에 그대로 반영되어 "
            "현대 음성학과 언어학에서도 과학적 문자 설계의 대표 사례로 높이 평가받는다."
        ),
        (
            "해양 순환에서 심층 해류는 표층수의 수온 하강과 해빙 형성 과정에서의 염분 농축으로 밀도가 높아진 물이 "
            "고위도 해역에서 침강하면서 시작된다. 북대서양 그린란드 인근과 남극 웨델해에서 형성된 차갑고 짠 심층수는 "
            "해저 지형을 따라 수백에서 수천 년에 걸쳐 전 대양을 천천히 이동하며 열과 용존 산소, 영양염류를 재분배한다. "
            "기후 변화로 빙하 융해수가 대량 유입되어 표층 염분이 낮아지면 침강 강도가 약화될 수 있으며, 이는 유럽과 "
            "북미 연안의 계절 기온 분포와 강수 패턴에 장기적인 연쇄 영향을 미칠 수 있다."
        ),
        (
            "현대 분산 스토리지 시스템에서 데이터 내구성을 확보하는 대표 기법은 다중 복제와 이레이저 코딩이다. "
            "3중 복제는 장애 복구 지연이 짧고 랜덤 읽기 처리량이 높지만 저장 공간 오버헤드가 200%에 달한다. 반면 "
            "리드-솔로몬 기반 (k, m) 이레이저 코딩은 원본 데이터를 k개 조각으로 나누고 m개의 패리티 조각을 추가해 "
            "동시에 m개 노드가 손실되어도 복원하면서 저장 오버헤드를 크게 줄인다. 따라서 접근 빈도가 높은 핫 데이터는 "
            "복제 방식으로 유지하고, 보관 기간이 긴 콜드 아카이브 계층은 이레이저 코딩으로 자동 전환하는 계층화가 널리 쓰인다."
        ),
        (
            "질문: 데이터베이스에서 인덱스를 너무 많이 만들면 어떤 문제가 생기나요?\n"
            "답변: 조회(SELECT) 성능은 빨라질 수 있지만, 레코드를 삽입·수정·삭제할 때마다 연결된 모든 "
            "B-트리 인덱스 페이지를 함께 갱신하고 잠금을 획득해야 하므로 쓰기 처리량이 크게 떨어집니다. 또한 인덱스 자체가 "
            "디스크와 버퍼 풀 메모리를 추가로 차지해 워킹 셋 캐시 적중률이 낮아지고, 옵티마이저가 실행 계획을 선택하는 "
            "비용도 늘어납니다.\n"
            "질문: 그럼 복합 인덱스의 컬럼 순서는 어떻게 잡아야 하나요?\n"
            "답변: 등호(=) 조건으로 자주 필터링되고 선택도가 높은 컬럼을 앞쪽에 두고, 범위 조건(BETWEEN, "
            ">, <)이나 정렬(ORDER BY)에 쓰이는 컬럼을 뒤쪽에 배치해 인덱스 레인지 스캔 범위를 최소화하는 것이 원칙입니다."
        ),
        (
            "반도체 미세 공정이 3나노미터 이하로 진입하면서 기존 FinFET 구조는 게이트가 채널의 세 면만 감싸는 한계로 "
            "인해 누설 전류를 억제하기 어려워졌다. 이를 극복하기 위해 도입된 GAA(Gate-All-Around) 나노시트 트랜지스터는 "
            "수평으로 적층된 얇은 실리콘 채널의 네 면 전체를 게이트 절연막과 금속으로 둘러싸 정전 제어 능력을 크게 "
            "개선했다. 나노시트 폭을 회로 블록별로 유연하게 조절하면 고성능 코어에는 큰 구동 전류를, 저전력 블록에는 "
            "낮은 누설 특성을 동시에 맞출 수 있어 모바일 SoC의 전성비 향상에 핵심 역할을 한다."
        ),
    ],
    "ja": [
        (
            "深層学習モデルの推論をエッジデバイス上で高速かつ省電力に実行するためには、浮動小数点演算の削減だけでは"
            "なく、外部DRAMからのメモリ転送帯域をいかに抑えるかが決定的に重要となる。特に自己回帰型言語モデルの"
            "デコード段階では、1トークンを生成するたびに数億から数十億個の重みパラメータを読み出す必要があるため、"
            "演算器が飽和する前に帯域幅の壁に突き当たる。グループ単位の非一様量子化やキャッシュ局所性を意識した"
            "メモリ配置を組み合わせることで、精度劣化を最小限に抑えながら実効スループットを大幅に引き上げられる。"
        ),
        (
            "日本の鉄道網では、都市圏の高密度運転と山間部の急勾配路線の双方に対応するため、交流・直流の複電圧方式や"
            "回生ブレーキ制御技術が独自に発展してきた。列車が減速する際に主電動機を発電機として動作させ、発生した"
            "電力を架線へ戻して近隣の力行列車で再利用する仕組みは、消費電力量の削減だけでなく摩擦ブレーキの摩耗低減"
            "にも寄与する。近年は変電所に蓄電池設備を併設し、回生失効が起きやすい閑散時間帯でも余剰電力を吸収して"
            "ピーク負荷を平準化する取り組みが全国の路線で広がっている。"
        ),
        (
            "地震波の解析では、伝播速度が速い縦波のP波と、遅れて到達し大きな揺れを引き起こす横波のS波の時間差から"
            "震源までの距離を推定する。緊急地震速報システムは、震源近傍の観測点でP波を検知した瞬間に波形の特徴から"
            "地震の規模と位置を自動計算し、主要動であるS波が都市部へ到達する数秒から数十秒前に警報を配信する。"
            "大規模な海溝型地震では断層破壊が広範囲に及ぶため、単一点の波形だけでなく観測網全体のリアルタイム揺れ"
            "分布を統合するPLUM法などの手法を併用して予測精度の安定化が図られている。"
        ),
        (
            "発酵食品の製造において、麹菌や乳酸菌、酵母といった微生物群の相互作用は風味と保存性の両方を決定づける。"
            "味噌や醤油の仕込みでは、まず麹菌が産生するアミラーゼやプロテアーゼが穀物のでんぷんを糖へ、タンパク質を"
            "アミノ酸へと分解する。続いて耐塩性乳酸菌が有機酸を生成してpHを下げ、雑菌の繁殖を抑えながら熟成環境を"
            "整える。さらに酵母によるアルコール発酵とメイラード反応が数か月から数年にわたり進行することで、複雑な"
            "香気成分と深い旨味が形成される。"
        ),
        (
            "質問: 光ファイバー通信が銅線ケーブルよりも長距離伝送に向いている理由を教えてください。\n"
            "回答: 光ファイバーはガラスやプラスチックの細い芯線の中を全反射させながら光信号を送る"
            "ため、銅線のように電気抵抗による発熱や高周波での表皮効果による減衰が極めて小さいのが特徴です。また"
            "電磁波ノイズの影響を受けにくく、異なる波長の光を1本のファイバーに多重化する波長分割多重(WDM)を使えば、"
            "1本あたり毎秒数十テラビット規模の大容量通信を数十キロメートル以上の中継間隔で安定して維持できます。\n"
            "質問: 弱点や取り扱い上の注意点はありますか？\n"
            "回答: 極端に小さく折り曲げると全反射条件が崩れて光漏れや断線が起きやすく、コネクタ端面の"
            "微細な汚れでも反射損失が増えるため、施工時の曲げ半径管理と端面清掃が不可欠です。"
        ),
        (
            "気象予報の数値シミュレーションでは、大気を水平方向と鉛直方向の三次元格子に分割し、運動方程式や連続の式、"
            "熱力学の第一法則といった流体力学の方程式群を時間ステップごとに数値積分する。しかし格子間隔よりも小さい"
            "積乱雲の対流や地形による微細な乱流は直接解像できないため、物理過程のパラメタリゼーションによって統計的"
            "な影響を組み込む必要がある。さらに初期値のわずかな誤差が時間とともに増幅するカオス性に対処するため、"
            "複数の初期条件から同時に計算するアンサンブル予報によって発生確率や不確実性を定量評価している。"
        ),
    ],
    "py": [
        (
            "import heapq\n"
            "from collections import defaultdict\n\n"
            "def dijkstra_shortest_paths(edges, source):\n"
            "    graph = defaultdict(list)\n"
            "    for u, v, w in edges:\n"
            "        if w < 0:\n"
            "            raise ValueError('Negative edge weights are not supported')\n"
            "        graph[u].append((v, float(w)))\n"
            "    dist = {source: 0.0}\n"
            "    parent = {source: None}\n"
            "    heap = [(0.0, source)]\n"
            "    while heap:\n"
            "        cur_d, u = heapq.heappop(heap)\n"
            "        if cur_d > dist.get(u, float('inf')):\n"
            "            continue\n"
            "        for v, weight in graph[u]:\n"
            "            cand = cur_d + weight\n"
            "            if cand < dist.get(v, float('inf')):\n"
            "                dist[v] = cand\n"
            "                parent[v] = u\n"
            "                heapq.heappush(heap, (cand, v))\n"
            "    return dist, parent\n"
        ),
        (
            "from collections import OrderedDict\n"
            "import threading\n\n"
            "class ThreadSafeLRUCache:\n"
            "    def __init__(self, capacity: int):\n"
            "        if capacity <= 0:\n"
            "            raise ValueError('capacity must be positive')\n"
            "        self._cap = capacity\n"
            "        self._data = OrderedDict()\n"
            "        self._lock = threading.RLock()\n"
            "        self.hits = 0\n"
            "        self.misses = 0\n\n"
            "    def get(self, key, default=None):\n"
            "        with self._lock:\n"
            "            if key not in self._data:\n"
            "                self.misses += 1\n"
            "                return default\n"
            "            self._data.move_to_end(key)\n"
            "            self.hits += 1\n"
            "            return self._data[key]\n\n"
            "    def put(self, key, value) -> None:\n"
            "        with self._lock:\n"
            "            if key in self._data:\n"
            "                self._data.move_to_end(key)\n"
            "            self._data[key] = value\n"
            "            if len(self._data) > self._cap:\n"
            "                self._data.popitem(last=False)\n"
        ),
        (
            "import csv\n"
            "import math\n"
            "from pathlib import Path\n\n"
            "def compute_rolling_zscores(csv_path: Path, col: str, window: int = 20):\n"
            "    values = []\n"
            "    with csv_path.open('r', encoding='utf-8', newline='') as fp:\n"
            "        reader = csv.DictReader(fp)\n"
            "        for row in reader:\n"
            "            raw = row.get(col, '').strip()\n"
            "            if raw:\n"
            "                values.append(float(raw))\n"
            "    out = []\n"
            "    win_sum = 0.0\n"
            "    win_sq = 0.0\n"
            "    for idx, val in enumerate(values):\n"
            "        win_sum += val\n"
            "        win_sq += val * val\n"
            "        if idx >= window:\n"
            "            old = values[idx - window]\n"
            "            win_sum -= old\n"
            "            win_sq -= old * old\n"
            "        n = min(idx + 1, window)\n"
            "        mean = win_sum / n\n"
            "        var = max(win_sq / n - mean * mean, 1e-12)\n"
            "        out.append((idx, val, (val - mean) / math.sqrt(var)))\n"
            "    return out\n"
        ),
        (
            "import asyncio\n"
            "import time\n\n"
            "class AsyncTokenBucket:\n"
            "    def __init__(self, rate_per_sec: float, burst: int):\n"
            "        self.rate = float(rate_per_sec)\n"
            "        self.capacity = float(burst)\n"
            "        self.tokens = float(burst)\n"
            "        self.updated = time.monotonic()\n"
            "        self._lock = asyncio.Lock()\n\n"
            "    async def acquire(self, cost: float = 1.0) -> float:\n"
            "        waited = 0.0\n"
            "        while True:\n"
            "            async with self._lock:\n"
            "                now = time.monotonic()\n"
            "                elapsed = now - self.updated\n"
            "                self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
            "                self.updated = now\n"
            "                if self.tokens >= cost:\n"
            "                    self.tokens -= cost\n"
            "                    return waited\n"
            "                deficit = cost - self.tokens\n"
            "                sleep_for = deficit / self.rate\n"
            "            await asyncio.sleep(sleep_for)\n"
            "            waited += sleep_for\n"
        ),
        (
            "from dataclasses import dataclass, field\n"
            "from typing import Iterable\n\n"
            "@dataclass\n"
            "class Interval:\n"
            "    start: int\n"
            "    end: int\n"
            "    tags: set[str] = field(default_factory=set)\n\n"
            "def merge_overlapping_intervals(items: Iterable[Interval]) -> list[Interval]:\n"
            "    ordered = sorted(items, key=lambda it: (it.start, it.end))\n"
            "    merged: list[Interval] = []\n"
            "    for cur in ordered:\n"
            "        if cur.end < cur.start:\n"
            "            raise ValueError(f'Invalid interval: {cur}')\n"
            "        if not merged or cur.start > merged[-1].end:\n"
            "            merged.append(Interval(cur.start, cur.end, set(cur.tags)))\n"
            "        else:\n"
            "            merged[-1].end = max(merged[-1].end, cur.end)\n"
            "            merged[-1].tags.update(cur.tags)\n"
            "    return merged\n\n"
            "def total_covered_length(items: Iterable[Interval]) -> int:\n"
            "    return sum(it.end - it.start for it in merge_overlapping_intervals(items))\n"
        ),
        (
            "import json\n"
            "import hashlib\n\n"
            "def canonical_json_digest(payload: dict) -> str:\n"
            "    encoded = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=False)\n"
            "    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()\n\n"
            "def flatten_nested_dict(obj: dict, prefix: str = '', sep: str = '.') -> dict[str, object]:\n"
            "    result: dict[str, object] = {}\n"
            "    for key, val in obj.items():\n"
            "        full_key = f'{prefix}{sep}{key}' if prefix else str(key)\n"
            "        if isinstance(val, dict) and val:\n"
            "            result.update(flatten_nested_dict(val, full_key, sep))\n"
            "        elif isinstance(val, list):\n"
            "            for i, elem in enumerate(val):\n"
            "                if isinstance(elem, dict):\n"
            "                    result.update(flatten_nested_dict(elem, f'{full_key}[{i}]', sep))\n"
            "                else:\n"
            "                    result[f'{full_key}[{i}]'] = elem\n"
            "        else:\n"
            "            result[full_key] = val\n"
            "    return result\n"
        ),
    ],
    "sql": [
        (
            "WITH monthly_sales AS (\n"
            "    SELECT\n"
            "        o.department_id,\n"
            "        DATE_TRUNC('month', o.order_date) AS sales_month,\n"
            "        COUNT(DISTINCT o.customer_id) AS unique_buyers,\n"
            "        SUM(oi.quantity * oi.unit_price * (1.0 - oi.discount_rate)) AS net_revenue\n"
            "    FROM orders o\n"
            "    INNER JOIN order_items oi ON oi.order_id = o.id\n"
            "    WHERE o.status = 'completed'\n"
            "      AND o.order_date >= DATE '2025-01-01'\n"
            "      AND o.order_date < DATE '2026-01-01'\n"
            "    GROUP BY o.department_id, DATE_TRUNC('month', o.order_date)\n"
            "),\n"
            "ranked AS (\n"
            "    SELECT\n"
            "        d.title AS department_name,\n"
            "        m.sales_month,\n"
            "        m.unique_buyers,\n"
            "        m.net_revenue,\n"
            "        LAG(m.net_revenue) OVER (PARTITION BY m.department_id ORDER BY m.sales_month) AS prev_rev,\n"
            "        DENSE_RANK() OVER (PARTITION BY m.sales_month ORDER BY m.net_revenue DESC) AS rev_rank\n"
            "    FROM monthly_sales m\n"
            "    JOIN departments d ON d.id = m.department_id\n"
            ")\n"
            "SELECT department_name, sales_month, unique_buyers, ROUND(net_revenue, 2) AS net_revenue,\n"
            "       ROUND((net_revenue - prev_rev) / NULLIF(prev_rev, 0) * 100.0, 2) AS mom_growth_pct\n"
            "FROM ranked WHERE rev_rank <= 5 ORDER BY sales_month DESC, rev_rank ASC;\n"
        ),
        (
            "CREATE TABLE IF NOT EXISTS sensor_readings (\n"
            "    device_id      BIGINT NOT NULL,\n"
            "    recorded_at    TIMESTAMPTZ NOT NULL,\n"
            "    temperature_c  DOUBLE PRECISION NOT NULL,\n"
            "    humidity_pct   DOUBLE PRECISION CHECK (humidity_pct BETWEEN 0 AND 100),\n"
            "    battery_mv     INTEGER NOT NULL,\n"
            "    PRIMARY KEY (device_id, recorded_at)\n"
            ");\n\n"
            "CREATE INDEX idx_sensor_low_battery ON sensor_readings (recorded_at DESC)\n"
            "WHERE battery_mv < 3400;\n\n"
            "SELECT\n"
            "    device_id,\n"
            "    DATE_TRUNC('hour', recorded_at) AS bucket_hr,\n"
            "    AVG(temperature_c) AS avg_temp,\n"
            "    PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY temperature_c) AS p95_temp,\n"
            "    MIN(battery_mv) AS min_batt_mv,\n"
            "    COUNT(*) AS sample_cnt\n"
            "FROM sensor_readings\n"
            "WHERE recorded_at >= NOW() - INTERVAL '7 days'\n"
            "GROUP BY device_id, DATE_TRUNC('hour', recorded_at)\n"
            "HAVING MIN(battery_mv) < 3500 OR MAX(temperature_c) > 65.0\n"
            "ORDER BY bucket_hr DESC, min_batt_mv ASC;\n"
        ),
        (
            "WITH RECURSIVE org_tree AS (\n"
            "    SELECT id, full_name, manager_id, role_title, 0 AS depth, ARRAY[id] AS path\n"
            "    FROM employees\n"
            "    WHERE manager_id IS NULL AND terminated_at IS NULL\n"
            "    UNION ALL\n"
            "    SELECT e.id, e.full_name, e.manager_id, e.role_title, t.depth + 1, t.path || e.id\n"
            "    FROM employees e\n"
            "    INNER JOIN org_tree t ON e.manager_id = t.id\n"
            "    WHERE e.terminated_at IS NULL AND NOT (e.id = ANY(t.path))\n"
            "),\n"
            "direct_counts AS (\n"
            "    SELECT manager_id, COUNT(*) AS direct_reports\n"
            "    FROM employees\n"
            "    WHERE terminated_at IS NULL AND manager_id IS NOT NULL\n"
            "    GROUP BY manager_id\n"
            ")\n"
            "SELECT\n"
            "    o.id, o.full_name, o.role_title, o.depth,\n"
            "    COALESCE(dc.direct_reports, 0) AS direct_reports\n"
            "FROM org_tree o\n"
            "LEFT JOIN direct_counts dc ON dc.manager_id = o.id\n"
            "WHERE o.depth <= 4\n"
            "ORDER BY o.path;\n"
        ),
        (
            "WITH first_touch AS (\n"
            "    SELECT\n"
            "        account_id,\n"
            "        DATE_TRUNC('week', MIN(created_at)) AS cohort_week\n"
            "    FROM subscription_events\n"
            "    WHERE event_type = 'trial_started'\n"
            "    GROUP BY account_id\n"
            "),\n"
            "weekly_activity AS (\n"
            "    SELECT DISTINCT\n"
            "        f.cohort_week,\n"
            "        f.account_id,\n"
            "        FLOOR(EXTRACT(EPOCH FROM (DATE_TRUNC('week', e.created_at) - f.cohort_week)) / 604800) AS week_num\n"
            "    FROM first_touch f\n"
            "    INNER JOIN subscription_events e ON e.account_id = f.account_id\n"
            "    WHERE e.event_type IN ('invoice_paid', 'api_usage')\n"
            ")\n"
            "SELECT\n"
            "    cohort_week,\n"
            "    week_num,\n"
            "    COUNT(DISTINCT account_id) AS retained_accounts,\n"
            "    ROUND(100.0 * COUNT(DISTINCT account_id) / FIRST_VALUE(COUNT(DISTINCT account_id))\n"
            "          OVER (PARTITION BY cohort_week ORDER BY week_num), 1) AS retention_pct\n"
            "FROM weekly_activity\n"
            "WHERE week_num BETWEEN 0 AND 12\n"
            "GROUP BY cohort_week, week_num\n"
            "ORDER BY cohort_week DESC, week_num ASC;\n"
        ),
        (
            "BEGIN;\n"
            "WITH locked_stock AS (\n"
            "    SELECT warehouse_id, sku, on_hand_qty, reserved_qty\n"
            "    FROM inventory_balances\n"
            "    WHERE sku = 'SKU-88412' AND (on_hand_qty - reserved_qty) >= 15\n"
            "    ORDER BY priority_rank ASC\n"
            "    LIMIT 1\n"
            "    FOR UPDATE SKIP LOCKED\n"
            "),\n"
            "updated AS (\n"
            "    UPDATE inventory_balances ib\n"
            "    SET reserved_qty = ib.reserved_qty + 15,\n"
            "        updated_at = NOW()\n"
            "    FROM locked_stock ls\n"
            "    WHERE ib.warehouse_id = ls.warehouse_id AND ib.sku = ls.sku\n"
            "    RETURNING ib.warehouse_id, ib.sku, ib.on_hand_qty - ib.reserved_qty AS remaining_avail\n"
            ")\n"
            "INSERT INTO reservation_ledger (warehouse_id, sku, qty_delta, reason, created_at)\n"
            "SELECT warehouse_id, sku, 15, 'checkout_hold', NOW()\n"
            "FROM updated;\n"
            "COMMIT;\n"
        ),
        (
            "SELECT\n"
            "    r.region_code,\n"
            "    p.category,\n"
            "    COUNT(DISTINCT s.shipment_id) AS total_shipments,\n"
            "    SUM(CASE WHEN s.delivered_at <= s.promised_at THEN 1 ELSE 0 END) AS on_time_cnt,\n"
            "    ROUND(100.0 * AVG(CASE WHEN s.delivered_at <= s.promised_at THEN 1.0 ELSE 0.0 END), 2) AS sla_rate,\n"
            "    ROUND(AVG(EXTRACT(EPOCH FROM (s.delivered_at - s.dispatched_at)) / 3600.0), 2) AS avg_transit_hrs\n"
            "FROM shipments s\n"
            "JOIN warehouses w ON w.id = s.origin_warehouse_id\n"
            "JOIN regions r ON r.id = w.region_id\n"
            "JOIN products p ON p.sku = s.primary_sku\n"
            "WHERE s.dispatched_at >= TIMESTAMP '2026-01-01 00:00:00'\n"
            "  AND s.delivered_at IS NOT NULL\n"
            "  AND s.carrier_code NOT IN ('INTERNAL_TEST', 'DEMO')\n"
            "GROUP BY GROUPING SETS ((r.region_code, p.category), (r.region_code), ())\n"
            "ORDER BY r.region_code NULLS LAST, sla_rate ASC;\n"
        ),
    ],
}


class SimpleRWKVTokenizer:
    def __init__(self, vocab_path: Path):
        self.root: dict = {}
        with open(vocab_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.rstrip("\r\n")
                if not line:
                    continue
                sp1 = line.find(" ")
                sp2 = line.rfind(" ")
                if sp1 < 0 or sp2 <= sp1:
                    continue
                idx = int(line[:sp1])
                raw = ast.literal_eval(line[sp1 + 1 : sp2])
                b = raw.encode("utf-8") if isinstance(raw, str) else bytes(raw)
                cur = self.root
                for byte in b:
                    nxt = cur.get(byte)
                    if nxt is None:
                        nxt = {}
                        cur[byte] = nxt
                    cur = nxt
                cur[-1] = idx

    def encode(self, text: str) -> list[int]:
        data = text.encode("utf-8")
        n = len(data)
        pos = 0
        ids: list[int] = []
        while pos < n:
            cur = self.root
            best_id = -1
            best_end = pos
            p = pos
            while p < n and data[p] in cur:
                cur = cur[data[p]]
                p += 1
                if -1 in cur:
                    best_id = cur[-1]
                    best_end = p
            if best_id < 0:
                pos += 1
            else:
                ids.append(best_id)
                pos = best_end
        return ids


def pack_w4nf4_tensors(
    q_idx: np.ndarray,      # [M, K] uint8 in [0..15]
    u_raw: np.ndarray,      # [M, K//64] uint8 in [0..255]
    z_u8: np.ndarray,       # [M, K//64] uint8 in [0..255]
) -> bytes:
    """Pack C1f tensors into HVX interleaved layout [M/32, K/128, 17, 128]."""
    M, K = q_idx.shape
    assert M % 32 == 0 and K % 128 == 0
    num_mb = M // 32
    num_gp = K // 128

    q_t = q_idx.reshape(num_mb, 32, num_gp, 16, 2, 4).transpose(0, 2, 3, 1, 5, 4)
    packed_q = (q_t[..., 0] | (q_t[..., 1] << 4)).reshape(num_mb, num_gp, 16, 128)

    u_t = u_raw.reshape(num_mb, 32, num_gp, 2).transpose(0, 2, 1, 3).astype("<u4")
    z_t = z_u8.reshape(num_mb, 32, num_gp, 2).transpose(0, 2, 1, 3).astype("<u4")
    meta_u32 = (z_t[..., 1] << 24) | (u_t[..., 1] << 16) | (z_t[..., 0] << 8) | u_t[..., 0]
    meta_bytes = np.ascontiguousarray(meta_u32).view(np.uint8).reshape(num_mb, num_gp, 1, 128)

    return np.ascontiguousarray(np.concatenate([packed_q, meta_bytes], axis=2)).tobytes()


def unpack_w4nf4_gemv_ref(p_bytes: bytes, x_q: np.ndarray, M: int, K: int) -> np.ndarray:
    """Scalar reference GEMV matching HVX rwkv_gemv_w4nf4_pg64_* (unshifted sum of prod)."""
    arr = np.frombuffer(p_bytes, dtype=np.uint8).reshape(M // 32, K // 128, 17, 128)
    y_out = np.zeros(M, dtype=np.int64)
    for mb in range(M // 32):
        for gp in range(K // 128):
            meta = arr[mb, gp, 16].view("<u4")
            u0 = (meta & 0xFF).astype(np.int64)
            z0 = ((meta >> 8) & 0xFF).astype(np.int64)
            u1 = ((meta >> 16) & 0xFF).astype(np.int64)
            z1 = ((meta >> 24) & 0xFF).astype(np.int64)
            for gl, u_v, z_v in ((0, u0, z0), (1, u1, z1)):
                g_acc = np.zeros(32, dtype=np.int64)
                for p in range(8):
                    v = arr[mb, gp, gl * 8 + p].reshape(32, 4)
                    lo = NF4_U8_NP[v & 0x0F].astype(np.int64) - z_v[:, None]
                    hi = NF4_U8_NP[v >> 4].astype(np.int64) - z_v[:, None]
                    k_lo = (2 * gp + gl) * 64 + p * 8
                    g_acc += lo @ x_q[k_lo : k_lo + 4].astype(np.int64)
                    g_acc += hi @ x_q[k_lo + 4 : k_lo + 8].astype(np.int64)
                y_out[mb * 32 : (mb + 1) * 32] += g_acc * u_v
    return y_out


def _fit_c1f_params_groups(
    w: torch.Tensor,
    h_diag: torch.Tensor | None = None,
    n_alphas: int = 9,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (es [M, ng], u_raw [M, ng], zi [M, ng], row_scale [M])."""
    M, K = w.shape
    G = 64
    ng = K // G
    alphas = torch.linspace(0.68, 1.00, n_alphas, dtype=torch.float32)

    es_all = torch.empty((M, ng), dtype=torch.float32)
    u_all = torch.empty((M, ng), dtype=torch.uint8)
    zi_all = torch.empty((M, ng), dtype=torch.float32)
    rs_all = torch.empty((M,), dtype=torch.float32)

    hw_g = None
    if h_diag is not None:
        hw_g = h_diag.float().clamp(min=0.0).view(1, ng, G)
        g_sum = hw_g.sum(dim=2, keepdim=True)
        hw_g = torch.where(g_sum > 1e-18, hw_g / g_sum.clamp(min=1e-18), torch.full_like(hw_g, 1.0 / G))

    chunk_m = 256
    for m0 in range(0, M, chunk_m):
        m1 = min(m0 + chunk_m, M)
        wg = w[m0:m1].view(m1 - m0, ng, G)
        wmin = wg.amin(dim=2)
        wmax = wg.amax(dim=2)
        wmid = 0.5 * (wmin + wmax)
        whalf = 0.5 * (wmax - wmin)

        best_s = (wmax - wmin) / NF4_SPAN
        best_zi = torch.zeros_like(best_s)
        best_err = torch.full_like(best_s, float("inf"))

        for a in alphas:
            sc = (2.0 * whalf * a) / NF4_SPAN
            inv = torch.where(sc > 1e-12, 1.0 / sc.clamp(min=1e-12), torch.zeros_like(sc))
            zi = torch.round(-wmid * inv).clamp(-128.0, 127.0)
            idx = torch.bucketize(wg * inv.unsqueeze(2) + zi.unsqueeze(2), NF4_MIDS)
            diff2 = (wg - (NF4_I8[idx] - zi.unsqueeze(2)) * sc.unsqueeze(2)).square()
            err = (diff2 * hw_g).sum(dim=2) if hw_g is not None else diff2.sum(dim=2)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, sc, best_s)
            best_zi = torch.where(better, zi, best_zi)

        row_scale = best_s.amax(dim=1).clamp(min=1e-12)
        u = torch.round((best_s / row_scale.unsqueeze(1)) * 255.0).clamp(0.0, 255.0)
        es = (row_scale.unsqueeze(1) / 255.0) * u

        es_all[m0:m1] = es
        u_all[m0:m1] = u.to(torch.uint8)
        zi_all[m0:m1] = best_zi
        rs_all[m0:m1] = row_scale

    return es_all, u_all, zi_all, rs_all


def quantize_w4nf4_group64_datafree(w_2d: np.ndarray, n_alphas: int = 13) -> tuple[bytes, np.ndarray, float]:
    """Data-free C1f quantization + HVX packing."""
    w = torch.from_numpy(np.ascontiguousarray(w_2d, dtype=np.float32))
    M, K = w.shape
    ng = K // 64
    es, u_raw, zi, rs = _fit_c1f_params_groups(w, h_diag=None, n_alphas=n_alphas)

    q_idx = torch.empty((M, K), dtype=torch.uint8)
    w_rec = torch.empty_like(w)
    chunk_m = 256
    for m0 in range(0, M, chunk_m):
        m1 = min(m0 + chunk_m, M)
        wg = w[m0:m1].view(m1 - m0, ng, 64)
        es_c, zi_c = es[m0:m1], zi[m0:m1]
        inv = torch.where(es_c > 1e-12, 1.0 / es_c.clamp(min=1e-12), torch.zeros_like(es_c))
        idx = torch.bucketize(wg * inv.unsqueeze(2) + zi_c.unsqueeze(2), NF4_MIDS)
        q_idx[m0:m1] = idx.to(torch.uint8).reshape(m1 - m0, K)
        q_val = torch.where(es_c.unsqueeze(2) > 0.0, NF4_I8[idx] - zi_c.unsqueeze(2), torch.zeros_like(wg))
        w_rec[m0:m1] = (q_val * es_c.unsqueeze(2)).reshape(m1 - m0, K)

    cos = float(F.cosine_similarity(w.reshape(-1), w_rec.reshape(-1), dim=0).item())
    z_u8 = (zi.to(torch.int32) + 128).clamp(0, 255).to(torch.uint8).numpy()
    packed = pack_w4nf4_tensors(q_idx.numpy(), u_raw.numpy(), z_u8)
    return packed, rs.numpy().astype(np.float32), cos


def _apply_c1f_fast(w: torch.Tensor) -> torch.Tensor:
    M, K = w.shape
    ng = K // 64
    w_rec = torch.empty_like(w)
    for m0 in range(0, M, 512):
        m1 = min(m0 + 512, M)
        wg = w[m0:m1].view(m1 - m0, ng, 64)
        wmin = wg.amin(dim=2)
        wmax = wg.amax(dim=2)
        wmid = 0.5 * (wmin + wmax)
        sc = (wmax - wmin) / NF4_SPAN
        rs = sc.amax(dim=1).clamp(min=1e-12)
        es = (rs.unsqueeze(1) / 255.0) * torch.round((sc / rs.unsqueeze(1)) * 255.0).clamp(0.0, 255.0)
        inv = torch.where(es > 1e-12, 1.0 / es.clamp(min=1e-12), torch.zeros_like(es))
        zi = torch.round(-wmid * inv).clamp(-128.0, 127.0)
        idx = torch.bucketize(wg * inv.unsqueeze(2) + zi.unsqueeze(2), NF4_MIDS)
        q_val = torch.where(es.unsqueeze(2) > 0.0, NF4_I8[idx] - zi.unsqueeze(2), torch.zeros_like(wg))
        w_rec[m0:m1] = (q_val * es.unsqueeze(2)).reshape(m1 - m0, K)
    return w_rec


def _quant_act_pg64(x: torch.Tensor, unsigned: bool = False) -> torch.Tensor:
    B, K = x.shape
    qmax = 255.0 if unsigned else 127.0
    g_amax_all = x.amax(dim=1, keepdim=True) if unsigned else x.abs().amax(dim=1, keepdim=True)
    xg = x.view(B, -1, 64)
    gam = xg.amax(dim=2) if unsigned else xg.abs().amax(dim=2)
    ratio = torch.where(gam > 1e-12, g_amax_all / gam.clamp(min=1e-12), torch.ones_like(gam))
    e = torch.floor(torch.log2(ratio.clamp(min=1.0))).clamp(0.0, 7.0)
    pow2 = torch.pow(2.0, e)
    pow2 = torch.where((e > 0) & (gam * pow2 > g_amax_all), pow2 * 0.5, pow2)
    scale_g = (g_amax_all / qmax) / pow2
    inv_g = torch.where((gam > 1e-12) & (g_amax_all > 1e-12), 1.0 / scale_g.clamp(min=1e-12), torch.zeros_like(scale_g))
    q = torch.round(xg * inv_g.unsqueeze(2)).clamp(0.0, 255.0) if unsigned else torch.round(xg * inv_g.unsqueeze(2)).clamp(-127.0, 127.0)
    return (q * scale_g.unsqueeze(2)).reshape(B, K)


def _quant_act_i8(x: torch.Tensor) -> torch.Tensor:
    am = x.abs().amax(dim=1, keepdim=True)
    sc = (am / 127.0).clamp(min=1e-12)
    return torch.where(am > 1e-12, torch.round(x / sc).clamp(-127.0, 127.0) * sc, torch.zeros_like(x))


def _quant_w8_row(w: torch.Tensor) -> torch.Tensor:
    rs = (w.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    return torch.round(w / rs).clamp(-127.0, 127.0) * rs


def _compute_h_inv_chol(H: torch.Tensor, damp_perc: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    H64 = H.to(torch.float64).clone()
    diag = torch.diagonal(H64)
    dead = diag <= 1e-12
    H64[dead, dead] = 1.0
    mean_d = float(diag[~dead].mean().item()) if (~dead).any() else 1.0
    for mult in (1.0, 2.5, 5.0, 10.0, 25.0):
        damp = damp_perc * mult * mean_d
        Hd = H64.clone()
        Hd.diagonal().add_(damp)
        try:
            L = torch.linalg.cholesky(Hd)
            H_inv = torch.cholesky_inverse(L)
            H_inv_u = torch.linalg.cholesky(H_inv, upper=True)
            return H_inv_u.to(torch.float32), dead
        except RuntimeError:
            continue
    raise RuntimeError("Cholesky failed even at 25x damping")


def _gptq_c1f_actorder(
    w_in: torch.Tensor,
    H: torch.Tensor,
    damp_perc: float = 0.01,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Exact act-order static-groups GPTQ for C1f.
    Returns (w_deq [M, K], q_idx [M, K] uint8, u_raw [M, ng] uint8, z_u8 [M, ng] uint8, row_scale [M] f32, cos).
    """
    M, K = w_in.shape
    G = 64
    W = w_in.float().clone()
    h_diag = torch.diagonal(H).float().clone()

    es_all, u_all, zi_all, rs_all = _fit_c1f_params_groups(W, h_diag=h_diag, n_alphas=9)
    perm = torch.argsort(h_diag, descending=True)
    inv_perm = torch.argsort(perm)
    W = W[:, perm].contiguous()
    H_p = H[perm][:, perm].contiguous()
    Hinv, dead_p = _compute_h_inv_chol(H_p, damp_perc=damp_perc)
    W[:, dead_p] = 0.0

    col_g = (perm // G).tolist()
    Q_deq = torch.zeros_like(W)
    Q_idx = torch.zeros((M, K), dtype=torch.uint8)
    for i1 in range(0, K, 64):
        i2 = min(i1 + 64, K)
        cnt = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        I1 = torch.zeros((M, cnt), dtype=torch.uint8)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        for j in range(cnt):
            col_idx = i1 + j
            w_col = W1[:, j]
            d = Hinv1[j, j]
            g = col_g[col_idx]
            es_c = es_all[:, g]
            zi_c = zi_all[:, g]
            inv = torch.where(es_c > 1e-12, 1.0 / es_c.clamp(min=1e-12), torch.zeros_like(es_c))
            idx = torch.bucketize(w_col * inv + zi_c, NF4_MIDS)
            q_col = torch.where(es_c > 0.0, (NF4_I8[idx] - zi_c) * es_c, torch.zeros_like(w_col))
            Q1[:, j] = q_col
            I1[:, j] = idx.to(torch.uint8)
            if not dead_p[col_idx]:
                err = (w_col - q_col) / d
                Err1[:, j] = err
                if j + 1 < cnt:
                    W1[:, j + 1 :] -= err.unsqueeze(1) * Hinv1[j, j + 1 :].unsqueeze(0)

        Q_deq[:, i1:i2] = Q1
        Q_idx[:, i1:i2] = I1
        if i2 < K:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    w_deq = Q_deq[:, inv_perm].contiguous()
    q_idx_np = Q_idx[:, inv_perm].contiguous().numpy()
    u_raw_np = u_all.numpy()
    z_u8_np = (zi_all.to(torch.int32) + 128).clamp(0, 255).to(torch.uint8).numpy()
    rs_np = rs_all.numpy().astype(np.float32)
    cos = float(F.cosine_similarity(w_in.reshape(-1), w_deq.reshape(-1), dim=0).item())
    return w_deq, q_idx_np, u_raw_np, z_u8_np, rs_np, cos


def _awq_search_conservative(
    weights: list[torch.Tensor],
    xs: list[torch.Tensor],
    unsigned_act: bool = False,
    max_ratio: float = 2.0,
) -> torch.Tensor:
    K = weights[0].shape[1]
    if max_ratio <= 1.0001:
        return torch.ones(K, dtype=torch.float32)
    act_abs = torch.zeros(K, dtype=torch.float32)
    for x in xs:
        act_abs += x.abs().mean(dim=0)
    act_abs = (act_abs / len(xs)).clamp(min=1e-5)

    xs_sub, ys_ref = [], []
    for w, x in zip(weights, xs):
        step = max(1, x.shape[0] // 320)
        x_s = x[::step][:320].contiguous()
        xs_sub.append(x_s)
        ys_ref.append(F.linear(x_s, w))

    best_s = torch.ones(K, dtype=torch.float32)
    best_loss = float("inf")
    lo_c, hi_c = 1.0 / max_ratio, max_ratio

    for alpha in (0.0, 0.2, 0.4, 0.6, 0.8):
        if alpha == 0.0:
            s = torch.ones(K, dtype=torch.float32)
        else:
            s = act_abs.pow(alpha)
            s = s / math.sqrt(float(s.max().item()) * float(s.min().item()) + 1e-12)
            s = s.clamp(lo_c, hi_c)
        inv_s = 1.0 / s
        total_loss = 0.0
        for w, x_s, y_ref in zip(weights, xs_sub, ys_ref):
            w_q = _apply_c1f_fast(w * s.unsqueeze(0))
            x_q = _quant_act_pg64(x_s * inv_s.unsqueeze(0), unsigned_act)
            total_loss += float((y_ref - F.linear(x_q, w_q)).square().mean().item())
        if total_loss < best_loss:
            best_loss = total_loss
            best_s = s.clone()
    return best_s


@torch.no_grad()
def calibrate_and_pack_layers_c1f(
    sd: dict[str, torch.Tensor],
    n_layers: int,
    d_model: int,
    n_heads: int,
    head_dim: int,
    vocab_path: Path,
    use_awq: bool = True,
    awq_max_ratio: float = 2.0,
    gptq_damp: float = 0.01,
) -> list[dict]:
    """
    Runs sequential layer-by-layer offline AWQ + act-order GPTQ calibration for C1f.
    Returns a list of per-layer dicts containing:
      - packed_body: {sub_name: (packed_bytes, row_scale_f32, cos)}
      - adjusted_lora: {k: float32 numpy array (original BlinkDL [in, out] orientation)}
      - adjusted_vecs: {"ln1.weight", "ln1.bias", "ln2.weight", "ln2.bias": float32 numpy array}
    """
    t0 = time.time()
    tok = SimpleRWKVTokenizer(vocab_path)
    all_texts = [t for dom in ("en", "ko", "ja", "py", "sql") for t in DEFAULT_CALIB_BY_DOMAIN[dom]]
    enc = [tok.encode(t) for t in all_texts]
    min_len = min(len(s) for s in enc)
    calib_toks = torch.tensor([s[:min_len] for s in enc], dtype=torch.long)
    B, T = calib_toks.shape
    D, H, N = d_model, n_heads, head_dim
    print(
        f"[C1f Calib] {B}x{T} = {B*T} balanced tokens (5 domains x {6*min_len}) | "
        f"AWQ={'ON (max_ratio=' + str(awq_max_ratio) + ')' if use_awq and awq_max_ratio > 1.0001 else 'OFF'} | "
        f"GPTQ=act-order (damp={gptq_damp})",
        flush=True,
    )

    emb_w8 = _quant_w8_row(sd["emb.weight"].detach().float().contiguous())
    ln0_w = sd["blocks.0.ln0.weight"].detach().float().contiguous()
    ln0_b = sd["blocks.0.ln0.bias"].detach().float().contiguous()
    x_cur = F.layer_norm(emb_w8[calib_toks], (D,), ln0_w, ln0_b, eps=1e-5)
    v_first_cur = None

    results: list[dict] = []

    for l in range(n_layers):
        t_l = time.time()
        p = f"blocks.{l}."

        def g(k: str) -> torch.Tensor:
            return sd[p + k].detach().float().contiguous().clone()

        ln1_w, ln1_b = g("ln1.weight"), g("ln1.bias")
        ln2_w, ln2_b = g("ln2.weight"), g("ln2.bias")
        ln_x_w, ln_x_b = g("att.ln_x.weight"), g("att.ln_x.bias")
        x_r, x_w, x_k, x_v, x_a, x_g = (
            g("att.x_r").reshape(-1), g("att.x_w").reshape(-1), g("att.x_k").reshape(-1),
            g("att.x_v").reshape(-1), g("att.x_a").reshape(-1), g("att.x_g").reshape(-1),
        )
        w0, a0 = g("att.w0").reshape(-1), g("att.a0").reshape(-1)
        w1, w2 = g("att.w1"), g("att.w2")
        a1, a2 = g("att.a1"), g("att.a2")
        g1, g2 = g("att.g1"), g("att.g2")
        v0 = g("att.v0").reshape(-1) if l > 0 else None
        v1 = g("att.v1") if l > 0 else None
        v2 = g("att.v2") if l > 0 else None
        k_k, k_a = g("att.k_k").reshape(-1), g("att.k_a").reshape(-1)
        r_k = g("att.r_k").reshape(H, N)
        ffn_x_k = g("ffn.x_k").reshape(-1)

        att_r = g("att.receptance.weight")
        att_k = g("att.key.weight")
        att_v = g("att.value.weight")
        att_o = g("att.output.weight")
        ffn_k = g("ffn.key.weight")
        ffn_v = g("ffn.value.weight")

        # Ensure LoRA orientation [in, out] for calibration math
        def ensure_in_out(t: torch.Tensor, in_d: int, out_d: int) -> tuple[torch.Tensor, bool]:
            if t.shape == (in_d, out_d):
                return t, False
            assert t.shape == (out_d, in_d)
            return t.T.contiguous(), True

        w1, w1_tr = ensure_in_out(w1, D, w1.shape[1] if w1.shape[0] == D else w1.shape[0])
        a1, a1_tr = ensure_in_out(a1, D, a1.shape[1] if a1.shape[0] == D else a1.shape[0])
        g1, g1_tr = ensure_in_out(g1, D, g1.shape[1] if g1.shape[0] == D else g1.shape[0])
        w2, w2_tr = ensure_in_out(w2, w1.shape[1], D)
        a2, a2_tr = ensure_in_out(a2, a1.shape[1], D)
        g2, g2_tr = ensure_in_out(g2, g1.shape[1], D)
        if l > 0:
            v1, v1_tr = ensure_in_out(v1, D, v1.shape[1] if v1.shape[0] == D else v1.shape[0])
            v2, v2_tr = ensure_in_out(v2, v1.shape[1], D)

        # 1. LN1 -> att_r, att_k, att_v (+ LoRA w1/a1/v1/g1)
        xn1 = F.layer_norm(x_cur, (D,), ln1_w, ln1_b, eps=1e-5)
        prev1 = torch.zeros_like(xn1)
        prev1[:, 1:, :] = xn1[:, :-1, :]
        xx1 = prev1 - xn1
        xr = (xn1 + xx1 * x_r).reshape(B * T, D)
        xk = (xn1 + xx1 * x_k).reshape(B * T, D)
        xv = (xn1 + xx1 * x_v).reshape(B * T, D)

        if use_awq and awq_max_ratio > 1.0001:
            s1 = _awq_search_conservative([att_r, att_k, att_v], [xr, xk, xv], False, awq_max_ratio)
            inv_s1 = 1.0 / s1
            ln1_w = ln1_w * inv_s1
            ln1_b = ln1_b * inv_s1
            att_r = att_r * s1.unsqueeze(0)
            att_k = att_k * s1.unsqueeze(0)
            att_v = att_v * s1.unsqueeze(0)
            w1 = w1 * s1.unsqueeze(1)
            a1 = a1 * s1.unsqueeze(1)
            g1 = g1 * s1.unsqueeze(1)
            if l > 0:
                v1 = v1 * s1.unsqueeze(1)
            xr, xk, xv = xr * inv_s1.unsqueeze(0), xk * inv_s1.unsqueeze(0), xv * inv_s1.unsqueeze(0)

        packed_body: dict[str, tuple[bytes, np.ndarray, float]] = {}

        for sub, w_t, x_m in (
            ("att.receptance.weight", att_r, xr),
            ("att.key.weight", att_k, xk),
            ("att.value.weight", att_v, xv),
        ):
            Hm = (x_m.T @ x_m) / float(B * T)
            w_deq, q_i, u_r, z_u, rs_np, cos = _gptq_c1f_actorder(w_t, Hm, damp_perc=gptq_damp)
            packed_body[sub] = (pack_w4nf4_tensors(q_i, u_r, z_u), rs_np, cos)
            if sub == "att.receptance.weight":
                att_r = w_deq
            elif sub == "att.key.weight":
                att_k = w_deq
            else:
                att_v = w_deq

        # Save adjusted LoRA raw floats (before W8 rounding; pack_rwkv7_hvx quantizes W8!)
        adj_lora_raw = {
            "att.w1": (w1.T if w1_tr else w1).numpy(),
            "att.w2": (w2.T if w2_tr else w2).numpy(),
            "att.a1": (a1.T if a1_tr else a1).numpy(),
            "att.a2": (a2.T if a2_tr else a2).numpy(),
            "att.g1": (g1.T if g1_tr else g1).numpy(),
        }
        if l > 0:
            adj_lora_raw["att.v1"] = (v1.T if v1_tr else v1).numpy()
            adj_lora_raw["att.v2"] = (v2.T if v2_tr else v2).numpy()

        w1_q8 = _quant_w8_row(w1.T).T.contiguous()
        w2_q8 = _quant_w8_row(w2.T).T.contiguous()
        a1_q8 = _quant_w8_row(a1.T).T.contiguous()
        a2_q8 = _quant_w8_row(a2.T).T.contiguous()
        g1_q8 = _quant_w8_row(g1.T).T.contiguous()
        g2_tmp_q8 = _quant_w8_row(g2.T).T.contiguous()
        if l > 0:
            v1_q8 = _quant_w8_row(v1.T).T.contiguous()
            v2_q8 = _quant_w8_row(v2.T).T.contiguous()

        # Attention forward to collect y_att
        xn1_q = F.layer_norm(x_cur, (D,), ln1_w, ln1_b, eps=1e-5)
        prev1_q = torch.zeros_like(xn1_q)
        prev1_q[:, 1:, :] = xn1_q[:, :-1, :]
        xx1_q = prev1_q - xn1_q
        xr_q = _quant_act_pg64((xn1_q + xx1_q * x_r).reshape(B * T, D), False)
        xk_q = _quant_act_pg64((xn1_q + xx1_q * x_k).reshape(B * T, D), False)
        xv_q = _quant_act_pg64((xn1_q + xx1_q * x_v).reshape(B * T, D), False)
        xw_q = _quant_act_i8((xn1_q + xx1_q * x_w).reshape(B * T, D))
        xa_q = _quant_act_i8((xn1_q + xx1_q * x_a).reshape(B * T, D))
        xg_q = _quant_act_i8((xn1_q + xx1_q * x_g).reshape(B * T, D))

        r = F.linear(xr_q, att_r).view(B, T, D)
        k = F.linear(xk_q, att_k).view(B, T, D)
        v = F.linear(xv_q, att_v).view(B, T, D)
        w = torch.exp(-0.6065306597 * torch.sigmoid(w0 + _quant_act_i8(torch.tanh(xw_q @ w1_q8)) @ w2_q8)).view(B, T, D)
        a = torch.sigmoid(a0 + _quant_act_i8(xa_q @ a1_q8) @ a2_q8).view(B, T, D)
        if l == 0:
            v_first_cur = v.clone()
        else:
            v = v + (v_first_cur - v) * torch.sigmoid(v0 + _quant_act_i8(xv_q @ v1_q8) @ v2_q8).view(B, T, D)
        g_out = (_quant_act_i8(torch.sigmoid(xg_q @ g1_q8)) @ g2_tmp_q8).view(B, T, D)

        S = torch.zeros(B, H, N, N, dtype=torch.float32)
        y_all = torch.empty(B, T, D, dtype=torch.float32)
        kk_all = F.normalize((k * k_k).view(B, T, H, N), dim=-1, eps=1e-12)
        ke_all = (k * (1.0 + (a - 1.0) * k_a)).view(B, T, H, N)
        r_all, w_all, v_all = r.view(B, T, H, N), w.view(B, T, H, N), v.view(B, T, H, N)
        ab_all = a.view(B, T, H, N) * kk_all
        for t in range(T):
            sa_t = (S * kk_all[:, t].unsqueeze(2)).sum(dim=-1, keepdim=True)
            S = S * w_all[:, t].unsqueeze(2) - sa_t * ab_all[:, t].unsqueeze(2) + v_all[:, t].unsqueeze(3) * ke_all[:, t].unsqueeze(2)
            y_all[:, t] = (S * r_all[:, t].unsqueeze(2)).sum(dim=-1).reshape(B, D)
        y_gn = F.group_norm(y_all.reshape(B * T, D), H, ln_x_w, ln_x_b, eps=64e-5).view(B, T, D)
        bonus = (r_all * ke_all * r_k).sum(dim=-1, keepdim=True)
        y_att = ((y_gn + (bonus * v_all).reshape(B, T, D)) * g_out).reshape(B * T, D)

        # 2. att_o (AWQ absorbed into g2 output columns -> per-row FP32 scale!)
        if use_awq and awq_max_ratio > 1.0001:
            so = _awq_search_conservative([att_o], [y_att], False, awq_max_ratio)
            inv_so = 1.0 / so
            g2 = g2 * inv_so.unsqueeze(0)
            att_o = att_o * so.unsqueeze(0)
            y_att = y_att * inv_so.unsqueeze(0)
        adj_lora_raw["att.g2"] = (g2.T if g2_tr else g2).numpy()

        Ho = (y_att.T @ y_att) / float(B * T)
        att_o, q_i, u_r, z_u, rs_np, cos = _gptq_c1f_actorder(att_o, Ho, damp_perc=gptq_damp)
        packed_body["att.output.weight"] = (pack_w4nf4_tensors(q_i, u_r, z_u), rs_np, cos)

        x_mid = x_cur + F.linear(_quant_act_pg64(y_att, False), att_o).view(B, T, D)

        # 3. ffn_k (AWQ absorbed into ln2_w, ln2_b)
        xn2 = F.layer_norm(x_mid, (D,), ln2_w, ln2_b, eps=1e-5)
        prev2 = torch.zeros_like(xn2)
        prev2[:, 1:, :] = xn2[:, :-1, :]
        xk2 = (xn2 + (prev2 - xn2) * ffn_x_k).reshape(B * T, D)

        if use_awq and awq_max_ratio > 1.0001:
            s2 = _awq_search_conservative([ffn_k], [xk2], False, awq_max_ratio)
            inv_s2 = 1.0 / s2
            ln2_w = ln2_w * inv_s2
            ln2_b = ln2_b * inv_s2
            ffn_k = ffn_k * s2.unsqueeze(0)
            xk2 = xk2 * inv_s2.unsqueeze(0)

        Hfk = (xk2.T @ xk2) / float(B * T)
        ffn_k_deq, ffk_qi, ffk_ur, ffk_zu, ffk_rs, ffk_cos = _gptq_c1f_actorder(ffn_k, Hfk, damp_perc=gptq_damp)
        ffk_bytes = pack_w4nf4_tensors(ffk_qi, ffk_ur, ffk_zu)

        fk = torch.relu(F.linear(_quant_act_pg64(xk2, False), ffn_k_deq))
        fk = fk * fk

        # 4. ffn_v (AWQ absorbed into ffn_k's FP32 row_scale via 1/sqrt(sfv)!)
        if use_awq and awq_max_ratio > 1.0001:
            sfv = _awq_search_conservative([ffn_v], [fk], True, awq_max_ratio)
            inv_sqrt_sfv = torch.rsqrt(sfv).numpy().astype(np.float32)
            ffk_rs = (ffk_rs * inv_sqrt_sfv).astype(np.float32)
            ffn_v = ffn_v * sfv.unsqueeze(0)
            fk = fk * (1.0 / sfv).unsqueeze(0)

        packed_body["ffn.key.weight"] = (ffk_bytes, ffk_rs, ffk_cos)

        Hfv = (fk.T @ fk) / float(B * T)
        ffn_v_deq, ffv_qi, ffv_ur, ffv_zu, ffv_rs, ffv_cos = _gptq_c1f_actorder(ffn_v, Hfv, damp_perc=gptq_damp)
        del Hfv
        packed_body["ffn.value.weight"] = (pack_w4nf4_tensors(ffv_qi, ffv_ur, ffv_zu), ffv_rs, ffv_cos)

        x_cur = x_mid + F.linear(_quant_act_pg64(fk, True), ffn_v_deq).view(B, T, D)

        results.append({
            "packed_body": packed_body,
            "adjusted_lora": adj_lora_raw,
            "adjusted_vecs": {
                "ln1.weight": ln1_w.numpy().astype(np.float32),
                "ln1.bias": ln1_b.numpy().astype(np.float32),
                "ln2.weight": ln2_w.numpy().astype(np.float32),
                "ln2.bias": ln2_b.numpy().astype(np.float32),
            },
        })
        if (l + 1) % 4 == 0 or l == n_layers - 1:
            print(
                f"  [C1f Calib] Layer {l+1:2d}/{n_layers} done "
                f"({time.time() - t0:.1f}s elapsed, last {time.time() - t_l:.1f}s, "
                f"ffn_v_cos={ffv_cos:.5f})",
                flush=True,
            )

    return results
