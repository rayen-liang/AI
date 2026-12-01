"""專案設定與 108 檔資產定義（TSMC + 100 家影響力公司 + 7 項總經指標）。"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_CANDIDATE_DIRS = [
    BASE_DIR,
    BASE_DIR.parent / "AI",
    BASE_DIR.parent,
]

TRAIN_FILENAME = "股票資訊_訓練集80%.csv"
TEST_FILENAME = "股票資訊_測試集20%.csv"

HORIZON_DAYS = 5
FUTURE_OPTION_VALUE = "__NEXT_5_FUTURE__"

MAX_ABS_RAW_LOG_RETURN = 0.6
CLIP_LOG_RETURN = 0.25
MIN_TRAIN_OBSERVATIONS = 20
VOL_FLOOR = 0.003

COMPANY_GROUPS = [
    {
        "name": "1. 核心大客戶/IC設計",
        "assets": [
            "Apple", "NVIDIA", "AMD", "Broadcom", "Qualcomm",
            "聯發科 (MediaTek)", "英特爾 (Intel)", "邁威爾 (Marvell)", "安謀 (Arm Holdings)",
            "索尼 (Sony Group)", "恩智浦 (NXP Semi)", "英飛凌 (Infineon)", "亞德諾 (Analog Devices)",
            "芯源系統 (Monolithic Power)", "思睿邏輯 (Cirrus Logic)", "思佳訊 (Skyworks)",
            "萊迪思 (Lattice Semi)", "世芯-KY (Alchip)", "創意 (Global Unichip)",
            "瑞昱 (Realtek)", "聯詠 (Novatek)", "藍巴斯 (Rambus)",
        ],
    },
    {
        "name": "2. 雲端AI資本支出巨頭",
        "assets": [
            "微軟 (Microsoft)", "Alphabet (Google)", "亞馬遜 (Amazon)", "Meta Platforms",
            "特斯拉 (Tesla)", "甲骨文 (Oracle)", "思科 (Cisco Systems)", "Arista Networks",
            "戴爾 (Dell Tech)", "Supermicro（美超微）", "騰訊 (Tencent)", "小米 (Xiaomi)",
        ],
    },
    {
        "name": "3. 上游設備/EDA/量測",
        "assets": [
            "ASML", "Applied Materials", "Lam Research", "KLA（科磊）",
            "新思科技 (Synopsys)", "益華電腦 (Cadence)", "東京威力科創 (Tokyo Electron)",
            "愛德萬測試 (Advantest)", "迪思科 (Disco Corp)", "Lasertec",
            "ASM International", "貝思半導體 (BE Semi)", "VAT Group", "Teradyne（泰瑞達）",
            "Onto Innovation", "Camtek", "Nova Ltd.", "MKS Instruments",
            "FormFactor", "庫力索法 (Kulicke & Soffa)",
        ],
    },
    {
        "name": "4. 上游材料/矽晶圓/氣體",
        "assets": [
            "信越化學 (Shin-Etsu)", "勝高 (SUMCO)", "豪雅 (Hoya Corp)", "台光電 (Elite Material)",
            "英特格 (Entegris)", "林德集團 (Linde)", "空氣產品 (Air Products)",
            "液化空氣 (Air Liquide)", "德國默克 (Merck KGaA)", "杜邦 (DuPont)", "Photronics",
        ],
    },
    {
        "name": "5. HBM記憶體/封測/光通訊",
        "assets": [
            "SK海力士 (SK hynix)", "Micron（美光）", "日月光投控（ASE）", "Amkor（艾克爾）",
            "康寧 (Corning)", "Coherent", "Fabrinet", "維諦技術 (Vertiv)",
            "安費諾 (Amphenol)", "台達電 (Delta Elec)",
        ],
    },
    {
        "name": "6. 台灣台積電核心供應鏈",
        "assets": [
            "漢唐 (UIS)", "帆宣 (Marketech)", "崇越 (Topco Sci)", "辛耘 (Scientech)",
            "中砂 (Kinik)", "華立 (Wah Lee)", "致茂 (Chroma ATE)", "穎崴 (WinWay)",
            "京元電子 (KYEC)", "欣興 (Unimicron)", "南電 (Nan Ya PCB)",
            "鴻海 (Hon Hai)", "廣達 (Quanta)", "緯穎 (Wiwynn)", "緯創 (Wistron)",
        ],
    },
    {
        "name": "7. 晶圓代工同業/IDM指標",
        "assets": [
            "三星", "聯電 (UMC)", "格羅方德 (GlobalFoundries)", "力積電 (Powerchip)",
            "中芯國際 (SMIC)", "華虹半導體 (Hua Hong)", "德州儀器 (Texas Inst)",
            "意法半導體 (STMicro)", "安森美 (ON Semi)", "微晶片科技 (Microchip)",
        ],
    },
]

COMPANY_ASSETS = [a for g in COMPANY_GROUPS for a in g["assets"]]
COMPANY_GROUP_BY_ASSET = {a: g["name"] for g in COMPANY_GROUPS for a in g["assets"]}

MACRO_ASSETS = [
    "韓國匯率",
    "VanEck",
    "SOXX（費半 ETF）",
    "美元兌新台幣匯率（USD/TWD）",
    "美元兌日圓匯率（USD/JPY）",
    "VIX 恐慌指數",
    "費城半導體指數（SOX）",
]

TRACKED_ASSETS = ["TSMC", *COMPANY_ASSETS, *MACRO_ASSETS]


def resolve_data_paths() -> tuple[Path, Path]:
    """自動尋找 80% 訓練集與 20% 測試集 CSV 路徑。"""
    for folder in DATA_CANDIDATE_DIRS:
        tr = folder / TRAIN_FILENAME
        te = folder / TEST_FILENAME
        if tr.exists() and te.exists():
            return tr, te
    raise FileNotFoundError(
        f"找不到 {TRAIN_FILENAME} 與 {TEST_FILENAME}，請確認檔案位於 "
        f"{[str(d) for d in DATA_CANDIDATE_DIRS]} 之一。"
    )
