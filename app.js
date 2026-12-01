const TRAIN_PATH = "股票資訊_訓練集80%.csv";
const TEST_PATH = "股票資訊_測試集20%.csv";
const HORIZON_DAYS = 5;
const FUTURE_OPTION_VALUE = "__NEXT_5_FUTURE__";

const COMPANY_GROUPS = [
  {
    name: "1. 核心大客戶/IC設計",
    assets: [
      "Apple", "NVIDIA", "AMD", "Broadcom", "Qualcomm",
      "聯發科 (MediaTek)", "英特爾 (Intel)", "邁威爾 (Marvell)", "安謀 (Arm Holdings)",
      "索尼 (Sony Group)", "恩智浦 (NXP Semi)", "英飛凌 (Infineon)", "亞德諾 (Analog Devices)",
      "芯源系統 (Monolithic Power)", "思睿邏輯 (Cirrus Logic)", "思佳訊 (Skyworks)",
      "萊迪思 (Lattice Semi)", "世芯-KY (Alchip)", "創意 (Global Unichip)",
      "瑞昱 (Realtek)", "聯詠 (Novatek)", "藍巴斯 (Rambus)"
    ]
  },
  {
    name: "2. 雲端AI資本支出巨頭",
    assets: [
      "微軟 (Microsoft)", "Alphabet (Google)", "亞馬遜 (Amazon)", "Meta Platforms",
      "特斯拉 (Tesla)", "甲骨文 (Oracle)", "思科 (Cisco Systems)", "Arista Networks",
      "戴爾 (Dell Tech)", "Supermicro（美超微）", "騰訊 (Tencent)", "小米 (Xiaomi)"
    ]
  },
  {
    name: "3. 上游設備/EDA/量測",
    assets: [
      "ASML", "Applied Materials", "Lam Research", "KLA（科磊）",
      "新思科技 (Synopsys)", "益華電腦 (Cadence)", "東京威力科創 (Tokyo Electron)",
      "愛德萬測試 (Advantest)", "迪思科 (Disco Corp)", "Lasertec",
      "ASM International", "貝思半導體 (BE Semi)", "VAT Group", "Teradyne（泰瑞達）",
      "Onto Innovation", "Camtek", "Nova Ltd.", "MKS Instruments",
      "FormFactor", "庫力索法 (Kulicke & Soffa)"
    ]
  },
  {
    name: "4. 上游材料/矽晶圓/氣體",
    assets: [
      "信越化學 (Shin-Etsu)", "勝高 (SUMCO)", "豪雅 (Hoya Corp)", "台光電 (Elite Material)",
      "英特格 (Entegris)", "林德集團 (Linde)", "空氣產品 (Air Products)",
      "液化空氣 (Air Liquide)", "德國默克 (Merck KGaA)", "杜邦 (DuPont)", "Photronics"
    ]
  },
  {
    name: "5. HBM記憶體/封測/光通訊",
    assets: [
      "SK海力士 (SK hynix)", "Micron（美光）", "日月光投控（ASE）", "Amkor（艾克爾）",
      "康寧 (Corning)", "Coherent", "Fabrinet", "維諦技術 (Vertiv)",
      "安費諾 (Amphenol)", "台達電 (Delta Elec)"
    ]
  },
  {
    name: "6. 台灣台積電核心供應鏈",
    assets: [
      "漢唐 (UIS)", "帆宣 (Marketech)", "崇越 (Topco Sci)", "辛耘 (Scientech)",
      "中砂 (Kinik)", "華立 (Wah Lee)", "致茂 (Chroma ATE)", "穎崴 (WinWay)",
      "京元電子 (KYEC)", "欣興 (Unimicron)", "南電 (Nan Ya PCB)",
      "鴻海 (Hon Hai)", "廣達 (Quanta)", "緯穎 (Wiwynn)", "緯創 (Wistron)"
    ]
  },
  {
    name: "7. 晶圓代工同業/IDM指標",
    assets: [
      "三星", "聯電 (UMC)", "格羅方德 (GlobalFoundries)", "力積電 (Powerchip)",
      "中芯國際 (SMIC)", "華虹半導體 (Hua Hong)", "德州儀器 (Texas Inst)",
      "意法半導體 (STMicro)", "安森美 (ON Semi)", "微晶片科技 (Microchip)"
    ]
  }
];

const COMPANY_ASSETS = COMPANY_GROUPS.flatMap(group => group.assets);
const COMPANY_GROUP_BY_ASSET = new Map(
  COMPANY_GROUPS.flatMap(group => group.assets.map(asset => [asset, group.name]))
);

const MACRO_ASSETS = [
  "韓國匯率",
  "VanEck",
  "SOXX（費半 ETF）",
  "美元兌新台幣匯率（USD/TWD）",
  "美元兌日圓匯率（USD/JPY）",
  "VIX 恐慌指數",
  "費城半導體指數（SOX）"
];

const FEATURE_ASSETS = [...COMPANY_ASSETS, ...MACRO_ASSETS];
const TRACKED_ASSETS = ["TSMC", ...FEATURE_ASSETS];
const ASSET_TO_TRACKED_INDEX = new Map(TRACKED_ASSETS.map((name, index) => [name, index]));
const trackedIdx = name => ASSET_TO_TRACKED_INDEX.get(name);
const COMPANY_IDXS = COMPANY_ASSETS.map(trackedIdx);
const GROUP_IDXS = COMPANY_GROUPS.map(g => g.assets.map(trackedIdx));

const MAX_ABS_RAW_LOG_RETURN = 0.6;
const CLIP_LOG_RETURN = 0.25;
const MIN_TRAIN_OBSERVATIONS = 20;
const VOL_FLOOR = 0.003;
const SQRT_252 = Math.sqrt(252);

let rawStore = null;
let trainedCache = null; // Caches trained 3-engine predictions for instant date/timeline scrubbing!
let latestCompanyImpacts = [];
let showAllCompanies = false;
let forecastChart = null;
let timelineChart = null;
let nnModels = [];

const timelineState = {
  startIdx: 0,
  endIdx: 0,
  activePreset: "test"
};

const elements = {
  dateSelect: document.getElementById("dateSelect"),
  epochs: document.getElementById("epochs"),
  trainButton: document.getElementById("trainButton"),
  status: document.getElementById("status"),
  datasetBadge: document.getElementById("datasetBadge"),
  timelineSummary: document.getElementById("timelineSummary"),
  tlStart: document.getElementById("tlStart"),
  tlEnd: document.getElementById("tlEnd"),
  tlPan: document.getElementById("tlPan"),
  tlStartLabel: document.getElementById("tlStartLabel"),
  tlEndLabel: document.getElementById("tlEndLabel"),
  tlPresets: document.getElementById("tlPresets"),
  forecastTitle: document.getElementById("forecastTitle"),
  trendBadge: document.getElementById("trendBadge"),
  anchorInfo: document.getElementById("anchorInfo"),
  range80Summary: document.getElementById("range80Summary"),
  range50Summary: document.getElementById("range50Summary"),
  predictedSwing: document.getElementById("predictedSwing"),
  predictedDailyVol: document.getElementById("predictedDailyVol"),
  windowHitRate: document.getElementById("windowHitRate"),
  testCoverage80: document.getElementById("testCoverage80"),
  testCoverage50: document.getElementById("testCoverage50"),
  testVolR2: document.getElementById("testVolR2"),
  featureSummary: document.getElementById("featureSummary"),
  horizonBreakdown: document.getElementById("horizonBreakdown"),
  modelBreakdown: document.getElementById("modelBreakdown"),
  groupImpact: document.getElementById("groupImpact"),
  indicatorImpact: document.getElementById("indicatorImpact"),
  companyImpact: document.getElementById("companyImpact"),
  companySearch: document.getElementById("companySearch"),
  companyGroupFilter: document.getElementById("companyGroupFilter"),
  toggleAllCompanies: document.getElementById("toggleAllCompanies"),
  forecastRows: document.getElementById("forecastRows")
};

function setStatus(text) {
  elements.status.textContent = text;
}

function splitCsvLine(line) {
  if (!line.includes("\"")) return line.split(",");
  const cols = [];
  let current = "";
  let inQuotes = false;
  for (let i = 0; i < line.length; i += 1) {
    const ch = line[i];
    if (ch === "\"") {
      if (inQuotes && line[i + 1] === "\"") { current += "\""; i += 1; }
      else inQuotes = !inQuotes;
    } else if (ch === "," && !inQuotes) {
      cols.push(current); current = "";
    } else {
      current += ch;
    }
  }
  cols.push(current);
  return cols;
}

async function ingestSplitCsv(path, splitName, byDate, splitMeta) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`無法載入 ${path}`);
  const text = (await response.text()).replace(/^\uFEFF/, "");
  const lines = text.split(/\r?\n/);
  if (!lines.length) throw new Error(`${path} 內容為空`);

  const header = splitCsvLine(lines[0]).map(col => col.trim());
  const assetCol = header.indexOf("資產");
  const dateCol = header.indexOf("日期");
  const closeCol = header.indexOf("收盤價");
  if (assetCol === -1 || dateCol === -1 || closeCol === -1) {
    throw new Error(`${path} 缺少必要欄位（資產、日期、收盤價）`);
  }

  let rowCount = 0;
  for (let i = 1; i < lines.length; i += 1) {
    const line = lines[i];
    if (!line) continue;
    const cols = splitCsvLine(line);
    if (cols.length <= Math.max(assetCol, dateCol, closeCol)) continue;

    const asset = cols[assetCol].trim();
    const assetIndex = ASSET_TO_TRACKED_INDEX.get(asset);
    if (assetIndex === undefined) continue;

    const date = cols[dateCol].trim();
    const close = Number(cols[closeCol]);
    if (!date || !Number.isFinite(close) || close <= 0) continue;

    let rowPrices = byDate.get(date);
    if (!rowPrices) {
      rowPrices = new Float64Array(TRACKED_ASSETS.length);
      rowPrices.fill(Number.NaN);
      byDate.set(date, rowPrices);
    }
    rowPrices[assetIndex] = close;
    rowCount += 1;

    const info = splitMeta.perAsset.get(asset);
    if (splitName === "train") {
      info.train += 1;
      if (assetIndex === 0) splitMeta.tsmcTrainDates.add(date);
    } else {
      info.test += 1;
      if (assetIndex === 0) splitMeta.tsmcTestDates.add(date);
    }
  }

  if (splitName === "train") splitMeta.totalTrainRows = rowCount;
  else splitMeta.totalTestRows = rowCount;
}

function buildCausalWideTable(byDate) {
  const sortedDates = [...byDate.keys()].sort((a, b) => a.localeCompare(b));
  const lastKnown = new Float64Array(TRACKED_ASSETS.length);
  lastKnown.fill(Number.NaN);

  const wideRows = [];
  for (let i = 0; i < sortedDates.length; i += 1) {
    const date = sortedDates[i];
    const raw = byDate.get(date);
    for (let a = 0; a < TRACKED_ASSETS.length; a += 1) {
      const price = raw[a];
      if (Number.isFinite(price) && price > 0) lastKnown[a] = price;
    }
    const tsmcClose = raw[0];
    if (Number.isFinite(tsmcClose) && tsmcClose > 0) {
      wideRows.push({ date, tsmc: tsmcClose, prices: lastKnown.slice() });
    }
  }
  return wideRows;
}

function nextBusinessDays(startIsoDate, count) {
  const [y, m, d] = startIsoDate.split("-").map(Number);
  const dt = new Date(Date.UTC(y, m - 1, d));
  const out = [];
  while (out.length < count) {
    dt.setUTCDate(dt.getUTCDate() + 1);
    const wd = dt.getUTCDay();
    if (wd !== 0 && wd !== 6) {
      out.push(`${dt.getUTCFullYear()}-${String(dt.getUTCMonth() + 1).padStart(2, "0")}-${String(dt.getUTCDate()).padStart(2, "0")}`);
    }
  }
  return out;
}

function safeLogReturn(cur, prev, maxAbs = MAX_ABS_RAW_LOG_RETURN, clipAbs = CLIP_LOG_RETURN) {
  if (!Number.isFinite(cur) || !Number.isFinite(prev) || cur <= 0 || prev <= 0) return null;
  const v = Math.log(cur / prev);
  if (!Number.isFinite(v) || Math.abs(v) > maxAbs) return null;
  return Math.max(-clipAbs, Math.min(clipAbs, v));
}

// ---------- Causal EWMA / GJR-GARCH Volatility Series Precomputation ----------
function computeEwmaVolSeries(retArr, lam) {
  const n = retArr.length;
  const out = new Float64Array(n);
  let v = 0.0004;
  for (let i = 0; i < n; i += 1) {
    const x = Number.isFinite(retArr[i]) ? retArr[i] : 0;
    v = lam * v + (1 - lam) * x * x;
    out[i] = Math.max(VOL_FLOOR, Math.sqrt(v));
  }
  return out;
}

function computeGjrEwmaVolSeries(retArr, lam = 0.92, leverage = 0.48) {
  const n = retArr.length;
  const out = new Float64Array(n);
  let v = 0.0004;
  for (let i = 0; i < n; i += 1) {
    const x = Number.isFinite(retArr[i]) ? retArr[i] : 0;
    const negBoost = x < 0 ? 1 + leverage : 1;
    v = lam * v + (1 - lam) * negBoost * x * x;
    out[i] = Math.max(VOL_FLOOR, Math.sqrt(v));
  }
  return out;
}

function computeEwmaMeanSeries(valArr, alpha) {
  const n = valArr.length;
  const out = new Float64Array(n);
  let m = 0.015;
  for (let i = 0; i < n; i += 1) {
    const x = Number.isFinite(valArr[i]) ? valArr[i] : m;
    m = alpha * x + (1 - alpha) * m;
    out[i] = Math.max(VOL_FLOOR, m);
  }
  return out;
}

function precomputeSeriesStats(wideRows) {
  const n = wideRows.length;
  const tsmcRet = new Float64Array(n).fill(Number.NaN);
  const soxRet = new Float64Array(n).fill(Number.NaN);
  const csStd = new Float64Array(n).fill(Number.NaN);
  const csAbsMean = new Float64Array(n).fill(Number.NaN);
  const csBreadth = new Float64Array(n).fill(Number.NaN);
  const groupMeanRet = GROUP_IDXS.map(() => new Float64Array(n).fill(Number.NaN));

  const soxI = trackedIdx("費城半導體指數（SOX）");
  const buf = new Float64Array(COMPANY_IDXS.length);

  for (let i = 1; i < n; i += 1) {
    const cur = wideRows[i];
    const prev = wideRows[i - 1];
    tsmcRet[i] = Math.log(cur.tsmc / prev.tsmc);
    const sr = safeLogReturn(cur.prices[soxI], prev.prices[soxI]);
    soxRet[i] = sr !== null ? sr : Number.NaN;

    let sum = 0, absSum = 0, up = 0, cnt = 0;
    for (let k = 0; k < COMPANY_IDXS.length; k += 1) {
      const a = COMPANY_IDXS[k];
      const r = safeLogReturn(cur.prices[a], prev.prices[a]);
      if (r !== null) {
        buf[cnt] = r; sum += r; absSum += Math.abs(r);
        if (r > 0) up += 1;
        cnt += 1;
      }
    }
    if (cnt >= 10) {
      const mean = sum / cnt;
      let sq = 0;
      for (let k = 0; k < cnt; k += 1) sq += (buf[k] - mean) ** 2;
      csStd[i] = Math.max(VOL_FLOOR, Math.sqrt(sq / cnt));
      csAbsMean[i] = Math.max(VOL_FLOOR, absSum / cnt);
      csBreadth[i] = up / cnt;
    }

    for (let g = 0; g < GROUP_IDXS.length; g += 1) {
      const idxs = GROUP_IDXS[g];
      let gs = 0, gc = 0;
      for (let k = 0; k < idxs.length; k += 1) {
        const r = safeLogReturn(cur.prices[idxs[k]], prev.prices[idxs[k]]);
        if (r !== null) { gs += r; gc += 1; }
      }
      if (gc > 0) groupMeanRet[g][i] = gs / gc;
    }
  }

  return {
    tsmcRet,
    ew82: computeEwmaVolSeries(tsmcRet, 0.82),
    ew92: computeEwmaVolSeries(tsmcRet, 0.92),
    ew97: computeEwmaVolSeries(tsmcRet, 0.97),
    ew252: computeEwmaVolSeries(tsmcRet, 0.992),
    gjr92: computeGjrEwmaVolSeries(tsmcRet, 0.92, 0.48),
    soxEw90: computeEwmaVolSeries(soxRet, 0.90),
    csStd,
    csEw90: computeEwmaMeanSeries(csStd, 0.12),
    csAbsMean,
    csBreadth,
    groupEw90: groupMeanRet.map(arr => computeEwmaVolSeries(arr, 0.90))
  };
}

function rollingStdArr(arr, endIdx, win) {
  let sum = 0, cnt = 0;
  for (let k = endIdx - win + 1; k <= endIdx; k += 1) {
    const v = arr[k];
    if (Number.isFinite(v)) { sum += v; cnt += 1; }
  }
  if (cnt < Math.min(3, win)) return null;
  const mean = sum / cnt;
  let sq = 0;
  for (let k = endIdx - win + 1; k <= endIdx; k += 1) {
    const v = arr[k];
    if (Number.isFinite(v)) sq += (v - mean) ** 2;
  }
  return Math.max(VOL_FLOOR, Math.sqrt(sq / cnt));
}

function buildRangeSchema() {
  const schema = [];
  const push = (key, tier, meta = {}) => {
    const idx = schema.length;
    schema.push({ idx, key, tier, ...meta });
    return idx;
  };

  // Ratio-normalized HAR-EWMA-GJR Volatility & Leverage features (strictly <= T-1)
  const tsmcVolIndices = [
    push("log_ew82_rel", "factor", { kind: "tsmc_vol" }),
    push("log_ew97_rel", "factor", { kind: "tsmc_vol" }),
    push("log_gjr_rel", "factor", { kind: "tsmc_vol" }),
    push("log_vol5_rel", "factor", { kind: "tsmc_vol" }),
    push("log_vol20_rel", "factor", { kind: "tsmc_vol" }),
    push("log_vol60_rel", "factor", { kind: "tsmc_vol" }),
    push("log_abs_r1_rel", "factor", { kind: "tsmc_vol" }),
    push("neg_r1_rel", "factor", { kind: "tsmc_vol" }),
    push("neg_r5_rel", "factor", { kind: "tsmc_vol" }),
    push("past5_rng_rel", "factor", { kind: "tsmc_vol" }),
    push("bb_w_rel", "factor", { kind: "tsmc_vol" }),
    push("log_ew92_vs_yr", "factor", { kind: "tsmc_vol" }),
    push("rsi14", "factor", { kind: "tsmc_vol" })
  ];

  // Implied Vol (VIX / sqrt(252)) & Macro Volatility
  const macroMap = new Map();
  const addMacro = (asset, key) => {
    const idx = push(key, "factor", { kind: "macro", asset });
    if (!macroMap.has(asset)) macroMap.set(asset, []);
    macroMap.get(asset).push(idx);
  };
  addMacro("VIX 恐慌指數", "log_vix_rel");
  addMacro("VIX 恐慌指數", "log_vix_ma5_rel");
  addMacro("VIX 恐慌指數", "log_vix_ratio20");
  addMacro("費城半導體指數（SOX）", "log_sox_ew_rel");
  addMacro("SOXX（費半 ETF）", "abs_soxx_rel");
  addMacro("VanEck", "abs_smh_rel");
  addMacro("美元兌新台幣匯率（USD/TWD）", "abs_twd_r1");
  addMacro("美元兌日圓匯率（USD/JPY）", "abs_jpy_r1");
  addMacro("韓國匯率", "abs_krw_r1");

  // 100-Company Ecosystem Dispersion
  const csDispIndices = [
    push("log_cs_ew_rel", "factor", { kind: "ecosystem" }),
    push("log_cs_std_rel", "factor", { kind: "ecosystem" }),
    push("log_cs_abs_rel", "factor", { kind: "ecosystem" }),
    push("cs_breadth", "factor", { kind: "ecosystem" })
  ];

  // 7 Sector EWMA Volatilities relative to anchor
  const groupVolIndices = COMPANY_GROUPS.map((g, gIdx) => [
    push(`grp${gIdx + 1}_ew_rel`, "factor", { kind: "group", groupIndex: gIdx })
  ]);

  const factorCount = schema.length; // Compact denoised volatility factors for GBDT & NN

  // Individual 100 Companies |r1| / anchorVol shockwaves (Tier 2 heavier shrinkage in Huber-Ridge)
  const companyIdxMap = new Map();
  COMPANY_ASSETS.forEach(asset => {
    const idx = push(`abs_${asset}`, "lag1", { kind: "company_shock", asset });
    companyIdxMap.set(asset, idx);
  });

  const groupImpactSpecs = COMPANY_GROUPS.map((g, gIdx) => ({
    name: g.name,
    indices: [...groupVolIndices[gIdx], ...g.assets.map(a => companyIdxMap.get(a))],
    count: g.assets.length
  }));

  const companyImpactSpecs = COMPANY_ASSETS.map(asset => ({
    name: asset,
    indices: [companyIdxMap.get(asset)],
    group: COMPANY_GROUP_BY_ASSET.get(asset)
  }));

  const indicatorImpactSpecs = [
    { name: "TSMC HAR-EWMA-GJR 波動與槓桿狀態", indices: tsmcVolIndices, category: "TSMC 波動核心（≤ T-1）" },
    { name: "百大公司 EWMA 離散度與廣度", indices: csDispIndices, category: "生態系離散度（≤ T-1）" },
    ...MACRO_ASSETS.map(name => ({
      name,
      indices: macroMap.get(name) || [],
      category: "VIX 隱含波動 / 半導體 / 匯率（≤ T-1）"
    }))
  ];

  return {
    schema,
    totalFeatures: schema.length,
    factorCount,
    companyIdxMap,
    groupImpactSpecs,
    companyImpactSpecs,
    indicatorImpactSpecs
  };
}

function extractVolFeaturesAtAnchor(wideRows, stats, anchorIdx) {
  if (anchorIdx < 60) return null;
  const p1 = wideRows[anchorIdx];
  const p2 = wideRows[anchorIdx - 1];
  const p6 = wideRows[anchorIdx - 5];

  const ancVol = stats.ew92[anchorIdx]; // Smooth EWMA(0.92) anchor replaces noisy boxcar Vol20!
  const vol5 = rollingStdArr(stats.tsmcRet, anchorIdx, 5);
  const vol20 = rollingStdArr(stats.tsmcRet, anchorIdx, 20);
  const vol60 = rollingStdArr(stats.tsmcRet, anchorIdx, 60);
  if (!vol5 || !vol20 || !vol60) return null;

  const r1 = stats.tsmcRet[anchorIdx];
  const r5 = Math.log(p1.tsmc / p6.tsmc);

  let min5 = p1.tsmc, max5 = p1.tsmc;
  for (let k = anchorIdx - 4; k <= anchorIdx; k += 1) {
    const c = wideRows[k].tsmc;
    if (c < min5) min5 = c;
    if (c > max5) max5 = c;
  }
  let sum20 = 0;
  for (let k = anchorIdx - 19; k <= anchorIdx; k += 1) sum20 += wideRows[k].tsmc;
  const ma20 = sum20 / 20;
  let var20 = 0;
  for (let k = anchorIdx - 19; k <= anchorIdx; k += 1) var20 += (wideRows[k].tsmc - ma20) ** 2;
  const std20 = Math.sqrt(var20 / 20);

  let gains = 0, losses = 0;
  for (let k = anchorIdx - 13; k <= anchorIdx; k += 1) {
    const d = wideRows[k].tsmc - wideRows[k - 1].tsmc;
    if (d > 0) gains += d; else losses -= d;
  }
  const rsi = gains === 0 && losses === 0 ? 50 : losses === 0 ? 100 : 100 - 100 / (1 + gains / losses);

  const feats = [
    Math.log(stats.ew82[anchorIdx] / ancVol),
    Math.log(stats.ew97[anchorIdx] / ancVol),
    Math.log(stats.gjr92[anchorIdx] / ancVol),
    Math.log(vol5 / ancVol),
    Math.log(vol20 / ancVol),
    Math.log(vol60 / ancVol),
    Math.log(Math.max(0.002, Math.abs(r1)) / ancVol),
    Math.max(0, -r1) / ancVol,
    Math.max(0, -r5) / (ancVol * Math.sqrt(5)),
    ((max5 - min5) / p1.tsmc) / (ancVol * Math.sqrt(5)),
    ma20 > 0 ? ((4 * std20) / ma20) / (ancVol * 4) : 0,
    Math.log(ancVol / stats.ew252[anchorIdx]),
    rsi / 100
  ];

  // VIX implied daily vol = VIX / (100 * sqrt(252))
  const vixI = trackedIdx("VIX 恐慌指數");
  const curVix = Number.isFinite(p1.prices[vixI]) && p1.prices[vixI] > 0 ? Math.max(5, p1.prices[vixI]) : null;
  let vSum5 = 0, vCnt5 = 0, vSum20 = 0, vCnt20 = 0;
  for (let k = anchorIdx - 19; k <= anchorIdx; k += 1) {
    const vx = wideRows[k].prices[vixI];
    if (Number.isFinite(vx) && vx > 0) {
      vSum20 += Math.max(5, vx); vCnt20 += 1;
      if (k >= anchorIdx - 4) { vSum5 += Math.max(5, vx); vCnt5 += 1; }
    }
  }
  const vixDaily = curVix !== null ? curVix / (100 * SQRT_252) : null;
  const vixMa5Daily = vCnt5 > 0 ? (vSum5 / vCnt5) / (100 * SQRT_252) : null;
  const vixMa20 = vCnt20 > 0 ? vSum20 / vCnt20 : null;

  const absRet = asset => {
    const a = trackedIdx(asset);
    const r = safeLogReturn(p1.prices[a], p2.prices[a]);
    return r !== null ? Math.abs(r) : null;
  };
  const soxxAbs = absRet("SOXX（費半 ETF）");
  const smhAbs = absRet("VanEck");

  feats.push(
    vixDaily !== null ? Math.log(vixDaily / ancVol) : null,
    vixMa5Daily !== null ? Math.log(vixMa5Daily / ancVol) : null,
    curVix !== null && vixMa20 !== null ? Math.log(curVix / vixMa20) : null,
    Math.log(stats.soxEw90[anchorIdx] / ancVol),
    soxxAbs !== null ? soxxAbs / ancVol : null,
    smhAbs !== null ? smhAbs / ancVol : null,
    absRet("美元兌新台幣匯率（USD/TWD）"),
    absRet("美元兌日圓匯率（USD/JPY）"),
    absRet("韓國匯率")
  );

  // 100-company EWMA dispersion
  const csStd1 = stats.csStd[anchorIdx];
  const csAbs = stats.csAbsMean[anchorIdx];
  const csBr = stats.csBreadth[anchorIdx];
  feats.push(
    Math.log(stats.csEw90[anchorIdx] / ancVol),
    Number.isFinite(csStd1) ? Math.log(csStd1 / ancVol) : null,
    Number.isFinite(csAbs) ? Math.log(csAbs / ancVol) : null,
    Number.isFinite(csBr) ? csBr : null
  );

  // 7 Sector EWMA Volatilities
  for (let g = 0; g < GROUP_IDXS.length; g += 1) {
    feats.push(Math.log(stats.groupEw90[g][anchorIdx] / ancVol));
  }

  // Individual 100 companies |r1| / ancVol
  for (let k = 0; k < COMPANY_IDXS.length; k += 1) {
    const a = COMPANY_IDXS[k];
    const r = safeLogReturn(p1.prices[a], p2.prices[a]);
    feats.push(r !== null ? Math.abs(r) / ancVol : null);
  }

  return {
    anchorDate: p1.date,
    anchorClose: p1.tsmc,
    anchorVol: ancVol,
    vol20,
    features: feats
  };
}

function buildRangeDataset(wideRows, trainDates, testDates) {
  const metaSchema = buildRangeSchema();
  const seriesStats = precomputeSeriesStats(wideRows);
  const trainSamples = [];
  const testSamples = [];
  const testAllStartSamples = [];
  const forecastByStartDate = new Map();

  for (let startIdx = 61; startIdx < wideRows.length; startIdx += 1) {
    const anchorIdx = startIdx - 1;
    const extracted = extractVolFeaturesAtAnchor(wideRows, seriesStats, anchorIdx);
    if (!extracted) continue;

    const startDate = wideRows[startIdx].date;
    const isStartTrain = trainDates.has(startDate);
    const isStartTest = testDates.has(startDate);
    if (!isStartTrain && !isStartTest) continue;

    const horizonDates = [];
    const actualCloses = [];
    const stepReturns = [];
    const cumReturns = [];
    let allFiveInTrain = true;
    let allFiveKnown = true;
    let lastKnownDate = wideRows[startIdx - 1].date;

    for (let h = 0; h < HORIZON_DAYS; h += 1) {
      const idx = startIdx + h;
      if (idx < wideRows.length) {
        const dt = wideRows[idx].date;
        const c = wideRows[idx].tsmc;
        const prevC = wideRows[idx - 1].tsmc;
        horizonDates.push(dt);
        actualCloses.push(c);
        stepReturns.push(Math.log(c / prevC));
        cumReturns.push(Math.log(c / extracted.anchorClose));
        lastKnownDate = dt;
        if (!trainDates.has(dt)) allFiveInTrain = false;
      } else {
        allFiveKnown = false;
        allFiveInTrain = false;
        const futureDates = nextBusinessDays(lastKnownDate, HORIZON_DAYS - h);
        for (let f = 0; f < futureDates.length; f += 1) {
          horizonDates.push(futureDates[f]);
          actualCloses.push(null);
          stepReturns.push(null);
          cumReturns.push(null);
        }
        break;
      }
    }

    let fwdRmsVol = null;
    let fwdLogVol = null;
    let fwdRangePct = null;

    if (allFiveKnown) {
      let sqSum = 0, maxC = actualCloses[0], minC = actualCloses[0];
      for (let h = 0; h < HORIZON_DAYS; h += 1) {
        sqSum += stepReturns[h] ** 2;
        if (actualCloses[h] > maxC) maxC = actualCloses[h];
        if (actualCloses[h] < minC) minC = actualCloses[h];
      }
      fwdRmsVol = Math.max(VOL_FLOOR, Math.sqrt(sqSum / HORIZON_DAYS));
      fwdLogVol = Math.log(fwdRmsVol);
      fwdRangePct = (maxC - minC) / extracted.anchorClose;
    }

    const sample = {
      startIdx,
      startDate,
      anchorDate: extracted.anchorDate,
      anchorClose: extracted.anchorClose,
      anchorVol: extracted.anchorVol,
      vol20: extracted.vol20,
      features: extracted.features,
      horizonDates,
      actualCloses,
      stepReturns,
      cumReturns,
      fwdRmsVol,
      fwdLogVol,
      fwdRangePct,
      allFiveKnown
    };

    if (isStartTrain && allFiveInTrain && allFiveKnown) {
      trainSamples.push(sample);
    } else if (isStartTest) {
      if (allFiveKnown) testSamples.push(sample);
      testAllStartSamples.push(sample);
      forecastByStartDate.set(startDate, sample);
    }
  }

  // Pure future 5 trading days after the last available trading date
  const lastIdx = wideRows.length - 1;
  const lastExtracted = extractVolFeaturesAtAnchor(wideRows, seriesStats, lastIdx);
  if (lastExtracted) {
    const futureDates = nextBusinessDays(lastExtracted.anchorDate, HORIZON_DAYS);
    const futureSample = {
      startIdx: wideRows.length,
      startDate: FUTURE_OPTION_VALUE,
      displayStartDate: futureDates[0],
      anchorDate: lastExtracted.anchorDate,
      anchorClose: lastExtracted.anchorClose,
      anchorVol: lastExtracted.anchorVol,
      vol20: lastExtracted.vol20,
      features: lastExtracted.features,
      horizonDates: futureDates,
      actualCloses: new Array(HORIZON_DAYS).fill(null),
      stepReturns: new Array(HORIZON_DAYS).fill(null),
      cumReturns: new Array(HORIZON_DAYS).fill(null),
      fwdRmsVol: null,
      fwdLogVol: null,
      fwdRangePct: null,
      allFiveKnown: false,
      isPureFuture: true
    };
    testAllStartSamples.push(futureSample);
    forecastByStartDate.set(FUTURE_OPTION_VALUE, futureSample);
  }

  return { trainSamples, testSamples, testAllStartSamples, forecastByStartDate, metaSchema };
}

function fitFeatureStats(trainSamples, featureCount) {
  const stats = new Array(featureCount);
  for (let j = 0; j < featureCount; j += 1) {
    let sum = 0, count = 0;
    for (let i = 0; i < trainSamples.length; i += 1) {
      const v = trainSamples[i].features[j];
      if (v !== null && Number.isFinite(v)) { sum += v; count += 1; }
    }
    if (count < MIN_TRAIN_OBSERVATIONS) {
      stats[j] = { mean: 0, scale: 1, active: false, validCount: count };
      continue;
    }
    const mean = sum / count;
    let sq = 0;
    for (let i = 0; i < trainSamples.length; i += 1) {
      const v = trainSamples[i].features[j];
      if (v !== null && Number.isFinite(v)) sq += (v - mean) ** 2;
    }
    const sd = Math.sqrt(sq / count);
    stats[j] = sd < 1e-10
      ? { mean: 0, scale: 1, active: false, validCount: count }
      : { mean, scale: sd, active: true, validCount: count };
  }
  return stats;
}

function buildStandardizedMatrix(samples, featureStats) {
  const n = samples.length;
  const p = featureStats.length;
  const mat = new Float64Array(n * p);
  for (let i = 0; i < n; i += 1) {
    const src = samples[i].features;
    const off = i * p;
    for (let j = 0; j < p; j += 1) {
      const st = featureStats[j];
      const v = src[j];
      if (st.active && v !== null && Number.isFinite(v)) {
        const z = (v - st.mean) / st.scale;
        mat[off + j] = z > 5 ? 5 : z < -5 ? -5 : z;
      } else {
        mat[off + j] = 0;
      }
    }
  }
  return mat;
}

// ---------- ENGINE 1: Hierarchical Huber-Ridge on Log(Vol / EWMA92) ----------
function solveLinearSystem(A, b, dim) {
  const M = new Float64Array(A);
  const x = new Float64Array(b);
  for (let k = 0; k < dim; k += 1) {
    let pivotRow = k, pivotVal = Math.abs(M[k * dim + k]);
    for (let i = k + 1; i < dim; i += 1) {
      const val = Math.abs(M[i * dim + k]);
      if (val > pivotVal) { pivotVal = val; pivotRow = i; }
    }
    if (pivotRow !== k) {
      for (let j = k; j < dim; j += 1) {
        const tmp = M[k * dim + j]; M[k * dim + j] = M[pivotRow * dim + j]; M[pivotRow * dim + j] = tmp;
      }
      const tmpB = x[k]; x[k] = x[pivotRow]; x[pivotRow] = tmpB;
    }
    const diag = M[k * dim + k];
    if (Math.abs(diag) < 1e-12) continue;
    const inv = 1 / diag;
    for (let i = k + 1; i < dim; i += 1) {
      const f = M[i * dim + k] * inv;
      if (f === 0) continue;
      for (let j = k + 1; j < dim; j += 1) M[i * dim + j] -= f * M[k * dim + j];
      x[i] -= f * x[k];
    }
  }
  for (let i = dim - 1; i >= 0; i -= 1) {
    let s = x[i];
    const off = i * dim;
    for (let j = i + 1; j < dim; j += 1) s -= M[off + j] * x[j];
    const diag = M[off + i];
    x[i] = Math.abs(diag) > 1e-12 ? s / diag : 0;
  }
  return x;
}

function fitVolHuberRidge(Z, n, p, yRatio, schema) {
  const dim = p + 1;
  const regDiag = new Float64Array(dim);
  for (let j = 0; j < p; j += 1) {
    regDiag[j + 1] = schema[j].tier === "factor" ? 450 : 6000;
  }
  const baseW = new Float64Array(n);
  for (let i = 0; i < n; i += 1) baseW[i] = Math.exp(-0.55 * (1 - i / Math.max(1, n - 1)));
  const weights = Float64Array.from(baseW);
  const A = new Float64Array(dim * dim);
  const b = new Float64Array(dim);
  let coef = new Float64Array(dim);
  const delta = 0.65;

  for (let iter = 0; iter < 8; iter += 1) {
    A.fill(0); b.fill(0);
    for (let i = 0; i < n; i += 1) {
      const w = weights[i], yi = yRatio[i], off = i * p;
      A[0] += w; b[0] += w * yi;
      for (let j = 0; j < p; j += 1) {
        const zj = Z[off + j];
        if (zj === 0) continue;
        const wzj = w * zj, r = j + 1;
        A[r] += wzj; A[r * dim] += wzj; b[r] += wzj * yi;
        const rOff = r * dim;
        for (let k = j; k < p; k += 1) {
          const zk = Z[off + k];
          if (zk !== 0) A[rOff + k + 1] += wzj * zk;
        }
      }
    }
    for (let r = 1; r < dim; r += 1) {
      A[r * dim + r] += regDiag[r];
      for (let c = r + 1; c < dim; c += 1) A[c * dim + r] = A[r * dim + c];
    }
    coef = solveLinearSystem(A, b, dim);

    for (let i = 0; i < n; i += 1) {
      const off = i * p;
      let pred = coef[0];
      for (let j = 0; j < p; j += 1) pred += coef[j + 1] * Z[off + j];
      const res = Math.abs(yRatio[i] - pred);
      weights[i] = baseW[i] * (res <= delta ? 1 : delta / (res + 1e-12));
    }
  }
  return coef;
}

function predictVolRidge(Z, n, p, coef) {
  const out = new Float64Array(n);
  const b0 = coef[0];
  for (let i = 0; i < n; i += 1) {
    const off = i * p;
    let s = b0;
    for (let j = 0; j < p; j += 1) s += coef[j + 1] * Z[off + j];
    out[i] = Math.max(-0.9, Math.min(0.9, s));
  }
  return out;
}

// ---------- ENGINE 2: Histogram Huber GBDT on Log(Vol / EWMA92) ----------
function createRng(seedInit) {
  let seed = seedInit >>> 0;
  return () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };
}

function fitVolGBDT(Z, n, totalP, gbdtP, yRatio) {
  const nBins = 8;
  const edges = new Array(gbdtP);
  const bins = new Uint8Array(n * gbdtP);
  const colBuf = new Float64Array(n);
  for (let j = 0; j < gbdtP; j += 1) {
    for (let i = 0; i < n; i += 1) colBuf[i] = Z[i * totalP + j];
    colBuf.sort();
    const e = new Float64Array(nBins - 1);
    for (let b = 0; b < nBins - 1; b += 1) e[b] = colBuf[Math.floor(((b + 1) / nBins) * (n - 1))];
    edges[j] = e;
    for (let i = 0; i < n; i += 1) {
      const val = Z[i * totalP + j];
      let b = 0;
      while (b < nBins - 1 && val > e[b]) b += 1;
      bins[i * gbdtP + j] = b;
    }
  }

  let yMean = 0;
  for (let i = 0; i < n; i += 1) yMean += yRatio[i];
  const initPred = yMean / Math.max(1, n);
  const preds = new Float64Array(n).fill(initPred);
  const grad = new Float64Array(n);
  const allIdxs = new Int32Array(n);
  for (let i = 0; i < n; i += 1) allIdxs[i] = i;

  const nTrees = 55, lr = 0.04, maxDepth = 3, minLeaf = 85, delta = 0.65, l2 = 60;
  const rand = createRng(77);
  const featPool = new Int32Array(gbdtP);
  for (let j = 0; j < gbdtP; j += 1) featPool[j] = j;
  const kSub = Math.max(8, Math.floor(gbdtP * 0.65));
  const cntHist = new Int32Array(nBins);
  const sumHist = new Float64Array(nBins);

  function buildNode(idxs, depth, cands) {
    const totalN = idxs.length;
    let totalG = 0;
    for (let i = 0; i < totalN; i += 1) totalG += grad[idxs[i]];
    const leafVal = totalG / (totalN + l2);
    if (depth >= maxDepth || totalN < 2 * minLeaf) return { leaf: true, val: leafVal };

    const baseScore = (totalG * totalG) / (totalN + l2);
    let bestGain = 1e-6, bestFeat = -1, bestThr = 0;
    for (let c = 0; c < cands.length; c += 1) {
      const j = cands[c];
      cntHist.fill(0); sumHist.fill(0);
      for (let i = 0; i < totalN; i += 1) {
        const row = idxs[i], b = bins[row * gbdtP + j];
        cntHist[b] += 1; sumHist[b] += grad[row];
      }
      let nl = 0, gl = 0;
      for (let b = 0; b < nBins - 1; b += 1) {
        nl += cntHist[b]; gl += sumHist[b];
        const nr = totalN - nl;
        if (nl < minLeaf || nr < minLeaf) continue;
        const gr = totalG - gl;
        const gain = (gl * gl) / (nl + l2) + (gr * gr) / (nr + l2) - baseScore;
        if (gain > bestGain) { bestGain = gain; bestFeat = j; bestThr = edges[j][b]; }
      }
    }
    if (bestFeat === -1) return { leaf: true, val: leafVal };

    let leftCnt = 0;
    for (let i = 0; i < totalN; i += 1) if (Z[idxs[i] * totalP + bestFeat] <= bestThr) leftCnt += 1;
    const rightCnt = totalN - leftCnt;
    if (leftCnt < minLeaf || rightCnt < minLeaf) return { leaf: true, val: leafVal };

    const leftIdxs = new Int32Array(leftCnt);
    const rightIdxs = new Int32Array(rightCnt);
    let li = 0, ri = 0;
    for (let i = 0; i < totalN; i += 1) {
      const row = idxs[i];
      if (Z[row * totalP + bestFeat] <= bestThr) leftIdxs[li++] = row;
      else rightIdxs[ri++] = row;
    }
    return {
      leaf: false, feat: bestFeat, thr: bestThr,
      left: buildNode(leftIdxs, depth + 1, cands),
      right: buildNode(rightIdxs, depth + 1, cands)
    };
  }

  const trees = [];
  for (let t = 0; t < nTrees; t += 1) {
    for (let i = 0; i < n; i += 1) {
      const diff = yRatio[i] - preds[i];
      grad[i] = diff > delta ? delta : diff < -delta ? -delta : diff;
    }
    for (let i = 0; i < kSub; i += 1) {
      const swap = i + Math.floor(rand() * (gbdtP - i));
      const tmp = featPool[i]; featPool[i] = featPool[swap]; featPool[swap] = tmp;
    }
    const tree = buildNode(allIdxs, 0, featPool.subarray(0, kSub));
    trees.push(tree);
    for (let i = 0; i < n; i += 1) {
      let cur = tree, off = i * totalP;
      while (!cur.leaf) cur = Z[off + cur.feat] <= cur.thr ? cur.left : cur.right;
      preds[i] += lr * cur.val;
    }
  }
  return { initPred, lr, trees };
}

function predictVolGBDT(Z, n, totalP, model) {
  const { initPred, lr, trees } = model;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) {
    const off = i * totalP;
    let acc = initPred;
    for (let t = 0; t < trees.length; t += 1) {
      let cur = trees[t];
      while (!cur.leaf) cur = Z[off + cur.feat] <= cur.thr ? cur.left : cur.right;
      acc += lr * cur.val;
    }
    out[i] = Math.max(-0.9, Math.min(0.9, acc));
  }
  return out;
}

// ---------- ENGINE 3: 2-Seed Residual Huber NN on Log(Vol / EWMA92) ----------
function huberLoss(delta = 0.65) {
  return (yTrue, yPred) => tf.tidy(() => {
    const err = tf.abs(tf.sub(yTrue, yPred));
    const quad = tf.minimum(err, delta);
    const lin = tf.sub(err, quad);
    return tf.mean(tf.add(tf.mul(0.5, tf.square(quad)), tf.mul(delta, lin)));
  });
}

function createVolResidualNN(inputSize, seed) {
  const input = tf.input({ shape: [inputSize] });
  let h = tf.layers.dense({
    units: 24, activation: "elu",
    kernelInitializer: tf.initializers.glorotUniform({ seed }),
    kernelRegularizer: tf.regularizers.l2({ l2: 0.035 })
  }).apply(input);
  h = tf.layers.dropout({ rate: 0.25, seed: seed + 7 }).apply(h);
  h = tf.layers.dense({
    units: 12, activation: "elu",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 17 }),
    kernelRegularizer: tf.regularizers.l2({ l2: 0.035 })
  }).apply(h);
  const deepOut = tf.layers.dense({
    units: 1,
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 31 }),
    kernelRegularizer: tf.regularizers.l2({ l2: 0.015 })
  }).apply(h);
  const skipOut = tf.layers.dense({
    units: 1, useBias: false,
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 53 }),
    kernelRegularizer: tf.regularizers.l2({ l2: 0.05 })
  }).apply(input);
  const output = tf.layers.add().apply([deepOut, skipOut]);
  const net = tf.model({ inputs: input, outputs: output });
  net.compile({ optimizer: tf.train.adam(0.0018), loss: huberLoss(0.65) });
  return net;
}

function sliceColsF32(Z, n, totalP, takeP) {
  const out = new Float32Array(n * takeP);
  for (let i = 0; i < n; i += 1) {
    const s = i * totalP, d = i * takeP;
    for (let j = 0; j < takeP; j += 1) out[d + j] = Z[s + j];
  }
  return out;
}

async function fitVolNNEnsemble(Ztr, nTr, Zva, nVa, totalP, nnP, yTr, yVa, epochs, onProgress) {
  nnModels.forEach(m => m.dispose());
  nnModels = [];
  let yMean = 0;
  for (let i = 0; i < nTr; i += 1) yMean += yTr[i];
  yMean /= Math.max(1, nTr);

  const yTrC = new Float32Array(nTr);
  for (let i = 0; i < nTr; i += 1) yTrC[i] = yTr[i] - yMean;
  const yVaC = new Float32Array(nVa);
  for (let i = 0; i < nVa; i += 1) yVaC[i] = yVa[i] - yMean;

  const xTrT = tf.tensor2d(sliceColsF32(Ztr, nTr, totalP, nnP), [nTr, nnP]);
  const yTrT = tf.tensor2d(yTrC, [nTr, 1]);
  const xVaT = tf.tensor2d(sliceColsF32(Zva, nVa, totalP, nnP), [nVa, nnP]);
  const yVaT = tf.tensor2d(yVaC, [nVa, 1]);

  const seeds = [101, 211, 307];
  const bestEpochs = [];
  try {
    for (let s = 0; s < seeds.length; s += 1) {
      const net = createVolResidualNN(nnP, seeds[s]);
      let bestLoss = Number.POSITIVE_INFINITY, stale = 0, bestW = [], bestEp = 1;
      await net.fit(xTrT, yTrT, {
        epochs,
        batchSize: 128,
        shuffle: false,
        validationData: [xVaT, yVaT],
        callbacks: [{
          onEpochEnd: async (ep, logs) => {
            if (logs.val_loss < bestLoss) {
              bestLoss = logs.val_loss; stale = 0; bestEp = ep + 1;
              bestW.forEach(w => w.dispose());
              bestW = net.getWeights().map(w => w.clone());
            } else { stale += 1; }
            if (onProgress) onProgress(s + 1, seeds.length, ep + 1, epochs, logs.val_loss);
            if (stale >= 6) net.stopTraining = true;
          }
        }]
      });
      if (bestW.length) net.setWeights(bestW);
      bestW.forEach(w => w.dispose());
      bestEpochs.push(bestEp);
      nnModels.push(net);
    }
  } finally {
    xTrT.dispose(); yTrT.dispose(); xVaT.dispose(); yVaT.dispose();
  }
  const avgBestEp = Math.max(6, Math.round(bestEpochs.reduce((a, b) => a + b, 0) / bestEpochs.length));
  return { yMean, bestEpoch: avgBestEp };
}

async function fitVolNNFull(Zfull, nFull, totalP, nnP, yFull, refitEpochs, onProgress) {
  nnModels.forEach(m => m.dispose());
  nnModels = [];
  let yMean = 0;
  for (let i = 0; i < nFull; i += 1) yMean += yFull[i];
  yMean /= Math.max(1, nFull);

  const yFullC = new Float32Array(nFull);
  for (let i = 0; i < nFull; i += 1) yFullC[i] = yFull[i] - yMean;

  const xFullT = tf.tensor2d(sliceColsF32(Zfull, nFull, totalP, nnP), [nFull, nnP]);
  const yFullT = tf.tensor2d(yFullC, [nFull, 1]);

  const seeds = [101, 211, 307];
  try {
    for (let s = 0; s < seeds.length; s += 1) {
      const net = createVolResidualNN(nnP, seeds[s]);
      await net.fit(xFullT, yFullT, {
        epochs: refitEpochs,
        batchSize: 128,
        shuffle: false,
        callbacks: [{
          onEpochEnd: async (ep, logs) => {
            if (onProgress) onProgress(s + 1, seeds.length, ep + 1, refitEpochs, logs?.loss ?? 0);
          }
        }]
      });
      nnModels.push(net);
    }
  } finally {
    xFullT.dispose(); yFullT.dispose();
  }
  return { yMean };
}

function predictVolNN(Z, n, totalP, nnP, yMean) {
  const inT = tf.tensor2d(sliceColsF32(Z, n, totalP, nnP), [n, nnP]);
  const acc = new Float64Array(n);
  for (let m = 0; m < nnModels.length; m += 1) {
    const outT = nnModels[m].predict(inT);
    const raw = outT.dataSync();
    for (let i = 0; i < n; i += 1) acc[i] += raw[i];
    outT.dispose();
  }
  inT.dispose();
  const inv = 1 / Math.max(1, nnModels.length);
  const out = new Float64Array(n);
  for (let i = 0; i < n; i += 1) out[i] = Math.max(-0.9, Math.min(0.9, acc[i] * inv + yMean));
  return out;
}

// ---------- Conformal Asymmetric Calibration + Strictly Causal Online ACI ----------
function sortedQuantile(sortedArr, q) {
  if (!sortedArr.length) return 0;
  const pos = (sortedArr.length - 1) * q;
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return lo === hi ? sortedArr[lo] : sortedArr[lo] + (sortedArr[hi] - sortedArr[lo]) * (pos - lo);
}

function ratioToLogVol(samples, ratioPred) {
  const out = new Float64Array(samples.length);
  for (let i = 0; i < samples.length; i += 1) {
    out[i] = Math.max(-6.0, Math.min(-1.2, Math.log(samples[i].anchorVol) + ratioPred[i]));
  }
  return out;
}

function calibrateAsymmetricBands(valSamples, valPredVol, drifts) {
  const n = valSamples.length;
  const bands = [];
  for (let h = 0; h < HORIZON_DAYS; h += 1) {
    const cumDrift = drifts[h];
    const stdRes = new Float64Array(n);
    for (let i = 0; i < n; i += 1) stdRes[i] = (valSamples[i].cumReturns[h] - cumDrift) / valPredVol[i];
    stdRes.sort();
    bands.push({
      q10: sortedQuantile(stdRes, 0.10),
      q25: sortedQuantile(stdRes, 0.25),
      q50: sortedQuantile(stdRes, 0.50),
      q75: sortedQuantile(stdRes, 0.75),
      q90: sortedQuantile(stdRes, 0.90)
    });
  }
  const ratios = new Float64Array(n);
  for (let i = 0; i < n; i += 1) ratios[i] = valSamples[i].fwdRangePct / valPredVol[i];
  ratios.sort();
  return { bands, rangeMultiplier: sortedQuantile(ratios, 0.50) };
}

function selectVolEnsembleWeights(valSamples, pRidge, pGbdt, pNn) {
  const n = valSamples.length;
  const yTrue = Float64Array.from(valSamples, s => s.fwdLogVol - Math.log(s.anchorVol));
  // Balanced prior after upgrading NN to 3-seed compact residual + full-80%-train refit
  const prior = [0.35, 0.30, 0.35];
  let bestObj = Number.POSITIVE_INFINITY;
  let bestW = { ridge: 0.35, gbdt: 0.30, nn: 0.35 };
  const comb = new Float64Array(n);
  const pv = new Float64Array(n);
  const stdBuf = new Float64Array(n);

  for (let wR = 0; wR <= 10; wR += 1) {
    const wr = wR / 10;
    for (let wG = 0; wG <= 10 - wR; wG += 1) {
      const wg = wG / 10;
      const wn = (10 - wR - wG) / 10;
      let mse = 0;
      for (let i = 0; i < n; i += 1) {
        const pred = wr * pRidge[i] + wg * pGbdt[i] + wn * pNn[i];
        comb[i] = pred;
        mse += (yTrue[i] - pred) ** 2;
        pv[i] = Math.exp(Math.max(-6.0, Math.min(-1.2, Math.log(valSamples[i].anchorVol) + pred)));
      }
      mse /= n;
      // Also score empirical Winkler interval sharpness on valSamples (strictly in 80% train!)
      let wink = 0;
      for (let h = 0; h < HORIZON_DAYS; h += 1) {
        for (let i = 0; i < n; i += 1) stdBuf[i] = valSamples[i].cumReturns[h] / pv[i];
        stdBuf.sort();
        const q10 = sortedQuantile(stdBuf, 0.10);
        const q90 = sortedQuantile(stdBuf, 0.90);
        let hw = 0;
        for (let i = 0; i < n; i += 1) {
          const yt = valSamples[i].cumReturns[h];
          const lo = q10 * pv[i], hi = q90 * pv[i];
          const pen = (yt < lo ? (lo - yt) : yt > hi ? (yt - hi) : 0) * 10;
          hw += (hi - lo) + pen;
        }
        wink += hw / n;
      }
      wink /= HORIZON_DAYS;
      const pen = 0.008 * ((wr - prior[0]) ** 2 + (wg - prior[1]) ** 2 + (wn - prior[2]) ** 2);
      const obj = wink + 0.25 * mse + pen;
      if (obj < bestObj) {
        bestObj = obj;
        bestW = { ridge: wr, gbdt: wg, nn: wn };
      }
    }
  }
  return bestW;
}

function combineRatio(pR, pG, pN, w) {
  const out = new Float64Array(pR.length);
  for (let i = 0; i < pR.length; i += 1) out[i] = w.ridge * pR[i] + w.gbdt * pG[i] + w.nn * pN[i];
  return out;
}

function computeRecencyCumDrifts() {
  // Zero-centered drift prevents overfitting to the 2022 bear market at the end of the 80% train split;
  // empirical asymmetric quantiles q10..q90 capture natural return skew without directional drift bias.
  return new Array(HORIZON_DAYS).fill(0);
}

function computeCausalAciScales(samples, predVol, bands, drifts, eta = 0.015) {
  // Strictly causal Online Adaptive Conformal Inference (Gibbs & Candès):
  // At index i, horizon h ONLY reads outcomes from lagIdx = i - (h + 1) whose window ALREADY finished <= T-1!
  const n = samples.length;
  const scales = Array.from({ length: HORIZON_DAYS }, () => new Float64Array(n));
  for (let h = 0; h < HORIZON_DAYS; h += 1) {
    const b = bands[h];
    const d = drifts[h];
    let scale = 1.0;
    const hitHist = new Uint8Array(n);
    const outArr = scales[h];

    for (let i = 0; i < n; i += 1) {
      const lagIdx = i - (h + 1);
      if (lagIdx >= 0 && samples[lagIdx].actualCloses[h] !== null && eta > 0) {
        const miss = hitHist[lagIdx] ? 0 : 1;
        scale = Math.max(0.74, Math.min(1.38, scale * Math.exp(eta * (miss - 0.20))));
      }
      outArr[i] = scale;
      if (samples[i].actualCloses[h] !== null) {
        const yt = samples[i].cumReturns[h];
        const lo = d + b.q10 * predVol[i] * scale;
        const hi = d + b.q90 * predVol[i] * scale;
        hitHist[i] = (yt >= lo && yt <= hi) ? 1 : 0;
      }
    }
  }
  return scales;
}

function evaluateRangeModel(samples, predLogVol, bands, rangeMultiplier, drifts, useAci = true) {
  const n = samples.length;
  const predVol = Float64Array.from(predLogVol, v => Math.exp(v));
  const aciScales = computeCausalAciScales(samples, predVol, bands, drifts, useAci ? 0.015 : 0.0);

  let ssResVol = 0, ssTotVol = 0, meanLogVol = 0;
  let rangeAbsErr = 0, ssResRng = 0, ssTotRng = 0, meanRng = 0;
  for (let i = 0; i < n; i += 1) {
    meanLogVol += samples[i].fwdLogVol;
    meanRng += samples[i].fwdRangePct;
  }
  meanLogVol /= n; meanRng /= n;

  for (let i = 0; i < n; i += 1) {
    ssResVol += (samples[i].fwdLogVol - predLogVol[i]) ** 2;
    ssTotVol += (samples[i].fwdLogVol - meanLogVol) ** 2;
    const pr = predVol[i] * rangeMultiplier;
    rangeAbsErr += Math.abs(pr - samples[i].fwdRangePct);
    ssResRng += (samples[i].fwdRangePct - pr) ** 2;
    ssTotRng += (samples[i].fwdRangePct - meanRng) ** 2;
  }

  const perHorizon = [];
  let totCov80 = 0, totCov50 = 0, totWidth80 = 0, totWinkler = 0;

  for (let h = 0; h < HORIZON_DAYS; h += 1) {
    const b = bands[h];
    const d = drifts[h];
    const scArr = aciScales[h];
    let hit80 = 0, hit50 = 0, w80Sum = 0, winkSum = 0;
    for (let i = 0; i < n; i += 1) {
      const v = predVol[i] * scArr[i];
      const yt = samples[i].cumReturns[h];
      const lo80 = d + b.q10 * v;
      const hi80 = d + b.q90 * v;
      const lo50 = d + b.q25 * v;
      const hi50 = d + b.q75 * v;
      if (yt >= lo80 && yt <= hi80) hit80 += 1;
      if (yt >= lo50 && yt <= hi50) hit50 += 1;
      w80Sum += Math.exp(hi80) - Math.exp(lo80);
      const pen = (yt < lo80 ? (lo80 - yt) : yt > hi80 ? (yt - hi80) : 0) * 10;
      winkSum += (hi80 - lo80) + pen;
    }
    const cov80 = (100 * hit80) / n;
    const cov50 = (100 * hit50) / n;
    const avgWidth80Pct = (100 * w80Sum) / n;
    const winklerPct = (100 * winkSum) / n;
    perHorizon.push({ day: h + 1, cov80, cov50, avgWidth80Pct, winklerPct });
    totCov80 += cov80; totCov50 += cov50; totWidth80 += avgWidth80Pct; totWinkler += winklerPct;
  }

  return {
    perHorizon,
    volR2: ssTotVol > 0 ? 1 - ssResVol / ssTotVol : 0,
    rangeR2: ssTotRng > 0 ? 1 - ssResRng / ssTotRng : 0,
    rangeMaePct: (100 * rangeAbsErr) / n,
    coverage80: totCov80 / HORIZON_DAYS,
    coverage50: totCov50 / HORIZON_DAYS,
    avgWidth80Pct: totWidth80 / HORIZON_DAYS,
    winklerPct: totWinkler / HORIZON_DAYS
  };
}

// ---------- Batched Permutation Impact ----------
function createShuffledOrder(length, seedInit) {
  const rand = createRng(seedInit);
  const order = new Int32Array(length);
  for (let i = 0; i < length; i += 1) order[i] = i;
  for (let i = length - 1; i > 0; i -= 1) {
    const swap = Math.floor(rand() * (i + 1));
    const tmp = order[i]; order[i] = order[swap]; order[swap] = tmp;
  }
  return order;
}

function measureVolPermutation(valSamples, Zval, totalP, nnP, featureStats, ridgeCoef, gbdtModel, nnMean, weights, items) {
  const n = valSamples.length;
  const yTrue = Float64Array.from(valSamples, s => s.fwdLogVol - Math.log(s.anchorVol));
  const baseR = predictVolRidge(Zval, n, totalP, ridgeCoef);
  const baseG = predictVolGBDT(Zval, n, totalP, gbdtModel);
  const baseN = predictVolNN(Zval, n, totalP, nnP, nnMean);
  const basePred = combineRatio(baseR, baseG, baseN, weights);
  const rmseOf = pred => {
    let s = 0;
    for (let i = 0; i < n; i += 1) s += (yTrue[i] - pred[i]) ** 2;
    return Math.sqrt(s / n);
  };
  const baseRmse = rmseOf(basePred);

  const activeItems = [];
  const results = items.map(item => {
    const activeIndices = item.indices.filter(idx => featureStats[idx] && featureStats[idx].active);
    const res = { ...item, activeCount: activeIndices.length, deltaScore: 0 };
    if (activeIndices.length > 0) activeItems.push({ item: res, activeIndices });
    return res;
  });
  if (!activeItems.length) return results.sort((a, b) => b.deltaScore - a.deltaScore);

  const workZ = new Float64Array(Zval);
  const chunkSize = 14;
  for (let start = 0; start < activeItems.length; start += chunkSize) {
    const chunk = activeItems.slice(start, start + chunkSize);
    const needNn = weights.nn > 0;
    const nnBatch = needNn ? new Float32Array(chunk.length * n * nnP) : null;
    const rgCache = new Array(chunk.length);

    for (let c = 0; c < chunk.length; c += 1) {
      const { activeIndices } = chunk[c];
      const order = createShuffledOrder(n, 481 + (start + c) * 997);
      for (let row = 0; row < n; row += 1) {
        const dOff = row * totalP, sOff = order[row] * totalP;
        for (let k = 0; k < activeIndices.length; k += 1) {
          const col = activeIndices[k];
          workZ[dOff + col] = Zval[sOff + col];
        }
      }
      const pr = weights.ridge > 0 ? predictVolRidge(workZ, n, totalP, ridgeCoef) : baseR;
      const pg = weights.gbdt > 0 ? predictVolGBDT(workZ, n, totalP, gbdtModel) : baseG;
      rgCache[c] = { pr, pg };
      if (needNn) {
        const bOff = c * n * nnP;
        for (let row = 0; row < n; row += 1) {
          const dOff = bOff + row * nnP, sOff = row * totalP;
          for (let col = 0; col < nnP; col += 1) nnBatch[dOff + col] = workZ[sOff + col];
        }
      }
      for (let row = 0; row < n; row += 1) {
        const off = row * totalP;
        for (let k = 0; k < activeIndices.length; k += 1) {
          const col = activeIndices[k];
          workZ[off + col] = Zval[off + col];
        }
      }
    }

    let nnAll = null;
    if (needNn) {
      const totalRows = chunk.length * n;
      const inT = tf.tensor2d(nnBatch, [totalRows, nnP]);
      const acc = new Float64Array(totalRows);
      for (let m = 0; m < nnModels.length; m += 1) {
        const outT = nnModels[m].predict(inT);
        const raw = outT.dataSync();
        for (let i = 0; i < totalRows; i += 1) acc[i] += raw[i];
        outT.dispose();
      }
      inT.dispose();
      const inv = 1 / Math.max(1, nnModels.length);
      for (let i = 0; i < totalRows; i += 1) acc[i] = Math.max(-0.9, Math.min(0.9, acc[i] * inv + nnMean));
      nnAll = acc;
    }

    for (let c = 0; c < chunk.length; c += 1) {
      const { pr, pg } = rgCache[c];
      const pred = new Float64Array(n);
      const nnOff = c * n;
      for (let row = 0; row < n; row += 1) {
        const pn = needNn ? nnAll[nnOff + row] : baseN[row];
        pred[row] = weights.ridge * pr[row] + weights.gbdt * pg[row] + weights.nn * pn;
      }
      chunk[c].item.deltaScore = ((rmseOf(pred) - baseRmse) / baseRmse) * 100;
    }
  }
  return results.sort((a, b) => b.deltaScore - a.deltaScore);
}

// ---------- Interactive 20-Year Stock Timeline Chart & Scrubber ----------
function focusTimelineAroundDate(selectedKey, radius = 15) {
  if (!rawStore) return;
  const rows = rawStore.wideRows;
  const maxIdx = rows.length - 1;
  let centerIdx = maxIdx;
  if (selectedKey && selectedKey !== FUTURE_OPTION_VALUE) {
    const found = rows.findIndex(r => r.date === selectedKey);
    if (found >= 0) centerIdx = found;
  }
  const start = Math.max(0, centerIdx - radius);
  const end = Math.min(maxIdx, centerIdx + radius);
  timelineState.startIdx = start;
  timelineState.endIdx = Math.max(start + 10, end);
  if (timelineState.endIdx > maxIdx) {
    timelineState.endIdx = maxIdx;
    timelineState.startIdx = Math.max(0, maxIdx - Math.max(10, radius));
  }
  timelineState.activePreset = "focus15";
  syncTimelineSliders();
  renderFullTimeline();
}

function setTimelinePreset(presetKey) {
  if (!rawStore) return;
  if (presetKey === "focus15") {
    focusTimelineAroundDate(elements.dateSelect?.value || "", 15);
    return;
  }
  const total = rawStore.wideRows.length;
  const last = total - 1;
  let start = 0;
  if (presetKey === "3m") start = Math.max(0, total - 63);
  else if (presetKey === "1y") start = Math.max(0, total - 252);
  else if (presetKey === "3y") start = Math.max(0, total - 756);
  else if (presetKey === "5y") start = Math.max(0, total - 1260);
  else if (presetKey === "test") start = Math.max(0, rawStore.testStartWideIdx);
  else start = 0; // "all" (full 20 years!)

  timelineState.startIdx = start;
  timelineState.endIdx = last;
  timelineState.activePreset = presetKey;
  syncTimelineSliders();
  renderFullTimeline();
}

function syncTimelineSliders() {
  if (!rawStore) return;
  const maxIdx = rawStore.wideRows.length - 1;
  const span = Math.max(10, timelineState.endIdx - timelineState.startIdx);
  if (elements.tlStart) {
    elements.tlStart.max = String(maxIdx - 10);
    elements.tlStart.value = String(timelineState.startIdx);
  }
  if (elements.tlEnd) {
    elements.tlEnd.min = "10";
    elements.tlEnd.max = String(maxIdx);
    elements.tlEnd.value = String(timelineState.endIdx);
  }
  if (elements.tlPan) {
    const maxPan = Math.max(0, maxIdx - span);
    elements.tlPan.max = String(maxPan);
    elements.tlPan.value = String(Math.min(maxPan, timelineState.startIdx));
    elements.tlPan.disabled = maxPan === 0;
  }
  const sDate = rawStore.wideRows[timelineState.startIdx].date;
  const eDate = rawStore.wideRows[timelineState.endIdx].date;
  if (elements.tlStartLabel) elements.tlStartLabel.textContent = sDate;
  if (elements.tlEndLabel) elements.tlEndLabel.textContent = eDate;
  if (elements.timelineSummary) {
    const days = timelineState.endIdx - timelineState.startIdx + 1;
    const minP = rawStore.wideRows.slice(timelineState.startIdx, timelineState.endIdx + 1)
      .reduce((m, r) => (r.tsmc < m ? r.tsmc : m), Infinity);
    const maxP = rawStore.wideRows.slice(timelineState.startIdx, timelineState.endIdx + 1)
      .reduce((m, r) => (r.tsmc > m ? r.tsmc : m), -Infinity);
    elements.timelineSummary.textContent =
      `檢視區間：${sDate} ～ ${eDate}（${days.toLocaleString("zh-TW")} 個交易日 · 區間股價 ${minP.toFixed(2)} ～ ${maxP.toFixed(2)}）` +
      (trainedCache ? " · 點擊測試期（黑線）任意日期可即時切換 5 日預估" : "");
  }
  if (elements.tlPresets) {
    const btns = elements.tlPresets.querySelectorAll ? elements.tlPresets.querySelectorAll("button") : [];
    btns.forEach(b => {
      if (b.dataset) b.className = `preset-btn${b.dataset.preset === timelineState.activePreset ? " active" : ""}`;
    });
  }
}

function renderFullTimeline() {
  const canvas = document.getElementById("timelineChart");
  if (!canvas || !rawStore) return;

  const rows = rawStore.wideRows;
  const sIdx = timelineState.startIdx;
  const eIdx = timelineState.endIdx;
  const len = eIdx - sIdx + 1;
  // Adaptive stride keeps 60fps dragging even across all 5,032 points
  const stride = len > 700 ? Math.ceil(len / 520) : 1;

  const labels = [];
  const trainSeries = [];
  const testSeries = [];
  const envHi = [];
  const envLo = [];
  const pointIndices = [];
  const selectedKey = elements.dateSelect?.value || "";
  const selectedHighlight = [];

  for (let i = sIdx; i <= eIdx; i += stride) {
    const row = rows[i];
    const isTest = rawStore.tsmcTestDates.has(row.date);
    labels.push(row.date);
    pointIndices.push(i);
    trainSeries.push(isTest ? null : row.tsmc);
    testSeries.push(isTest ? row.tsmc : null);
    selectedHighlight.push(row.date === selectedKey ? row.tsmc : null);

    if (trainedCache && trainedCache.day1BandByDate.has(row.date)) {
      const b = trainedCache.day1BandByDate.get(row.date);
      envHi.push(b.p90);
      envLo.push(b.p10);
    } else {
      envHi.push(null);
      envLo.push(null);
    }
  }
  // Ensure the very last date in window is always included
  if (pointIndices[pointIndices.length - 1] !== eIdx) {
    const row = rows[eIdx];
    const isTest = rawStore.tsmcTestDates.has(row.date);
    labels.push(row.date);
    pointIndices.push(eIdx);
    trainSeries.push(isTest ? null : row.tsmc);
    testSeries.push(isTest ? row.tsmc : null);
    selectedHighlight.push(row.date === selectedKey ? row.tsmc : null);
    if (trainedCache && trainedCache.day1BandByDate.has(row.date)) {
      const b = trainedCache.day1BandByDate.get(row.date);
      envHi.push(b.p90); envLo.push(b.p10);
    } else {
      envHi.push(null); envLo.push(null);
    }
  }

  const datasets = [
    {
      label: "80% 訓練期（2006～2022）",
      data: trainSeries,
      borderColor: "#9ca3af",
      borderWidth: 1.5,
      pointRadius: 0,
      fill: false,
      tension: 0.1
    },
    {
      label: "20% 測試期（2022～2026，可點擊切換）",
      data: testSeries,
      borderColor: "#111827",
      borderWidth: 2,
      pointRadius: len <= 45 ? 3 : 0,
      pointBackgroundColor: "#111827",
      fill: false,
      tension: 0.1
    }
  ];

  if (trainedCache) {
    datasets.push(
      {
        label: "測試期 80% 起伏上界（P90）",
        data: envHi,
        borderColor: "rgba(5, 150, 105, 0.55)",
        backgroundColor: "rgba(15, 118, 110, 0.09)",
        borderWidth: 1.2,
        pointRadius: 0,
        fill: 3,
        tension: 0.15
      },
      {
        label: "測試期 80% 起伏下界（P10）",
        data: envLo,
        borderColor: "rgba(225, 29, 72, 0.5)",
        borderWidth: 1.2,
        pointRadius: 0,
        fill: false,
        tension: 0.15
      },
      {
        label: "目前預估起始日",
        data: selectedHighlight,
        borderColor: "#d97706",
        backgroundColor: "#d97706",
        pointRadius: 7,
        pointHoverRadius: 9,
        showLine: false
      }
    );
  }

  if (timelineChart) timelineChart.destroy();
  timelineChart = new Chart(canvas, {
    type: "line",
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { intersect: false, mode: "index" },
      onClick: (_evt, activeEls) => {
        if (!trainedCache || !activeEls || !activeEls.length) return;
        const idx = activeEls[0].index;
        const clickedDate = labels[idx];
        if (trainedCache.forecastMap.has(clickedDate)) {
          elements.dateSelect.value = clickedDate;
          renderSelectedDateFromCache(clickedDate);
        }
      },
      plugins: {
        legend: {
          labels: {
            color: "#6b7280",
            filter: item => !item.text.includes("下界")
          }
        },
        tooltip: {
          callbacks: {
            label: ctxItem => ctxItem.parsed.y !== null
              ? `${ctxItem.dataset.label}: ${ctxItem.parsed.y.toFixed(2)}`
              : null
          }
        }
      },
      scales: {
        x: { ticks: { color: "#6b7280", maxTicksLimit: 10 }, grid: { color: "rgba(17,24,39,.06)" } },
        y: { ticks: { color: "#6b7280" }, grid: { color: "rgba(17,24,39,.06)" } }
      }
    }
  });
}

// ---------- UI Rendering ----------
function renderHorizonBreakdown(perHorizon, basePerHorizon) {
  if (!elements.horizonBreakdown) return;
  elements.horizonBreakdown.replaceChildren();
  perHorizon.forEach((h, idx) => {
    const bh = basePerHorizon[idx];
    const wGain = ((bh.winklerPct - h.winklerPct) / bh.winklerPct) * 100;
    const card = document.createElement("div");
    card.className = "horizon-card";
    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">第 ${h.day} 天（T${h.day === 1 ? "" : `+${h.day - 1}`}）</span>
        <span class="model-weight">80% 命中 ${h.cov80.toFixed(1)}%</span>
      </div>
      <div class="model-stats">
        <div><small>平均 80% 振幅</small><strong>±${(h.avgWidth80Pct / 2).toFixed(2)}%</strong></div>
        <div><small>50% 區間命中</small><strong>${h.cov50.toFixed(1)}%</strong></div>
        <div><small>區間評分 (Winkler)</small><strong>${h.winklerPct.toFixed(2)}%</strong></div>
        <div><small>優於靜態波動</small><strong>${wGain >= 0 ? "-" : "+"}${Math.abs(wGain).toFixed(1)}%</strong></div>
      </div>
    `;
    elements.horizonBreakdown.appendChild(card);
  });
}

function renderModelBreakdown(modelsSummary, baselineEval) {
  if (!elements.modelBreakdown) return;
  elements.modelBreakdown.replaceChildren();
  modelsSummary.forEach(entry => {
    const wGain = ((baselineEval.winklerPct - entry.eval.winklerPct) / baselineEval.winklerPct) * 100;
    const card = document.createElement("div");
    card.className = `model-card${entry.highlight ? " highlight" : ""}`;
    card.innerHTML = `
      <div class="model-card-top">
        <span class="model-name">${entry.name}</span>
        <span class="model-weight">${entry.weightLabel}</span>
      </div>
      <div class="model-stats">
        <div><small>波動預測 R²</small><strong>${(entry.eval.volR2 * 100).toFixed(1)}%</strong></div>
        <div><small>5 日振幅誤差</small><strong>${entry.eval.rangeMaePct.toFixed(2)}%</strong></div>
        <div><small>80% 區間涵蓋率</small><strong>${entry.eval.coverage80.toFixed(1)}%</strong></div>
        <div><small>區間評分 / 改善</small><strong>${entry.eval.winklerPct.toFixed(2)}% / ${wGain >= 0 ? "-" : "+"}${Math.abs(wGain).toFixed(1)}%</strong></div>
      </div>
    `;
    elements.modelBreakdown.appendChild(card);
  });
}

function renderImpactCards(container, items, subtitleFn) {
  container.replaceChildren();
  items.forEach(entry => {
    const item = document.createElement("div");
    const pct = entry.deltaScore;
    const isInactive = entry.activeCount === 0;
    const stateClass = isInactive ? "neutral" : pct > 0.05 ? "helpful" : pct < -0.05 ? "harmful" : "neutral";
    item.className = `impact-row ${stateClass}`;
    const valueText = isInactive ? "未參與訓練" : `${pct > 0 ? "+" : ""}${pct.toFixed(2)}% 誤差`;
    const defaultNote = isInactive
      ? "晚於 80% 訓練截止日上市，自動遮罩"
      : pct > 0.05
        ? "打亂後波動預估誤差上升，有助判讀起伏範圍"
        : pct < -0.05
          ? "打亂後誤差略降"
          : "影響接近零";
    item.innerHTML = `
      <span>${entry.name}</span>
      <strong>${valueText}</strong>
      <small>${subtitleFn ? subtitleFn(entry, defaultNote) : defaultNote}</small>
    `;
    container.appendChild(item);
  });
}

function renderCompanyImpactList() {
  if (!latestCompanyImpacts.length) return;
  const query = (elements.companySearch?.value || "").trim().toLowerCase();
  const groupFilter = elements.companyGroupFilter?.value || "ALL";
  const filtered = latestCompanyImpacts.filter(entry => {
    if (groupFilter !== "ALL" && entry.group !== groupFilter) return false;
    if (query && !entry.name.toLowerCase().includes(query) && !entry.group.toLowerCase().includes(query)) return false;
    return true;
  });
  const isFiltered = query.length > 0 || groupFilter !== "ALL";
  const visible = (showAllCompanies || isFiltered) ? filtered : filtered.slice(0, 12);

  renderImpactCards(elements.companyImpact, visible, (entry, defaultNote) => {
    const counts = rawStore?.perAsset.get(entry.name);
    const splitText = counts
      ? `80/20：訓 ${counts.train.toLocaleString("zh-TW")} / 測 ${counts.test.toLocaleString("zh-TW")}`
      : "";
    return `${entry.group} · ${splitText} · ${defaultNote}`;
  });

  if (elements.toggleAllCompanies) {
    if (isFiltered) {
      elements.toggleAllCompanies.textContent = `符合條件共 ${filtered.length} 家`;
      elements.toggleAllCompanies.disabled = true;
    } else {
      elements.toggleAllCompanies.disabled = false;
      elements.toggleAllCompanies.textContent = showAllCompanies
        ? "收合為前 12 名"
        : `展開全部 ${filtered.length} 家公司`;
    }
  }
}

function renderSelectedDateFromCache(dateKey) {
  if (!trainedCache) return;
  const bundle = trainedCache.forecastMap.get(dateKey);
  if (!bundle) return;

  const { selectedSample, selectedForecast, selPredVol, selPredSwingPct } = bundle;
  const { evalEns, evalBase, testSampleCount, activeCompanyCount, totalFeatures, weights } = trainedCache;

  const firstDay = selectedForecast[0];
  const fifthDay = selectedForecast[HORIZON_DAYS - 1];
  const knownDays = selectedForecast.filter(d => d.actualClose !== null);
  const hits80 = knownDays.filter(d => d.actualClose >= d.p10 && d.actualClose <= d.p90).length;
  const swingDollars = selectedSample.anchorClose * (selPredSwingPct / 100);

  elements.forecastTitle.textContent =
    `僅讀取 ≤ ${selectedSample.anchorDate} 資訊 → 預估 ${firstDay.date} 至 ${fifthDay.date} 起伏範圍`;
  elements.anchorInfo.textContent = `${selectedSample.anchorDate} · ${selectedSample.anchorClose.toFixed(2)}`;
  elements.range80Summary.textContent = `${fifthDay.p10.toFixed(1)} ～ ${fifthDay.p90.toFixed(1)}`;
  elements.range50Summary.textContent = `${fifthDay.p25.toFixed(1)} ～ ${fifthDay.p75.toFixed(1)}`;
  elements.predictedSwing.textContent = `約 ${selPredSwingPct.toFixed(1)}%（±${(swingDollars / 2).toFixed(1)} 元）`;
  elements.predictedDailyVol.textContent = `${(selPredVol * 100).toFixed(2)}% / 日`;
  elements.windowHitRate.textContent = knownDays.length
    ? `${hits80} / ${knownDays.length} 天（${((100 * hits80) / knownDays.length).toFixed(0)}%）`
    : "純未來推估";
  elements.testCoverage80.textContent = `${evalEns.coverage80.toFixed(1)}%（目標 80%）`;
  elements.testCoverage50.textContent = `${evalEns.coverage50.toFixed(1)}%（目標 50%）`;
  elements.testVolR2.textContent = `R² ${(evalEns.volR2 * 100).toFixed(1)}% · 振幅誤差 ${evalEns.rangeMaePct.toFixed(2)}%`;
  elements.featureSummary.textContent = `${activeCompanyCount}/100 家 · ${totalFeatures} 維`;

  const halfPct5 = ((fifthDay.p90 - fifthDay.p10) / (2 * selectedSample.anchorClose)) * 100;
  elements.trendBadge.className = "trend up";
  elements.trendBadge.textContent = `5 日 80% 振幅 ±${halfPct5.toFixed(1)}%`;

  // Render Anchor + 5 Daily Range Cards
  elements.forecastRows.replaceChildren();
  const anchorCard = document.createElement("div");
  anchorCard.className = "forecast-row anchor";
  anchorCard.innerHTML = `
    <span>${selectedSample.anchorDate} · 資訊截止日（前一天 T-1）</span>
    <strong>已知收盤 ${selectedSample.anchorClose.toFixed(2)}</strong>
    <div class="range-line">條件日波動預估 ${(selPredVol * 100).toFixed(2)}%（EWMA 基準 ${(selectedSample.anchorVol * 100).toFixed(2)}%）</div>
    <small>模型僅讀取此日（含）以前之全市場資訊（含因果 ACI 校準）</small>
  `;
  elements.forecastRows.appendChild(anchorCard);

  selectedForecast.forEach(item => {
    const card = document.createElement("div");
    const dnPct = (item.p10 / selectedSample.anchorClose - 1) * 100;
    const upPct = (item.p90 / selectedSample.anchorClose - 1) * 100;
    card.className = `forecast-row${item.day === 1 ? " selected" : ""}`;

    let statusHtml = `<small>50% 核心區間：${item.p25.toFixed(2)} ～ ${item.p75.toFixed(2)} · 尚未開盤</small>`;
    if (item.actualClose !== null) {
      const in50 = item.actualClose >= item.p25 && item.actualClose <= item.p75;
      const in80 = item.actualClose >= item.p10 && item.actualClose <= item.p90;
      const tag = in50 ? "落於 50% 核心區間內 ✓" : in80 ? "落於 80% 起伏範圍內 ✓" : "突破 80% 範圍（極端事件）";
      statusHtml = `<small>真實 ${item.actualClose.toFixed(2)} · ${tag}</small>`;
    }

    card.innerHTML = `
      <span>${item.date} · 第 ${item.day} 天${item.day === 1 ? "（選擇日）" : ""}</span>
      <strong>${item.p10.toFixed(2)} ～ ${item.p90.toFixed(2)}</strong>
      <div class="range-line">相對 T-1：${dnPct.toFixed(1)}% ～ +${upPct.toFixed(1)}% · 中位 ${item.p50.toFixed(2)}</div>
      ${statusHtml}
    `;
    elements.forecastRows.appendChild(card);
  });

  // Render 5-Day Fan Chart
  const anc = selectedSample.anchorClose;
  const chartLabels = [
    `${selectedSample.anchorDate} (T-1 基準)`,
    ...selectedForecast.map(d => `${d.date} (+${d.day})`)
  ];

  if (forecastChart) forecastChart.destroy();
  forecastChart = new Chart(document.getElementById("forecastChart"), {
    type: "line",
    data: {
      labels: chartLabels,
      datasets: [
        {
          label: "80% 起伏上限（樂觀上探 P90）",
          data: [anc, ...selectedForecast.map(d => d.p90)],
          borderColor: "rgba(5, 150, 105, 0.85)",
          backgroundColor: "rgba(15, 118, 110, 0.08)",
          borderWidth: 1.8,
          borderDash: [5, 4],
          pointRadius: [0, 3.5, 3.5, 3.5, 3.5, 4.5],
          pointBackgroundColor: "#059669",
          fill: 4,
          tension: 0.25
        },
        {
          label: "50% 核心區間（高機率起伏帶 P25～P75）",
          data: [anc, ...selectedForecast.map(d => d.p75)],
          borderColor: "rgba(15, 118, 110, 0.35)",
          backgroundColor: "rgba(15, 118, 110, 0.14)",
          borderWidth: 1.1,
          pointRadius: 0,
          fill: 3,
          tension: 0.25
        },
        {
          label: "預估中位參考線（P50）",
          data: [anc, ...selectedForecast.map(d => d.p50)],
          borderColor: "#0f766e",
          borderWidth: 1.8,
          borderDash: [3, 3],
          pointRadius: [6, 3, 3, 3, 3, 4],
          pointBackgroundColor: ["#d97706", "#0f766e", "#0f766e", "#0f766e", "#0f766e", "#0f766e"],
          fill: false,
          tension: 0.25
        },
        {
          label: "50% 核心下緣",
          data: [anc, ...selectedForecast.map(d => d.p25)],
          borderColor: "rgba(15, 118, 110, 0.35)",
          borderWidth: 1.1,
          pointRadius: 0,
          fill: false,
          tension: 0.25
        },
        {
          label: "80% 起伏下限（悲觀下探 P10）",
          data: [anc, ...selectedForecast.map(d => d.p10)],
          borderColor: "rgba(225, 29, 72, 0.8)",
          borderWidth: 1.8,
          borderDash: [5, 4],
          pointRadius: [0, 3.5, 3.5, 3.5, 3.5, 4.5],
          pointBackgroundColor: "#e11d48",
          fill: false,
          tension: 0.25
        },
        {
          label: "真實收盤價",
          data: [anc, ...selectedForecast.map(d => d.actualClose)],
          borderColor: "#111827",
          borderWidth: 2.4,
          pointRadius: [6, 5, 5, 5, 5, 5.5],
          pointBackgroundColor: ["#d97706", "#111827", "#111827", "#111827", "#111827", "#111827"],
          fill: false,
          tension: 0.18
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { intersect: false, mode: "index" },
      plugins: {
        legend: {
          labels: { color: "#6b7280", filter: item => item.text !== "50% 核心下緣" }
        },
        tooltip: {
          callbacks: {
            label: ctxItem => ctxItem.parsed.y !== null
              ? `${ctxItem.dataset.label}: ${ctxItem.parsed.y.toFixed(2)}`
              : `${ctxItem.dataset.label}: 尚未開盤`
          }
        }
      },
      scales: {
        x: { ticks: { color: "#6b7280" }, grid: { color: "rgba(17,24,39,.06)" } },
        y: { ticks: { color: "#6b7280" }, grid: { color: "rgba(17,24,39,.06)" } }
      }
    }
  });

  const wGain = ((evalBase.winklerPct - evalEns.winklerPct) / evalBase.winklerPct) * 100;
  setStatus(
    `[HAR-EWMA-GJR + 因果 ACI] 測試集 (${testSampleCount} 視窗) 波動 R² ${(evalEns.volR2 * 100).toFixed(1)}% · ` +
    `80% 涵蓋率 ${evalEns.coverage80.toFixed(1)}% · 50% 涵蓋率 ${evalEns.coverage50.toFixed(1)}% · ` +
    `區間評分優於靜態基準 ${wGain >= 0 ? "-" : "+"}${Math.abs(wGain).toFixed(1)}% · ` +
    `權重 Ridge ${(weights.ridge * 100).toFixed(0)}% / GBDT ${(weights.gbdt * 100).toFixed(0)}% / NN ${(weights.nn * 100).toFixed(0)}%`
  );

  // Sync highlight marker & test-period envelope on the 20-year timeline
  syncTimelineSliders();
  renderFullTimeline();
}

async function trainAndPredict() {
  const selectedKey = elements.dateSelect.value;
  const epochs = Math.max(10, Math.min(300, Number(elements.epochs.value) || 25));
  elements.trainButton.disabled = true;

  try {
    setStatus("建立嚴格 ≤ T-1 HAR-EWMA-GJR ＋ VIX 隱含波動特徵...");
    await new Promise(resolve => setTimeout(resolve, 0));

    const { trainSamples, testSamples, testAllStartSamples, metaSchema } = rawStore.dataset;
    if (trainSamples.length < 200) throw new Error("訓練視窗資料不足");

    const valStart = Math.floor(trainSamples.length * 0.85);
    const innerTrain = trainSamples.slice(0, valStart - 4);
    const valSamples = trainSamples.slice(valStart);
    const totalP = metaSchema.totalFeatures;
    const nnP = metaSchema.factorCount;

    const innerStats = fitFeatureStats(innerTrain, totalP);
    const Zinner = buildStandardizedMatrix(innerTrain, innerStats);
    const ZvalInner = buildStandardizedMatrix(valSamples, innerStats);
    const yInnerRatio = Float64Array.from(innerTrain, s => s.fwdLogVol - Math.log(s.anchorVol));
    const yValRatio = Float64Array.from(valSamples, s => s.fwdLogVol - Math.log(s.anchorVol));

    setStatus("訓練引擎 1/3：分層 Huber-Ridge（HAR-EWMA-GJR）...");
    await new Promise(resolve => setTimeout(resolve, 0));
    const innerRidge = fitVolHuberRidge(Zinner, innerTrain.length, totalP, yInnerRatio, metaSchema.schema);
    const valRidgeRatio = predictVolRidge(ZvalInner, valSamples.length, totalP, innerRidge);

    setStatus("訓練引擎 2/3：8-bin 直方圖 Huber GBDT 條件波動樹...");
    await new Promise(resolve => setTimeout(resolve, 0));
    const innerGbdt = fitVolGBDT(Zinner, innerTrain.length, totalP, nnP, yInnerRatio);
    const valGbdtRatio = predictVolGBDT(ZvalInner, valSamples.length, totalP, innerGbdt);

    const { yMean: nnYMeanInner, bestEpoch: nnBestEpoch } = await fitVolNNEnsemble(
      Zinner, innerTrain.length, ZvalInner, valSamples.length,
      totalP, nnP, yInnerRatio, yValRatio, epochs,
      (s, tot, ep, maxEp, loss) => {
        setStatus(`訓練引擎 3/3：三種子殘差 Huber 神經網路（種子 ${s}/${tot} · ${ep}/${maxEp} 輪 · 驗證 loss ${loss.toFixed(4)}）`);
      }
    );
    const valNnRatio = predictVolNN(ZvalInner, valSamples.length, totalP, nnP, nnYMeanInner);

    const weights = selectVolEnsembleWeights(valSamples, valRidgeRatio, valGbdtRatio, valNnRatio);
    const valEnsRatio = combineRatio(valRidgeRatio, valGbdtRatio, valNnRatio, weights);
    const valEnsLV = ratioToLogVol(valSamples, valEnsRatio);
    const valRidgeLV = ratioToLogVol(valSamples, valRidgeRatio);
    const valGbdtLV = ratioToLogVol(valSamples, valGbdtRatio);
    const valNnLV = ratioToLogVol(valSamples, valNnRatio);

    const innerDrifts = computeRecencyCumDrifts(innerTrain);
    const { bands: ensBands, rangeMultiplier: ensMult } = calibrateAsymmetricBands(
      valSamples, Float64Array.from(valEnsLV, v => Math.exp(v)), innerDrifts
    );
    const { bands: ridgeBands, rangeMultiplier: ridgeMult } = calibrateAsymmetricBands(
      valSamples, Float64Array.from(valRidgeLV, v => Math.exp(v)), innerDrifts
    );
    const { bands: gbdtBands, rangeMultiplier: gbdtMult } = calibrateAsymmetricBands(
      valSamples, Float64Array.from(valGbdtLV, v => Math.exp(v)), innerDrifts
    );
    const { bands: nnBands, rangeMultiplier: nnMult } = calibrateAsymmetricBands(
      valSamples, Float64Array.from(valNnLV, v => Math.exp(v)), innerDrifts
    );
    const { bands: baseBands, rangeMultiplier: baseMult } = calibrateAsymmetricBands(
      valSamples, Float64Array.from(valSamples, s => s.vol20), innerDrifts
    );

    // Compute permutation impacts on inner validation BEFORE refitting NN on full 80% train
    const groupImpact = measureVolPermutation(
      valSamples, ZvalInner, totalP, nnP, innerStats, innerRidge, innerGbdt, nnYMeanInner, weights, metaSchema.groupImpactSpecs
    );
    const indicatorImpact = measureVolPermutation(
      valSamples, ZvalInner, totalP, nnP, innerStats, innerRidge, innerGbdt, nnYMeanInner, weights, metaSchema.indicatorImpactSpecs
    );
    latestCompanyImpacts = measureVolPermutation(
      valSamples, ZvalInner, totalP, nnP, innerStats, innerRidge, innerGbdt, nnYMeanInner, weights, metaSchema.companyImpactSpecs
    );

    setStatus("在完整 80% 訓練集重訓三引擎並執行因果 Online ACI 校準...");
    await new Promise(resolve => setTimeout(resolve, 0));

    const fullStats = fitFeatureStats(trainSamples, totalP);
    const ZtrainFull = buildStandardizedMatrix(trainSamples, fullStats);
    const ZtestFull = buildStandardizedMatrix(testSamples, fullStats);
    const yTrainFullRatio = Float64Array.from(trainSamples, s => s.fwdLogVol - Math.log(s.anchorVol));

    const finalRidge = fitVolHuberRidge(ZtrainFull, trainSamples.length, totalP, yTrainFullRatio, metaSchema.schema);
    const finalGbdt = fitVolGBDT(ZtrainFull, trainSamples.length, totalP, nnP, yTrainFullRatio);
    const { yMean: nnYMeanFull } = await fitVolNNFull(
      ZtrainFull, trainSamples.length, totalP, nnP, yTrainFullRatio, nnBestEpoch,
      (s, tot, ep, maxEp) => {
        setStatus(`在完整 80% 訓練集重訓神經網路（種子 ${s}/${tot} · ${ep}/${maxEp} 輪）...`);
      }
    );
    const fullDrifts = computeRecencyCumDrifts(trainSamples);

    const testRidgeRatio = predictVolRidge(ZtestFull, testSamples.length, totalP, finalRidge);
    const testGbdtRatio = predictVolGBDT(ZtestFull, testSamples.length, totalP, finalGbdt);
    const testNnRatio = predictVolNN(ZtestFull, testSamples.length, totalP, nnP, nnYMeanFull);
    const testEnsRatio = combineRatio(testRidgeRatio, testGbdtRatio, testNnRatio, weights);

    const testRidgeLV = ratioToLogVol(testSamples, testRidgeRatio);
    const testGbdtLV = ratioToLogVol(testSamples, testGbdtRatio);
    const testNnLV = ratioToLogVol(testSamples, testNnRatio);
    const testEnsLV = ratioToLogVol(testSamples, testEnsRatio);
    const testBaseLV = Float64Array.from(testSamples, s => Math.log(s.vol20));

    const evalEns = evaluateRangeModel(testSamples, testEnsLV, ensBands, ensMult, fullDrifts, true);
    const evalRidge = evaluateRangeModel(testSamples, testRidgeLV, ridgeBands, ridgeMult, fullDrifts, true);
    const evalGbdt = evaluateRangeModel(testSamples, testGbdtLV, gbdtBands, gbdtMult, fullDrifts, true);
    const evalNn = evaluateRangeModel(testSamples, testNnLV, nnBands, nnMult, fullDrifts, true);
    const evalBase = evaluateRangeModel(testSamples, testBaseLV, baseBands, baseMult, fullDrifts, false);

    // Precompute & cache ALL test start dates + pure future 5 days with strictly causal Online ACI!
    const ZallFull = buildStandardizedMatrix(testAllStartSamples, fullStats);
    const allRatio = combineRatio(
      predictVolRidge(ZallFull, testAllStartSamples.length, totalP, finalRidge),
      predictVolGBDT(ZallFull, testAllStartSamples.length, totalP, finalGbdt),
      predictVolNN(ZallFull, testAllStartSamples.length, totalP, nnP, nnYMeanFull),
      weights
    );
    const allLV = ratioToLogVol(testAllStartSamples, allRatio);
    const allPredVol = Float64Array.from(allLV, v => Math.exp(v));
    const allAciScales = computeCausalAciScales(testAllStartSamples, allPredVol, ensBands, fullDrifts, 0.015);

    const forecastMap = new Map();
    const day1BandByDate = new Map();
    for (let i = 0; i < testAllStartSamples.length; i += 1) {
      const s = testAllStartSamples[i];
      const pv = allPredVol[i];
      const selectedForecast = Array.from({ length: HORIZON_DAYS }, (_, h) => {
        const b = ensBands[h];
        const d = fullDrifts[h];
        const effVol = pv * allAciScales[h][i];
        const anc = s.anchorClose;
        return {
          day: h + 1,
          date: s.horizonDates[h],
          p10: anc * Math.exp(d + b.q10 * effVol),
          p25: anc * Math.exp(d + b.q25 * effVol),
          p50: anc * Math.exp(d + b.q50 * effVol),
          p75: anc * Math.exp(d + b.q75 * effVol),
          p90: anc * Math.exp(d + b.q90 * effVol),
          actualClose: s.actualCloses[h]
        };
      });
      forecastMap.set(s.startDate, {
        selectedSample: s,
        selectedForecast,
        selPredVol: pv,
        selPredSwingPct: pv * ensMult * 100
      });
      if (!s.isPureFuture) {
        day1BandByDate.set(s.startDate, { p10: selectedForecast[0].p10, p90: selectedForecast[0].p90 });
      }
    }

    const activeCompanyCount = COMPANY_ASSETS.filter(name => {
      const idx = metaSchema.companyIdxMap.get(name);
      return fullStats[idx] && fullStats[idx].active;
    }).length;

    trainedCache = {
      forecastMap,
      day1BandByDate,
      evalEns,
      evalBase,
      testSampleCount: testSamples.length,
      activeCompanyCount,
      totalFeatures: totalP,
      weights
    };

    renderHorizonBreakdown(evalEns.perHorizon, evalBase.perHorizon);
    renderModelBreakdown([
      { name: "三引擎條件波動整合 ＋ ACI（最終區間）", weightLabel: "三引擎整合", eval: evalEns, highlight: true },
      { name: "分層 Huber-Ridge（HAR-EWMA-GJR）", weightLabel: `權重 ${(weights.ridge * 100).toFixed(0)}%`, eval: evalRidge },
      { name: "直方圖 Huber GBDT 條件波動", weightLabel: `權重 ${(weights.gbdt * 100).toFixed(0)}%`, eval: evalGbdt },
      { name: "三種子殘差神經網路條件波動", weightLabel: `權重 ${(weights.nn * 100).toFixed(0)}%`, eval: evalNn },
      { name: "靜態歷史 Vol20 基準", weightLabel: "基準線", eval: evalBase }
    ], evalBase);

    renderImpactCards(
      elements.groupImpact,
      groupImpact,
      (entry, defaultNote) => `涵蓋 ${entry.count} 家公司（有效特徵 ${entry.activeCount} 維）· ${defaultNote}`
    );
    renderImpactCards(
      elements.indicatorImpact,
      indicatorImpact,
      (entry, defaultNote) => `${entry.category} · ${defaultNote}`
    );
    renderCompanyImpactList();

    renderSelectedDateFromCache(selectedKey);
    // Auto-zoom timeline to [selectedDate - 15 trading days, selectedDate + 15 trading days] after training!
    focusTimelineAroundDate(selectedKey, 15);
  } catch (error) {
    console.error(error);
    setStatus(`錯誤：${error.message}`);
  } finally {
    elements.trainButton.disabled = false;
  }
}

async function init() {
  try {
    setStatus("載入 80% 訓練集與 20% 測試集（含 100 家公司與 20 年完整時間軸）...");
    const byDate = new Map();
    const splitMeta = {
      tsmcTrainDates: new Set(),
      tsmcTestDates: new Set(),
      perAsset: new Map(TRACKED_ASSETS.map(name => [name, { train: 0, test: 0 }])),
      totalTrainRows: 0,
      totalTestRows: 0
    };

    await Promise.all([
      ingestSplitCsv(TRAIN_PATH, "train", byDate, splitMeta),
      ingestSplitCsv(TEST_PATH, "test", byDate, splitMeta)
    ]);

    const wideRows = buildCausalWideTable(byDate);
    const dataset = buildRangeDataset(wideRows, splitMeta.tsmcTrainDates, splitMeta.tsmcTestDates);
    const testStartWideIdx = wideRows.findIndex(r => splitMeta.tsmcTestDates.has(r.date));

    rawStore = {
      wideRows,
      dataset,
      tsmcTrainDates: splitMeta.tsmcTrainDates,
      tsmcTestDates: splitMeta.tsmcTestDates,
      testStartWideIdx: testStartWideIdx >= 0 ? testStartWideIdx : 0,
      perAsset: splitMeta.perAsset,
      totalTrainRows: splitMeta.totalTrainRows,
      totalTestRows: splitMeta.totalTestRows
    };

    const loadedCompanies = COMPANY_ASSETS.filter(name => {
      const info = splitMeta.perAsset.get(name);
      return info && info.train + info.test > 0;
    }).length;

    const testKeys = [...dataset.forecastByStartDate.keys()].filter(k => k !== FUTURE_OPTION_VALUE);
    const futureSample = dataset.forecastByStartDate.get(FUTURE_OPTION_VALUE);
    const optionsHtml = testKeys.map(date => {
      const s = dataset.forecastByStartDate.get(date);
      const suffix = s.allFiveKnown ? "" : "（含未來推估）";
      return `<option value="${date}">${date}（讀取 ≤ ${s.anchorDate}）${suffix}</option>`;
    });
    if (futureSample) {
      optionsHtml.push(
        `<option value="${FUTURE_OPTION_VALUE}">${futureSample.displayStartDate} 起未來五日（讀取 ≤ ${futureSample.anchorDate}）</option>`
      );
    }

    elements.dateSelect.innerHTML = optionsHtml.join("");
    const lastFullDate = dataset.testSamples.length
      ? dataset.testSamples[dataset.testSamples.length - 1].startDate
      : testKeys[testKeys.length - 1];
    elements.dateSelect.value = lastFullDate;

    // Bind 20-year interactive timeline controls
    if (elements.tlPresets) {
      elements.tlPresets.addEventListener("click", evt => {
        const btn = evt.target && evt.target.dataset ? evt.target : null;
        if (btn && btn.dataset.preset) setTimelinePreset(btn.dataset.preset);
      });
    }
    if (elements.tlStart) {
      elements.tlStart.addEventListener("input", () => {
        const v = Number(elements.tlStart.value);
        timelineState.startIdx = Math.min(v, timelineState.endIdx - 10);
        timelineState.activePreset = "custom";
        syncTimelineSliders();
        renderFullTimeline();
      });
    }
    if (elements.tlEnd) {
      elements.tlEnd.addEventListener("input", () => {
        const v = Number(elements.tlEnd.value);
        timelineState.endIdx = Math.max(v, timelineState.startIdx + 10);
        timelineState.activePreset = "custom";
        syncTimelineSliders();
        renderFullTimeline();
      });
    }
    if (elements.tlPan) {
      elements.tlPan.addEventListener("input", () => {
        const span = timelineState.endIdx - timelineState.startIdx;
        const maxStart = rawStore.wideRows.length - 1 - span;
        const nextStart = Math.max(0, Math.min(maxStart, Number(elements.tlPan.value)));
        timelineState.startIdx = nextStart;
        timelineState.endIdx = nextStart + span;
        timelineState.activePreset = "custom";
        syncTimelineSliders();
        renderFullTimeline();
      });
    }

    if (elements.companyGroupFilter) {
      elements.companyGroupFilter.innerHTML = [
        `<option value="ALL">全部 7 大族群（100 家）</option>`,
        ...COMPANY_GROUPS.map(g => `<option value="${g.name}">${g.name}（${g.assets.length} 家）</option>`)
      ].join("");
      elements.companyGroupFilter.addEventListener("change", renderCompanyImpactList);
    }
    if (elements.companySearch) elements.companySearch.addEventListener("input", renderCompanyImpactList);
    if (elements.toggleAllCompanies) {
      elements.toggleAllCompanies.addEventListener("click", () => {
        showAllCompanies = !showAllCompanies;
        renderCompanyImpactList();
      });
    }

    elements.datasetBadge.textContent =
      `已載入 ${loadedCompanies} 家影響力公司 + ${MACRO_ASSETS.length} 項總經指標 · ` +
      `完整 20 年時間軸 ${wideRows.length.toLocaleString("zh-TW")} 交易日（${wideRows[0].date} ～ ${wideRows[wideRows.length - 1].date}）· ` +
      `80% 訓練 ${dataset.trainSamples.length.toLocaleString("zh-TW")} 視窗 / 20% 測試 ${dataset.testSamples.length.toLocaleString("zh-TW")} 視窗`;
    elements.featureSummary.textContent = `${loadedCompanies} 家 · ${dataset.metaSchema.totalFeatures} 維`;

    // Instant switching once trained + auto-zoom to ±15 trading days!
    elements.dateSelect.addEventListener("change", () => {
      if (trainedCache) {
        renderSelectedDateFromCache(elements.dateSelect.value);
        focusTimelineAroundDate(elements.dateSelect.value, 15);
      } else {
        setStatus("已選取起始日期，點擊按鈕訓練並預估後五日起伏範圍");
      }
    });
    elements.trainButton.addEventListener("click", trainAndPredict);

    // Initialize full 20-year timeline view (default showing full 20 years!)
    setTimelinePreset("all");
    setStatus(`資料載入完成 · 20 年時間軸已就緒，可拖曳檢視全歷史並點擊按鈕訓練模型`);
  } catch (error) {
    console.error(error);
    setStatus(`載入失敗：${error.message}`);
  }
}

init();
