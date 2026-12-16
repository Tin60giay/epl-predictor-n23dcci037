const D = window.DEMO_DATA;
if (!D) {
  document.body.innerHTML = '<div style="padding:40px;font-family:sans-serif;"><h2>Missing demo_data.js</h2><p>Run <code>python -m epl export</code> first.</p></div>';
}

let activeLang = 'en';
let activeSeason = D.defaultSeason || '2024-25';
let activeModel = 'v3b';
let filterClub = 'ALL';
let filterMW = 'ALL';
function curSeason() { return D.seasons[activeSeason]; }
let selectedMatchId = curSeason().matches[0].id;
let revealActual = false;

const animState = {
  hits: 0,
  acc: 0,
  probs: { H: 0, D: 0, A: 0 },
  rafCount: null,
  rafProb: null
};

const MODEL_ORDER = ['baseline', 'v1', 'v2', 'v3a', 'v3b', 'v3b_lr', 'market'];

const I18N = {
  en: {
    eyebrow: 'INTRO TO DATA SCIENCE · TEAM N23DCCI037 · INTERACTIVE DATA DASHBOARD',
    title: 'Premier League Pre-Match Outcome Predictor',
    splits: s => s === '2024-25'
      ? 'TRAIN: 2020–23 (1,140) · VAL: 2023–24 (380) · TEST: 2024–25 (380)'
      : s === '2026-27'
        ? `FROZEN MODEL (TRAIN 2020–23) · LIVE DEMO 2026–27 (150 played, up to ${curSeason().lastDate}) · NO RETRAINING`
        : `FROZEN ODDS-FREE MODELS (TRAIN 2020–23) · UPCOMING MW 16 FORECAST (${curSeason().lastDate})`,
    seasonTabs: { '2024-25': '2024–25 Test (380)', '2026-27': '2026–27 Live (150)', '2026-27-next': 'MW 16 Upcoming (10)' },
    allClubs: n => `All 20 Clubs (${n})`,
    allMWs: w => `All ${w} Matchweeks`,
    mwSingle: w => `Matchweek ${w} Only`,
    mwLong: w => `Matchweek ${w}`,
    mwShort: w => `MW ${w}`,
    fig01a: isUp => isUp
      ? '10x10 waffle lattice showing predicted Home, Away, and Draw split across the upcoming Matchweek 16 fixtures.'
      : '10x10 waffle lattice showing correct Home, correct Away/Draw, and missed ratios per 100 filtered matches.',
    source: s => s === '2024-25'
      ? 'Source: Premier League 2024–25 Holdout Test'
      : s === '2026-27'
        ? `Source: Premier League 2026–27 Live Demo (up to ${curSeason().lastDate})`
        : `Source: OpenFootball 2026–27 Schedule (${curSeason().lastDate})`,
    accTag: 'ACCURACY',
    upcomingTag: d => `UPCOMING · ${d}`,
    centerCap: (total, modelLbl, s) => s === '2024-25'
      ? `of <strong>${total}</strong> unseen 2024–25 matches predicted accurately by <strong>${modelLbl}</strong>.`
      : s === '2026-27'
        ? `of <strong>${total}</strong> live 2026–27 matches predicted accurately by frozen <strong>${modelLbl}</strong>.`
        : `upcoming MW 16 fixtures forecasted by frozen <strong>${modelLbl}</strong> (odds-free).`,
    wHome: n => `Correct Home (${n})`,
    wOther: n => `Correct Away/Draw (${n})`,
    wMiss: n => `Missed (${n})`,
    wPredH: n => `Pred Home (${n})`,
    wPredA: n => `Pred Away (${n})`,
    wPredD: n => `Pred Draw (${n})`,
    matrixTitle: lbl => `${lbl} · Match Matrix`,
    matrixMeta: (h, m) => `${h} hit (green) · ${m} miss (plum)`,
    matrixMetaUp: (ph, pa, pd) => `Pred: ${ph} Home · ${pa} Away · ${pd} Draw`,
    upcomingBadge: 'UPCOMING',
    naNoOdds: 'N/A (No odds)',
    upcomingOutcome: d => `Scheduled (${d})`,
    mwProbCol: 'Top Prob',
    lblH: 'HOME (H)',
    lblD: 'DRAW (D)',
    lblA: 'AWAY (A)',
    fig01bc: 'Click any square above to inspect a match. Bars show live predicted H / D / A probabilities.',
    fig02a: 'FIG. 02A · Live Match Predictor (Pick Fixture — Auto Pre-Match Features)',
    btnRandom: 'Random Match',
    btnReveal: 'Reveal Actual Score',
    btnHide: 'Hide Actual Score',
    btnPrev: '← Prev',
    btnNext: 'Next →',
    roleHome: 'Home',
    roleAway: 'Away',
    preElo: v => `Pre-match Elo: ${v}`,
    outPredLbl: 'Active Model Prediction',
    outMktLbl: 'Bet365 Opening Favorite',
    outActLbl: 'Actual Outcome',
    hiddenScore: 'Hidden (Click Reveal)',
    hitWord: 'HIT',
    missWord: 'MISS',
    ctxHead: 'AUTO-COMPUTED ZERO-LEAKAGE PRE-MATCH INDICATORS',
    ctxLabels: [
      'Elo Diff (H-A)', '5-Match Form (H / A)', '15-Match GD Diff', 'SOT Net 15 Diff',
      'Rest Days Diff', 'Bet365 P(Home)', 'Bet365 P(Draw)', 'Bet365 P(Away)'
    ],
    crossHead: 'CROSS-MODEL CONSENSUS ON THIS FIXTURE',
    thModel: 'Model',
    thPred: 'Pred',
    thStatus: 'Status',
    mwTitle: w => `FIG. 02B · Matchweek ${w} Simulation`,
    mwScore: (h, n) => `Score: ${h} / ${n}`,
    mwCount: n => `${n} Fixtures`,
    mwDesc: 'All 10 fixtures from the selected matchweek. Click any row to load its pre-match Elo, rolling stats, and probabilities into the predictor.',
    thFixture: 'Fixture',
    thActual: 'Actual',
    thHit: 'Hit?',
    outcomes: { H: 'Home Win (H)', D: 'Draw (D)', A: 'Away Win (A)' },
    modelLabels: {
      baseline: 'Majority Baseline',
      v1: 'V1 · Random Forest',
      v2: 'V2 · Random Forest',
      v3a: 'V3A · Logistic Reg',
      v3b: 'V3B · Random Forest',
      v3b_lr: 'V3B · Logistic Reg',
      market: 'Bet365 Market'
    },
    tabPrefixes: {
      baseline: 'Baseline',
      v1: 'V1 · RF',
      v2: 'V2 · RF',
      v3a: 'V3A · LR',
      v3b: 'V3B · RF',
      v3b_lr: 'V3B · LR',
      market: 'Bet365'
    },
    ttScoreHidden: 'Score hidden (Reveal OFF)'
  },
  vi: {
    eyebrow: 'NHẬP MÔN KHOA HỌC DỮ LIỆU · NHÓM N23DCCI037 · INTERACTIVE DATA DASHBOARD',
    title: 'Hệ thống Dự đoán Kết quả Ngoại hạng Anh',
    splits: s => s === '2024-25'
      ? 'TRAIN: 2020–23 (1.140) · VAL: 2023–24 (380) · TEST: 2024–25 (380)'
      : s === '2026-27'
        ? `MÔ HÌNH KHÓA TỪ TRAIN 2020–23 · DEMO MÙA HIỆN TẠI 2026–27 (150 trận tới ${curSeason().lastDate}) · KHÔNG TRAIN LẠI`
        : `MÔ HÌNH KHÔNG DÙNG KÈO (TRAIN 2020–23) · DỰ ĐOÁN VÒNG 16 SẮP ĐÁ (${curSeason().lastDate})`,
    seasonTabs: { '2024-25': '2024–25 Test (380)', '2026-27': '2026–27 Hiện tại (150)', '2026-27-next': 'Vòng 16 Sắp đá (10)' },
    allClubs: n => `Tất cả 20 CLB (${n})`,
    allMWs: w => `Tất cả ${w} vòng đấu`,
    mwSingle: w => `Chỉ Vòng ${w}`,
    mwLong: w => `Vòng ${w}`,
    mwShort: w => `Vòng ${w}`,
    fig01a: isUp => isUp
      ? 'Lưới 10x10 ô thể hiện tỷ lệ dự đoán Chủ nhà, Đội khách và Hòa cho 10 trận Vòng 16 sắp đá.'
      : 'Lưới 10x10 ô thể hiện tỷ lệ dự đoán đúng Chủ nhà, đúng Khách/Hòa và đoán sai trên mỗi 100 trận đang lọc.',
    source: s => s === '2024-25'
      ? 'Nguồn: Tập Test Ngoại hạng Anh 2024–25'
      : s === '2026-27'
        ? `Nguồn: Demo Mùa hiện tại 2026–27 (tới ${curSeason().lastDate})`
        : `Nguồn: Lịch đấu OpenFootball 2026–27 (${curSeason().lastDate})`,
    accTag: 'ĐỘ CHÍNH XÁC',
    upcomingTag: d => `SẮP ĐÁ · ${d}`,
    centerCap: (total, modelLbl, s) => s === '2024-25'
      ? `trên <strong>${total}</strong> trận mùa 2024–25 được dự đoán đúng bởi <strong>${modelLbl}</strong>.`
      : s === '2026-27'
        ? `trên <strong>${total}</strong> trận mùa 2026–27 được dự đoán đúng bởi mô hình giữ nguyên <strong>${modelLbl}</strong>.`
        : `trận Vòng 16 sắp tới được dự đoán trước bởi <strong>${modelLbl}</strong> (không cần kèo).`,
    wHome: n => `Đúng Chủ nhà (${n})`,
    wOther: n => `Đúng Khách/Hòa (${n})`,
    wMiss: n => `Đoán sai (${n})`,
    wPredH: n => `Đoán Chủ nhà (${n})`,
    wPredA: n => `Đoán Khách (${n})`,
    wPredD: n => `Đoán Hòa (${n})`,
    matrixTitle: lbl => `${lbl} · Ma trận từng trận`,
    matrixMeta: (h, m) => `${h} đúng (xanh) · ${m} sai (tím đậm)`,
    matrixMetaUp: (ph, pa, pd) => `Dự đoán: ${ph} Chủ nhà · ${pa} Khách · ${pd} Hòa`,
    upcomingBadge: 'CHƯA ĐÁ',
    naNoOdds: 'Chưa có kèo',
    upcomingOutcome: d => `Lịch đá (${d})`,
    mwProbCol: 'Độ tự tin',
    lblH: 'CHỦ NHÀ (H)',
    lblD: 'HÒA (D)',
    lblA: 'KHÁCH (A)',
    fig01bc: 'Bấm vào bất kỳ ô vuông nào phía trên để soi trận đó. Ba cột màu thể hiện xác suất dự đoán H / D / A.',
    fig02a: 'FIG. 02A · Dự đoán Trận đấu (Chọn trận — Tự động nạp đặc trưng trước trận)',
    btnRandom: 'Trận ngẫu nhiên',
    btnReveal: 'Hiện tỷ số thật',
    btnHide: 'Ẩn tỷ số thật',
    btnPrev: '← Trước',
    btnNext: 'Sau →',
    roleHome: 'Chủ nhà',
    roleAway: 'Đội khách',
    preElo: v => `Elo trước trận: ${v}`,
    outPredLbl: 'Mô hình đang chọn dự đoán',
    outMktLbl: 'Kèo mở Bet365 nghiêng về',
    outActLbl: 'Kết quả thực tế',
    hiddenScore: 'Đang ẩn (Bấm Hiện tỷ số)',
    hitWord: 'ĐÚNG',
    missWord: 'SAI',
    ctxHead: 'CHỈ SỐ TRƯỚC GIỜ BÓNG LĂN TỰ TÍNH KHÔNG RÒ RỈ',
    ctxLabels: [
      'Hiệu số Elo (H-A)', 'Phong độ 5 trận (H / A)', 'Hiệu số bàn 15 trận', 'Sút trúng đích ròng 15T',
      'Chênh ngày nghỉ', 'Bet365 P(Chủ nhà)', 'Bet365 P(Hòa)', 'Bet365 P(Khách)'
    ],
    crossHead: 'ĐỐI CHIẾU CÙNG LÚC 7 MÔ HÌNH TRÊN TRẬN NÀY',
    thModel: 'Mô hình',
    thPred: 'Dự đoán',
    thStatus: 'Kết quả',
    mwTitle: w => `FIG. 02B · Mô phỏng trọn Vòng ${w}`,
    mwScore: (h, n) => `Đúng: ${h} / ${n}`,
    mwCount: n => `${n} trận đấu`,
    mwDesc: 'Toàn bộ 10 trận trong vòng đang chọn. Bấm vào 1 dòng để nạp Elo, phong độ và xác suất vào bảng dự đoán.',
    thFixture: 'Cặp đấu',
    thActual: 'Thực tế',
    thHit: 'Đúng?',
    outcomes: { H: 'Chủ nhà thắng (H)', D: 'Hòa (D)', A: 'Khách thắng (A)' },
    modelLabels: {
      baseline: 'Baseline (Luôn đoán H)',
      v1: 'V1 · Random Forest',
      v2: 'V2 · Random Forest',
      v3a: 'V3A · Logistic Reg',
      v3b: 'V3B · Random Forest',
      v3b_lr: 'V3B · Logistic Reg',
      market: 'Kèo mở Bet365'
    },
    tabPrefixes: {
      baseline: 'Baseline',
      v1: 'V1 · RF',
      v2: 'V2 · RF',
      v3a: 'V3A · LR',
      v3b: 'V3B · RF',
      v3b_lr: 'V3B · LR',
      market: 'Bet365'
    },
    ttScoreHidden: 'Đang ẩn tỷ số (Bấm Hiện tỷ số để xem)'
  }
};

function t() { return I18N[activeLang]; }

function easeOutCubic(x) { return 1 - Math.pow(1 - x, 3); }

function animateHeroNumbers(targetNum, targetAcc, badgeTextOverride = null) {
  if (animState.rafCount) cancelAnimationFrame(animState.rafCount);
  const startHits = animState.hits;
  const startAcc = animState.acc;
  const numEl = document.getElementById('center-giant-num');
  const pctEl = document.getElementById('center-pct-tag');
  const dur = 520;
  const t0 = performance.now();

  function frame(now) {
    const p = Math.min(1, (now - t0) / dur);
    const e = easeOutCubic(p);
    const curH = Math.round(startHits + (targetNum - startHits) * e);
    numEl.textContent = curH;
    if (badgeTextOverride) {
      pctEl.textContent = badgeTextOverride;
    } else {
      const curA = startAcc + (targetAcc - startAcc) * e;
      pctEl.textContent = `${curA.toFixed(2)}% ${t().accTag}`;
    }
    if (p < 1) {
      animState.rafCount = requestAnimationFrame(frame);
    } else {
      animState.hits = targetNum;
      animState.acc = targetAcc;
    }
  }
  animState.rafCount = requestAnimationFrame(frame);
}

function animateProbNumbers(targetProbs) {
  if (animState.rafProb) cancelAnimationFrame(animState.rafProb);
  const start = { ...animState.probs };
  const dur = 420;
  const t0 = performance.now();

  function frame(now) {
    const p = Math.min(1, (now - t0) / dur);
    const e = easeOutCubic(p);
    ['H', 'D', 'A'].forEach(c => {
      const val = start[c] + (targetProbs[c] - start[c]) * e;
      document.getElementById('pct-' + c).textContent = `${Math.round(val * 100)}%`;
      document.getElementById('lbl-' + c).textContent = val.toFixed(2);
    });
    if (p < 1) {
      animState.rafProb = requestAnimationFrame(frame);
    } else {
      animState.probs = { ...targetProbs };
    }
  }
  animState.rafProb = requestAnimationFrame(frame);
}

// Populate filter dropdowns
const clubSel = document.getElementById('club-filter');
const mwFilterSel = document.getElementById('mw-filter');
const pickMwSel = document.getElementById('pick-mw');

function rebuildStaticDropdowns() {
  const s = curSeason();
  const minW = s.minMw || 1;
  const clubs = Array.from(new Set(s.matches.flatMap(m => [m.home, m.away]))).sort();
  const prevClub = clubs.includes(clubSel.value) ? clubSel.value : 'ALL';
  const prevMw = (Number(mwFilterSel.value) >= minW && Number(mwFilterSel.value) <= s.maxMw) ? mwFilterSel.value : 'ALL';

  clubSel.innerHTML = `<option value="ALL">${t().allClubs(s.total)}</option>`;
  clubs.forEach(c => {
    const opt = document.createElement('option');
    opt.value = c;
    opt.textContent = c;
    clubSel.appendChild(opt);
  });
  clubSel.value = prevClub;
  filterClub = prevClub;

  mwFilterSel.innerHTML = s.isUpcoming
    ? `<option value="ALL">${t().mwSingle(minW)}</option>`
    : `<option value="ALL">${t().allMWs(s.maxMw)}</option>`;
  pickMwSel.innerHTML = '';
  for (let w = minW; w <= s.maxMw; w++) {
    const o1 = document.createElement('option');
    o1.value = String(w);
    o1.textContent = t().mwLong(w);
    mwFilterSel.appendChild(o1);

    const o2 = document.createElement('option');
    o2.value = String(w);
    o2.textContent = t().mwShort(w);
    pickMwSel.appendChild(o2);
  }
  mwFilterSel.value = prevMw;
  filterMW = prevMw;
}

function applyStaticI18n() {
  const tr = t();
  const s = curSeason();
  if (s.isUpcoming && ['v3b', 'v3b_lr', 'market'].includes(activeModel)) {
    activeModel = 'v2';
  }
  document.documentElement.lang = activeLang;
  document.getElementById('source-link').textContent = activeLang === 'vi' ? 'Mã nguồn và dữ liệu' : 'Code & data';
  document.getElementById('txt-eyebrow').textContent = tr.eyebrow;
  document.getElementById('txt-title').textContent = tr.title;
  document.getElementById('txt-splits').textContent = tr.splits(activeSeason);
  document.getElementById('txt-fig01a').textContent = tr.fig01a(s.isUpcoming);
  document.getElementById('txt-source').textContent = tr.source(activeSeason);
  document.getElementById('txt-lbl-h').textContent = tr.lblH;
  document.getElementById('txt-lbl-d').textContent = tr.lblD;
  document.getElementById('txt-lbl-a').textContent = tr.lblA;
  document.getElementById('txt-fig01bc').textContent = tr.fig01bc;
  document.getElementById('txt-fig02a').textContent = tr.fig02a;
  document.getElementById('btn-random').textContent = tr.btnRandom;
  document.getElementById('btn-prev').textContent = tr.btnPrev;
  document.getElementById('btn-next').textContent = tr.btnNext;
  document.getElementById('txt-role-home').textContent = tr.roleHome;
  document.getElementById('txt-role-away').textContent = tr.roleAway;
  document.getElementById('txt-out-pred-lbl').textContent = tr.outPredLbl;
  document.getElementById('txt-out-mkt-lbl').textContent = tr.outMktLbl;
  document.getElementById('txt-out-act-lbl').textContent = tr.outActLbl;
  document.getElementById('txt-ctx-head').textContent = tr.ctxHead;
  document.getElementById('txt-cross-head').textContent = tr.crossHead;
  document.getElementById('th-model').textContent = tr.thModel;
  document.getElementById('th-pred').textContent = tr.thPred;
  document.getElementById('th-status').textContent = tr.thStatus;
  document.getElementById('txt-mw-desc').textContent = tr.mwDesc;
  document.getElementById('th-fixture').textContent = tr.thFixture;
  document.getElementById('th-mw-pred').textContent = tr.thPred;
  document.getElementById('th-mw-act').textContent = s.isUpcoming ? tr.mwProbCol : tr.thActual;
  document.getElementById('th-mw-hit').textContent = s.isUpcoming ? tr.thStatus : tr.thHit;

  document.querySelectorAll('#season-tabs .seg-btn').forEach(btn => {
    const sn = btn.getAttribute('data-season');
    btn.textContent = tr.seasonTabs[sn];
  });

  document.querySelectorAll('#model-tabs .seg-btn').forEach(btn => {
    const m = btn.getAttribute('data-model');
    const info = s.summary[m];
    const isUnavail = Boolean(info && info.unavailable);
    btn.disabled = isUnavail;
    btn.classList.toggle('active', m === activeModel);
    if (isUnavail) {
      btn.textContent = `${tr.tabPrefixes[m]} (—)`;
    } else if (info.accuracy == null) {
      btn.textContent = tr.tabPrefixes[m];
    } else {
      const acc = info.accuracy.toFixed(1);
      const accDisp = activeLang === 'vi' ? acc.replace('.', ',') : acc;
      btn.textContent = `${tr.tabPrefixes[m]} (${accDisp}%)`;
    }
  });
  rebuildStaticDropdowns();
}

function getFilteredMatches() {
  return curSeason().matches.filter(m => {
    const okClub = filterClub === 'ALL' || m.home === filterClub || m.away === filterClub;
    const okMW = filterMW === 'ALL' || m.mw === Number(filterMW);
    return okClub && okMW;
  });
}

function tagHtml(code) {
  const cls = code === 'H' ? 'tag-h' : code === 'D' ? 'tag-d' : 'tag-a';
  return `<span class="tag ${cls}">${code}</span>`;
}

function renderHero(withCascade = true) {
  const tr = t();
  const s = curSeason();
  const isUp = Boolean(s.isUpcoming);
  const list = getFilteredMatches();
  const total = list.length;

  let hits = 0, hitH = 0, hitOther = 0;
  let predH = 0, predD = 0, predA = 0;
  list.forEach(m => {
    const p = m.pred[activeModel];
    if (isUp) {
      if (p === 'H') predH++;
      else if (p === 'D') predD++;
      else if (p === 'A') predA++;
    } else if (p === m.actual) {
      hits++;
      if (p === 'H') hitH++;
      else hitOther++;
    }
  });
  const misses = total - hits;
  const accNum = total ? (hits / total) * 100 : 0;
  const centerNum = isUp ? total : hits;
  const badgeOverride = isUp ? tr.upcomingTag(s.lastDate) : null;

  if (withCascade) {
    animateHeroNumbers(centerNum, accNum, badgeOverride);
  } else {
    animState.hits = centerNum;
    animState.acc = accNum;
    document.getElementById('center-giant-num').textContent = centerNum;
    document.getElementById('center-pct-tag').textContent = badgeOverride || `${accNum.toFixed(2)}% ${tr.accTag}`;
  }

  const modelLbl = tr.modelLabels[activeModel];
  document.getElementById('center-caption').innerHTML = tr.centerCap(total, modelLbl, activeSeason);

  // Waffle 10x10 with diagonal stagger animation
  const nSolid = total ? Math.round(((isUp ? predH : hitH) / total) * 100) : 0;
  const nHatch = total ? Math.round(((isUp ? predA : hitOther) / total) * 100) : 0;
  const waffle = document.getElementById('waffle-grid');
  waffle.innerHTML = '';
  for (let i = 0; i < 100; i++) {
    const cell = document.createElement('div');
    const r = Math.floor(i / 10), c = i % 10;
    const cls = i < nSolid ? 'solid-violet' : i < nSolid + nHatch ? 'hatch-violet' : 'missed';
    cell.className = `w-cell ${cls}${withCascade ? ' animate-pop' : ''}`;
    if (withCascade) cell.style.animationDelay = `${(r + c) * 14}ms`;
    waffle.appendChild(cell);
  }
  document.getElementById('waffle-n').textContent = `n = ${total}`;
  document.getElementById('waffle-legend').innerHTML = isUp
    ? `
      <span class="legend-item"><span class="swatch solid"></span>${tr.wPredH(predH)}</span>
      <span class="legend-item"><span class="swatch hatch"></span>${tr.wPredA(predA)}</span>
      <span class="legend-item"><span class="swatch"></span>${tr.wPredD(predD)}</span>
    `
    : `
      <span class="legend-item"><span class="swatch solid"></span>${tr.wHome(hitH)}</span>
      <span class="legend-item"><span class="swatch hatch"></span>${tr.wOther(hitOther)}</span>
      <span class="legend-item"><span class="swatch"></span>${tr.wMiss(misses)}</span>
    `;

  // Unit Matrix with cascade + floating tooltip
  document.getElementById('matrix-title').textContent = tr.matrixTitle(modelLbl);
  document.getElementById('matrix-meta').textContent = isUp
    ? tr.matrixMetaUp(predH, predA, predD)
    : tr.matrixMeta(hits, misses);
  const grid = document.getElementById('unit-grid');
  grid.innerHTML = '';
  list.forEach((m, idx) => {
    const sq = document.createElement('div');
    const p = m.pred[activeModel];
    const statusCls = isUp
      ? (p === 'H' ? 'pred-h' : p === 'A' ? 'pred-a' : 'pred-d')
      : (p === m.actual ? 'hit' : 'miss');
    sq.className = `u-sq ${statusCls}${m.id === selectedMatchId ? ' selected' : ''}${withCascade ? ' animate-in' : ''}`;
    if (withCascade) sq.style.animationDelay = `${Math.min(idx, 120) * 2.5}ms`;
    sq.dataset.mid = m.id;
    sq.onclick = () => selectMatchById(m.id);
    grid.appendChild(sq);
  });
}

function populateFixtureDropdown(mw) {
  const sel = document.getElementById('pick-match');
  const weekMatches = curSeason().matches.filter(m => m.mw === mw);
  sel.innerHTML = '';
  weekMatches.forEach(m => {
    const opt = document.createElement('option');
    opt.value = m.id;
    opt.textContent = `${m.home} vs ${m.away} (${m.date})`;
    sel.appendChild(opt);
  });
}

function triggerPop(el) {
  el.classList.remove('pop-anim');
  void el.offsetWidth;
  el.classList.add('pop-anim');
}

function renderSelectedMatch(animateBars = true) {
  const tr = t();
  const s = curSeason();
  const m = s.matches.find(x => x.id === selectedMatchId) || s.matches[0];
  pickMwSel.value = String(m.mw);
  populateFixtureDropdown(m.mw);
  document.getElementById('pick-match').value = String(m.id);

  // Prob bars (FIG. 01C)
  const pr = m.prob[activeModel];
  document.getElementById('prob-match-title').textContent = `${m.home} vs ${m.away}`;
  document.getElementById('prob-model-tag').textContent = tr.modelLabels[activeModel];
  ['H', 'D', 'A'].forEach(c => {
    const pct = Math.round(pr[c] * 100);
    const barH = Math.max(12, Math.min(100, pct));
    document.getElementById('bar-' + c).style.height = barH + '%';
  });
  if (animateBars) {
    animateProbNumbers(pr);
  } else {
    animState.probs = { ...pr };
    ['H', 'D', 'A'].forEach(c => {
      document.getElementById('pct-' + c).textContent = `${Math.round(pr[c] * 100)}%`;
      document.getElementById('lbl-' + c).textContent = pr[c].toFixed(2);
    });
  }

  // Banner
  const isUp = Boolean(s.isUpcoming);
  document.getElementById('m-home').textContent = m.home;
  document.getElementById('m-away').textContent = m.away;
  document.getElementById('m-helo').textContent = tr.preElo(m.ctx.h_elo);
  document.getElementById('m-aelo').textContent = tr.preElo(m.ctx.a_elo);
  document.getElementById('m-date').textContent = `${tr.mwShort(m.mw)} · ${m.date}`;
  const scoreEl = document.getElementById('m-score');
  scoreEl.textContent = isUp ? 'VS' : (revealActual ? `${m.hg} : ${m.ag}` : '? : ?');

  // Outcome strip
  const predCode = m.pred[activeModel];
  const mktCode = m.pred.market;
  document.getElementById('out-pred').innerHTML = `${tagHtml(predCode)} ${tr.outcomes[predCode]}`;
  document.getElementById('out-mkt').innerHTML = mktCode
    ? `${tagHtml(mktCode)} ${(m.prob.market[mktCode] * 100).toFixed(0)}%`
    : `<span style="color:var(--muted);">${tr.naNoOdds}</span>`;

  const actBox = document.getElementById('out-actual-box');
  const actEl = document.getElementById('out-actual');
  const revealBtn = document.getElementById('reveal-btn');
  actBox.className = 'out-box';
  if (isUp) {
    revealBtn.disabled = true;
    revealBtn.textContent = tr.upcomingBadge;
    actEl.innerHTML = `<span class="tag tag-d">${tr.upcomingBadge}</span> ${tr.upcomingOutcome(m.date)}`;
  } else {
    revealBtn.disabled = false;
    revealBtn.textContent = revealActual ? tr.btnHide : tr.btnReveal;
    if (revealActual) {
      const isHit = predCode === m.actual;
      actBox.classList.add(isHit ? 'win-hit' : 'win-miss');
      actEl.innerHTML = `${tagHtml(m.actual)} ${tr.outcomes[m.actual]} · <strong>${isHit ? tr.hitWord : tr.missWord}</strong>`;
    } else {
      actEl.textContent = tr.hiddenScore;
    }
  }

  // Pre-match context indicators
  const lbls = tr.ctxLabels;
  const ctxVals = [
    (m.ctx.elo_diff >= 0 ? '+' : '') + m.ctx.elo_diff,
    `${m.ctx.hp5 ?? '—'} / ${m.ctx.ap5 ?? '—'}`,
    m.ctx.gd15_diff ?? '—',
    m.ctx.sot_net15_diff ?? '—',
    m.ctx.rest_diff ?? '—',
    m.ctx.odd_pH != null ? (m.ctx.odd_pH * 100).toFixed(1) + '%' : '—',
    m.ctx.odd_pD != null ? (m.ctx.odd_pD * 100).toFixed(1) + '%' : '—',
    m.ctx.odd_pA != null ? (m.ctx.odd_pA * 100).toFixed(1) + '%' : '—'
  ];
  document.getElementById('ctx-grid').innerHTML = lbls.map((k, i) => `
  <div class="ctx-cell"><div class="ctx-k">${k}</div><div class="ctx-v">${ctxVals[i]}</div></div>
`).join('');

  // Cross-model consensus table
  document.getElementById('cross-model-tbody').innerHTML = MODEL_ORDER.map(key => {
    const mp = m.pred[key];
    const mpr = m.prob[key];
    if (!mp || !mpr) {
      return `
      <tr style="opacity:0.5;">
        <td>${tr.modelLabels[key]}</td>
        <td colspan="5" style="color:var(--muted); font-family:var(--mono); font-size:11px;">${tr.naNoOdds}</td>
      </tr>
    `;
    }
    const hit = mp === m.actual;
    const statusHtml = isUp
      ? `<span class="tag tag-d">${tr.upcomingBadge}</span>`
      : revealActual
        ? `<span class="tag ${hit ? 'tag-hit' : 'tag-miss'}">${hit ? tr.hitWord : tr.missWord}</span>`
        : '<span style="color:var(--muted);">—</span>';
    return `
    <tr class="${key === activeModel ? 'active-model-row' : ''}">
      <td>${tr.modelLabels[key]}</td>
      <td>${tagHtml(mp)}</td>
      <td>${(mpr.H * 100).toFixed(0)}%</td>
      <td>${(mpr.D * 100).toFixed(0)}%</td>
      <td>${(mpr.A * 100).toFixed(0)}%</td>
      <td>${statusHtml}</td>
    </tr>
  `;
  }).join('');

  // Matchweek simulator table (FIG. 02B)
  const weekList = curSeason().matches.filter(x => x.mw === m.mw);
  let wkHits = 0;
  weekList.forEach(x => { if (!isUp && x.pred[activeModel] === x.actual) wkHits++; });
  document.getElementById('mw-sim-title').textContent = tr.mwTitle(m.mw);
  document.getElementById('mw-sim-score').textContent = isUp
    ? tr.mwCount(weekList.length)
    : revealActual
      ? tr.mwScore(wkHits, weekList.length)
      : tr.mwCount(weekList.length);

  document.getElementById('mw-sim-tbody').innerHTML = weekList.map(x => {
    const xp = x.pred[activeModel];
    const xpr = x.prob[activeModel];
    const xHit = xp === x.actual;
    if (isUp) {
      return `
      <tr class="mw-row ${x.id === m.id ? 'selected-row' : ''}" onclick="selectMatchById(${x.id})">
        <td>${x.home} vs ${x.away}</td>
        <td>${tagHtml(xp)}</td>
        <td style="font-family:var(--mono);">${(xpr[xp] * 100).toFixed(0)}%</td>
        <td><span class="tag tag-d">${tr.upcomingBadge}</span></td>
      </tr>
    `;
    }
    return `
    <tr class="mw-row ${x.id === m.id ? 'selected-row' : ''}" onclick="selectMatchById(${x.id})">
      <td>${x.home} vs ${x.away}</td>
      <td>${tagHtml(xp)}</td>
      <td>${revealActual ? `${x.hg}-${x.ag} (${x.actual})` : '—'}</td>
      <td>${revealActual ? `<span class="tag ${xHit ? 'tag-hit' : 'tag-miss'}">${xHit ? tr.hitWord : tr.missWord}</span>` : '—'}</td>
    </tr>
  `;
  }).join('');
}

function selectMatchById(id) {
  selectedMatchId = id;
  renderHero(false);
  renderSelectedMatch(true);
  triggerPop(document.getElementById('m-score'));
}

function pickRandomMatch() {
  const list = getFilteredMatches();
  const pick = list[Math.floor(Math.random() * list.length)] || curSeason().matches[0];
  selectMatchById(pick.id);
}

function stepMatch(delta) {
  const list = curSeason().matches;
  const idx = list.findIndex(m => m.id === selectedMatchId);
  const next = (idx + delta + list.length) % list.length;
  selectMatchById(list[next].id);
}

function toggleReveal() {
  revealActual = !revealActual;
  renderSelectedMatch(false);
  triggerPop(document.getElementById('m-score'));
  triggerPop(document.getElementById('out-actual-box'));
}

// Unit Matrix Floating Tooltip
const sqTooltip = document.getElementById('sq-tooltip');
function moveSqTooltip(e) {
  if (sqTooltip.style.display !== 'block') return;
  const pad = 12;
  let x = e.clientX + pad, y = e.clientY + pad;
  const r = sqTooltip.getBoundingClientRect();
  if (x + r.width > window.innerWidth - 10) x = e.clientX - r.width - pad;
  if (y + r.height > window.innerHeight - 10) y = e.clientY - r.height - pad;
  sqTooltip.style.left = Math.max(8, x) + 'px';
  sqTooltip.style.top = Math.max(8, y) + 'px';
}
document.getElementById('unit-grid').addEventListener('mouseover', e => {
  const sq = e.target.closest('.u-sq');
  if (!sq) return;
  const m = curSeason().matches.find(x => x.id === Number(sq.dataset.mid));
  if (!m) return;
  const tr = t();
  const s = curSeason();
  const pred = m.pred[activeModel];
  const isHit = pred === m.actual;
  const statusSpan = s.isUpcoming
    ? `<span class="tt-hit">${tr.upcomingBadge}</span>`
    : `<span class="${isHit ? 'tt-hit' : 'tt-miss'}">${isHit ? tr.hitWord : tr.missWord}</span>`;
  const scoreLine = s.isUpcoming
    ? tr.upcomingOutcome(m.date)
    : (revealActual ? `${m.hg}–${m.ag} (${m.actual})` : tr.ttScoreHidden);
  sqTooltip.innerHTML = `
  <div class="tt-title">${m.home} vs ${m.away}</div>
  <div>${tr.mwShort(m.mw)} · ${m.date}</div>
  <div>${tr.thPred}: <strong>${pred}</strong> · ${statusSpan}</div>
  <div>${scoreLine}</div>
`;
  sqTooltip.style.display = 'block';
  moveSqTooltip(e);
});
document.getElementById('unit-grid').addEventListener('mousemove', moveSqTooltip);
document.getElementById('unit-grid').addEventListener('mouseout', e => {
  if (e.target.closest('.u-sq')) sqTooltip.style.display = 'none';
});

// Event wiring
document.getElementById('model-tabs').addEventListener('click', e => {
  const btn = e.target.closest('.seg-btn');
  if (!btn || btn.disabled) return;
  document.querySelectorAll('#model-tabs .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  activeModel = btn.getAttribute('data-model');
  renderHero(true);
  renderSelectedMatch(true);
});

document.getElementById('season-tabs').addEventListener('click', e => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  const nextSeason = btn.getAttribute('data-season');
  if (nextSeason === activeSeason) return;
  activeSeason = nextSeason;
  document.querySelectorAll('#season-tabs .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  filterClub = 'ALL';
  filterMW = 'ALL';
  clubSel.value = 'ALL';
  mwFilterSel.value = 'ALL';
  const matches = curSeason().matches;
  selectedMatchId = activeSeason === '2026-27' ? matches[matches.length - 1].id : matches[0].id;
  applyStaticI18n();
  renderHero(true);
  renderSelectedMatch(true);
});

document.getElementById('lang-tabs').addEventListener('click', e => {
  const btn = e.target.closest('.seg-btn');
  if (!btn) return;
  const newLang = btn.getAttribute('data-lang');
  if (newLang === activeLang) return;
  activeLang = newLang;
  document.querySelectorAll('#lang-tabs .seg-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  applyStaticI18n();
  renderHero(false);
  renderSelectedMatch(false);
});

clubSel.addEventListener('change', () => {
  filterClub = clubSel.value;
  const list = getFilteredMatches();
  if (list.length && !list.some(m => m.id === selectedMatchId)) selectedMatchId = list[0].id;
  renderHero(true);
  renderSelectedMatch(true);
});

mwFilterSel.addEventListener('change', () => {
  filterMW = mwFilterSel.value;
  const list = getFilteredMatches();
  if (list.length && !list.some(m => m.id === selectedMatchId)) selectedMatchId = list[0].id;
  renderHero(true);
  renderSelectedMatch(true);
});

pickMwSel.addEventListener('change', () => {
  const mw = Number(pickMwSel.value);
  const first = curSeason().matches.find(m => m.mw === mw);
  if (first) selectMatchById(first.id);
});

document.getElementById('pick-match').addEventListener('change', e => {
  selectMatchById(Number(e.target.value));
});

applyStaticI18n();
renderHero(true);
renderSelectedMatch(true);
