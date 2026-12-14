/* XO Mind — app controller */
(function () {
  'use strict';
  var AI = window.XOAI;
  var HUMAN = 1, BRAIN = 2;
  var STORE_KEY = 'xomind.v3';
  var VERSION = '2.9';
  var SPEEDS = [0.125, 0.5, 1, 3, 10, 60, 400, 2000, 8000];

  var S = { board: new Array(9).fill(0), turn: HUMAN, over: false, line: null, winner: 0, busy: false };
  var settings = { showThinking: true, startMode: 'human', trainPerGame: 40, trainAmount: 2000, speedIdx: 3, cores: 1, mode: 'perfect' };
  var DEVICE_CORES = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) ? Math.max(1, navigator.hardwareConcurrency | 0) : 1;
  var WORKERS_OK = (typeof Worker !== 'undefined') && (typeof location === 'undefined' || location.protocol !== 'file:');
  var stats = { games: 0, you: 0, brain: 0, draws: 0, history: [] };
  var savedBrain = null;
  var brain = null;
  var lastInsight = '';
  var $ = function (id) { return document.getElementById(id); };
  function fmt(n) { return (n || 0).toLocaleString('en-US'); }
  function pct(v) { return Math.round(v * 100) + '%'; }
  function buzz(ms) { try { if (navigator.vibrate) navigator.vibrate(ms); } catch (e) {} }

  /* ---------------- storage ---------------- */
  function load() {
    try {
      var raw = localStorage.getItem(STORE_KEY);
      if (!raw) return false;
      var o = JSON.parse(raw);
      if (o.settings) for (var k in o.settings) if (k in settings) settings[k] = o.settings[k];
      if (o.stats) stats = Object.assign(stats, o.stats);
      if (o.brain) savedBrain = o.brain;
      return true;
    } catch (e) { return false; }
  }
  function save() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify({ v: 3, settings: settings, stats: stats, brain: brain ? brain.toJSON() : null }));
    } catch (e) { /* storage full or blocked: the app still plays */ }
  }
  var BRAIN_OPTS = {
    alpha0: 0.5, alphaPow: 0.7, gamma: 0.98, depth: 1,
    hidden: 32, lr: 0.03, passes: 3, batch: 16, distillEvery: 3,
    epsStart: 0.3, epsDecay: 0.9, trainEps: 0.3
  };
  function newBrain() {
    var o = {};
    for (var k in BRAIN_OPTS) if (Object.prototype.hasOwnProperty.call(BRAIN_OPTS, k)) o[k] = BRAIN_OPTS[k];
    o.mode = settings.mode;
    return AI.create('brain', o);
  }
  function applyMode() {
    if (!brain) return;
    brain.mode = settings.mode === 'learn' ? 'learn' : 'perfect';
  }
  function bootBrain() {
    brain = newBrain();
    applyMode();
    if (savedBrain) { try { brain.load(savedBrain); } catch (e) { brain.reset(); } }
  }

  /* ---------------- board rendering ---------------- */
  var cells = [].slice.call(document.querySelectorAll('#board .cell'));
  var ICON_C = { win: '#35e0b0', loss: '#ffb347', draw: '#98a3c2' };
  function winIcon() {
    return '<svg viewBox="0 0 48 48" width="46" height="46" aria-hidden="true">' +
      '<circle cx="24" cy="24" r="21" fill="none" stroke="' + ICON_C.win + '" stroke-width="2" stroke-opacity=".45"/>' +
      '<path d="M14 25.5 L21 32.5 L34 17.5" fill="none" stroke="' + ICON_C.win + '" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round"/></svg>';
  }
  function lossIcon() {
    return '<svg viewBox="0 0 48 48" width="46" height="46" aria-hidden="true">' +
      '<circle cx="24" cy="24" r="21" fill="none" stroke="' + ICON_C.loss + '" stroke-width="2" stroke-opacity=".45"/>' +
      '<circle cx="24" cy="24" r="9.5" fill="none" stroke="' + ICON_C.loss + '" stroke-width="4.4"/></svg>';
  }
  function drawIcon() {
    return '<svg viewBox="0 0 64 48" width="62" height="46" aria-hidden="true">' +
      '<path d="M10 14 L22 34 M22 14 L10 34" fill="none" stroke="' + ICON_C.win + '" stroke-width="4" stroke-linecap="round"/>' +
      '<circle cx="44" cy="24" r="10" fill="none" stroke="' + ICON_C.loss + '" stroke-width="4"/>' +
      '<path d="M6 24 H58" stroke="' + ICON_C.draw + '" stroke-width="1.6" stroke-dasharray="3 4" stroke-opacity=".5"/></svg>';
  }

  function xSVG() { return '<svg viewBox="0 0 100 100"><path d="M22 22 L78 78"/><path d="M78 22 L22 78"/></svg>'; }
  function oSVG() { return '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="27"/></svg>'; }

  function renderBoard(opts) {
    opts = opts || {};
    var ex = null;
    if (settings.showThinking && !S.over && S.turn === BRAIN) ex = brain.explain(S.board, BRAIN);
    for (var i = 0; i < 9; i++) {
      var c = cells[i], v = S.board[i];
      c.className = 'cell' + (v === HUMAN ? ' filled x' : v === BRAIN ? ' filled o' : '');
      if (S.over && S.line && S.line.indexOf(i) >= 0) c.className += ' win';
      c.innerHTML = v === HUMAN ? xSVG() : v === BRAIN ? oSVG() : '';
      if (ex && v === 0) {
        var best = -1;
        for (var j = 0; j < ex.moves.length; j++) if (ex.values[ex.moves[j]] > best) best = ex.values[ex.moves[j]];
        var isBest = ex.best.indexOf(i) >= 0;
        var badge = document.createElement('span');
        badge.className = 'conf' + (isBest ? ' best' : '');
        badge.textContent = pct(ex.probs[i]);
        c.appendChild(badge);
      }
    }
    if (opts.ghost >= 0 && cells[opts.ghost]) {
      cells[opts.ghost].classList.add('ghost');
      setTimeout(function () { cells[opts.ghost].classList.remove('ghost'); }, 320);
    }
  }

  function info() { return brain.info(); }

  function renderPanels() {
    var n = info();
    $('cGames').textContent = fmt(stats.games);
    $('cYou').textContent = fmt(stats.you);
    $('cBrain').textContent = fmt(stats.brain);
    $('cDraw').textContent = fmt(stats.draws);

    $('bcKind').textContent = 'جدول + شبكة';
    $('bcMain').textContent = fmt(n.positions);
    $('bcMainLabel').textContent = 'موقف متعلّم';
    $('bcSelf').textContent = fmt(n.selfPlayGames);
    $('bcEps').textContent = pct(n.eps);
    $('epsBar').style.width = Math.max(4, Math.round(n.eps * 100)) + '%';

    var pill = 'لسه مبيعرفش حاجة';
    if ((n.positions || 0) > 0) {
      if (stats.games === 0) pill = 'بدأ يتعلم';
      else if (stats.you > stats.brain) pill = 'بيتعلم منك';
      else if (stats.brain > stats.you) pill = 'بقى بيلعب كويس';
      else pill = 'بيتعادل معاك';
    }
    $('learnPill').textContent = pill;
    $('insight').textContent = lastInsight || 'أول مباراة: هيلعب على غير هدى، وبعدها يبدأ يتعلم.';
  }

  function setStatus(txt, thinking) {
    var el = $('statusText');
    el.textContent = txt;
    el.className = 'status' + (thinking ? ' thinking' : '');
  }

  /* ---------------- game flow ---------------- */
  function startGame(silent) {
    S.board = new Array(9).fill(0);
    S.over = false; S.line = null; S.winner = 0; S.busy = false;
    var first = HUMAN;
    if (settings.startMode === 'brain') first = BRAIN;
    else if (settings.startMode === 'alt') first = (stats.games % 2 === 1) ? BRAIN : HUMAN;
    S.turn = first;
    $('resultCard').hidden = true;
    brain.beginEpisode();
    renderBoard();
    renderPanels();
    if (S.turn === BRAIN) {
      setStatus('بيفكر', true);
      S.busy = true;
      renderBoard();
      setTimeout(brainMove, 520);
    } else {
      setStatus('دورك — العب X', false);
    }
  }

  function humanMove(i) {
    if (S.over || S.busy || S.turn !== HUMAN || S.board[i]) return;
    buzz(8);
    brain.record(S.board, HUMAN, i);
    S.board[i] = HUMAN;
    var w = AI.winner(S.board);
    if (w || AI.isFull(S.board)) return finish(w);
    S.turn = BRAIN; S.busy = true;
    setStatus('بيفكر', true);
    renderBoard();
    setTimeout(brainMove, 420 + Math.random() * 260);
  }

  function brainMove() {
    if (S.over) return;
    var d = brain.pick(S.board, BRAIN, false);
    if (d.action < 0) return finish(null);
    brain.record(S.board, BRAIN, d.action);
    S.board[d.action] = BRAIN;
    var w = AI.winner(S.board);
    if (w || AI.isFull(S.board)) return finish(w);
    S.turn = HUMAN; S.busy = false;
    setStatus('دورك — العب X', false);
    renderBoard({ ghost: d.action });
    renderPanels();
  }

  function finish(w) {
    S.over = true; S.busy = false;
    S.winner = w ? w.player : 0;
    S.line = w ? w.line : null;
    var before = info().positions || 0;
    brain.finishEpisode(S.winner);
    var after = info().positions || 0;

    stats.games++;
    if (S.winner === HUMAN) stats.you++;
    else if (S.winner === BRAIN) stats.brain++;
    else stats.draws++;
    stats.history.push(S.winner === HUMAN ? 'w' : S.winner === BRAIN ? 'l' : 'd');
    if (stats.history.length > 60) stats.history.shift();

    var bits = ['اتعلم ' + fmt(Math.max(after - before, 0)) + ' موقف جديد من المباراة دي'];
    if (S.winner === BRAIN) bits.push('وكسب، فتقييمه للحركات اللي لعبها طلع.');
    else if (S.winner === HUMAN) bits.push('وخسر، فتقييمه للحركات اللي لعبها نزل.');
    else bits.push('وتعادل.');
    lastInsight = bits.join(' ');

    setStatus(S.winner === HUMAN ? 'كسبت' : S.winner === BRAIN ? 'الذكاء كسب' : 'تعادل', false);
    renderBoard();
    renderPanels();
    save();
    renderStats();
    showResult();

    var train = settings.trainPerGame;
    if (train > 0) {
      lastInsight += ' وبعدها بيدرّب نفسه ' + fmt(train) + ' مباراة.';
      renderPanels();
      setTimeout(function () { brain.trainSelfPlay(train); save(); renderPanels(); renderStats(); }, 900);
    }
  }

  function showResult() {
    var won = S.winner === HUMAN, lost = S.winner === BRAIN;
    $('resEmoji').innerHTML = won ? winIcon() : lost ? lossIcon() : drawIcon();
    $('resTitle').textContent = won ? 'كسبت!' : lost ? 'الذكاء كسب' : 'تعادل';
    $('resSub').textContent = won ? 'خد بالك: بقى بيعرف مواقف أكتر دلوقتي.'
      : lost ? 'اتعلم من الغلطة دي، المرة الجاية هيكون أصعب.' : 'مباراة نضيفة من الطرفين.';
    var n = info();
    $('resStats').innerHTML =
      '<div><b>' + fmt(n.positions) + '</b>موقف</div>' +
      '<div><b>' + fmt(n.selfPlayGames) + '</b>مباراة لوحده</div>' +
      '<div><b>' + fmt(stats.games) + '</b>مباراة معاك</div>';
    var card = $('resultCard');
    card.hidden = false;
    try { card.scrollIntoView({ block: 'center', behavior: 'auto' }); } catch (e) { card.scrollIntoView(); }
  }

  /* ---------------- stats screen ---------------- */
  function renderStats() {
    var n = info();
    var strip = $('resultStrip');
    strip.innerHTML = '';
    var hist = stats.history.slice(-20);
    hist.forEach(function (r) {
      var el = document.createElement('i');
      el.className = r;
      el.textContent = r === 'w' ? 'أ' : r === 'l' ? 'ذ' : '=';
      strip.appendChild(el);
    });
    $('stripHint').textContent = stats.games === 0 ? 'لسه مفيش مباراة بينك وبينه. المباريات اللي بيلعبها لوحده متحسوبة تحت في «تقييمه للمواقف».'
      : 'آخر ' + hist.length + ' مباراة (أ = أنت كسبت، ذ = الذكاء كسب، = = تعادل).';

    $('stPositions').textContent = fmt(n.positions);
    $('stPositionsLabel').textContent = 'موقف متعلّم';
    $('stUpdates').textContent = fmt(n.updates);
    $('stUpdatesLabel').textContent = 'تعديل على تقييمه';
    $('stSelf').textContent = fmt(n.selfPlayGames);

    var val = brain.value(S.board, S.turn === HUMAN ? HUMAN : BRAIN);
    $('stValue').textContent = Math.abs(val) < 0.005 ? '0.00' : (val > 0 ? '+' : '') + val.toFixed(2);
    $('valNeedle').style.left = 'calc(' + ((val + 1) / 2 * 100).toFixed(1) + '% - 1.5px)';

    renderMinis(); renderNet();
  }

  function renderMinis() {
    var arr = [];
    for (var q0 = 0; q0 < brain.seenN; q0++) {
      var cc = brain.seen[q0];
      arr.push({ c: cc, v: brain.tbl[cc] });
    }
    arr.sort(function (a, b) { return Math.abs(b.v) - Math.abs(a.v); });
    var top = [], bestWin = arr.filter(function (x) { return x.v > 0.05; })[0];
    var bestLoss = arr.filter(function (x) { return x.v < -0.05; })[0];
    if (bestWin) top.push(bestWin);
    if (bestLoss) top.push(bestLoss);
    for (var q = 0; q < arr.length && top.length < 3; q++) if (top.indexOf(arr[q]) < 0) top.push(arr[q]);
    var box = $('minis');
    box.innerHTML = '';
    if (!top.length) { box.innerHTML = '<p class="hint" style="grid-column:1/-1">لسه متعلمش أي موقف. العب مباراة أو درّبه.</p>'; return; }
    top.forEach(function (t) {
      var d = document.createElement('div');
      d.className = 'mini';
      var g = '<div class="grid">';
      var bd = AI.boardFromCode(t.c);
      for (var i = 0; i < 9; i++) {
        var ch = bd[i];
        g += '<i class="' + (ch === 1 ? 'x' : ch === 2 ? 'o' : '') + '">' + (ch === 1 ? 'X' : ch === 2 ? 'O' : '') + '</i>';
      }
      d.innerHTML = g + '</div><b>' + (t.v >= 0 ? '+' : '') + t.v.toFixed(2) + '</b>';
      box.appendChild(d);
    });
  }

  function renderNet() {
    var H = brain.hidden, f = brain.forward(S.board, S.turn === HUMAN ? HUMAN : BRAIN);
    var W = 320, HT = 190, inX = 24, hidX = 165, outX = 300;
    var inYs = [], hidYs = [];
    for (var i = 0; i < 9; i++) inYs.push(14 + i * (HT - 26) / 8);
    for (var k = 0; k < H; k++) hidYs.push(10 + k * (HT - 20) / (H - 1));
    var svg = '<svg class="net" viewBox="0 0 ' + W + ' ' + HT + '" preserveAspectRatio="xMidYMid meet">';
    for (var a = 0; a < 9; a++) {
      for (var b = 0; b < H; b++) {
        var w = brain.w1[a * H + b], mag = Math.min(1, Math.abs(w) * 2.2);
        if (mag < 0.06) continue;
        svg += '<line x1="' + inX + '" y1="' + inYs[a].toFixed(1) + '" x2="' + hidX + '" y2="' + hidYs[b].toFixed(1) +
          '" stroke="' + (w > 0 ? '#4ea8ff' : '#ff6b6b') + '" stroke-width="' + (0.3 + mag * 0.9).toFixed(2) +
          '" stroke-opacity="' + (0.05 + mag * 0.35).toFixed(2) + '"/>';
      }
    }
    for (var b2 = 0; b2 < H; b2++) {
      var w2 = brain.w2[b2], m2 = Math.min(1, Math.abs(w2) * 2.2);
      if (m2 < 0.06) continue;
      svg += '<line x1="' + hidX + '" y1="' + hidYs[b2].toFixed(1) + '" x2="' + outX + '" y2="' + (HT / 2) +
        '" stroke="' + (w2 > 0 ? '#4ea8ff' : '#ff6b6b') + '" stroke-width="' + (0.3 + m2).toFixed(2) +
        '" stroke-opacity="' + (0.06 + m2 * 0.4).toFixed(2) + '"/>';
    }
    for (var c = 0; c < 9; c++) {
      var val = f.e[c];
      svg += '<circle cx="' + inX + '" cy="' + inYs[c].toFixed(1) + '" r="3.4" fill="' +
        (val > 0 ? '#35e0b0' : val < 0 ? '#ffb347' : 'rgba(255,255,255,.16)') + '"/>';
    }
    for (var d2 = 0; d2 < H; d2++) {
      var hv = f.h[d2];
      svg += '<circle cx="' + hidX + '" cy="' + hidYs[d2].toFixed(1) + '" r="3.2" fill="' + (hv >= 0 ? '#35e0b0' : '#ffb347') +
        '" fill-opacity="' + (0.25 + Math.abs(hv) * 0.75).toFixed(2) + '"/>';
    }
    svg += '<circle cx="' + outX + '" cy="' + (HT / 2) + '" r="9" fill="none" stroke="#eef2ff" stroke-width="1.4" stroke-opacity=".6"/>';
    svg += '<circle cx="' + outX + '" cy="' + (HT / 2) + '" r="' + (3 + Math.abs(f.out) * 6).toFixed(1) + '" fill="' + (f.out >= 0 ? '#35e0b0' : '#ff6b6b') + '"/></svg>';
    $('net').innerHTML = svg;
    $('nnShape').textContent = '9 مدخلات ← ' + H + ' خلية مخفية ← 1 مخرج، ' + fmt(9 * H + H + H + 1) + ' وزن';
    var exact = brain.value(S.board, S.turn === HUMAN ? HUMAN : BRAIN);
    $('nnOut').textContent = (f.out >= 0 ? '+' : '') + f.out.toFixed(2);
    $('stExact').textContent = Math.abs(exact) < 0.005 ? '0.00' : (exact > 0 ? '+' : '') + exact.toFixed(2);
    $('nnLoss').textContent = (brain.lossEMA || 0).toFixed(3);
  }

  /* ---------------- training screen ---------------- */
  var T = { running: false, paused: false, total: 0, done: 0, t0: 0, lastTs: 0, carry: 0, rate: 0,
    tally: { x: 0, o: 0, d: 0 }, replay: null, acc: 0, samples: [] };
  var tCells = [].slice.call(document.querySelectorAll('#trainBoard .cell'));

  function speedLabel(i) {
    var v = SPEEDS[i];
    if (v === 0.125) return 'مباراة كل ٨ ثواني';
    if (v === 0.5) return 'مباراة كل ثانيتين';
    return v + ' مباراة/ث';
  }

  function renderTrainBoard(b) {
    for (var i = 0; i < 9; i++) {
      var c = tCells[i], v = b[i];
      c.className = 'cell' + (v === HUMAN ? ' filled x' : v === BRAIN ? ' filled o' : '');
      c.innerHTML = v === HUMAN ? xSVG() : v === BRAIN ? oSVG() : '';
    }
  }

  function updateTrainUI() {
    var n = info();
    $('tGames').textContent = fmt(T.done);
    $('tRate').textContent = fmt(Math.round(T.rate));
    $('tX').textContent = fmt(T.tally.x);
    $('tO').textContent = fmt(T.tally.o);
    $('tD').textContent = fmt(T.tally.d);
    $('tLoss').textContent = (brain.lossEMA || 0).toFixed(2);
    var p = T.total ? Math.min(100, T.done / T.total * 100) : 0;
    $('tBar').style.width = p.toFixed(1) + '%';
    var left = Math.max(0, T.total - T.done);
    var eta = T.rate > 0 ? Math.round(left / T.rate) : 0;
    $('tProgressText').textContent = T.running || T.paused
      ? fmt(T.done) + ' من ' + fmt(T.total) + ' مباراة' + (T.paused ? ' — متوقف مؤقت' : (eta ? ' — باقي ~' + eta + ' ثانية' : ''))
      : (T.done ? 'خلص: ' + fmt(T.done) + ' مباراة.' : 'اختار عدد المباريات واضغط ابدأ.');
  }

  function trainFrame(ts) {
    if (!T.running || T.paused) return;
    if (!T.lastTs) T.lastTs = ts;
    var dt = Math.min(0.2, (ts - T.lastTs) / 1000) || 0.016;
    T.lastTs = ts;
    var gps = SPEEDS[settings.speedIdx];
    var want = T.carry + gps * dt;
    var n = Math.floor(want);
    T.carry = want - n;
    if (n === 0 && gps < 1 && Math.random() < want) n = 1;

    var budget = performance.now() + 14;
    var played = 0;
    while (T.mode === 'single' && played < n && T.done < T.total && performance.now() < budget) {
      var g = brain.selfPlayGame();
      T.done++; played++;
      if (g.result === HUMAN) T.tally.x++; else if (g.result === BRAIN) T.tally.o++; else T.tally.d++;
      if (!T.replay || gps >= 60) {
        var fin = new Array(9).fill(0);
        if (gps >= 60) for (var q = 0; q < g.moves.length; q++) fin[g.moves[q].a] = g.moves[q].p;
        T.replay = { moves: g.moves, idx: gps >= 60 ? g.moves.length : 0, board: fin };
      }
      else T.replay = { moves: g.moves, idx: 0, board: new Array(9).fill(0) };
    }

    if (T.replay) {
      var mps = Math.min(45, Math.max(0.9, gps * 9));
      T.acc += mps * dt;
      var steps = Math.floor(T.acc);
      if (steps > 0) {
        T.acc -= steps;
        for (var i = 0; i < steps && T.replay.idx < T.replay.moves.length; i++) {
          var m = T.replay.moves[T.replay.idx++];
          T.replay.board[m.a] = m.p;
        }
      }
      renderTrainBoard(T.replay.board);
    }

    var now = performance.now();
    T.samples.push({ t: now, d: T.done });
    while (T.samples.length > 2 && now - T.samples[0].t > 1200) T.samples.shift();
    var s0 = T.samples[0];
    T.rate = (now - s0.t) > 200 ? (T.done - s0.d) / ((now - s0.t) / 1000) : 0;

    updateTrainUI();
    if (T.done >= T.total) return finishTraining();
    T.timer = setTimeout(function () { trainFrame(performance.now()); }, 16);
  }

  function startWorkers() {
    var n = Math.max(1, Math.min(settings.cores, DEVICE_CORES));
    var base = Math.floor(T.total / n), rem = T.total % n;
    var snap = brain.exportSparse();
    T.wDone = []; T.tables = []; T.pending = 0; T.workers = [];
    for (var i = 0; i < n; i++) {
      var games = base + (i < rem ? 1 : 0);
      if (games <= 0) continue;
      var idx = T.pending++;
      T.wDone.push(0);
      var w = new Worker('worker.js');
      T.workers.push(w);
      w.onmessage = (function (slot) {
        return function (ev) {
          var d = ev.data;
          if (d.cmd === 'progress') {
            T.wDone[slot] = d.done;
            var sum = 0;
            for (var k = 0; k < T.wDone.length; k++) sum += T.wDone[k];
            T.done = Math.min(T.total, sum);
            if (d.game) {
              T.replay = { moves: d.game.moves, idx: 0, board: new Array(9).fill(0) };
              if (d.game.result === HUMAN) T.tally.x++; else if (d.game.result === BRAIN) T.tally.o++; else T.tally.d++;
            }
          } else if (d.cmd === 'done') {
            T.tables[slot] = d.table;
            T.pending--;
            if (T.pending <= 0) {
              brain.mergeSparse(T.tables);
              brain.selfPlayGames += T.done;
              brain.episodes += T.done;
              finishTraining();
            }
          }
        };
      })(idx);
      w.postMessage({ cmd: 'train', games: games, opts: BRAIN_OPTS, table: snap });
    }
    if (!T.pending) finishTraining();
  }

  function stopWorkers() {
    if (!T.workers) return;
    for (var i = 0; i < T.workers.length; i++) { try { T.workers[i].terminate(); } catch (e) { } }
    T.workers = [];
    T.pending = 0;
  }

  function startTraining() {
    T.mode = (settings.cores > 1 && WORKERS_OK) ? 'parallel' : 'single';
    T.total = settings.trainAmount;
    T.done = 0; T.tally = { x: 0, o: 0, d: 0 }; T.rate = 0; T.carry = 0;
    T.samples = []; T.lastTs = 0; T.replay = null; T.acc = 0;
    T.running = true; T.paused = false;
    $('tStart').hidden = true; $('tPause').hidden = false; $('tStop').hidden = false;
    $('tPause').textContent = 'إيقاف مؤقت';
    renderTrainBoard(new Array(9).fill(0));
    updateTrainUI();
    if (T.timer) clearTimeout(T.timer);
    if (T.mode === 'parallel') startWorkers();
    T.timer = setTimeout(function () { trainFrame(performance.now()); }, 16);
  }

  function finishTraining() {
    stopWorkers();
    T.running = false; T.paused = false;
    $('tStart').hidden = false; $('tPause').hidden = true; $('tStop').hidden = true;
    $('tStart').textContent = 'درّب كمان';
    T.rate = 0;
    updateTrainUI();
    save(); renderPanels(); renderStats();
    $('tProgressText').textContent = 'خلص: ' + fmt(T.done) + ' مباراة. روح لـ«اللي اتعلمه» وشوف الفرق.';
  }

  function pauseTraining() {
    if (!T.running) return;
    if (T.timer) { clearTimeout(T.timer); T.timer = null; }
    T.paused = !T.paused;
    $('tPause').textContent = T.paused ? 'كمّل' : 'إيقاف مؤقت';
    if (!T.paused) { T.lastTs = 0; T.timer = setTimeout(function () { trainFrame(performance.now()); }, 16); }
    updateTrainUI();
    save();
  }

  function stopTraining() {
    if (T.timer) { clearTimeout(T.timer); T.timer = null; }
    T.running = false; T.paused = false;
    $('tStart').hidden = false; $('tPause').hidden = true; $('tStop').hidden = true;
    $('tStart').textContent = 'ابدأ التدريب';
    updateTrainUI();
    save(); renderPanels(); renderStats();
  }

  /* ---------------- settings wiring ---------------- */
  function seg(id, onPick) {
    var box = $(id);
    box.addEventListener('click', function (e) {
      var b = e.target.closest('button');
      if (!b) return;
      [].forEach.call(box.children, function (c) { c.classList.toggle('on', c === b); });
      onPick(b.getAttribute('data-v'));
    });
  }

  function applyCustomAmount() {
    var v = parseInt($('tCustom').value, 10);
    if (!isFinite(v) || v < 1) { $('tCustom').value = ''; return; }
    v = Math.min(2000000, v);
    settings.trainAmount = v;
    $('tCustom').value = v;
    [].forEach.call($('tAmount').children, function (c) { c.classList.remove('on'); });
    save();
    updateTrainUI();
  }

  function renderCorePicker() {
    var box = $('corePick');
    if (!box) return;
    var max = Math.max(1, DEVICE_CORES);
    if (settings.cores > max) settings.cores = max;
    box.innerHTML = '';
    for (var i = 1; i <= max; i++) {
      var b = document.createElement('button');
      b.textContent = i === 1 ? 'نواة واحدة' : (i + ' أنوية');
      if (i === settings.cores) b.className = 'on';
      b.setAttribute('data-v', String(i));
      box.appendChild(b);
    }
    box.onclick = function (e) {
      var b = e.target.closest('button');
      if (!b) return;
      settings.cores = parseInt(b.getAttribute('data-v'), 10) || 1;
      [].forEach.call(box.children, function (c) { c.classList.toggle('on', c === b); });
      save();
      renderCoresHint();
    };
    renderCoresHint();
  }

  function renderCoresHint() {
    var el = $('coresHint');
    if (!el) return;
    var n = DEVICE_CORES;
    var mode = !WORKERS_OK ? 'التوازي مش متاح هنا، فهيشتغل على نواة واحدة.'
      : (settings.cores > 1 ? 'التدريب هيشتغل على ' + settings.cores + ' أنوية فعليًا.' : 'التدريب هيشتغل على نواة واحدة.');
    var have = n === 1 ? 'نواة واحدة' : (n + ' أنوية معالج');
    el.textContent = 'جهازك فيه ' + have + '. اختار كام واحدة يشتغل عليها التدريب. ' + mode;
  }

  function bindSettings() {
    seg('segStart', function (v) { settings.startMode = v; save(); startGame(true); });
    seg('segTrain', function (v) { settings.trainPerGame = parseInt(v, 10) || 0; save(); });
    seg('tAmount', function (v) {
      settings.trainAmount = parseInt(v, 10) || 2000;
      $('tCustom').value = '';
      save();
    });
    $('tCustomGo').addEventListener('click', applyCustomAmount);
    $('tCustom').addEventListener('keydown', function (e) { if (e.key === 'Enter') applyCustomAmount(); });
    $('tCustom').addEventListener('input', function () { [].forEach.call($('tAmount').children, function (c) { c.classList.remove('on'); }); });

    renderCorePicker();
    (function () {
      var box = $('segMode');
      if (!box) return;
      [].forEach.call(box.children, function (c) { c.classList.toggle('on', c.getAttribute('data-v') === settings.mode); });
    })();

    seg('segMode', function (v) {
      settings.mode = v;
      applyMode();
      save();
      var el = $('modeHint');
      if (el) el.textContent = v === 'learn'
        ? 'دلوقتي بيلعب على اللي اتعلمه بس: بيبدأ مايعرفش حاجة فبيغلط ويخسر، وبيبقى أقوى كل ما تدرّبه. درّبه من شاشة التدريب.'
        : 'دلوقتي بيحسب كل الخطوط لحد آخر اللعبة، فمستحيل يخسر. اللي اتعلمه لسه بيتحسب في اختياره بين الحركات المتساوية.';
    });
    $('segMode').setAttribute('data-mode', settings.mode);

    $('swThinking').checked = settings.showThinking;
    $('swThinking').addEventListener('change', function () { settings.showThinking = this.checked; save(); renderBoard(); });

    $('btnTrainNow').addEventListener('click', function () { showScreen('train'); });
    $('trainClose').addEventListener('click', function () { stopTraining(); showScreen('settings'); });
    $('tStart').addEventListener('click', startTraining);
    $('tPause').addEventListener('click', pauseTraining);
    $('tStop').addEventListener('click', stopTraining);

    var sp = $('tSpeed');
    sp.value = settings.speedIdx;
    $('tSpeedLabel').textContent = speedLabel(settings.speedIdx);
    sp.addEventListener('input', function () {
      settings.speedIdx = parseInt(this.value, 10) || 0;
      $('tSpeedLabel').textContent = speedLabel(settings.speedIdx);
      save();
    });

    $('btnReset').addEventListener('click', function () { $('confirmSheet').hidden = false; });
    $('confirmCancel').addEventListener('click', function () { $('confirmSheet').hidden = true; });
    $('confirmReset').addEventListener('click', function () {
      brain.reset();
      savedBrain = null;
      stats = { games: 0, you: 0, brain: 0, draws: 0, history: [] };
      T.done = 0; T.tally = { x: 0, o: 0, d: 0 }; T.replay = null;
      lastInsight = 'اتمسح كل حاجة. الذكاء رجع صفر، وأول مباراة هيلعبها عشوائي.';
      save();
      $('confirmSheet').hidden = true;
      startGame(true);
      renderPanels(); renderStats(); updateTrainUI();
      setStatus('دورك — العب X', false);
    });

    $('btnHow').addEventListener('click', function () { $('helpSheet').hidden = false; });
    $('helpBtn').addEventListener('click', function () { $('helpSheet').hidden = false; });
    $('helpClose').addEventListener('click', function () { $('helpSheet').hidden = true; });
    $('helpSheet').addEventListener('click', function (e) { if (e.target === this) this.hidden = true; });

    function nextGame() {
      $('resultCard').hidden = true;
      startGame(true);
      setStatus(S.turn === HUMAN ? 'دورك — العب X' : 'بيفكر', S.turn === BRAIN);
    }
    $('btnNext').addEventListener('click', nextGame);
    $('btnNextStats').addEventListener('click', function () { showScreen('stats'); });

    [].forEach.call(document.querySelectorAll('.tab'), function (t) {
      t.addEventListener('click', function () { showScreen(t.getAttribute('data-screen')); });
    });
  }

  function showScreen(name) {
    [].forEach.call(document.querySelectorAll('.screen'), function (s) {
      s.classList.toggle('active', s.id === 'screen-' + name);
    });
    [].forEach.call(document.querySelectorAll('.tab'), function (t) {
      t.classList.toggle('on', t.getAttribute('data-screen') === name);
    });
    if (name === 'stats') renderStats();
    if (name === 'play') renderBoard();
    if (name === 'train') updateTrainUI();
    window.scrollTo(0, 0);
  }

  /* ---------------- native hooks ---------------- */
  window.showForceUpdate = function (url) {
    $('forceUpdate').hidden = false;
    $('btnUpdate').addEventListener('click', function () { window.location.href = url; });
  };
  window.XOMindVersion = VERSION;

  /* ---------------- start ---------------- */
  function init() {
    var had = load();
    bootBrain();
    bindSettings();
    [].forEach.call(cells, function (c) {
      c.addEventListener('click', function () { humanMove(parseInt(c.getAttribute('data-i'), 10)); });
    });
    $('verNum').textContent = VERSION;
    renderPanels(); renderStats(); updateTrainUI();
    startGame(true);
    if (!had || stats.games === 0) setTimeout(function () { $('helpSheet').hidden = false; }, 400);
    document.addEventListener('visibilitychange', function () {
      if (document.hidden) { if (T.running && !T.paused) pauseTraining(); save(); }
    });
    window.addEventListener('pagehide', save);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
