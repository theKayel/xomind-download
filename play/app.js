/* XO Mind — app controller */
(function () {
  'use strict';
  var AI = window.XOAI;
  var HUMAN = 1, BRAIN = 2;
  var STORE_KEY = 'xomind.v1';
  var VERSION = '1.2';

  var S = {
    board: new Array(9).fill(0),
    turn: HUMAN,
    over: false,
    line: null,
    winner: 0,
    busy: false,
    pendingTrain: 0
  };

  var settings = { kind: 'table', showThinking: true, startMode: 'human', trainPerGame: 40 };
  var stats = { games: 0, you: 0, brain: 0, draws: 0, history: [] };
  var saved = { table: null, nn: null };
  var brain = null;
  var lastInsight = '';

  var $ = function (id) { return document.getElementById(id); };

  /* ---------------- storage ---------------- */
  function load() {
    try {
      var raw = localStorage.getItem(STORE_KEY);
      if (!raw) return false;
      var o = JSON.parse(raw);
      if (o.settings) for (var k in o.settings) if (k in settings) settings[k] = o.settings[k];
      if (o.stats) stats = Object.assign(stats, o.stats);
      if (o.brains) saved = Object.assign(saved, o.brains);
      return true;
    } catch (e) { return false; }
  }
  function save() {
    try {
      saved[settings.kind] = brain ? brain.toJSON() : null;
      localStorage.setItem(STORE_KEY, JSON.stringify({ v: 1, settings: settings, stats: stats, brains: saved }));
    } catch (e) { /* storage full or blocked: the app still plays */ }
  }

  function newBrain(kind) {
    return AI.create(kind, kind === 'nn'
      ? { hidden: 32, lr: 0.02, trainSteps: 60, batchSize: 16, trainEps: 0.3, epsStart: 0.3, epsDecay: 0.9 }
      : { alpha0: 0.5, alphaPow: 0.7, gamma: 0.97, trainEps: 0.3, epsStart: 0.3, epsDecay: 0.9 });
  }

  function bootBrain() {
    brain = newBrain(settings.kind);
    var snap = saved[settings.kind];
    if (snap) { try { brain.load(snap); } catch (e) { brain.reset(); } }
  }

  /* ---------------- small helpers ---------------- */
  function fmt(n) { return (n || 0).toLocaleString('en-US'); }
  function pct(v) { return Math.round(v * 100) + '%'; }
  function buzz(ms) { try { if (navigator.vibrate) navigator.vibrate(ms); } catch (e) {} }

  function xSVG() { return '<svg viewBox="0 0 100 100"><path d="M22 22 L78 78"/><path d="M78 22 L22 78"/></svg>'; }
  function oSVG() { return '<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="27"/></svg>'; }

  /* ---------------- rendering: board ---------------- */
  var cells = [].slice.call(document.querySelectorAll('.cell'));

  function renderBoard(opts) {
    opts = opts || {};
    var ex = null;
    if (settings.showThinking && !S.over && S.turn === BRAIN) ex = brain.explain(S.board, BRAIN);
    for (var i = 0; i < 9; i++) {
      var c = cells[i], v = S.board[i];
      c.className = 'cell' + (v === HUMAN ? ' filled x' : v === BRAIN ? ' filled o' : '');
      if (S.over && S.line && S.line.indexOf(i) >= 0) c.className += ' win';
      if (v === HUMAN) c.innerHTML = xSVG();
      else if (v === BRAIN) c.innerHTML = oSVG();
      else c.innerHTML = '';
      if (ex && v === 0) {
        var best = 0, bi = -1;
        for (var j = 0; j < ex.moves.length; j++) if (ex.probs[ex.moves[j]] > best) { best = ex.probs[ex.moves[j]]; bi = ex.moves[j]; }
        var badge = document.createElement('span');
        badge.className = 'conf' + (i === bi ? ' best' : '');
        badge.textContent = pct(ex.probs[i]);
        c.appendChild(badge);
      }
    }
    if (opts.ghost >= 0) {
      var g = cells[opts.ghost];
      if (g) { g.classList.add('ghost'); setTimeout(function () { g.classList.remove('ghost'); }, 320); }
    }
  }

  /* ---------------- rendering: play screen text ---------------- */
  function info() { return brain.info(); }

  function renderPanels() {
    var n = info();
    $('cGames').textContent = fmt(stats.games);
    $('cYou').textContent = fmt(stats.you);
    $('cBrain').textContent = fmt(stats.brain);
    $('cDraw').textContent = fmt(stats.draws);

    $('bcKind').textContent = settings.kind === 'nn' ? 'شبكة عصبية' : 'جدول';
    if (settings.kind === 'nn') {
      $('bcMain').textContent = fmt(n.params);
      $('bcMainLabel').textContent = 'وزن في الشبكة';
    } else {
      $('bcMain').textContent = fmt(n.positions);
      $('bcMainLabel').textContent = 'موقف متعلّم';
    }
    $('bcSelf').textContent = fmt(n.selfPlayGames);
    $('bcEps').textContent = pct(n.eps);
    $('epsBar').style.width = Math.max(4, Math.round(n.eps * 100)) + '%';

    var pill = 'لسه مبيعرفش حاجة';
    if (n.positions > 0 || settings.kind === 'nn') {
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
    $('nextBar').hidden = true;
    brain.beginEpisode();
    renderBoard();
    renderPanels();
    if (!silent) lastInsight = lastInsight || '';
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
    S.turn = BRAIN;
    S.busy = true;
    setStatus('بيفكر', true);
    renderBoard();
    setTimeout(brainMove, 480 + Math.random() * 240);
  }

  function brainMove() {
    if (S.over) return;
    var d = brain.pick(S.board, BRAIN, true);
    if (d.action < 0) return finish(null);
    brain.record(S.board, BRAIN, d.action);
    S.board[d.action] = BRAIN;
    var w = AI.winner(S.board);
    if (w || AI.isFull(S.board)) return finish(w);
    S.turn = HUMAN;
    S.busy = false;
    setStatus('دورك — العب X', false);
    renderBoard({ ghost: d.action });
    renderPanels();
  }

  function finish(w) {
    S.over = true;
    S.busy = false;
    S.winner = w ? w.player : 0;
    S.line = w ? w.line : null;
    var positionsBefore = info().positions || 0;
    brain.finishEpisode(S.winner);
    var positionsAfter = info().positions || 0;

    stats.games++;
    if (S.winner === HUMAN) stats.you++;
    else if (S.winner === BRAIN) stats.brain++;
    else stats.draws++;
    stats.history.push(S.winner === HUMAN ? 'w' : S.winner === BRAIN ? 'l' : 'd');
    if (stats.history.length > 60) stats.history.shift();

    var learned = positionsAfter - positionsBefore;
    var n = info();
    var bits = [];
    if (settings.kind === 'table') {
      bits.push('اتعلم ' + fmt(Math.max(learned, 0)) + ' موقف جديد من المباراة دي');
    } else {
      bits.push('عدّل أوزان الشبكة على ' + fmt(7) + ' مواقف من المباراة دي');
    }
    if (S.winner === BRAIN) bits.push('وكسب، فتقييمه للحركات اللي لعبها طلع.');
    else if (S.winner === HUMAN) bits.push('وخسر، فتقييمه للحركات اللي لعبها نزل.');
    else bits.push('وتعادل، فالحركات دي بقت متعادلة في نظره.');
    lastInsight = bits.join(' ');

    setStatus(S.winner === HUMAN ? 'كسبت' : S.winner === BRAIN ? 'الذكاء كسب' : 'تعادل', false);
    $('nextBar').hidden = false;   // always reachable, whatever happens to the overlay
    renderBoard();
    renderPanels();
    save();
    renderStats();

    var train = settings.trainPerGame;
    if (train > 0) {
      lastInsight += ' وبعدها بيدرّب نفسه ' + fmt(train) + ' مباراة.';
      renderPanels();
    }
    setTimeout(function () { showResult(); }, 780);
    if (train > 0) setTimeout(function () { trainChunk(train); }, 1500);
  }

  function showResult() {
    var won = S.winner === HUMAN, lost = S.winner === BRAIN;
    $('resEmoji').textContent = won ? '🎉' : lost ? '🤖' : '🤝';
    $('resTitle').textContent = won ? 'كسبت!' : lost ? 'الذكاء كسب' : 'تعادل';
    $('resSub').textContent = won
      ? 'خد بالك: بقى بيعرف مواقف أكتر دلوقتي.'
      : lost ? 'اتعلم من الغلطة دي، المرة الجاية هيكون أصعب.'
        : 'مباراة نضيفة من الطرفين.';
    var n = info();
    $('resStats').innerHTML =
      '<div><b>' + fmt(n.positions || n.params) + '</b>' + (settings.kind === 'nn' ? 'وزن' : 'موقف') + '</div>' +
      '<div><b>' + fmt(n.selfPlayGames) + '</b>مباراة لوحده</div>' +
      '<div><b>' + fmt(stats.games) + '</b>مباراة معاك</div>';
    $('resultOverlay').hidden = false;
  }

  /* ---------------- self-play training ---------------- */
  function trainChunk(total, done, onDone) {
    done = done || 0;
    var CHUNK = 8;
    var k = Math.min(CHUNK, total - done);
    for (var i = 0; i < k; i++) brain.selfPlayGame();
    done += k;
    renderPanels();
    if (done < total) {
      setTimeout(function () { trainChunk(total, done, onDone); }, 16);
    } else {
      save();
      renderStats();
      if (onDone) onDone();
    }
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
    $('stripHint').textContent = stats.games === 0
      ? 'لسه مفيش مباريات.'
      : 'آخر ' + hist.length + ' مباراة (أ = أنت كسبت، ذ = الذكاء كسب، = = تعادل).';

    var nn = settings.kind === 'nn';
    $('stPositions').textContent = nn ? fmt(n.params) : fmt(n.positions);
    $('stPositionsLabel').textContent = nn ? 'وزن في الشبكة' : 'موقف متعلّم';
    $('stUpdates').textContent = fmt(n.updates);
    $('stUpdatesLabel').textContent = nn ? 'تحديث للأوزان' : 'تعديل على تقييمه';
    $('stSelf').textContent = fmt(n.selfPlayGames);

    var val = brain.value(S.board, S.turn === HUMAN ? HUMAN : BRAIN);
    $('stValue').textContent = Math.abs(val) < 0.005 ? '0.00' : (val > 0 ? '+' : '') + val.toFixed(2);
    var needle = $('valNeedle');
    needle.style.left = 'calc(' + ((val + 1) / 2 * 100).toFixed(1) + '% - 1.5px)';

    $('cardTable').hidden = settings.kind !== 'table';
    $('cardNN').hidden = settings.kind !== 'nn';

    if (settings.kind === 'table') renderMinis();
    else renderNet();
  }

  function renderMinis() {
    var arr = [];
    brain.table.forEach(function (v, k) { arr.push({ k: k, v: v, n: brain.visits.get(k) || 1 }); });
    arr.sort(function (a, b) { return Math.abs(b.v) - Math.abs(a.v); });
    var top = [];
    var bestWin = arr.filter(function (x) { return x.v > 0.05; })[0];
    var bestLoss = arr.filter(function (x) { return x.v < -0.05; })[0];
    if (bestWin) top.push(bestWin);
    if (bestLoss) top.push(bestLoss);
    for (var q = 0; q < arr.length && top.length < 3; q++) if (top.indexOf(arr[q]) < 0) top.push(arr[q]);
    var box = $('minis');
    box.innerHTML = '';
    if (!top.length) {
      box.innerHTML = '<p class="hint" style="grid-column:1/-1">لسه متعلمش أي موقف. العب مباراة أو درّبه.</p>';
      return;
    }
    top.forEach(function (t) {
      var d = document.createElement('div');
      d.className = 'mini';
      var g = '<div class="grid">';
      for (var i = 0; i < 9; i++) {
        var ch = t.k[i];
        g += '<i class="' + (ch === '1' ? 'x' : ch === '2' ? 'o' : '') + '">' + (ch === '1' ? 'X' : ch === '2' ? 'O' : '') + '</i>';
      }
      g += '</div>';
      d.innerHTML = g + '<b>' + (t.v >= 0 ? '+' : '') + t.v.toFixed(2) + '</b>';
      box.appendChild(d);
    });
  }

  function renderNet() {
    var H = brain.hidden, f = brain.forward(S.board, S.turn === HUMAN ? HUMAN : BRAIN);
    var W = 320, HT = 190;
    var inX = 24, hidX = 165, outX = 300;
    var inYs = [], hidYs = [];
    for (var i = 0; i < 9; i++) inYs.push(14 + i * (HT - 26) / 8);
    for (var k = 0; k < H; k++) hidYs.push(10 + k * (HT - 20) / (H - 1));
    var svg = '<svg class="net" viewBox="0 0 ' + W + ' ' + HT + '" preserveAspectRatio="xMidYMid meet">';
    // edges input -> hidden
    for (var a = 0; a < 9; a++) {
      for (var b = 0; b < H; b++) {
        var w = brain.w1[a * H + b];
        var mag = Math.min(1, Math.abs(w) * 2.2);
        if (mag < 0.06) continue;
        svg += '<line x1="' + inX + '" y1="' + inYs[a].toFixed(1) + '" x2="' + hidX + '" y2="' + hidYs[b].toFixed(1) +
          '" stroke="' + (w > 0 ? '#4ea8ff' : '#ff6b6b') + '" stroke-width="' + (0.3 + mag * 0.9).toFixed(2) +
          '" stroke-opacity="' + (0.05 + mag * 0.35).toFixed(2) + '"/>';
      }
    }
    // edges hidden -> output
    for (var b2 = 0; b2 < H; b2++) {
      var w2 = brain.w2[b2];
      var m2 = Math.min(1, Math.abs(w2) * 2.2);
      if (m2 < 0.06) continue;
      svg += '<line x1="' + hidX + '" y1="' + hidYs[b2].toFixed(1) + '" x2="' + outX + '" y2="' + (HT / 2) +
        '" stroke="' + (w2 > 0 ? '#4ea8ff' : '#ff6b6b') + '" stroke-width="' + (0.3 + m2).toFixed(2) +
        '" stroke-opacity="' + (0.06 + m2 * 0.4).toFixed(2) + '"/>';
    }
    // input nodes
    for (var c = 0; c < 9; c++) {
      var val = f.e[c];
      var fill = val > 0 ? '#35e0b0' : val < 0 ? '#ffb347' : 'rgba(255,255,255,.16)';
      svg += '<circle cx="' + inX + '" cy="' + inYs[c].toFixed(1) + '" r="3.4" fill="' + fill + '"/>';
    }
    // hidden nodes
    for (var d2 = 0; d2 < H; d2++) {
      var hv = f.h[d2];
      var op = 0.25 + Math.abs(hv) * 0.75;
      svg += '<circle cx="' + hidX + '" cy="' + hidYs[d2].toFixed(1) + '" r="3.2" fill="' + (hv >= 0 ? '#35e0b0' : '#ffb347') +
        '" fill-opacity="' + op.toFixed(2) + '"/>';
    }
    // output node
    svg += '<circle cx="' + outX + '" cy="' + (HT / 2) + '" r="9" fill="none" stroke="#eef2ff" stroke-width="1.4" stroke-opacity=".6"/>';
    svg += '<circle cx="' + outX + '" cy="' + (HT / 2) + '" r="' + (3 + Math.abs(f.out) * 6).toFixed(1) + '" fill="' + (f.out >= 0 ? '#35e0b0' : '#ff6b6b') + '"/>';
    svg += '</svg>';
    $('net').innerHTML = svg;
    $('nnShape').textContent = '9 مدخلات ← ' + H + ' خلية مخفية ← 1 مخرج، ' + fmt(9 * H + H + H + 1) + ' وزن';
    $('nnOut').textContent = (f.out >= 0 ? '+' : '') + f.out.toFixed(2);
    $('nnLoss').textContent = (brain.lossEMA || 0).toFixed(3);
    $('nnUpd').textContent = fmt(brain.updates);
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

  function bindSettings() {
    seg('segKind', function (v) {
      if (v === settings.kind) return;
      saved[settings.kind] = brain.toJSON();
      settings.kind = v;
      bootBrain();
      save();
      startGame(true);
      lastInsight = v === 'nn'
        ? 'بقى عنده شبكة عصبية: 9 مدخلات و32 خلية مخفية. بيعيد تعلّم تقييمه من جديد.'
        : 'بقى بيستخدم الجدول: بيحفظ كل موقف على حدة وبيتعلم أسرع.';
      renderPanels(); renderStats();
      setStatus(S.turn === HUMAN ? 'دورك — العب X' : 'بيفكر', S.turn === BRAIN);
    });
    seg('segStart', function (v) { settings.startMode = v; save(); startGame(true); });
    seg('segTrain', function (v) { settings.trainPerGame = parseInt(v, 10) || 0; save(); });

    $('swThinking').checked = settings.showThinking;
    $('swThinking').addEventListener('change', function () {
      settings.showThinking = this.checked;
      save(); renderBoard();
    });

    $('btnTrainNow').addEventListener('click', function () {
      if (S.busy) return;
      var total = 500, st = $('trainStatus');
      st.textContent = 'بيدرّب نفسه… 0 / ' + total;
      this.disabled = true;
      var self = this;
      trainChunk(total, 0, function () {
        st.textContent = 'خلص. بيلعب مع نفسه ' + fmt(info().selfPlayGames) + ' مباراة لحد دلوقتي.';
        self.disabled = false;
      });
      var iv = setInterval(function () {
        var m = /(\d+)/.exec(st.textContent);
        var cur = m ? parseInt(m[1], 10) : 0;
        if (cur >= total || !self.disabled) { clearInterval(iv); return; }
      }, 400);
    });

    $('btnReset').addEventListener('click', function () { $('confirmSheet').hidden = false; });
    $('confirmCancel').addEventListener('click', function () { $('confirmSheet').hidden = true; });
    $('confirmReset').addEventListener('click', function () {
      brain.reset();
      saved = { table: null, nn: null };
      stats = { games: 0, you: 0, brain: 0, draws: 0, history: [] };
      lastInsight = 'اتمسح كل حاجة. الذكاء رجع صفر، وأول مباراة هيلعبها عشوائي.';
      save();
      $('confirmSheet').hidden = true;
      startGame(true);
      renderPanels(); renderStats();
      setStatus('دورك — العب X', false);
      $('trainStatus').textContent = '';
    });

    $('btnHow').addEventListener('click', function () { $('helpSheet').hidden = false; });
    $('helpBtn').addEventListener('click', function () { $('helpSheet').hidden = false; });
    $('helpClose').addEventListener('click', function () { $('helpSheet').hidden = true; });

    function nextGame() {
      $('resultOverlay').hidden = true;
      $('nextBar').hidden = true;
      startGame(true);
      setStatus(S.turn === HUMAN ? 'دورك — العب X' : 'بيفكر', S.turn === BRAIN);
    }
    $('btnAgain').addEventListener('click', nextGame);
    $('btnNext').addEventListener('click', nextGame);
    $('btnNextStats').addEventListener('click', function () { showScreen('stats'); });
    $('resultOverlay').addEventListener('click', function (e) {
      if (e.target === this) this.hidden = true;   // tapping the backdrop never traps the player
    });
    $('helpSheet').addEventListener('click', function (e) {
      if (e.target === this) this.hidden = true;
    });
    $('btnSeeLearn').addEventListener('click', function () {
      $('resultOverlay').hidden = true;
      showScreen('stats');
    });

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
    renderPanels();
    renderStats();
    startGame(true);
    if (!had || stats.games === 0) {
      setTimeout(function () { $('helpSheet').hidden = false; }, 400);
    }
    document.addEventListener('visibilitychange', function () { if (document.hidden) save(); });
    window.addEventListener('pagehide', save);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
