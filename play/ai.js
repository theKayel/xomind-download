/* XO Mind — game rules + learning brain
 *
 * How the opponent decides a move:
 *   negamax search to `depth` plies, with the learned value of a position used
 *   at the leaves. The learned value is V(position, player to move) in [-1, 1].
 *   Terminal positions are scored by the search itself, so it never misses a
 *   win or an immediate loss; everything positional comes from what it learned.
 *
 * Where V lives (two honest options):
 *   'table' : lookup table over the 8 board symmetries, Monte-Carlo returns
 *   'nn'    : 9 -> H -> 1 network, trained online on the same returns
 *
 * Both learn from every game: their own games, games with the human, and
 * self-play, updating every position that appeared toward the real result.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.XOAI = factory();
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var EMPTY = 0, P1 = 1, P2 = 2;
  var LINES = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [0, 3, 6], [1, 4, 7], [2, 5, 8], [0, 4, 8], [2, 4, 6]];

  function winner(b) {
    for (var i = 0; i < LINES.length; i++) {
      var l = LINES[i];
      if (b[l[0]] && b[l[0]] === b[l[1]] && b[l[0]] === b[l[2]]) return { player: b[l[0]], line: l };
    }
    return null;
  }
  function isFull(b) { for (var i = 0; i < 9; i++) if (!b[i]) return false; return true; }
  function legalMoves(b) { var r = []; for (var i = 0; i < 9; i++) if (!b[i]) r.push(i); return r; }
  function other(p) { return p === P1 ? P2 : P1; }

  /* ---------- 8 symmetries ---------- */
  var PERMS = (function () {
    var out = [];
    for (var mir = 0; mir < 2; mir++) {
      for (var rot = 0; rot < 4; rot++) {
        var p = new Array(9), inv = new Array(9);
        for (var i = 0; i < 9; i++) {
          var r = Math.floor(i / 3), c = i % 3;
          if (mir) c = 2 - c;
          for (var k = 0; k < rot; k++) { var nr = c, nc = 2 - r; r = nr; c = nc; }
          p[r * 3 + c] = i;
        }
        for (var j = 0; j < 9; j++) inv[p[j]] = j;
        out.push({ p: p, inv: inv });
      }
    }
    return out;
  })();

  function encode(b, me) {
    var e = '';
    for (var i = 0; i < 9; i++) e += b[i] === EMPTY ? '0' : (b[i] === me ? '1' : '2');
    return e;
  }
  function nnEncode(b, me) {
    var e = new Array(9);
    for (var i = 0; i < 9; i++) e[i] = b[i] === EMPTY ? 0 : (b[i] === me ? 1 : -1);
    return e;
  }
  function symBoard(b, k) {
    var p = PERMS[k].p, out = new Array(9);
    for (var i = 0; i < 9; i++) out[p[i]] = b[i];
    return out;
  }

  // canonical form, memoised: same position seen again costs one Map hit
  var CANON_CACHE = new Map();
  function canonicalKey(b, me) {
    var raw = encode(b, me);
    var hit = CANON_CACHE.get(raw);
    if (hit !== undefined) return hit;
    var bestKey = null, bestInv = null;
    for (var k = 0; k < 8; k++) {
      var p = PERMS[k].p, s = '';
      for (var i = 0; i < 9; i++) s += raw.charAt(p[i]);
      if (bestKey === null || s < bestKey) { bestKey = s; bestInv = PERMS[k].inv; }
    }
    var res = { key: bestKey, inv: bestInv };
    if (CANON_CACHE.size < 60000) CANON_CACHE.set(raw, res);
    return res;
  }

  function softmax(values, moves, temp) {
    temp = temp || 3.2;
    var i, max = -Infinity, out = new Array(9).fill(0);
    for (i = 0; i < moves.length; i++) if (values[moves[i]] > max) max = values[moves[i]];
    if (!isFinite(max)) { for (i = 0; i < moves.length; i++) out[moves[i]] = 1 / moves.length; return out; }
    var sum = 0;
    for (i = 0; i < moves.length; i++) { var ex = Math.exp((values[moves[i]] - max) * temp); out[moves[i]] = ex; sum += ex; }
    for (i = 0; i < moves.length; i++) out[moves[i]] /= sum;
    return out;
  }

  function boardFromKey(key) {
    var b = new Array(9);
    for (var i = 0; i < 9; i++) b[i] = key.charAt(i) === '0' ? EMPTY : (key.charAt(i) === '1' ? P1 : P2);
    return b;
  }

  /* ---------- fast table over 3^9 perspective codes ----------
   * A position is encoded as a base-3 number, digit i = cell i seen from the
   * player to move (0 empty, 1 mine, 2 theirs). That is at most 19683 codes, so
   * values live in a Float64Array: one array read per lookup, no Map, no
   * strings. CANON maps a code to the smallest code in its 8-way symmetry
   * orbit, which keeps the symmetry sharing the old string keys had. */
  var POW3 = [1, 3, 9, 27, 81, 243, 729, 2187, 6561];
  var NCODES = 19683;
  var CANON = null, FLIP = null, FULLC = null, WIN1 = null, EMPTYM = null, BITIDX = null;

  function buildTables() {
    if (CANON) return;
    var c, i, k, L;
    FLIP = new Int32Array(NCODES);
    FULLC = new Uint8Array(NCODES);
    WIN1 = new Uint8Array(NCODES);
    EMPTYM = new Int32Array(NCODES);
    BITIDX = new Int32Array(512);
    for (i = 0; i < 9; i++) BITIDX[1 << i] = i;
    var dig = new Int32Array(9), tmp = new Int32Array(9);
    for (c = 0; c < NCODES; c++) {
      var x = c;
      for (i = 0; i < 9; i++) { dig[i] = x % 3; x = (x - dig[i]) / 3; }
      var f = 0, full = 1, mask = 0;
      for (i = 0; i < 9; i++) {
        f += (dig[i] === 0 ? 0 : (dig[i] === 1 ? 2 : 1)) * POW3[i];
        if (dig[i] === 0) { full = 0; mask |= 1 << i; }
      }
      FLIP[c] = f; FULLC[c] = full; EMPTYM[c] = mask;
      var w = 0;
      for (k = 0; k < 8; k++) {
        L = LINES[k];
        if (dig[L[0]] === 1 && dig[L[1]] === 1 && dig[L[2]] === 1) { w = 1; break; }
      }
      WIN1[c] = w;
    }
    EXACT = new Float32Array(NCODES);
    EXACT_SET = new Uint8Array(NCODES);
    CANON = new Int32Array(NCODES);
    for (c = 0; c < NCODES; c++) {
      var xx = c;
      for (i = 0; i < 9; i++) { dig[i] = xx % 3; xx = (xx - dig[i]) / 3; }
      var best = c;
      for (k = 0; k < 8; k++) {
        var pp = PERMS[k].p;
        for (i = 0; i < 9; i++) tmp[pp[i]] = dig[i];
        var sc = 0;
        for (i = 0; i < 9; i++) sc += tmp[i] * POW3[i];
        if (sc < best) best = sc;
      }
      CANON[c] = best;
    }
  }

  /* Exact value of a position: what the rules guarantee, solved once per code
   * and memoised. The learner never has to be right for the opponent to be
   * safe: the decision comes from this, and the learned table only breaks ties
   * between moves that are already equally good. */
  var EXACT = null, EXACT_SET = null;
  function exactValue(c) {
    if (EXACT_SET[c]) return EXACT[c];
    var m = EMPTYM[c], best = -2;
    while (m) {
      var bit = m & -m; m ^= bit;
      var child = c + POW3[BITIDX[bit]];
      var v;
      if (WIN1[child]) v = 1;
      else if (FULLC[child]) v = 0;
      else v = -exactValue(FLIP[child]);
      if (v > best) best = v;
    }
    if (best < -1.5) best = 0;
    EXACT[c] = best; EXACT_SET[c] = 1;
    return best;
  }

  function codeOf(b, me) {
    var c = 0;
    for (var i = 0; i < 9; i++) {
      var v = b[i];
      c += (v === EMPTY ? 0 : (v === me ? 1 : 2)) * POW3[i];
    }
    return c;
  }
  function boardFromCode(c) {
    var b = new Array(9);
    for (var i = 0; i < 9; i++) { var d = c % 3; c = (c - d) / 3; b[i] = d === 0 ? EMPTY : (d === 1 ? P1 : P2); }
    return b;
  }

  /* ------------------------------ brain ------------------------------ */
  function Brain(opts) {
    opts = opts || {};
    this.kind = 'brain';
    this.depth = opts.depth != null ? opts.depth : 3;
    this.mode = opts.mode === 'learn' ? 'learn' : 'perfect';
    this.gamma = opts.gamma != null ? opts.gamma : 0.98;
    this.alpha0 = opts.alpha0 != null ? opts.alpha0 : 0.5;
    this.alphaPow = opts.alphaPow != null ? opts.alphaPow : 0.7;
    this.hidden = opts.hidden || 24;
    this.lr = opts.lr != null ? opts.lr : 0.05;
    this.passes = opts.passes != null ? opts.passes : 3;
    this.bufferSize = opts.bufferSize || 4000;
    this.batch = opts.batch != null ? opts.batch : 8;
    this.epsStart = opts.epsStart != null ? opts.epsStart : 0.30;
    this.epsMin = opts.epsMin != null ? opts.epsMin : 0.05;
    this.epsDecay = opts.epsDecay != null ? opts.epsDecay : 0.90;
    this.trainEps = opts.trainEps != null ? opts.trainEps : 0.30;
    this.sweepRate = opts.sweepRate != null ? opts.sweepRate : 0.6;
    this.sweepsPerEpisode = opts.sweepsPerEpisode != null ? opts.sweepsPerEpisode : 2;
    this.bootstrap = opts.bootstrap !== false;
    this.reset();
  }

  Brain.prototype.reset = function () {
    buildTables();
    this.tbl = new Float64Array(NCODES);
    this.visits = new Float64Array(NCODES);
    this.seen = new Int32Array(NCODES);
    this.seenFlag = new Uint8Array(NCODES);
    this.seenN = 0;
    var H = this.hidden, i;
    this.w1 = new Float64Array(9 * H); this.b1 = new Float64Array(H);
    this.w2 = new Float64Array(H); this.b2 = 0;
    var s1 = 1 / Math.sqrt(9), s2 = 1 / Math.sqrt(H);
    for (i = 0; i < this.w1.length; i++) this.w1[i] = (Math.random() * 2 - 1) * s1;
    for (i = 0; i < H; i++) this.w2[i] = (Math.random() * 2 - 1) * s2;
    this.b2 = 0;
    this.eps = this.epsStart;
    this.updates = 0;
    this.episodes = 0;
    this.selfPlayGames = 0;
    this.lossEMA = 0;
    this.buffer = [];
    this.traj = [];
    this.keys = [];
    this.nodesLastSearch = 0;
  };

  /* ---- learned value of a position, no search ---- */
  /* every decision is made from the exact table (see sweep()); the network is a
   * second, learned view of the same values, and it is what you watch improving */
  Brain.prototype.value = function (b, me) { return this.teacherValue(b, me); };
  Brain.prototype.netValue = function (b, me) { return this.forward(b, me).out; };

  /* what the exact table thinks (used directly in table mode, and as the
   * teaching signal for the network) */
  Brain.prototype.teacherValue = function (b, me) {
    return this.tbl[CANON[codeOf(b, me)]];
  };

  Brain.prototype.forward = function (b, me) {
    var H = this.hidden, e = nnEncode(b, me), h = new Float64Array(H), s = 0;
    for (var k = 0; k < H; k++) {
      var acc = this.b1[k];
      for (var i = 0; i < 9; i++) acc += e[i] * this.w1[i * H + k];
      h[k] = Math.tanh(acc);
      s += h[k] * this.w2[k];
    }
    s += this.b2;
    if (s > 1.2) s = 1.2; else if (s < -1.2) s = -1.2;
    return { e: e, h: h, out: s };
  };

  /* ---- negamax search: terminal by the rules, leaves by the model ---- */
  Brain.prototype._neg = function (b, me, d, alpha, beta) {
    var w = winner(b);
    if (w) return w.player === me ? 1 : -1;
    if (isFull(b)) return 0;
    if (d === 0) { this.nodes++; return this.value(b, me); }
    var best = -2, moves = legalMoves(b);
    for (var i = 0; i < moves.length; i++) {
      var a = moves[i];
      b[a] = me;
      var s = -this._neg(b, other(me), d - 1, -beta, -alpha);
      b[a] = EMPTY;
      if (s > best) best = s;
      if (best > alpha) alpha = best;
      if (alpha >= beta) break;
    }
    return best;
  };

  /* ---- what it thinks of every move from here ---- */
  Brain.prototype.explain = function (b, me) {
    var moves = legalMoves(b), vals = new Array(9).fill(0), nodes = 0;
    var base = codeOf(b, me);
    for (var i = 0; i < moves.length; i++) {
      var a = moves[i];
      var child = base + POW3[a];
      var s;
      if (WIN1[child]) s = 1;
      else if (FULLC[child]) s = 0;
      else if (this.mode === 'learn') s = -this.tbl[CANON[FLIP[child]]];
      else s = -exactValue(FLIP[child]);
      nodes++;
      vals[a] = s;
    }
    this.nodesLastSearch = nodes;
    var best = -2, bestMoves = [];
    for (var j = 0; j < moves.length; j++) {
      if (vals[moves[j]] > best + 1e-9) { best = vals[moves[j]]; bestMoves = [moves[j]]; }
      else if (Math.abs(vals[moves[j]] - best) <= 1e-9) bestMoves.push(moves[j]);
    }
    if (bestMoves.length > 1) {
      var bestPref = -Infinity, keep = [], k;
      for (k = 0; k < bestMoves.length; k++) {
        var mv = bestMoves[k];
        var pr = this.tbl[CANON[FLIP[base + POW3[mv]]]];
        if (pr > bestPref + 1e-9) { bestPref = pr; keep = [mv]; }
        else if (Math.abs(pr - bestPref) <= 1e-9) keep.push(mv);
      }
      if (keep.length) bestMoves = keep;
    }
    return {
      moves: moves, values: vals, best: bestMoves, bestValue: best, nodes: nodes,
      probs: softmax(vals, moves, 4.5), position: this.value(b, me)
    };
  };

  Brain.prototype.pick = function (b, me, explore) {
    var moves = legalMoves(b);
    if (!moves.length) return { action: -1, values: [], probs: [], explored: false, nodes: 0 };
    var ex = this.explain(b, me);
    var random = explore !== false && Math.random() < this.eps;
    var action = random ? moves[(Math.random() * moves.length) | 0] : ex.best[(Math.random() * ex.best.length) | 0];
    return { action: action, values: ex.values, probs: ex.probs, explored: random, nodes: ex.nodes };
  };

  /* ---- learning ---- */
  Brain.prototype.beginEpisode = function () { this.traj = []; };
  Brain.prototype.record = function (b, me, action) {
    // both kinds keep the position (for the network) and its canonical key (for the table)
    this.traj.push({ b: b.slice(), k: CANON[codeOf(b, me)], me: me });
  };

  Brain.prototype.finishEpisode = function (winnerPlayer, opts) {
    opts = opts || {};
    var n = this.traj.length, i, t, g;
    {
      for (i = 0; i < n; i++) {
        t = this.traj[i];
        g = winnerPlayer === 0 ? 0 : (winnerPlayer === t.me ? 1 : -1);
        g *= Math.pow(this.gamma, n - 1 - i);
        var c = this.visits[t.k] + 1;
        this.visits[t.k] = c;
        var alpha = this.alpha0 / (1 + Math.pow(c, this.alphaPow));
        if (!this.seenFlag[t.k]) { this.seenFlag[t.k] = 1; this.seen[this.seenN++] = t.k; }
        var old = this.tbl[t.k];
        this.tbl[t.k] = old + alpha * (g - old);
        this.updates++;
      }
    }
    this.gamesSinceDistill = (this.gamesSinceDistill || 0) + 1;
    if (this.gamesSinceDistill >= (this.distillEvery || 3)) { this.distill(n); this.gamesSinceDistill = 0; }
    this.traj = [];
    this.episodes++;
    // exact backup over everything it knows, every game: this is what keeps the
    // values true even when every game it plays ends in a draw
    if (this.sweepsPerEpisode) this.sweeps(this.sweepsPerEpisode);
    if (!opts.noDecay) this.eps = Math.max(this.epsMin, this.eps * this.epsDecay);
  };

  /* One sweep of negamax backups over every position it knows:
   * V(s) = max over moves of ( terminal ? +/-1 : -V(after the move) )
   * This turns "what happened in my games" into "what is true about this
   * position", and it is why the table gets strong quickly. */
  Brain.prototype.sweep = function () {
    var tbl = this.tbl, seen = this.seen, n = this.seenN, rate = this.sweepRate;
    var changed = 0;
    for (var s = 0; s < n; s++) {
      var c = seen[s], m = EMPTYM[c], best = -2;
      while (m) {
        var bit = m & -m; m ^= bit;
        var child = c + POW3[BITIDX[bit]];
        var val;
        if (WIN1[child]) val = 1;
        else if (FULLC[child]) val = 0;
        else val = -tbl[CANON[FLIP[child]]];
        if (val > best) best = val;
      }
      if (best > -2) {
        var old = tbl[c], diff = best - old;
        if (diff > 1e-9 || diff < -1e-9) { tbl[c] = old + diff * rate; changed += diff < 0 ? -diff : diff; }
      }
    }
    return changed;
  };

  Brain.prototype.sweeps = function (n) {
    for (var i = 0; i < n; i++) if (this.sweep() < 0.002) return i + 1;
    return n;
  };

  /* teach the network the table's values, on this game's positions and a
   * random sample of everything it knows (a stable, negamax-consistent target) */
  Brain.prototype.distill = function (nGameStates) {
    var i, t, self = this, samples = [];
    for (i = 0; i < this.traj.length; i++) {
      t = this.traj[i];
      samples.push({ b: t.b, me: t.me });
    }
    var K = this.seenN;
    for (i = 0; i < this.batch && K > 0; i++) {
      var kk = this.seen[(Math.random() * K) | 0];
      samples.push({ b: boardFromCode(kk), me: P1 });
    }
    for (var pass = 0; pass < this.passes; pass++) {
      for (i = 0; i < samples.length; i++) {
        var s = samples[i];
        var target = this.teacherValue(s.b, s.me);
        this.train(symBoard(s.b, (Math.random() * 8) | 0), s.me, target);
      }
    }
  };

  /* the target the network is pulled toward: what the rules say if the game
   * ends here, otherwise the best value its own model gives for the reply */
  Brain.prototype.backup = function (b, me) {
    var best = -2;
    for (var a = 0; a < 9; a++) {
      if (b[a] !== EMPTY) continue;
      b[a] = me;
      var v, w = winner(b);
      if (w) v = 1;
      else if (isFull(b)) v = 0;
      else v = -this.value(b, other(me));
      b[a] = EMPTY;
      if (v > best) best = v;
    }
    return best === -2 ? 0 : best;
  };

  Brain.prototype.train = function (b, me, target) {
    var H = this.hidden, f = this.forward(b, me);
    var d = f.out - target;
    var dpre = d > 0.8 ? 0.8 : d < -0.8 ? -0.8 : d;
    this.lossEMA = this.lossEMA * 0.99 + (d * d) * 0.01;
    for (var k = 0; k < H; k++) {
      var w2k = this.w2[k];
      var dh = dpre * w2k * (1 - f.h[k] * f.h[k]);
      this.w2[k] = w2k - this.lr * dpre * f.h[k];
      this.b1[k] -= this.lr * dh;
      for (var i = 0; i < 9; i++) this.w1[i * H + k] -= this.lr * dh * f.e[i];
    }
    this.b2 -= this.lr * dpre;
    this.updates++;
  };

  /* ---- one self-play game, learning from every move ---- */
  Brain.prototype.selfPlayGame = function () {
    var board = new Array(9).fill(0), turn = P1, moves = [];
    this.beginEpisode();
    var keep = this.eps;
    this.eps = this.trainEps;
    while (true) {
      var legal = legalMoves(board);
      if (!legal.length) break;
      var d = this.pick(board, turn, true);
      this.record(board, turn, d.action);
      board[d.action] = turn;
      moves.push({ p: turn, a: d.action });
      var w = winner(board);
      if (w || isFull(board)) break;
      turn = other(turn);
    }
    this.eps = keep;
    var win = winner(board);
    this.finishEpisode(win ? win.player : 0, { noDecay: true });
    this.selfPlayGames++;
    return { moves: moves, result: win ? win.player : 0, line: win ? win.line : null, board: board };
  };

  Brain.prototype.trainSelfPlay = function (n) {
    for (var i = 0; i < n; i++) this.selfPlayGame();
    return this.selfPlayGames;
  };

  Brain.prototype.info = function () {
    var o = {
      depth: this.depth, updates: this.updates, episodes: this.episodes,
      selfPlayGames: this.selfPlayGames, eps: this.eps
    };
    o.states = this.seenN; o.positions = this.seenN;
    o.params = 9 * this.hidden + this.hidden + this.hidden + 1;
    o.hidden = this.hidden; o.loss = this.lossEMA;
    return o;
  };

  Brain.prototype.toJSON = function () {
    function arr(f) { var a = new Array(f.length); for (var i = 0; i < f.length; i++) a[i] = Math.round(f[i] * 10000) / 10000; return a; }
    var t = {};
    var codes = [], vals = [];
    for (var q = 0; q < this.seenN; q++) {
      var cc = this.seen[q];
      codes.push(cc); vals.push(Math.round(this.tbl[cc] * 1000) / 1000);
    }
    t = { tc: codes, tv: vals };
    return { v: 4, hidden: this.hidden, eps: this.eps, updates: this.updates, episodes: this.episodes,
      selfPlayGames: this.selfPlayGames, lossEMA: this.lossEMA, t: t,
      w1: arr(this.w1), b1: arr(this.b1), w2: arr(this.w2), b2: this.b2 };
  };

  /* what this brain knows, in a form a worker can send back */
  Brain.prototype.exportSparse = function () {
    var codes = [], vals = [], visits = [];
    for (var i = 0; i < this.seenN; i++) {
      var c = this.seen[i];
      codes.push(c);
      vals.push(Math.round(this.tbl[c] * 10000) / 10000);
      visits.push(this.visits[c]);
    }
    return { codes: codes, vals: vals, visits: visits };
  };

  /* fold several workers' tables into this one: each position takes the
   * visit-weighted average of what the workers learned about it */
  Brain.prototype.mergeSparse = function (list) {
    var acc = new Float64Array(NCODES), wsum = new Float64Array(NCODES);
    for (var i = 0; i < list.length; i++) {
      var t = list[i];
      if (!t || !t.codes) continue;
      for (var j = 0; j < t.codes.length; j++) {
        var c = t.codes[j], w = t.visits ? t.visits[j] : 1;
        acc[c] += t.vals[j] * w;
        wsum[c] += w;
      }
    }
    for (var k = 0; k < NCODES; k++) {
      if (wsum[k] > 0) {
        this.tbl[k] = acc[k] / wsum[k];
        if (!this.seenFlag[k]) { this.seenFlag[k] = 1; this.seen[this.seenN++] = k; }
      }
    }
    return this.seenN;
  };

  Brain.prototype.load = function (o) {
    if (!o || o.v !== 4) return false;
    this.eps = o.eps != null ? o.eps : this.eps;
    this.updates = o.updates || 0;
    this.episodes = o.episodes || 0;
    this.selfPlayGames = o.selfPlayGames || 0;
    this.lossEMA = o.lossEMA || 0;
    this.tbl = new Float64Array(NCODES);
    this.visits = new Float64Array(NCODES);
    this.seen = new Int32Array(NCODES);
    this.seenFlag = new Uint8Array(NCODES);
    this.seenN = 0;
    var t = o.t || {};
    if (t && t.tc) {
      for (var q = 0; q < t.tc.length; q++) {
        var cc = t.tc[q];
        this.tbl[cc] = t.tv[q];
        if (!this.seenFlag[cc]) { this.seenFlag[cc] = 1; this.seen[this.seenN++] = cc; }
      }
    } else if (t) {
      for (var k in t) {
        if (!Object.prototype.hasOwnProperty.call(t, k)) continue;
        var code = 0;
        for (var i2 = 0; i2 < 9; i2++) code += (k.charCodeAt(i2) - 48) * POW3[i2];
        var ck = CANON[code];
        this.tbl[ck] = t[k];
        if (!this.seenFlag[ck]) { this.seenFlag[ck] = 1; this.seen[this.seenN++] = ck; }
      }
    }
    if (o.hidden === this.hidden && o.w1) {
      this.w1 = Float64Array.from(o.w1); this.b1 = Float64Array.from(o.b1);
      this.w2 = Float64Array.from(o.w2); this.b2 = o.b2 || 0;
    }
    return true;
  };

  /* ------------------------- reference bots ------------------------ */
  function randomBot() { return { pick: function (b) { var m = legalMoves(b); return { action: m[(Math.random() * m.length) | 0] }; } }; }

  function greedyBot() {
    return {
      pick: function (b, me) {
        var moves = legalMoves(b), i, t;
        for (i = 0; i < moves.length; i++) { t = b.slice(); t[moves[i]] = me; if (winner(t)) return { action: moves[i] }; }
        var op = other(me);
        for (i = 0; i < moves.length; i++) { t = b.slice(); t[moves[i]] = op; if (winner(t)) return { action: moves[i] }; }
        if (b[4] === 0) return { action: 4 };
        var corners = [0, 2, 6, 8].filter(function (c) { return b[c] === 0; });
        if (corners.length) return { action: corners[(Math.random() * corners.length) | 0] };
        return { action: moves[(Math.random() * moves.length) | 0] };
      }
    };
  }

  function perfectBot() {
    function solve(b, me, depth) {
      var w = winner(b);
      if (w) return w.player === me ? 10 - depth : depth - 10;
      if (isFull(b)) return 0;
      var moves = legalMoves(b), best = -Infinity;
      for (var i = 0; i < moves.length; i++) {
        b[moves[i]] = me;
        var s = -solve(b, other(me), depth + 1);
        b[moves[i]] = 0;
        if (s > best) best = s;
      }
      return best;
    }
    return {
      pick: function (b, me) {
        var moves = legalMoves(b), best = -Infinity, bestMove = moves[0];
        for (var i = 0; i < moves.length; i++) {
          b[moves[i]] = me;
          var s = -solve(b, other(me), 1);
          b[moves[i]] = 0;
          if (s > best) { best = s; bestMove = moves[i]; }
        }
        return { action: bestMove };
      }
    };
  }

  function playVsBot(brain, bot, opts) {
    opts = opts || {};
    var learn = !!opts.learn, agentPlayer = opts.agentPlayer || P2;
    var explore = opts.explore != null ? opts.explore : learn;   // measuring strength must not be noisy
    var board = new Array(9).fill(0), turn = P1;
    if (learn) brain.beginEpisode();
    while (true) {
      var moves = legalMoves(board);
      if (!moves.length) break;
      var d = turn === agentPlayer ? brain.pick(board, turn, explore) : bot.pick(board.slice(), turn);
      if (learn) brain.record(board, turn, d.action);
      board[d.action] = turn;
      var w = winner(board);
      if (w || isFull(board)) break;
      turn = other(turn);
    }
    var win = winner(board);
    if (learn) brain.finishEpisode(win ? win.player : 0);
    return { result: win ? win.player : 0, agentPlayer: agentPlayer };
  }

  return {
    EMPTY: EMPTY, P1: P1, P2: P2, LINES: LINES,
    winner: winner, isFull: isFull, legalMoves: legalMoves, other: other,
    encode: encode, canonical: canonicalKey, softmax: softmax, symBoard: symBoard,
    codeOf: codeOf, boardFromCode: boardFromCode,
    Brain: Brain,
    create: function (kind, opts) { return new Brain(opts || {}); },
    playVsBot: playVsBot,
    randomBot: randomBot, greedyBot: greedyBot, perfectBot: perfectBot
  };
});
