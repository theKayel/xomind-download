/* XO Mind — game rules + learning brain
 *
 * How the opponent thinks:
 *   1. it keeps a learned value V(position, player-to-move) in [-1, 1]
 *      (-1 = the player to move is losing, +1 = winning)
 *   2. to move it looks one ply ahead: for each empty cell it scores the position
 *      it would leave behind, -V(after my move), and plays the best one
 *   3. after every game it moves the values it visited toward the real result
 *      (Monte-Carlo returns, discounted), for both players, and it can train
 *      against itself
 *
 * Two honest places to keep V:
 *   'table' : a lookup table over the 8 symmetries of the board (fast, exact)
 *   'nn'    : a 9 -> H -> 1 neural network trained on the same targets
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

  /* ---------- 8 symmetries of the board ---------- */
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

  // 1 = the player to move, 2 = the other player, 0 = empty
  function encode(b, me) {
    var e = new Array(9);
    for (var i = 0; i < 9; i++) e[i] = b[i] === EMPTY ? 0 : (b[i] === me ? 1 : 2);
    return e;
  }

  // -1 / 0 / +1 input vector for the network
  function nnEncode(b, me) {
    var e = new Array(9);
    for (var i = 0; i < 9; i++) e[i] = b[i] === EMPTY ? 0 : (b[i] === me ? 1 : -1);
    return e;
  }

  function canonical(b, me) {
    var e = encode(b, me), bestKey = null, best = null;
    for (var k = 0; k < 8; k++) {
      var p = PERMS[k].p, s = '';
      for (var i = 0; i < 9; i++) s += e[p[i]];
      if (bestKey === null || s < bestKey) { bestKey = s; best = PERMS[k]; }
    }
    return { key: bestKey, inv: best.inv };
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

  function argmaxTies(moves, values) {
    var best = -Infinity, ties = [];
    for (var i = 0; i < moves.length; i++) {
      var q = values[moves[i]];
      if (q > best + 1e-9) { best = q; ties = [moves[i]]; }
      else if (Math.abs(q - best) <= 1e-9) ties.push(moves[i]);
    }
    return ties[(Math.random() * ties.length) | 0];
  }

  // apply symmetry k to a board (same position, rotated / mirrored)
  function symBoard(b, k) {
    var p = PERMS[k].p, out = new Array(9);
    for (var i = 0; i < 9; i++) out[p[i]] = b[i];
    return out;
  }

  /* ------------------------------ brain ------------------------------ */
  function Brain(opts) {
    opts = opts || {};
    this.kind = opts.kind === 'nn' ? 'nn' : 'table';
    this.gamma = opts.gamma != null ? opts.gamma : 0.97;
    this.alpha0 = opts.alpha0 != null ? opts.alpha0 : 0.5;
    this.alphaPow = opts.alphaPow != null ? opts.alphaPow : 0.7;
    this.hidden = opts.hidden || 16;
    this.lr = opts.lr != null ? opts.lr : 0.06;
    this.replay = opts.replay || 8;
    this.bufferSize = opts.bufferSize || 6000;
    this.trainSteps = opts.trainSteps || 60;
    this.batchSize = opts.batchSize || 12;
    this.epsStart = opts.epsStart != null ? opts.epsStart : 0.30;
    this.trainEps = opts.trainEps != null ? opts.trainEps : 0.30;
    this.epsMin = opts.epsMin != null ? opts.epsMin : 0.05;
    this.epsDecay = opts.epsDecay != null ? opts.epsDecay : 0.90;
    this.reset();
  }
  Brain.prototype.reset = function () {
    this.table = new Map();
    this.visits = new Map();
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
  };

  /* value of a position for the player to move */
  Brain.prototype.value = function (b, me) {
    if (this.kind === 'table') {
      var v = this.table.get(canonical(b, me).key);
      return v === undefined ? 0 : v;
    }
    return this.forward(b, me).out;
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
    return { e: e, h: h, out: s, pre: s };
  };

  /* what it thinks of every move from this position */
  Brain.prototype.explain = function (b, me) {
    var moves = legalMoves(b), vals = new Array(9).fill(0), self = this;
    for (var i = 0; i < moves.length; i++) {
      var a = moves[i], t = b.slice();
      t[a] = me;
      var w = winner(t);
      vals[a] = w ? 1 : (isFull(t) ? 0 : -self.value(t, other(me)));
    }
    return { moves: moves, values: vals, probs: softmax(vals, moves, 3.2), position: this.value(b, me) };
  };

  Brain.prototype.pick = function (b, me, explore) {
    var moves = legalMoves(b);
    if (!moves.length) return { action: -1, values: [], probs: [], explored: false };
    var ex = this.explain(b, me);
    var spread = 0;
    for (var i = 0; i < moves.length; i++) spread = Math.max(spread, Math.abs(ex.values[moves[i]]));
    var random = explore !== false && (Math.random() < this.eps || spread < 1e-6);
    var action = random ? moves[(Math.random() * moves.length) | 0] : argmaxTies(moves, ex.values);
    return { action: action, values: ex.values, probs: ex.probs, explored: random };
  };

  Brain.prototype.beginEpisode = function () { this.traj = []; };
  Brain.prototype.record = function (b, me, action) {
    if (this.kind === 'table') this.traj.push({ k: canonical(b, me).key, me: me });
    else this.traj.push({ b: b.slice(), me: me });
  };

  /* winnerPlayer: 0 = draw, else P1/P2 */
  Brain.prototype.finishEpisode = function (winnerPlayer, opts) {
    opts = opts || {};
    var n = this.traj.length, i, t, g;
    if (this.kind === 'table') {
      for (i = 0; i < n; i++) {
        t = this.traj[i];
        g = winnerPlayer === 0 ? 0 : (winnerPlayer === t.me ? 1 : -1);
        g *= Math.pow(this.gamma, n - 1 - i);
        var c = (this.visits.get(t.k) || 0) + 1;
        this.visits.set(t.k, c);
        var alpha = this.alpha0 / (1 + Math.pow(c, this.alphaPow));
        var old = this.table.get(t.k) || 0;
        this.table.set(t.k, old + alpha * (g - old));
        this.updates++;
      }
    } else {
      // store this game's experience, then review random past experience
      for (i = 0; i < n; i++) {
        t = this.traj[i];
        g = winnerPlayer === 0 ? 0 : (winnerPlayer === t.me ? 1 : -1);
        g *= Math.pow(this.gamma, n - 1 - i);
        this.buffer.push({ b: t.b, me: t.me, t: g });
      }
      while (this.buffer.length > this.bufferSize) this.buffer.shift();
      var steps = this.trainSteps, B = this.buffer.length;
      for (var st = 0; st < steps; st++) {
        for (var j = 0; j < this.batchSize; j++) {
          var e = this.buffer[(Math.random() * B) | 0];
          this.train(symBoard(e.b, (Math.random() * 8) | 0), e.me, e.t);
        }
      }
    }
    this.traj = [];
    this.episodes++;
    if (!opts.noDecay) this.eps = Math.max(this.epsMin, this.eps * this.epsDecay);
  };

  /* one gradient step of the value net toward `target` */
  Brain.prototype.train = function (b, me, target) {
    var H = this.hidden, f = this.forward(b, me);
    var d = f.out - target;
    var dpre = d;
    if (dpre > 0.8) dpre = 0.8; else if (dpre < -0.8) dpre = -0.8;
    this.lossEMA = this.lossEMA * 0.98 + (d * d) * 0.02;
    for (var k = 0; k < H; k++) {
      var w2k = this.w2[k];
      var dh = dpre * w2k * (1 - f.h[k] * f.h[k]);   // gradient into the hidden unit, before w2 moves
      this.w2[k] = w2k - this.lr * dpre * f.h[k];
      this.b1[k] -= this.lr * dh;
      for (var i = 0; i < 9; i++) this.w1[i * H + k] -= this.lr * dh * f.e[i];
    }
    this.b2 -= this.lr * dpre;
    this.updates++;
  };

  /* one full game against itself, learning from every move */
  Brain.prototype.selfPlayGame = function () {
    var board = new Array(9).fill(0), turn = P1;
    this.beginEpisode();
    while (true) {
      var moves = legalMoves(board);
      if (!moves.length) break;
      var keep = this.eps;
      this.eps = this.trainEps;
      var d = this.pick(board, turn, true);
      this.eps = keep;
      this.record(board, turn, d.action);
      board[d.action] = turn;
      var w = winner(board);
      if (w || isFull(board)) break;
      turn = other(turn);
    }
    var win = winner(board);
    this.finishEpisode(win ? win.player : 0, { noDecay: true });
    this.selfPlayGames++;
    return { result: win ? win.player : 0, board: board, line: win ? win.line : null };
  };

  Brain.prototype.trainSelfPlay = function (n) {
    for (var i = 0; i < n; i++) this.selfPlayGame();
    return this.selfPlayGames;
  };

  Brain.prototype.info = function () {
    var o = {
      kind: this.kind, updates: this.updates, episodes: this.episodes,
      selfPlayGames: this.selfPlayGames, eps: this.eps
    };
    if (this.kind === 'table') { o.states = this.table.size; o.positions = this.table.size; }
    else { o.params = 9 * this.hidden + this.hidden + this.hidden + 1; o.hidden = this.hidden; o.loss = this.lossEMA; }
    return o;
  };

  Brain.prototype.toJSON = function () {
    if (this.kind === 'table') {
      var t = {};
      this.table.forEach(function (v, k) { t[k] = Math.round(v * 1000) / 1000; });
      return { v: 2, kind: 'table', eps: this.eps, updates: this.updates, episodes: this.episodes, selfPlayGames: this.selfPlayGames, t: t };
    }
    function arr(f) { var a = new Array(f.length); for (var i = 0; i < f.length; i++) a[i] = Math.round(f[i] * 10000) / 10000; return a; }
    return { v: 2, kind: 'nn', hidden: this.hidden, eps: this.eps, updates: this.updates, episodes: this.episodes,
      selfPlayGames: this.selfPlayGames, lossEMA: this.lossEMA,
      w1: arr(this.w1), b1: arr(this.b1), w2: arr(this.w2), b2: this.b2 };
  };

  Brain.prototype.load = function (o) {
    if (!o || o.v !== 2 || o.kind !== this.kind) return false;
    this.eps = o.eps != null ? o.eps : this.eps;
    this.updates = o.updates || 0;
    this.episodes = o.episodes || 0;
    this.selfPlayGames = o.selfPlayGames || 0;
    if (o.kind === 'table') {
      this.table = new Map();
      var t = o.t || {};
      for (var k in t) if (Object.prototype.hasOwnProperty.call(t, k)) this.table.set(k, t[k]);
    } else {
      if (o.hidden !== this.hidden || !o.w1) return false;
      this.w1 = Float64Array.from(o.w1); this.b1 = Float64Array.from(o.b1);
      this.w2 = Float64Array.from(o.w2); this.b2 = o.b2 || 0;
      this.lossEMA = o.lossEMA || 0;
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

  /* one game: brain vs a bot; the brain learns if learn is set */
  function playVsBot(brain, bot, opts) {
    opts = opts || {};
    var learn = !!opts.learn, agentPlayer = opts.agentPlayer || P2;
    var board = new Array(9).fill(0), turn = P1;
    if (learn) brain.beginEpisode();
    while (true) {
      var moves = legalMoves(board);
      if (!moves.length) break;
      var d = turn === agentPlayer ? brain.pick(board, turn, true) : bot.pick(board.slice(), turn);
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
    encode: encode, canonical: canonical, softmax: softmax,
    Brain: Brain,
    create: function (kind, opts) { return new Brain(Object.assign({ kind: kind }, opts || {})); },
    playVsBot: playVsBot,
    randomBot: randomBot, greedyBot: greedyBot, perfectBot: perfectBot
  };
});
