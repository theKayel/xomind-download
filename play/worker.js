/* Training worker: plays a share of the self-play games on its own thread so
 * training can use more than one CPU core. It starts from the table the page
 * sends, and reports back what it learned. */
try {
  importScripts('ai.js');
} catch (err) {
  self.postMessage({ cmd: 'error', message: 'importScripts: ' + err.message });
}

var brain = null;

self.onerror = function (msg) {
  self.postMessage({ cmd: 'error', message: 'worker: ' + msg });
};

self.onmessage = function (e) {
  var d = e.data;
  if (d.cmd !== 'train') return;
  try {
    brain = XOAI.create('table', d.opts || {});
    if (d.table && d.table.codes && d.table.codes.length) brain.load({ tc: d.table.codes, tv: d.table.vals });
    var total = d.games | 0;
    var batch = 50;
    var done = 0;
    var lastGame = null;
    while (done < total) {
      var n = Math.min(batch, total - done);
      for (var i = 0; i < n; i++) lastGame = brain.selfPlayGame();
      done += n;
      self.postMessage({ cmd: 'progress', done: done, game: lastGame });
    }
    var out = brain.exportSparse();
    self.postMessage({ cmd: 'done', done: done, table: out, positions: brain.seenN, updates: brain.updates });
  } catch (err) {
    self.postMessage({ cmd: 'error', message: 'train: ' + err.message });
  }
};
