    (async function main() {
      'use strict';

      const $ = (id) => document.getElementById(id);
      const now = () => new Date().toLocaleTimeString();

      const LS = {
        languageMeta: 'enhanced-ai-ultra-language-meta-v3',
        tabularMeta: 'enhanced-ai-ultra-tabular-meta-v3'
      };

      const state = {
        languageModel: null,
        tabularModel: null,
        mobileNet: null,
        imageCacheKey: null,
        imageEmbedding: null,
        languageMeta: null,
        tabularMeta: null,
        rows: [],
        columns: [],
        lastTrainingVectors: null,
        lastHoldout: null,
        lastImportance: null,
        logs: []
      };

      window.languageModel = null;
      window.tabularModel = null;
      window.appendLog = appendLog;

      function appendLog(message, level = 'info') {
        const entry = `[${now()}] ${message}`;
        state.logs.push(entry);
        const div = document.createElement('div');
        div.className = `log-${level}`;
        div.textContent = entry;
        div.hidden = !entry.toLowerCase().includes($('log-filter')?.value.toLowerCase() || '');
        $('logs').appendChild(div);
        $('logs').scrollTop = $('logs').scrollHeight;
      }

      function setOutput(id, text) {
        $(id).textContent = text;
      }

      function setProgress(id, value) {
        $(id).style.width = `${Math.max(0, Math.min(100, value))}%`;
      }

      function downloadText(filename, text, type = 'text/plain') {
        const blob = new Blob([text], { type });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        a.click();
        setTimeout(()=>URL.revokeObjectURL(url),30000);
      }

      function safeNumber(value, fallback) {
        const n = Number(value);
        return Number.isFinite(n) ? n : fallback;
      }

      function shuffleInPlace(arr, seed = 1337) {
        // Deterministic tiny PRNG so runs are easier to reproduce.
        let s = seed >>> 0;
        const rand = () => {
          s ^= s << 13; s ^= s >>> 17; s ^= s << 5;
          return ((s >>> 0) / 4294967296);
        };
        for (let i = arr.length - 1; i > 0; i--) {
          const j = Math.floor(rand() * (i + 1));
          [arr[i], arr[j]] = [arr[j], arr[i]];
        }
        return arr;
      }

      function setOptimizerLearningRate(model, lr) {
        const opt = model && model.optimizer;
        if (!opt) return;
        if (typeof opt.setLearningRate === 'function') opt.setLearningRate(lr);
        else if (opt.learningRate != null) opt.learningRate = lr;
      }

      function computeScheduledLearningRate(baseLr, epoch, epochs, schedule, plateauState) {
        const t = Math.max(0, Math.min(1, epoch / Math.max(1, epochs - 1)));
        if (schedule === 'cosine') return baseLr * (0.08 + 0.92 * 0.5 * (1 + Math.cos(Math.PI * t)));
        if (schedule === 'onecycle') {
          if (t < 0.3) return baseLr * (0.1 + 2.9 * (t / 0.3));
          return baseLr * (3.0 - 2.9 * ((t - 0.3) / 0.7));
        }
        if (schedule === 'plateau') return baseLr * Math.pow(0.5, plateauState.reductions || 0);
        return baseLr;
      }

      // Layer weights returned by getWeights belong to the live model. Only the
      // explicit cloneWeights checkpoints below can be disposed separately.
      function flattenWeightsData(model) {
        const weights=model.getWeights();
        const vector=new Float32Array(weights.reduce((n,w)=>n+w.size,0));
        let offset=0;
        for(const w of weights){vector.set(w.dataSync(),offset);offset+=w.size;}
        return vector;
      }

      function relativeWeightDrift(baseVec, model) {
        if (!baseVec?.length) return NaN;
        let num=0,den=0,offset=0;
        for(const w of model.getWeights()){
          const data=w.dataSync();
          for(let j=0;j<data.length;j++){
            const old=baseVec[offset++],delta=data[j]-old;
            num+=delta*delta;den+=old*old;
          }
        }
        return Math.sqrt(num)/(Math.sqrt(den)+1e-9);
      }

      function cloneWeights(model) {
        return model.getWeights().map(w => w.clone());
      }

      function disposeWeights(weights) {
        if (weights) weights.forEach(w => w.dispose());
      }

      async function liveHoldoutProbe(model, meta, X, y) {
        if (!X || !X.length || !y || !y.length) return [NaN, NaN];
        const sampleN = Math.min(64, X.length);
        const xs = X.slice(0, sampleN);
        const ys = y.slice(0, sampleN);
        const pred = await predictArray(model, xs);
        if (meta.taskType === 'classification') {
          const probs = pred.map(r => Array.isArray(r) ? r : [r]);
          const labelCount = Object.keys(meta.labelMap).length;
          const met = classificationMetrics(probs, ys, labelCount);
          return [met.accuracy, met.avgConfidence];
        }
        const values = pred.map(r => Array.isArray(r) ? r[0] : r);
        const met = regressionMetrics(values, ys);
        return [met.mae, met.residualStd];
      }

      function makeTrainingReport(history, meta) {
        if (!history || !history.length) return 'No training report yet.';
        const last = history[history.length - 1];
        const bestVal = history.reduce((best, h) => Number.isFinite(h.valLoss) && h.valLoss < best.valLoss ? h : best, { valLoss: Infinity, epoch: null });
        const lossStart = history[0].loss;
        const lossEnd = last.loss;
        const improvement = Number.isFinite(lossStart) && Number.isFinite(lossEnd) ? ((lossStart - lossEnd) / Math.max(1e-9, Math.abs(lossStart))) * 100 : NaN;
        const gap = Number.isFinite(last.valLoss) && Number.isFinite(last.loss) ? last.valLoss - last.loss : NaN;
        let verdict = 'Stable';
        if (Number.isFinite(gap) && gap > Math.abs(last.loss) * 0.35) verdict = 'Validation loss exceeds training loss by over 35%. Check for overfitting or a difficult validation split.';
        else if (Number.isFinite(improvement) && improvement < 5) verdict = 'Possible underfitting or learning-rate issue: loss barely moved.';
        else if (Number.isFinite(gap) && gap < -Math.abs(last.loss) * 0.15) verdict = 'Validation loss is lower. Dropout, regularisation or a small validation set may explain the difference.';
        const lines = [
          `Architecture: ${meta.architecture || 'unknown'} (${meta.taskType})`,
          `Epochs actually run: ${history.length}`,
          `Final loss: ${Number(last.loss).toFixed(5)}`,
          `Best val loss: ${Number.isFinite(bestVal.valLoss) ? bestVal.valLoss.toFixed(5) + ' at epoch ' + bestVal.epoch : 'n/a'}`,
          `Loss improvement: ${Number.isFinite(improvement) ? improvement.toFixed(2) + '%' : 'n/a'}`,
          `Final generalization gap: ${Number.isFinite(gap) ? gap.toFixed(5) : 'n/a'}`,
          `Final LR: ${Number.isFinite(last.lr) ? last.lr.toExponential(3) : 'n/a'}`,
          `Speed: ${Number.isFinite(last.rowsPerSec) ? last.rowsPerSec.toFixed(1) + ' rows/s' : 'n/a'}`,
          `Diagnosis: ${verdict}`
        ];
        return lines.join('\n');
      }

