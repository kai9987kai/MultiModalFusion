      // ---------- CSV / tabular model ----------
      function isMissing(value) {
        return value == null || /^(?:na|n\/a|null|nan)?$/i.test(String(value).trim());
      }

      function parseCSVText(text) {
        // Parse arrays first. A duplicate or empty column must never silently shadow another one.
        const parsed = Papa.parse(String(text).replace(/^\uFEFF/, ''), { skipEmptyLines: 'greedy' });
        const error = parsed.errors.find(e => e.code !== 'UndetectableDelimiter');
        if (error) throw new Error('CSV ' + error.message + (error.row == null ? '' : ' (record ' + (error.row + 1) + ')'));
        const names = (parsed.data.shift() || []).map(v => v.trim());
        if (names.length < 2) throw new Error('Use a header and at least two CSV columns.');
        if (names.some(name => !name) || new Set(names).size !== names.length)
          throw new Error('Give every column a nonempty, unique name.');
        const rows = [];
        let short = 0;
        for (const [idx, fields] of parsed.data.entries()) {
          if (fields.length > names.length) throw new Error('Record ' + (idx + 2) + ' has more fields than the CSV header. Quote values containing commas.');
          if (!fields.some(value => !isMissing(value))) continue;
          if (fields.length < names.length) short++;
          rows.push(Object.fromEntries(names.map((name, j) => [name, fields[j] ?? ''])));
        }
        if (short) appendLog('Filled absent trailing columns on ' + short + ' records.', 'warn');
        if (!rows.length) throw new Error('No data rows found under the CSV header.');
        return rows;
      }

      async function parseCSVFile(file) {
        const text = await file.text();
        return parseCSVText(text);
      }

      function populateLabelSelect(columns) {
        const select = $('label-column');
        select.innerHTML = '';
        columns.forEach((col, i) => {
          const opt = document.createElement('option');
          opt.value = col;
          opt.textContent = col;
          if (i === columns.length - 1) opt.selected = true;
          select.appendChild(opt);
        });
      }

      function renderPreview(rows, columns) {
        if (!rows.length) {
          $('dataset-preview').innerHTML = '<div class="output small">No rows found.</div>';
          return;
        }
        const sample = rows.slice(0, 30);
        const html = [`<table><thead><tr>${columns.map(c => `<th>${escapeHtml(c)}</th>`).join('')}</tr></thead><tbody>`];
        sample.forEach(row => {
          html.push(`<tr>${columns.map(c => `<td>${escapeHtml(row[c])}</td>`).join('')}</tr>`);
        });
        html.push('</tbody></table>');
        $('dataset-preview').innerHTML = html.join('');
      }

      function escapeHtml(v) {
        return String(v ?? '').replace(/[&<>"]/g, s => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[s]));
      }

      function detectColumnTypes(rows, featureCols) {
        const types = Object.create(null);
        for (const col of featureCols) {
          let total = 0, numeric = 0;
          for (const row of rows) {
            const v = row[col];
            if (isMissing(v)) continue;
            total++;
            if (Number.isFinite(Number(v))) numeric++;
          }
          types[col] = total > 0 && numeric / total >= 0.9 ? 'numeric' : 'categorical';
        }
        return types;
      }

      function median(values) {
        const arr = values.filter(Number.isFinite).sort((a, b) => a - b);
        if (!arr.length) return 0;
        const mid = Math.floor(arr.length / 2);
        return arr.length % 2 ? arr[mid] : (arr[mid - 1] + arr[mid]) / 2;
      }

      function mode(values) {
        const counts = new Map();
        values.forEach(v => counts.set(v, (counts.get(v) || 0) + 1));
        let best = '__MISSING__', n = -1;
        counts.forEach((count, value) => { if (count > n) { best = value; n = count; } });
        return best;
      }

      function hashString(str, buckets) {
        let h = 2166136261;
        for (let i = 0; i < str.length; i++) {
          h ^= str.charCodeAt(i);
          h += (h << 1) + (h << 4) + (h << 7) + (h << 8) + (h << 24);
        }
        return Math.abs(h >>> 0) % buckets;
      }

      function createTabularMeta(rows, labelCol, taskType, omitted = []) {
        const featureCols = state.columns.filter(c => c !== labelCol && !omitted.includes(c));
        const colTypes = detectColumnTypes(rows, featureCols);
        const meta = {
          schemaVersion: 5,
          createdAt: new Date().toISOString(),
          labelCol,
          taskType,
          featureCols,
          colTypes,
          numericStats: Object.create(null),
          encoders: Object.create(null),
          vectorNames: [],
          labelMap: null,
          reverseLabelMap: null,
          minFeatures: null,
          maxFeatures: null
        };

        for (const col of featureCols) {
          if (colTypes[col] === 'numeric') {
            const vals = rows.filter(r => !isMissing(r[col])).map(r => Number(r[col])).filter(Number.isFinite);
            meta.numericStats[col] = {
              median: median(vals),
              min: vals.length ? vals.reduce((a,b) => Math.min(a,b), Infinity) : 0,
              max: vals.length ? vals.reduce((a,b) => Math.max(a,b), -Infinity) : 0,
              mean: vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : 0
            };
            meta.vectorNames.push(col);
          } else {
            const values = rows.filter(r => !isMissing(r[col])).map(r => String(r[col]).trim());
            const unique = [...new Set(values)].sort();
            if (unique.length <= 30) {
              let other = '__OTHER__';
              while (unique.includes(other)) other += '_';
              const levels = [...unique, other];
              meta.encoders[col] = { type: 'onehot', levels, other, mode: mode(values) };
              levels.forEach(level => meta.vectorNames.push(`${col}=${level}`));
            } else {
              const buckets = 16;
              meta.encoders[col] = { type: 'hash', buckets, mode: mode(values), uniqueCount: unique.length };
              for (let i = 0; i < buckets; i++) meta.vectorNames.push(`${col}#hash${i}`);
            }
          }
        }

        if (taskType === 'classification') {
          const labels = rows.map(r => String(r[labelCol]).trim()).filter(v => !isMissing(v));
          const uniqueLabels = [...new Set(labels)].sort();
          meta.labelMap = Object.fromEntries(uniqueLabels.map((label, i) => [label, i]));
          meta.reverseLabelMap = Object.fromEntries(uniqueLabels.map((label, i) => [i, label]));
        }
        return meta;
      }

      function vectorizeRow(row, meta) {
        const vector = [];
        for (const col of meta.featureCols) {
          if (meta.colTypes[col] === 'numeric') {
            const n = isMissing(row[col]) ? NaN : Number(row[col]);
            vector.push(Number.isFinite(n) ? n : meta.numericStats[col].median);
          } else {
            const enc = meta.encoders[col];
            const raw = isMissing(row[col]) ? enc.mode : String(row[col]).trim();
            if (enc.type === 'onehot') {
              const levels = enc.levels;
              const idx = levels.includes(raw) ? levels.indexOf(raw) : levels.indexOf(enc.other ?? '__OTHER__');
              for (let i = 0; i < levels.length; i++) vector.push(i === idx ? 1 : 0);
            } else {
              const arr = new Array(enc.buckets).fill(0);
              arr[hashString(raw, enc.buckets)] = 1;
              vector.push(...arr);
            }
          }
        }
        return vector;
      }

      function buildFeatureMatrix(rows, meta) {
        const X = [];
        const y = [];
        let skipped = 0;
        for (const row of rows) {
          const rawLabel = row[meta.labelCol];
          if (isMissing(rawLabel)) { skipped++; continue; }
          let label;
          if (meta.taskType === 'classification') {
            label = meta.labelMap[String(rawLabel).trim()];
            if (label === undefined) { skipped++; continue; }
          } else {
            label = Number(rawLabel);
            if (!Number.isFinite(label)) { skipped++; continue; }
          }
          X.push(vectorizeRow(row, meta));
          y.push(label);
        }
        appendLog(`Vectorized ${X.length} rows, skipped ${skipped}. Final feature dimension=${meta.vectorNames.length}.`, skipped ? 'warn' : 'good');
        return { X, y };
      }

      function normalizeMatrix(X, meta, fit = false) {
        if (fit) {
          const dim = X[0].length;
          const min = new Array(dim).fill(Infinity);
          const max = new Array(dim).fill(-Infinity);
          X.forEach(row => row.forEach((v, i) => { if (v < min[i]) min[i] = v; if (v > max[i]) max[i] = v; }));
          meta.minFeatures = min.map(v => Number.isFinite(v) ? v : 0);
          meta.maxFeatures = max.map(v => Number.isFinite(v) ? v : 1);
        }
        return X.map(row => row.map((v, i) => {
          const denom = (meta.maxFeatures[i] - meta.minFeatures[i]) || 1;
          return (v - meta.minFeatures[i]) / denom;
        }));
      }

      function mean(values) { return values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0; }

      function std(values) {
        if (values.length < 2) return 0;
        const m = mean(values);
        return Math.sqrt(mean(values.map(v => (v - m) ** 2)));
      }

      function quantile(values, q) {
        const arr = values.filter(Number.isFinite).slice().sort((a, b) => a - b);
        if (!arr.length) return 0;
        const pos = Math.min(arr.length - 1, Math.max(0, Math.ceil(q * arr.length) - 1));
        return arr[pos];
      }

      function classificationMetrics(probs, labels, labelCount) {
        // Preserve all class-level counts while keeping the visible matrix small.
        const matrixSize = Math.min(labelCount, 32);
        const grouped = matrixSize < labelCount;
        const matrix = Array.from({length:matrixSize}, () => Array(matrixSize).fill(0));
        const sparse = grouped ? new Map() : null;
        const actual = new Uint32Array(labelCount), predicted = new Uint32Array(labelCount), hits = new Uint32Array(labelCount);
        let correct = 0, nll = 0, totalConfidence = 0;
        for (let i = 0; i < probs.length; i++) {
          const row = probs[i], truth = labels[i];
          let pred = 0;
          for (let k = 1; k < row.length; k++) if (row[k] > row[pred]) pred = k;
          actual[truth]++;
          predicted[pred]++;
          if (truth === pred) { hits[pred]++; correct++; }
          matrix[Math.min(matrixSize-1,truth)][Math.min(matrixSize-1,pred)]++;
          if (grouped) {
            const key = truth * labelCount + pred;
            sparse.set(key, (sparse.get(key) || 0) + 1);
          }
          nll -= Math.log(Math.max(1e-9,row[truth]));
          totalConfidence += row[pred];
        }
        const fByClass = [];
        for (let k = 0; k < labelCount; k++) {
          const count = actual[k] + predicted[k];
          if (count) fByClass.push(2*hits[k]/count);
        }
        const n = labels.length || 1;
        const stats = {macroF1:mean(fByClass),accuracy:correct/n,nll:nll/n,avgConfidence:totalConfidence/n,matrix};
        if (grouped) stats.sparseConfusion = Array.from(sparse, ([key,count]) => [Math.floor(key/labelCount),key%labelCount,count]);
        return stats;
      }

      function regressionMetrics(preds, labels) {
        const errors = preds.map((p, i) => p - labels[i]);
        const abs = errors.map(Math.abs);
        const mse = mean(errors.map(e => e * e));
        const yMean = mean(labels);
        const ssRes = errors.reduce((s, e) => s + e * e, 0);
        const ssTot = labels.reduce((s, y) => s + (y - yMean) ** 2, 0);
        return { mse, rmse: Math.sqrt(mse), mae: mean(abs), r2: ssTot ? 1 - ssRes / ssTot : null, residualStd: std(errors) };
      }

      function originalTargets(arr, scale) {
        if (scale) for (const row of arr) row[0] = row[0] * scale.sd + scale.mean;
        if (arr.some(row => row.some(v => !Number.isFinite(v)))) {
          throw new Error('Non-finite prediction. Check feature ranges and reduce the learning rate.');
        }
        return arr;
      }

      async function predictArray(model, X) {
        const result = [];
        for (let i = 0; i < X.length; i += 512) {
          const out = tf.tidy(() => model.predict(tf.tensor2d(X.slice(i, i + 512))));
          try { result.push(...originalTargets(await out.array(), model.targetScale)); }
          finally { out.dispose(); }
        }
        return result;
      }

      function tabularSplits(rows, options) {
        const {labelCol, taskType, seed, valSplit, testSplit, calibrationSplit} = options;
        if (![valSplit,testSplit,calibrationSplit].every(v=>Number.isFinite(v)&&v>=0&&v<1)) throw new Error('Invalid split fractions.');
        const classes = taskType === 'classification';
        const valid = rows.filter(r => !isMissing(r[labelCol]) && (classes || Number.isFinite(+r[labelCol])));
        if (valid.length < 4) throw new Error('At least four usable labelled rows are required.');
        const labels = classes ? new Set(valid.map(r => String(r[labelCol]).trim())) : null;
        if (classes && labels.size < 2) throw new Error('Classification requires two or more label classes.');
        if (valSplit + testSplit + calibrationSplit >= 1) {
          throw new Error('Validation, test and calibration fractions must sum to less than one.');
        }
        const count = ratio => ratio > 0 ? Math.max(1, Math.round(valid.length * ratio)) : 0;
        let va = count(valSplit), te = count(testSplit), ca = count(calibrationSplit);
        const minTrain = Math.max(2, labels?.size || 0);
        if (valid.length < 10 && valid.length - va - te - ca < minTrain && ca) {
          ca = 0;
          appendLog('Calibration omitted to keep training rows for this tiny dataset.', 'warn');
        }
        if (valid.length - va - te - ca < minTrain)
          throw new Error(`Reduce the split fractions to leave at least ${minTrain} training rows, or check the label type.`);

        // Random disjoint partitions. Only move rows when a class would have no training example.
        shuffleInPlace(valid, seed);
        const start = te + va + ca;
        const key = row => String(row[labelCol]).trim();
        let swaps = 0;
        if (classes) {
          const counts = new Map();
          for (let i = start; i < valid.length; i++) counts.set(key(valid[i]), (counts.get(key(valid[i])) || 0) + 1);
          for (let i = 0; i < start; i++) {
            if (counts.has(key(valid[i]))) continue;
            const j = valid.findIndex((r,k) => k >= start && counts.get(key(r)) > 1);
            counts.set(key(valid[j]), counts.get(key(valid[j])) - 1);
            counts.set(key(valid[i]), 1);
            [valid[i], valid[j]] = [valid[j], valid[i]];
            swaps++;
          }
        }
        return {
          train: valid.slice(start), validation: valid.slice(te, te + va),
          test: valid.slice(0,te), calibration: valid.slice(te + va,start),
          skipped: rows.length - valid.length, swaps
        };
      }

      const tabNumber = (n, digits = 4) => Number.isFinite(n) ? n.toLocaleString('en-GB', {maximumFractionDigits: digits}) : '—';
      const tabPercent = n => Number.isFinite(n) ? tabNumber(100 * n, 2) + '%' : '—';

      async function calibrateUncertainty(model, meta, X, y) {
        meta.uncertainty = null;
        if (!X.length) return 'No separate calibration rows. Set a calibration fraction to enable prediction sets and intervals.';
        const pred = await predictArray(model, X);
        const classification = meta.taskType === 'classification';
        const errors = pred.map((row, i) => classification ? 1 - row[y[i]] : Math.abs(row[0] - y[i]));
        const n = errors.length;
        const alpha = meta.alpha;
        // Finite-sample split conformal quantile. A rank beyond n represents +infinity.
        const rank = Math.ceil((n + 1) * (1 - alpha) - Number.EPSILON * (n + 1));
        const trivial = rank > n;
        const q90 = trivial ? (classification ? 1 : null) : errors.sort((a,b) => a-b)[rank - 1];
        meta.uncertainty = {
          type: classification ? 'classification_conformal' : 'regression_residual_conformal',
          q90, alpha, holdoutN: n, rank, trivial
        };
        const lines = [`${tabPercent(1-alpha)} nominal coverage · ${n} calibration rows · rank ${rank}`];
        if (trivial) lines.push(`Too few calibration rows for a finite cutoff. ${classification ? 'All labels included.' : 'Unbounded interval.'} Use at least ${Math.ceil(1 / alpha - 1 - 1e-10)} calibration rows at this alpha.`);
        else lines.push(classification ? `Include labels with probability ≥ ${tabNumber(1-q90,6)} (score quantile ${tabNumber(q90,6)}).` : `Add and subtract ${tabNumber(q90,6)} from each prediction.`);
        lines.push('Coverage assumes exchangeable data. Small or shifted samples can give misleading results.');
        if (meta.classSwaps) lines.push('Class balancing changed the split. Treat coverage as exploratory.');
        return lines.join('\n');
      }

      async function evaluateTabular(model, meta, training, validation, test) {
        const split = test.y.length ? 'test' : validation.y.length ? 'validation' : 'train';
        const { X, y } = split === 'test' ? test : split === 'validation' ? validation : training;
        const pred = await predictArray(model, X);
        const classification = meta.taskType === 'classification';
        const u = meta.uncertainty;
        const metric = classification ? 'accuracy' : 'mae';
        const stats = classification ? classificationMetrics(pred, y, pred[0].length)
          : regressionMetrics(pred.map(r => r[0]), y);
        const score = stats[metric];
        const reference = classification ? mode(training.y) : median(training.y);
        const baseline = mean(y.map(v => classification ? Number(v === reference) : Math.abs(v - reference)));
        const improvement = classification ? score - baseline : baseline - score;
        const coverage = u && split === 'test' ? mean(pred.map((p,i) => Number(u.trivial ||
          (classification ? 1-p[y[i]] : Math.abs(p[0]-y[i])) <= u.q90))) : null;
        const metrics = {taskType: meta.taskType, split, n: y.length, metric, score, baseline, improvement, ...stats, coverage};
        if (!classification) {
          metrics.residuals = pred.slice(0,20).map(([value],i) => ({ actual: y[i], predicted: value, residual: value - y[i] }));
        }
        return metrics;
      }

      function tabularSummary(meta) {
        const m = meta.metrics;
        if (!m) return 'Evaluation unavailable for this model.';
        const classes = meta.taskType === 'classification';
        const fmt = classes ? tabPercent : tabNumber;
        const counts = meta.splitCounts;
        const lines = [
          `${m.split === 'test' ? 'Test' : m.split === 'validation' ? 'Validation' : 'Training'} ${classes ? 'accuracy' : 'MAE'} ${fmt(m.score)} · ${m.n} rows`,
          `Training ${classes ? 'majority-class' : 'median'} baseline ${fmt(m.baseline)} · ${m.improvement >= 0 ? '+' : '−'}${classes ? tabNumber(100*Math.abs(m.improvement),2)+' pp' : tabNumber(Math.abs(m.improvement))} improvement`,
          classes ? `Macro F1 ${tabNumber(m.macroF1)} · NLL ${tabNumber(m.nll)} · Mean confidence ${tabPercent(m.avgConfidence)}`
                  : `MSE ${tabNumber(m.mse)} · RMSE ${tabNumber(m.rmse)} · R² ${tabNumber(m.r2)} · Residual SD ${tabNumber(m.residualStd)}`,
          `Train ${counts.train} · Validation ${counts.validation} · Calibration ${counts.calibration} · Test ${counts.test} · Skipped ${counts.skipped}`
        ];
        if (m.split !== 'test') lines.push('No independent test. This score can overstate generalisation.');
        if (m.n < 30) lines.push('Small evaluation sample. Treat these results as exploratory.');
        if (m.coverage != null && !meta.uncertainty?.trivial) lines.push(`Observed test coverage ${tabPercent(m.coverage)}`);
        if (meta.classSwaps) lines.push(`Adjusted ${meta.classSwaps} split assignment(s) to keep all classes in training.`);
        return lines.join('\n');
      }

      function renderTabularEvaluation(meta) {
        const panel = $('evaluation-output');
        panel.textContent = tabularSummary(meta);
        const m = meta.metrics;
        if (!m) return;
        const table = document.createElement('table');
        const caption = table.createCaption();
        const heading = table.createTHead().insertRow(), body = table.createTBody();
        const header = (row,label) => {
          const th = document.createElement('th');
          th.textContent = label;
          row.appendChild(th);
        };
        if (m.matrix) {
          const names = m.matrix.map((_,i) => meta.reverseLabelMap[i]);
          caption.textContent = 'Confusion matrix · actual rows and predicted columns';
          if (m.sparseConfusion) {
            names[names.length-1] = 'Remaining classes';
            const exportBtn = document.createElement('button');
            exportBtn.textContent = 'Export full confusion counts';
            exportBtn.addEventListener('click', () => {
              const counts = m.sparseConfusion.map(([a,p,count]) => [meta.reverseLabelMap[a],meta.reverseLabelMap[p],count]);
              downloadText('confusion-counts.csv', Papa.unparse([['Actual','Predicted','Nonzero count'],...counts], {escapeFormulae:true}),'text/csv');
            });
            panel.append(document.createElement('br'),exportBtn);
          }
          ['Actual', ...names].forEach(name => header(heading, name));
          m.matrix.forEach((values,i) => {
            const row = body.insertRow();
            header(row, names[i]);
            const total = values.reduce((a,b) => a+b,0);
            values.forEach((value,j) => {
              const td = row.insertCell();
              td.textContent = value;
              if (value) {
                const fill = i === j ? 'var(--good)' : 'var(--warn)';
                td.style.background = `color-mix(in srgb, ${fill} ${Math.round(10 + 20 * value / total)}%, transparent)`;
              }
            });
          });
        } else if (m.residuals) {
          caption.textContent = `Residuals · predicted minus actual · first ${m.residuals.length} of ${m.n}`;
          ['Actual','Predicted','Residual'].forEach(name => header(heading, name));
          m.residuals.forEach(r => {
            const row = body.insertRow();
            [r.actual,r.predicted,r.residual].forEach(v => { row.insertCell().textContent = tabNumber(v,3); });
          });
        } else return;
        const wrap = document.createElement('div');
        wrap.style.cssText = 'max-width:100%;overflow:auto;max-height:320px;margin-top:14px;white-space:nowrap';
        wrap.appendChild(table);
        panel.appendChild(wrap);
      }

      function aggregateQualityWarnings() {
        if (!state.rows.length) return 'No dataset loaded.';
        const warnings = [];
        const seen = new Set();
        let duplicates = 0;
        for (const row of state.rows) {
          const key = JSON.stringify(row);
          if (seen.has(key)) duplicates++; else seen.add(key);
        }
        if (duplicates) warnings.push(`Duplicate rows detected: ${duplicates}`);
        for (const col of state.columns) {
          const vals = state.rows.map(r => r[col]);
          const missingRatio = vals.filter(isMissing).length / vals.length;
          const unique = new Set(vals.filter(v => !isMissing(v)).map(v => String(v))).size;
          const numericVals = vals.filter(v => !isMissing(v)).map(Number).filter(Number.isFinite);
          if (unique <= 1) warnings.push(`${col}: no variation among observed values.`);
          if (missingRatio > 0.25) warnings.push(`${col}: high missing ratio ${(missingRatio * 100).toFixed(1)}%`);
          if (/(?:^|[ _-])(?:id|uuid|email|phone|name)(?:$|[ _-])/i.test(col) && unique / vals.length > 0.8) warnings.push(`${col}: may be identifier-like and could overfit.`);
          if (numericVals.length > 4) {
            const m = mean(numericVals), sd = std(numericVals);
            const outliers = sd ? numericVals.filter(v => Math.abs(v - m) > 3 * sd).length : 0;
            if (outliers) warnings.push(`${col}: ${outliers} rough z-score outlier(s).`);
          }
        }
        const label = $('label-column').value;
        state.possibleLeaks=[];
        if ($('task-type').value === 'classification' && state.rows.length > 5) {
          const targets = new Set(state.rows.map(r=>r[label]));
          for (const col of state.columns.filter(c=>c !== label)) {
            const lookup = new Map();
            const exact = state.rows.every(r => {
              const value = r[col];
              if (isMissing(value) || (lookup.has(value) && lookup.get(value)!==r[label])) return false;
              lookup.set(value,r[label]);
              return true;
            });
            if (targets.size > 1 && exact && lookup.size <= state.rows.length/2) {
              state.possibleLeaks.push(col);
              warnings.push(col+' perfectly identifies '+label+' in this sample. Check for label leakage.');
            }
          }
        }
        return warnings.length ? warnings.map(w => `• ${w}`).join('\n') : 'No major quality warnings found. Still validate labels, leakage, and train/test split manually.';
      }

      function updateQualityOutput() {
        const summary = aggregateQualityWarnings();
        setOutput('quality-output', summary);
      }

      function createTabularModel(inputDim, taskType, labelCount, hiddenUnits, lr, architecture = 'residual', dropoutRate = 0.12, seed = 2026) {
        let nextSeed = seed;
        const dense = config => tf.layers.dense({ ...config, kernelInitializer: tf.initializers.glorotUniform({seed: ++nextSeed}) });
        const input = tf.input({ shape: [inputDim], name: 'tabular_vector' });
        const drop = Math.max(0, Math.min(0.6, dropoutRate));
        let x;

        if (architecture === 'compact') {
          x = dense({ units: Math.max(8, Math.floor(hiddenUnits / 2)), activation: 'relu', kernelRegularizer: tf.regularizers.l2({ l2: 1e-5 }), name: 'compact_dense_1' }).apply(input);
          x = tf.layers.dropout({ rate: drop, name: 'compact_dropout' }).apply(x);
          x = dense({ units: Math.max(6, Math.floor(hiddenUnits / 4)), activation: 'relu', name: 'compact_dense_2' }).apply(x);
        } else if (architecture === 'wide') {
          x = dense({ units: hiddenUnits * 2, activation: 'relu', kernelRegularizer: tf.regularizers.l2({ l2: 2e-5 }), name: 'wide_dense_1' }).apply(input);
          x = tf.layers.batchNormalization({ name: 'wide_bn_1' }).apply(x);
          x = tf.layers.dropout({ rate: Math.min(0.6, drop + 0.08), name: 'wide_dropout_1' }).apply(x);
          x = dense({ units: hiddenUnits, activation: 'relu', name: 'wide_dense_2' }).apply(x);
          x = tf.layers.dropout({ rate: drop, name: 'wide_dropout_2' }).apply(x);
        } else if (architecture === 'gated') {
          const a = dense({ units: hiddenUnits, activation: 'relu', kernelRegularizer: tf.regularizers.l2({ l2: 2e-5 }), name: 'gated_value' }).apply(input);
          const g = dense({ units: hiddenUnits, activation: 'sigmoid', name: 'gated_gate' }).apply(input);
          x = tf.layers.multiply({ name: 'gated_feature_product' }).apply([a, g]);
          x = tf.layers.layerNormalization({ name: 'gated_layer_norm' }).apply(x);
          x = tf.layers.dropout({ rate: drop, name: 'gated_dropout_1' }).apply(x);
          const refine = dense({ units: hiddenUnits, activation: 'relu', name: 'gated_refine' }).apply(x);
          x = tf.layers.add({ name: 'gated_residual_add' }).apply([x, refine]);
        } else {
          const h1 = dense({ units: hiddenUnits, activation: 'relu', kernelRegularizer: tf.regularizers.l2({ l2: 1e-5 }), name: 'res_dense_1' }).apply(input);
          const h1n = tf.layers.batchNormalization({ name: 'res_bn_1' }).apply(h1);
          const h1d = tf.layers.dropout({ rate: drop, name: 'res_dropout_1' }).apply(h1n);
          const h2 = dense({ units: hiddenUnits, activation: 'relu', name: 'res_dense_2' }).apply(h1d);
          const skip = dense({ units: hiddenUnits, activation: 'linear', name: 'res_skip_projection' }).apply(input);
          x = tf.layers.add({ name: 'residual_add' }).apply([h2, skip]);
          x = tf.layers.layerNormalization({ name: 'res_layer_norm' }).apply(x);
          x = tf.layers.dropout({ rate: Math.max(0, drop / 2), name: 'res_dropout_2' }).apply(x);
        }

        const head = dense({ units: Math.max(8, Math.floor(hiddenUnits / 3)), activation: 'relu', name: 'prediction_head' }).apply(x);
        const output = taskType === 'classification'
          ? dense({ units: labelCount, activation: 'softmax', name: 'class_probs' }).apply(head)
          : dense({ units: 1, name: 'regression_value' }).apply(head);
        const model = tf.model({ inputs: input, outputs: output, name: `enhanced_tabular_${architecture}` });
        if (taskType === 'classification') {
          model.compile({ optimizer: tf.train.adam(lr), loss: labelCount > 32 ? 'sparseCategoricalCrossentropy' : 'categoricalCrossentropy', metrics: ['accuracy'] });
        } else {
          model.compile({ optimizer: tf.train.adam(lr), loss: 'meanSquaredError', metrics: ['mae'] });
        }
        return model;
      }

      async function loadRows(rows, sourceName) {
        if (!rows || !rows.length) {
          throw new Error('No rows found in CSV.');
        }
        if (Object.keys(rows[0]).length < 2) throw new Error('Choose at least two CSV columns.');
        state.rows = rows;
        state.omittedColumns = [];
        state.tableHash = tabularHash(rows);
        state.groupedImportance = state.lastImportance = state.lastTrainingVectors = state.lastHoldout = null;
        setOutput('importance-output', 'Train a model or load the matching training data to explain features.');
        state.columns = Object.keys(rows[0]);
        if (state.tabularMeta) Object.assign(state, recoverTabularVectors(state.tabularMeta));
        populateLabelSelect(state.columns);
        renderPreview(state.rows, state.columns);
        profileDataset();
        updateQualityOutput();
        appendLog(`Loaded ${rows.length} rows and ${state.columns.length} columns from ${sourceName}.`, 'good');
        await onDatasetChange(sourceName);
      }

      function profileDataset() {
        if (!state.rows.length) return;
        const lines = [];
        lines.push(`Rows: ${state.rows.length}`);
        lines.push(`Columns: ${state.columns.length}`);
        lines.push('');
        for (const col of state.columns) {
          const vals = state.rows.map(r => r[col]);
          const missing = vals.filter(isMissing).length;
          const nums = vals.filter(v => !isMissing(v)).map(Number).filter(Number.isFinite);
          const unique = new Set(vals.filter(v => !isMissing(v)).map(v => String(v))).size;
          const numericRatio = vals.length ? nums.length / (vals.length - missing || 1) : 0;
          lines.push(`${col}: unique=${unique}, missing=${missing}, numericRatio=${numericRatio.toFixed(2)}${nums.length ? `, median=${median(nums).toFixed(3)}` : ''}`);
        }
        lines.push('');
        lines.push('See Quality checks for warnings.');
        setOutput('profile-output', lines.join('\n'));
      }

      function tabularHash(rows) {
        // Local cache identity, not an authentication tag.
        let a = 2166136261, b = 5381;
        for (const row of rows) {
          const s = JSON.stringify(row);
          for (let i = 0; i < s.length; i++) {
            a = Math.imul(a ^ s.charCodeAt(i), 16777619);
            b = Math.imul(b, 33) ^ s.charCodeAt(i);
          }
        }
        return `${rows.length}-${(a >>> 0).toString(16)}-${(b >>> 0).toString(16)}`;
      }

      function tabularVectors(rows, meta, fit = false) {
        const { X, y } = buildFeatureMatrix(rows, meta);
        const scaled = normalizeMatrix(X, meta, fit);
        if (scaled.some(row => row.some(v => !Number.isFinite(Math.fround(v))))) throw new Error('Feature values exceed the available numeric range.');
        return {X: scaled, y};
      }

      function recoverTabularVectors(meta) {
        if (!state.rows.length || !meta.tableHash || meta.tableHash !== state.tableHash || meta.schemaVersion !== 5) return {};
        const rows = tabularSplits(state.rows, meta);
        return {lastTrainingVectors:tabularVectors(rows.train,meta),lastHoldout:tabularVectors(rows.test,meta)};
      }

      function renderFeatureOrder(meta) {
        $('feature-order').textContent = `${meta.featureCols.length} inputs → ${meta.vectorNames.length} encoded features · ${meta.featureCols.join(', ')}`;
        const example = meta.featureCols.map(c => meta.colTypes[c] === 'numeric' ? meta.numericStats[c].median : meta.encoders[c].mode);
        $('predict-input').placeholder = Papa.unparse([example]);
      }

      function tabularSettings() {
        if (!state.rows.length) throw new Error('Load a sample or a CSV file first.');
        const number = (id, integer = false) => {
          const el = $(id), n = Number(el.value);
          if (!el.value.trim() || !Number.isFinite(n) || (integer && !Number.isSafeInteger(n)) ||
            (el.min && n < Number(el.min)) || (el.max && n > Number(el.max))) {
            throw new Error(`Check the ${id.replaceAll('-', ' ')} value${el.min && el.max ? ' (' + el.min + ' to ' + el.max + ')' : ''}.`);
          }
          return n;
        };
        return {
          labelCol: $('label-column').value || state.columns.at(-1),
          taskType: $('task-type').value, epochs: number('epochs',true), batchSize: number('batch-size',true),
          lr: number('learning-rate'), valSplit: number('val-split'), testSplit: number('test-split'),
          calibrationSplit: number('calibration-split'), alpha: number('calibration-alpha'),
          patience: number('patience',true), hidden: number('hidden-units',true), seed: number('random-seed',true),
          architecture: $('architecture-type').value, dropoutRate: number('dropout-rate'), lrSchedule: $('lr-schedule').value,
          restoreBest: $('restore-best').checked, liveProbeEnabled: $('live-holdout-probe').checked,
          autoReport: $('auto-train-report').checked, tableHash: state.tableHash, backend: tf.getBackend(),
          omittedColumns: [...(state.omittedColumns || [])]
        };
      }

      function tabularSeries(h) {
        return [
          [tabLossChart, [h.loss,h.valLoss]], [metricChart, [h.trainMetric,h.valMetric]],
          [gapChart, [h.gap]], [lrChart, [h.lr]], [speedChart, [h.rowsPerSec,h.epochMs]],
          [memoryChart, [h.tensors,h.mb]], [holdoutChart, [h.holdoutScore,h.holdoutAux]], [driftChart, [h.drift]]
        ];
      }

      function tabularLiveValues(h, best) {
        $('live-best-loss').textContent = Number.isFinite(best) ? best.toFixed(5) : '—';
        $('live-gap').textContent = Number.isFinite(h.gap) ? h.gap.toFixed(5) : '—';
        $('live-lr').textContent = Number.isFinite(h.lr) ? h.lr.toExponential(2) : '—';
        $('live-speed').textContent = Number.isFinite(h.rowsPerSec) ? h.rowsPerSec.toFixed(1) : '—';
      }

      function replayTabularHistory(meta) {
        resetTrainingObservatory();
        const history = meta?.trainingHistory || [];
        const best = history.reduce((v,h) => Number.isFinite(h.valLoss) ? Math.min(v,h.valLoss) : v,Infinity);
        history.forEach(h => {
          tabularSeries(h).forEach(([chart,values]) => {
            chart.data.labels.push(String(h.epoch));
            values.forEach((v,i) => chart.data.datasets[i].data.push(Number.isFinite(v) ? v : null));
          });
        });
        if (history.length) {
          tabularSeries(history.at(-1)).forEach(([chart]) => chart.update('none'));
          tabularLiveValues(history.at(-1), best);
        }
        setProgress('progress-bar', history.length ? 100 : 0);
      }

      function tabularReport(meta) {
        const history = meta.trainingHistory || [];
        const notes = [
          makeTrainingReport(history, meta), '',
          `Seed ${meta.seed ?? 'unknown'} · ${meta.lrSchedule || 'unknown'} schedule · ${meta.backend || 'unknown backend'}`,
          meta.bestEpoch && meta.restoreBest ? `Restored validation checkpoint ${meta.bestEpoch}.` : 'Using final weights.',
          meta.targetScale ? 'Fitting loss uses standardised targets. MAE and predictions use original units.' : '',
          '', tabularSummary(meta), '', meta.uncertaintyReport || ''
        ];
        return notes.join('\n').trim();
      }

      function renderTabularResult(meta) {
        renderFeatureOrder(meta);
        renderTabularEvaluation(meta);
        setOutput('report-output', meta.autoReport === false ? 'Automatic report off. Export history for the full report.' : tabularReport(meta));
        setOutput('uncertainty-output', meta.uncertaintyReport || (meta.uncertainty ?
          `Legacy calibration · ${meta.uncertainty.holdoutN} rows · score ${tabNumber(meta.uncertainty.q90)}` : 'No uncertainty calibration available.'));
        setOutput('importance-output', 'Use Explain features to estimate permutation importance.');
        setOutput('predict-output', meta.metrics ? tabularSummary(meta).split('\n').slice(0,2).join('\n') : 'Model loaded. Enter values to predict.');
      }

      async function trainTabularModel() {
        const settings = tabularSettings();
        const { labelCol, taskType, architecture, seed, epochs, lr, batchSize, dropoutRate,
          hidden, lrSchedule, restoreBest, liveProbeEnabled, patience } = settings;
        const parts = tabularSplits(state.rows, settings);
        // Learn preprocessing exclusively from the training partition.
        const meta = Object.assign(createTabularMeta(parts.train, labelCol, taskType, settings.omittedColumns), settings);
        meta.splitCounts = { train: parts.train.length, validation: parts.validation.length, test: parts.test.length,
          calibration: parts.calibration.length, skipped: parts.skipped };
        meta.classSwaps = parts.swaps;
        const classification = taskType === 'classification';
        const labelCount = classification ? Object.keys(meta.labelMap).length : 1;
        if (!meta.vectorNames.length) throw new Error('No usable input features.');
        const training = tabularVectors(parts.train, meta, true);
        const validation = tabularVectors(parts.validation, meta);
        const calibration = tabularVectors(parts.calibration, meta);
        const test = tabularVectors(parts.test, meta);
        meta.targetScale = classification ? null : {mean: mean(training.y), sd: std(training.y) || 1};
        if (meta.targetScale && ![meta.targetScale.mean,meta.targetScale.sd].every(Number.isFinite))
          throw new Error('Target values exceed the available numeric range.');
        const toFeatures = part => tf.tensor2d(part.X);
        const toLabels = part => {
          if (!classification) return tf.tensor2d(part.y.map(y => (y - meta.targetScale.mean) / meta.targetScale.sd), [part.y.length,1]);
          if (labelCount > 32) return tf.tensor2d(part.y, [part.y.length,1], 'float32');
          return tf.tidy(() => tf.oneHot(tf.tensor1d(part.y,'int32'),labelCount));
        };
        const model = createTabularModel(meta.vectorNames.length, taskType, labelCount, hidden, lr, architecture, dropoutRate, seed);
        model.targetScale = meta.targetScale;
        let best = Infinity, stale = 0, bestWeights = null;
        let latestLr = lr, epochStartMs = 0;
        const inputs = [], plateauState = {reductions:0};
        const history = meta.trainingHistory = [];
        const dropouts = model.layers.filter(layer => layer.getClassName() === 'Dropout');
        let batchSeed = seed >>> 0;
        try {
          resetTrainingObservatory();
          setProgress('progress-bar',0);
          const initialWeightVec = flattenWeightsData(model);
          inputs.push(toFeatures(training));
          inputs.push(toLabels(training));
          if (validation.y.length) {
            inputs.push(toFeatures(validation));
            inputs.push(toLabels(validation));
          }
          appendLog(`Tabular ${taskType} · ${architecture} · ${lrSchedule} · ${JSON.stringify(meta.splitCounts)}`);
          if (!validation.y.length) appendLog('No validation data. Checkpointing, validation probe, early stopping and plateau reductions are inactive.', 'warn');
          await model.fit(inputs[0],inputs[1],{
            epochs, batchSize, shuffle: false, validationData: inputs.length > 2 ? inputs.slice(2) : undefined,
            callbacks: {
              onEpochBegin(epoch) {
                latestLr = computeScheduledLearningRate(lr, epoch, epochs, lrSchedule, plateauState);
                setOptimizerLearningRate(model, latestLr);
                epochStartMs = performance.now();
              },
              onBatchBegin() {
                // Keep seeded, distinct dropout masks per batch. Do not override Math.random globally.
                for (const layer of dropouts) layer.seed = batchSeed = (Math.imul(1664525,batchSeed) + 1013904223) >>> 0;
              },
              async onEpochEnd(epoch,logs) {
                const loss = logs.loss, valLoss = logs.val_loss ?? null;
                if (!Number.isFinite(loss) || (valLoss != null && !Number.isFinite(valLoss))) {
                  model.stopTraining = true;
                  meta.diverged = true;
                  return;
                }
                const epochMs = Math.max(0.01, performance.now() - epochStartMs);
                const rowsPerSec = training.y.length * 1000 / epochMs;
                const scale = meta.targetScale?.sd || 1;
                const trainMetric = (logs.acc ?? logs.accuracy ?? logs.mae ?? 0) * scale;
                const valMetric = valLoss == null ? null : (logs.val_acc ?? logs.val_accuracy ?? logs.val_mae ?? 0)*scale;
                const gap = valLoss == null ? null : valLoss - loss;
                const drift = relativeWeightDrift(initialWeightVec,model);
                const holdout = liveProbeEnabled ? await liveHoldoutProbe(model,meta,validation.X,validation.y) : [null,null];
                if (valLoss != null) {
                  if (valLoss < best) {
                    best = valLoss;
                    meta.bestEpoch = epoch + 1;
                    stale = 0;
                    if (restoreBest) {
                      disposeWeights(bestWeights);
                      bestWeights = cloneWeights(model);
                    }
                  } else {
                    stale++;
                    if (lrSchedule === 'plateau' && stale % Math.max(2,Math.floor((patience || 6) / 2)) === 0) {
                      plateauState.reductions++;
                      appendLog('Plateau schedule halved the next learning rate.', 'warn');
                    }
                    if (patience && stale >= patience) {
                      meta.stopReason = 'early';
                      model.stopTraining = true;
                      appendLog(`Early stopping at epoch ${epoch+1}.`,'warn');
                    }
                  }
                }
                const mem = tf.memory();
                const h = {epoch:epoch+1,loss,valLoss,trainMetric,valMetric,gap,lr:latestLr,epochMs,rowsPerSec,
                  tensors:mem.numTensors,mb:mem.numBytes/(1024*1024), holdoutScore:Number.isFinite(holdout[0])?holdout[0]:null,
                  holdoutAux:Number.isFinite(holdout[1])?holdout[1]:null, drift};
                history.push(h);
                tabularSeries(h).forEach(([chart,values]) => pushChart(chart,String(h.epoch),values));
                tabularLiveValues(h,best);
                setProgress('progress-bar', h.epoch * 100 / epochs);
                appendLog(`Tabular epoch ${h.epoch}/${epochs} · loss ${tabNumber(loss)} · val ${tabNumber(valLoss)} · ${classification ? 'accuracy' : 'MAE'} ${tabNumber(trainMetric)} · gap ${tabNumber(gap)} · LR ${latestLr.toExponential(2)}`);
                await tf.nextFrame();
                if (await runCheckpoint(h.epoch,epochs) === false) {
                  model.stopTraining = true;
                  meta.stopReason = 'stopped';
                }
              }
            }
          });
          if (meta.diverged) throw new Error('Training diverged. Check inputs or lower the learning rate.');
          if (!history.length) throw new Error('No training epochs completed.');
          if (bestWeights) {
            model.setWeights(bestWeights);
            appendLog(`Restored validation checkpoint ${meta.bestEpoch}.`,'good');
          }
          meta.uncertaintyReport = await calibrateUncertainty(model, meta, calibration.X, calibration.y);
          meta.metrics = await evaluateTabular(model, meta, training, validation, test);
          const previous = state.tabularModel;
          state.tabularModel = window.tabularModel = model;
          state.tabularMeta = meta;
          state.lastTrainingVectors = training;
          state.lastHoldout = test;
          state.groupedImportance = state.lastImportance = null;
          if (previous) disposeModel(previous);
          renderTabularResult(meta);
          appendLog(`Tabular training ${meta.stopReason === 'stopped' ? 'stopped' : 'completed'} · ${tabularSummary(meta).split('\n')[0]}`,'good');
          await onTabularResult(history,meta.metrics);
          return meta;
        } finally {
          disposeWeights(bestWeights);
          tf.dispose(inputs);
          if (state.tabularModel !== model) {
            disposeModel(model);
            replayTabularHistory(state.tabularMeta);
          }
          updateStats();
        }
      }

      function parsePredictInput(meta) {
        const raw = $('predict-input').value.trim();
        if (!raw) throw new Error('Enter feature values first.');
        if (raw.startsWith('{')) {
          const row = JSON.parse(raw);
          if (!meta.featureCols.some(name => Object.hasOwn(row,name))) throw new Error('None of the expected feature names matched the JSON object.');
          return Object.fromEntries(meta.featureCols.map(name => [name, Object.hasOwn(row,name) ? row[name] : null]));
        }
        const parsed = Papa.parse(raw, {delimiter:','});
        if (parsed.errors.length || parsed.data.length !== 1 || parsed.data[0].length !== meta.featureCols.length)
          throw new Error(`Expected ${meta.featureCols.length} values in this order: ${meta.featureCols.join(', ')}`);
        return Object.fromEntries(meta.featureCols.map((col,i) => [col,parsed.data[0][i].trim()]));
      }

      async function stochasticPredictTabular(norm, samples) {
        // Only dropout is stochastic. Batch-normalisation remains in inference mode,
        // so taking a sample cannot change the learned population statistics.
        const model = state.tabularModel;
        const layers = model.layers.filter(l => l.getClassName() === 'Dropout' && l.rate > 0);
        if (!layers.length) return [];
        const draws = [];
        const x = tf.tensor2d(norm);
        try {
          for (let i = 0; i < samples; i++) {
            const out = tf.tidy(() => {
              const orig = layers.map(l => ({call:l.call, seed:l.seed}));
              try {
                layers.forEach((l,j) => {
                  l.seed = ((state.tabularMeta.seed || 1337) + 104729 * i + 997*j) >>> 0;
                  l.call = (inputs, opts) => orig[j].call.call(l, inputs, {...opts, training:true});
                });
                return model.predict(x);
              } finally {
                layers.forEach((l,j) => { l.call = orig[j].call; l.seed = orig[j].seed; });
              }
            });
            try { draws.push(originalTargets(await out.array(),model.targetScale)[0]); }
            finally { out.dispose(); }
            if (i % 8 === 7) await tf.nextFrame();
          }
        } finally { x.dispose(); }
        return draws;
      }

      function summariseMCDropout(draws, meta) {
        if (!draws.length) return '\n\nMC dropout unavailable. No active dropout layers.';
        const lines = [`MC dropout · ${draws.length} samples`];
        if (meta.taskType === 'classification') {
          const means = draws[0].map((_,i) => mean(draws.map(r => r[i])));
          const entropy = -means.reduce((s,p) => s + (p > 0 ? p*Math.log(p) : 0),0);
          const top = means.indexOf(Math.max(...means));
          lines.push(`Mean top class · ${meta.reverseLabelMap[top]} (${tabPercent(means[top])})`,
            `Top-class SD · ${tabPercent(std(draws.map(r => r[top])))}`, `Predictive entropy · ${tabNumber(entropy)} nats`);
        } else {
          const vals = draws.map(d => d[0]);
          lines.push(`Mean ${tabNumber(mean(vals),6)} · SD ${tabNumber(std(vals),6)}`,
            `Min ${tabNumber(Math.min(...vals),6)} · Max ${tabNumber(Math.max(...vals),6)}`);
        }
        return '\n\n' + lines.join('\n');
      }

      async function predictTabular() {
        try {
          const meta = state.tabularMeta;
          if (!state.tabularModel || !meta) throw new Error('Train or load a tabular model first.');
          const row = parsePredictInput(meta);
          const warnings = [];
          for (const name of meta.featureCols) {
            const v = row[name];
            if (isMissing(v)) warnings.push(`${name} was imputed.`);
            else if (meta.colTypes[name] === 'numeric') {
              if (!Number.isFinite(Number(v))) throw new Error(`${name} must be a number or blank.`);
              const stats = meta.numericStats[name];
              if (+v < stats.min || +v > stats.max) warnings.push(`${name} is outside the training range.`);
            } else {
              const enc = meta.encoders[name];
              if (enc.type === 'onehot' && !enc.levels.includes(String(v).trim())) warnings.push(`${name} uses an unseen category.`);
            }
          }
          const norm = normalizeMatrix([vectorizeRow(row,meta)],meta);
          const [pred] = await predictArray(state.tabularModel,norm);
          const u = meta.uncertainty;
          const lines = [];
          if (meta.taskType === 'classification') {
            const top = pred.map((p,i) => ({label:meta.reverseLabelMap[i], p})).sort((a,b) => b.p-a.p);
            lines.push(`Predicted class: ${top[0].label}`, `Confidence: ${tabPercent(top[0].p)}`);
            if (u?.type === 'classification_conformal') {
              const set = top.filter(t => 1-t.p <= u.q90).map(t => t.label);
              lines.push(`${tabPercent(1-(u.alpha ?? .1))} nominal prediction set: {${set.join(', ')}}`,
                `Threshold p ≥ ${tabNumber(1-u.q90,6)} from ${u.holdoutN} rows${u.trivial ? ' (too few rows for a finite cutoff)' : ''}`);
            }
            lines.push('', 'Top classes', ...top.slice(0,5).map(t => `${t.label} · ${tabPercent(t.p)}`));
          } else {
            lines.push(`Predicted value: ${tabNumber(pred[0],6)}`);
            if (u?.type === 'regression_residual_conformal') {
              const bounds = u.trivial ? 'unbounded (too few calibration rows)' :
                `${tabNumber(pred[0]-u.q90,6)} to ${tabNumber(pred[0]+u.q90,6)}`;
              lines.push(`${tabPercent(1-(u.alpha ?? .1))} nominal interval: ${bounds}`);
            }
          }
          if (warnings.length) lines.push('', ...warnings);
          let text = lines.join('\n');
          const samples = Math.max(1,Math.min(80,parseInt($('mc-samples').value,10) || 1));
          if (samples > 1) text += summariseMCDropout(await stochasticPredictTabular(norm,samples),meta);
          setOutput('predict-output',text);
          appendLog('Tabular prediction generated.', 'good');
          updateStats();
          return pred;
        } catch (err) {
          setOutput('predict-output',`Prediction error: ${err.message || err}`);
          throw err;
        }
      }

      const tabularStore = 'indexeddb://enhanced-ai-pro-tabular-model-v5';
      const tabularLegacyStore = 'localstorage://enhanced-ai-pro-tabular-model';

      function adoptTabularModel(model,meta = model.getUserDefinedMetadata()?.tabularMeta) {
        if (!meta || !['classification','regression'].includes(meta.taskType) ||
          ![meta.featureCols,meta.vectorNames].every(a => Array.isArray(a) && a.length && a.every(k => typeof k === 'string')) ||
          model.inputs.length !== 1 || model.outputs.length !== 1 || model.inputs[0].shape.length !== 2 || model.outputs[0].shape.length !== 2 ||
          model.inputs[0].shape.at(-1) !== meta.vectorNames.length ||
          model.outputs[0].shape.at(-1) !== (meta.taskType === 'classification' ? Object.keys(meta.labelMap || {}).length : 1) ||
          ![meta.minFeatures,meta.maxFeatures].every(a => a?.length === meta.vectorNames.length && a.every(Number.isFinite))) {
          throw new Error('The tabular model and its preprocessing metadata do not match.');
        }
        if (meta.targetScale && (!Number.isFinite(meta.targetScale.mean) || !Number.isFinite(meta.targetScale.sd) || meta.targetScale.sd <= 0))
          throw new Error('Invalid regression target scale.');
        if (meta.taskType === 'classification' && Object.entries(meta.labelMap).some(([k,v]) =>
          !Number.isSafeInteger(v) || v < 0 || v >= model.outputs[0].shape.at(-1) || meta.reverseLabelMap?.[v] !== k))
          throw new Error('The class labels do not match the outputs.');
        for (const name of meta.featureCols) {
          if (meta.colTypes?.[name] === 'numeric' && Number.isFinite(meta.numericStats?.[name]?.median)) continue;
          const enc = meta.encoders?.[name];
          if (meta.colTypes?.[name] === 'categorical' && enc && (
            (enc.type === 'onehot' && Array.isArray(enc.levels) && enc.levels.length <= meta.vectorNames.length) ||
            (enc.type === 'hash' && Number.isSafeInteger(enc.buckets) && enc.buckets > 0 && enc.buckets <= meta.vectorNames.length)
          )) continue;
          throw new Error('Invalid tabular feature encoding.');
        }
        const example = vectorizeRow(Object.create(null),meta);
        if (example.length !== meta.vectorNames.length || !example.every(Number.isFinite)) throw new Error('Invalid tabular encoders.');
        if (meta.trainingHistory && (!Array.isArray(meta.trainingHistory) ||
            meta.trainingHistory.some(h => !h || !Number.isFinite(h.epoch)))) throw new Error('Invalid training history.');
        const m = meta.metrics;
        if (m && (!meta.splitCounts || !Number.isFinite(m.score) || !Number.isFinite(m.baseline) ||
            (m.matrix && (!Array.isArray(m.matrix) || !m.matrix.every(row => Array.isArray(row) && row.every(Number.isFinite)))) ||
            (m.residuals && (!Array.isArray(m.residuals) || !m.residuals.every(r => r && Number.isFinite(r.actual)))))) {
          throw new Error('Invalid tabular evaluation metadata.');
        }
        const caches = recoverTabularVectors(meta);
        const previous = state.tabularModel;
        model.targetScale = meta.targetScale || null;
        state.tabularModel = window.tabularModel = model;
        state.tabularMeta = meta;
        state.groupedImportance = state.lastImportance = state.lastTrainingVectors = state.lastHoldout = null;
        if (previous && model !== previous) disposeModel(previous);
        $('task-type').value = meta.taskType;
        if (state.columns.includes(meta.labelCol)) $('label-column').value = meta.labelCol;
        Object.assign(state,caches);
        renderTabularResult(meta);
        replayTabularHistory(meta);
        updateStats();
      }

      async function saveTabularModel() {
        if (!state.tabularModel || !state.tabularMeta) throw new Error('Train or load a model before saving.');
        state.tabularModel.setUserDefinedMetadata({tabularMeta:JSON.parse(JSON.stringify(state.tabularMeta))});
        await state.tabularModel.save(tabularStore);
        appendLog('Tabular model and preprocessing saved together in IndexedDB.', 'good');
        toast('Tabular model saved on this device.', 'good');
      }

      async function loadTabularModel() {
        let model, meta;
        try {
          try {
            model = await tf.loadLayersModel(tabularStore);
            meta = model.getUserDefinedMetadata()?.tabularMeta;
          } catch (err) {
            if (model) throw err;
            const legacy = localStorage.getItem(LS.tabularMeta);
            if (!legacy) throw new Error('No tabular model is saved in this browser.');
            meta = JSON.parse(legacy);
            model = await tf.loadLayersModel(tabularLegacyStore);
          }
          adoptTabularModel(model,meta);
          appendLog('Tabular model and preprocessing loaded.', 'good');
          toast('Tabular model loaded.', 'good');
        } catch (err) {
          if (model && model !== state.tabularModel) disposeModel(model);
          throw err;
        }
      }

      async function downloadTabularModel() {
        if (!state.tabularModel || !state.tabularMeta) throw new Error('No model to download.');
        state.tabularModel.setUserDefinedMetadata({tabularMeta:JSON.parse(JSON.stringify(state.tabularMeta))});
        await state.tabularModel.save('downloads://enhanced-ai-pro-tabular-model');
        downloadText('enhanced-ai-pro-tabular-meta.json',JSON.stringify(state.tabularMeta,null,2),'application/json');
        appendLog('Tabular model download started.','good');
      }

      async function exportPredictionsCSV() {
        const meta = state.tabularMeta;
        if (!meta || !state.tabularModel || !state.rows.length) throw new Error('Load a model and its input data before exporting.');
        const absent = meta.featureCols.filter(name => !state.columns.includes(name));
        if (absent.length) throw new Error(`The loaded data lacks model inputs: ${absent.join(', ')}`);
        const vectors = normalizeMatrix(state.rows.map(row => vectorizeRow(row,meta)),meta);
        const predictions = await predictArray(state.tabularModel,vectors);
        const resultName = key => {
          let name = key;
          while (state.columns.includes(name)) name += '_model';
          return name;
        };
        const label = resultName('predicted_label'), confidence = resultName('predicted_confidence'), value = resultName('predicted_value');
        const rows = state.rows.map((row,i) => {
          const p = predictions[i];
          if (meta.taskType === 'regression') return {...row,[value]:p[0]};
          const best = p.indexOf(Math.max(...p));
          return {...row,[label]:meta.reverseLabelMap[best],[confidence]:p[best]};
        });
        downloadText('enhanced-ai-pro-predictions.csv',Papa.unparse(rows,{escapeFormulae:true}),'text/csv');
        appendLog('Prediction CSV exported.', 'good');
      }

      async function computePermutationImportance() {
        const meta = state.tabularMeta;
        if (!meta || !state.tabularModel || !state.lastTrainingVectors) throw new Error('Train a tabular model or reload its matching dataset first.');
        const useTest = state.lastHoldout?.X.length >= 3;
        const source = useTest ? state.lastHoldout : state.lastTrainingVectors;
        const X = source.X.slice(0,120), y = source.y.slice(0,120);
        if (X.length < 2) throw new Error('Need at least two rows for permutation importance.');
        const score = async matrix => {
          const pred = await predictArray(state.tabularModel,matrix);
          return mean(pred.map((p,i) => meta.taskType === 'classification' ?
            -Math.log(Math.max(1e-9,p[y[i]])) : (p[0]-y[i])**2));
        };
        const base = await score(X);
        const groups = [];
        let start = 0;
        for (const feature of meta.featureCols) {
          const enc = meta.encoders[feature];
          const size = meta.colTypes[feature] === 'numeric' ? 1 : enc.buckets || enc.levels.length;
          groups.push({feature,start,size});
          start += size;
        }
        const calculate = async items => {
          const results = [];
          for (const {feature,start,size} of items.slice(0,80)) {
            const differences = [];
            for (let trial = 0; trial < 3; trial++) {
              const order = shuffleInPlace(X.slice(),(meta.seed || 2026) + 104729 * (trial + 1));
              const permuted = X.map((row,i) => {
                const out = row.slice();
                for (let j = start; j < start + size; j++) out[j] = order[i][j];
                return out;
              });
              differences.push((await score(permuted)) - base);
            }
            results.push({ feature, delta:mean(differences), sd:std(differences) });
            if (results.length % 6 === 0) await tf.nextFrame();
          }
          return results.sort((a,b) => b.delta - a.delta);
        };
        setOutput('importance-output','Computing permutation importance…');
        const grouped = await calculate(groups);
        const encoded = groups.length === meta.vectorNames.length ? grouped :
          await calculate(meta.vectorNames.map((feature,start) => ({feature,start,size:1})));
        state.lastImportance = encoded;
        state.groupedImportance = grouped;
        const bars = items => {
          const maxDelta = Math.max(1e-12,...items.map(item => Math.abs(item.delta)));
          return items.slice(0,12).map(item => {
            const pct = Math.abs(item.delta)/maxDelta*100;
            return `<div class="bar-row"><div class="mono">${escapeHtml(item.feature)}</div><div class="bar-track"><div class="bar-fill" style="width:${pct.toFixed(1)}%;background:var(${item.delta < 0 ? '--warn' : '--accent'})"></div></div><div class="mono" title="SD ${tabNumber(item.sd)}">${tabNumber(item.delta)}</div></div>`;
          }).join('');
        };
        $('importance-output').innerHTML = `<div>${useTest ? 'Test' : 'Training'} · ${X.length} rows · baseline ${meta.taskType === 'classification' ? 'NLL' : 'MSE'} ${tabNumber(base)}</div><div>Change in error · mean of 3 shuffles per input. Higher means more influential.</div><h3>Raw features · ${grouped.length}/${groups.length} scanned</h3>${bars(grouped)}<details><summary>Encoded features · ${encoded.length}/${meta.vectorNames.length} scanned</summary>${bars(encoded)}</details>`;
        appendLog('Raw and encoded permutation feature importance computed.', 'good');
      }

      function scanAnomalies() {
        if (!state.rows.length) throw new Error('Load a dataset first.');
        const labelCol = $('label-column').value || state.columns.at(-1);
        const meta = createTabularMeta(state.rows,labelCol,$('task-type').value);
        const vectors = state.rows.map(row => vectorizeRow(row,meta));
        const norm = normalizeMatrix(vectors,meta,true);

        const dims = norm[0] ? norm[0].length : 0;
        const means = Array(dims).fill(0);
        norm.forEach(row => row.forEach((v, i) => { means[i] += v; }));
        for (let i = 0; i < dims; i++) means[i] /= norm.length;
        const scores = norm.map((row, idx) => ({ idx, score: Math.sqrt(row.reduce((s, v, i) => s + (v - means[i]) ** 2, 0) / Math.max(1, dims)) }));
        scores.sort((a, b) => b.score - a.score);
        const top = scores.slice(0, 10).map(s => `Row ${s.idx + 1}: anomaly score=${s.score.toFixed(4)} | ${meta.featureCols.slice(0, 5).map(c => `${c}=${state.rows[s.idx][c]}`).join(', ')}`).join('\n');
        setOutput('quality-output', `${aggregateQualityWarnings()}\n\nTop distance-based anomaly candidates:\n${top}`);
        appendLog('Anomaly scan completed.', 'good');
      }

      function exportTrainingHistory() {
        const hist = state.tabularMeta && state.tabularMeta.trainingHistory;
        if (!hist || !hist.length) throw new Error('Train a tabular model first.');
        const csv = Papa.unparse(hist, {escapeFormulae:true});
        downloadText('training-history.csv', csv, 'text/csv');
        downloadText('training-report.txt', tabularReport(state.tabularMeta), 'text/plain');
        appendLog('Training history and report exported.', 'good');
      }

      function smartSuggestSettings() {
        if (!state.rows.length) throw new Error('Load a dataset first.');
        const labelCol = $('label-column').value || state.columns[state.columns.length - 1];
        const features = state.columns.filter(c => c !== labelCol && !(state.omittedColumns||[]).includes(c));
        const rows = state.rows.length;
        const types = detectColumnTypes(state.rows,features);
        const highCard = features.filter(col => types[col] === 'categorical' && new Set(state.rows.map(r => String(r[col]))).size > 30).length;
        $('epochs').value = rows < 80 ? 80 : rows < 500 ? 50 : 25;
        $('batch-size').value = rows < 100 ? 8 : rows < 1000 ? 32 : 64;
        $('hidden-units').value = features.length > 20 || highCard ? 128 : 64;
        $('dropout-rate').value = rows < 100 ? 0.18 : highCard ? 0.22 : 0.12;
        $('architecture-type').value = rows < 80 ? 'compact' : highCard ? 'gated' : rows > 800 ? 'wide' : 'residual';
        $('patience').value = rows < 80 ? 12 : 8;
        appendLog('Suggested tabular settings based on row count and feature cardinality.', 'good');
        setOutput('quality-output', `${aggregateQualityWarnings()}\n\nSuggested settings applied:\narchitecture=${$('architecture-type').value}\nepochs=${$('epochs').value}\nbatch=${$('batch-size').value}\nhidden=${$('hidden-units').value}\ndropout=${$('dropout-rate').value}`);
      }

      function inspectTabularModel() {
        if (!state.tabularModel) return setOutput($('model-inspection') ? 'model-inspection' : 'profile-output', 'No tabular model built or loaded.');
        const lines = [];
        lines.push(`Parameters: ${state.tabularModel.countParams().toLocaleString()}`);
        lines.push('');
        state.tabularModel.layers.forEach((layer, i) => lines.push(`${i + 1}. ${layer.name} | ${layer.getClassName()} | output=${JSON.stringify(layer.outputShape)}`));
        if (state.tabularMeta) {
          lines.push('');
          lines.push(`Task: ${state.tabularMeta.taskType}`);
          lines.push(`Label: ${state.tabularMeta.labelCol}`);
          lines.push(`Raw features: ${state.tabularMeta.featureCols.join(', ')}`);
          lines.push(`Encoded dimension: ${state.tabularMeta.vectorNames.length}`);
          if (state.tabularMeta.labelMap) lines.push(`Labels: ${Object.keys(state.tabularMeta.labelMap).join(', ')}`);
          if (state.tabularMeta.architecture) lines.push(`Architecture: ${state.tabularMeta.architecture}, dropout=${state.tabularMeta.dropoutRate}`);
          if (state.tabularMeta.uncertainty) lines.push(`Uncertainty: ${state.tabularMeta.uncertainty.type}, holdout=${state.tabularMeta.uncertainty.holdoutN}`);
        }
        setOutput($('model-inspection') ? 'model-inspection' : 'profile-output', lines.join('\n'));
      }

