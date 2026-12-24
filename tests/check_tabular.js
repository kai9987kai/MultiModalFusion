// App helpers start an async closure. These stubs isolate model logic from charts and navigation.
const sink = () => ({data:{labels:[], datasets:[{data:[]},{data:[]}]}, update(){}});
const [tabLossChart,metricChart,gapChart,lrChart,speedChart,memoryChart,holdoutChart,driftChart] =
  Array.from({length:8},sink);
function resetTrainingObservatory() {}
function pushChart() {}
function toast() {}
function onDatasetChange() {}
function onTabularResult() {}
function updateStats() {}
function runCheckpoint() { return true; }
function disposeModel(model) { model.optimizer?.dispose(); model.dispose(); }

const assert = (ok, description) => { if (!ok) throw new Error(description); };
const passed = [];
await tf.setBackend('cpu');
await tf.ready();
const initialTensors = tf.memory().numTensors;
$('epochs').value = '5';
$('batch-size').value = '4';
for (const [task, data] of [['classification',sampleClassificationCSV],['regression',sampleRegressionCSV]]) {
  $('task-type').value = task;
  await loadRows(parseCSVText(data),'sample');
  let previous;
  for (const architecture of ['residual','residual','compact','gated','wide']) {
    $('architecture-type').value = architecture;
    const meta = await trainTabularModel();
    const losses = JSON.stringify(meta.trainingHistory.map(h => h.loss));
    assert(meta.metrics.split === 'test' && Number.isFinite(meta.metrics.score), 'missing test metric');
    assert(meta.uncertainty.trivial, 'small calibration set should have an unbounded cutoff');
    if (architecture === 'residual' && previous) assert(losses === previous,'seeded losses did not replay');
    previous = losses;
    const predict = async () => JSON.stringify(await predictArray(state.tabularModel,state.lastHoldout.X));
    const before = await predict(), n = tf.memory().numTensors;
    $('predict-input').value = $('predict-input').placeholder;
    await predictTabular();
    await computePermutationImportance();
    scanAnomalies();
    inspectTabularModel();
    assert(before === await predict(), 'inference changed the trained weights');
    assert(n === tf.memory().numTensors, 'post-training tools leaked tensors');
    await saveTabularModel();
    await loadTabularModel();
    assert(before === await predict(), 'IndexedDB reload changed predictions');
  }
  passed.push(task+' · seeded replay, four architectures, inference, interpretation and IndexedDB');
}

const rows = Array.from({length:200}, (_,i) => ({x:i,c:['a','b','c'][i%3],y:i*2.5}));
await loadRows(rows,'synthetic');
$('calibration-alpha').value = '.2';
const parts = tabularSplits(rows,tabularSettings());
parts.train[0].x = '';
parts.train[1].x = 'NA';
parts.test[0].x = 1e6;
parts.test[1].c = 'unseen';
await loadRows(rows,'synthetic with held-out changes');
const meta = await trainTabularModel();
assert(meta.numericStats.x.max < 1e6 && !meta.encoders.c.levels.includes('unseen'), 'test data leaked into encoders');
assert(parts.train.slice(0,2).every(r => vectorizeRow(r,meta)[0] === meta.numericStats.x.median),'incorrect imputation');
assert(meta.uncertainty.rank === 17 && meta.uncertainty.q90 > 0 && meta.metrics.coverage != null, 'calibration rank');
const draws = await stochasticPredictTabular([state.lastHoldout.X[0]],12);
assert(new Set(draws.map(r => r[0])).size > 1,'MC dropout repeated the same mask');
$('predict-input').value = '{"x":100,"c":"unseen"}';
await predictTabular();
assert($('predict-output').textContent.includes('80% nominal interval'), 'regression ignored alpha');
assert($('predict-output').textContent.includes('unseen category'), 'no new category warning');
passed.push('Training-only encoders, missing values, calibration rank, user alpha, active dropout');

for (const raw of ['a,a\n1,2','a,\n1,2','a,b\n1,2,3']) {
  let rejected = false;
  try { parseCSVText(raw); } catch { rejected = true; }
  assert(rejected, 'malformed CSV accepted');
}
$('task-type').value = 'classification';
const lines = Array.from({length:50}, (_,i) => [i,'A',i%2,i%2?'constructor':'__proto__'].join(','));
await loadRows(parseCSVText('x,constructor,__proto__,<img src=x>\n' + lines.join('\n')), 'edge cases');
for (const id of ['test-split','val-split','calibration-split']) $(id).value = '0';
const edge = await trainTabularModel();
assert(edge.metrics.split === 'train' && !edge.uncertainty && edge.trainingHistory[0].valLoss === null,'disabled partitions');
assert(!$('dataset-preview').querySelector('img') && !$('feature-order').querySelector('img'), 'unescaped CSV markup');
await saveTabularModel();
await loadTabularModel();
assert(Object.hasOwn(state.tabularMeta.labelMap,'__proto__'),'prototype-named field lost');
const invalid = JSON.parse(JSON.stringify(state.tabularMeta));
invalid.encoders.constructor = {type:'hash',buckets:0};
let mismatch = false;
try { adoptTabularModel(state.tabularModel,invalid); } catch { mismatch = true; }
assert(mismatch && state.tabularMeta !== invalid, 'invalid metadata replaced the active model');
passed.push('Invalid CSV, literal markup, unusual labels, malformed model metadata, zero-sized validation, calibration and test splits');

$('epochs').value = '1';
await loadRows(Array.from({length:80},(_,i) => ({x:i,label:String(i%40)})), '40 classes');
const many = await trainTabularModel();
assert(many.metrics.sparseConfusion.reduce((n,row)=>n+row[2],0)===80,'sparse confusion counts');
passed.push('Many-class training and full sparse confusion counts');
disposeModel(state.tabularModel);
const netTensors = tf.memory().numTensors - initialTensors;
assert(netTensors === 0,'tensor count did not return to baseline');
window.tabularChecks = {version:tf.version.tfjs,backend:tf.getBackend(),passed,netTensors};
})().catch(error => { window.tabularChecks = {error:String(error.stack || error)}; });
