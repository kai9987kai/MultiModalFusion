      const cfgMap={
        labelCol:'label-column',taskType:'task-type',architecture:'architecture-type',epochs:'epochs',hidden:'hidden-units',
        batchSize:'batch-size',lr:'learning-rate',seed:'random-seed',dropoutRate:'dropout-rate',lrSchedule:'lr-schedule',
        valSplit:'val-split',testSplit:'test-split',calibrationSplit:'calibration-split',patience:'patience',alpha:'calibration-alpha',
        liveProbeEnabled:'live-holdout-probe',restoreBest:'restore-best',autoReport:'auto-train-report'
      };
      function restoreConfig(meta){
        for(const [k,id] of Object.entries(cfgMap)){
          const el=$(id);
          if(meta[k]==null)continue;
          if(el.tagName==='SELECT'&&![...el.options].some(o=>o.value===String(meta[k])))continue;
          if(el.type==='checkbox')el.checked=!!meta[k];else el.value=meta[k];
        }
        state.omittedColumns=Array.isArray(meta.omittedColumns)?meta.omittedColumns.filter(n=>state.columns.includes(n)&&n!==$('label-column').value):[];
        updateSplit();updateQualityOutput();updateInputSelection();
      }
      const historyKey='observatory.5.history';
      function getPref(key,fallback){
        try{return JSON.parse(localStorage.getItem(key)??'null')??fallback;}catch{return fallback;}
      }
      function setPref(key,value){
        try{localStorage.setItem(key,JSON.stringify(value));return true;}catch{return false;}
      }
      let runs=getPref(historyKey,[]);
      if(!Array.isArray(runs))runs=[];
      runs=runs.filter(r=>r&&typeof r.title==='string'&&r.config&&Array.isArray(r.history)).slice(0,30);
      let checkedRuns=new Set(runs.slice(0,2).map(r=>r.id));
      let persistence=true;
      function saveRun(entry) {
        // Keep curves and settings only. Never copy the input records or vocabularies to history.
        const date=new Date().toISOString();
        entry={...entry,date,id:date+'-'+runs.length};
        runs.unshift(entry);runs=runs.slice(0,30);
        checkedRuns=new Set(runs.filter(r=>r.kind===entry.kind&&r.config.taskType===entry.config.taskType&&r.hash===entry.hash).slice(0,2).map(r=>r.id));
        persistence=setPref(historyKey,runs);
        if(!persistence)appendLog('Browser storage unavailable or full. New history entries are in memory only.','warn');
        renderRuns();
      }
      function onLanguageResult(history,mode){
        const m=state.languageMeta;
        const config={seed:m.seed,epochs:history.length,imageMode:m.imageMode,taskType:'language',vocabCount:m.vocab.length,trainExamples:m.trainExamples};
        saveRun({kind:'language',title:mode==='fine'?'Fine-tune':'Pre-train',history,config,backend:tf.getBackend(),params:state.languageModel.countParams()});
        lmChart.update('none');
        toast('Language model ready to generate.','good');
      }
      async function onTabularResult(history,metrics){
        referenceActive=false;
        const m=state.tabularMeta;
        const config={...Object.fromEntries(Object.keys(cfgMap).map(k=>[k,m[k]])),omittedColumns:m.omittedColumns||[]};
        const {metric,score,baseline,improvement,split,n,coverage}=metrics;
        saveRun({kind:'tabular',title:sourceName,source,config,history,backend:tf.getBackend(),hash:state.tableHash,params:state.tabularModel.countParams(),metrics:{metric,score,baseline,improvement,split,n,coverage}});
        showTrace();populateSweep();chartView();
        if($('color-mode').value!=='actual')await drawFeatures();
        toast((m.stopReason==='stopped'?'Stopped after ':'Completed ')+history.length+' epochs · '+metrics.split+' '+(metric==='accuracy'?'accuracy '+tabPercent(score):'MAE '+tabNumber(score)),'good');
      }
      function showTrace(){
        const m=state.tabularMeta,epochs=m?.trainingHistory?.length;
        $('trace-status').dataset.live='false';
        let label=referenceActive?'Reference run':m?'Active model':'No runs yet';
        if(m?.tableHash&&state.tableHash!==m.tableHash)label='Other dataset';
        setOutput('trace-status',label+(epochs?' · '+epochs+' epochs':''));
        $('trace-status').title=referenceActive?'Recorded CPU training on the bundled synthetic sample. Train model starts a new run.':m?m.taskType+' · '+m.labelCol+' · '+m.architecture:'Start a run to see training data.';
      }
      function compareRuns(){
        const selected=runs.filter(r=>checkedRuns.has(r.id));
        const key=$('compare-metric').value;
        const length=Math.max(0,...selected.map(r=>r.history.length));
        compareChart.data.labels=Array.from({length},(_,i)=>String(i+1));
        compareChart.data.datasets=selected.map((r,i)=>({
          ...lineSeries('#'+(runs.length-runs.indexOf(r))+' '+r.title+' · '+(r.config.architecture||'MoE'),i),
          data:r.history.map(h=>Number.isFinite(h[key])?h[key]:null)
        }));
        compareChart.update('none');
        const distinct=new Set(selected.map(r=>JSON.stringify([r.kind,r.hash,r.config.taskType,r.config.seed,r.config.labelCol,r.config.valSplit,r.config.calibrationSplit,r.config.testSplit])));
        const none=compareChart.data.datasets.some(d=>!d.data.some(Number.isFinite));
        setOutput('compare-note',!selected.length?'Select up to six runs in the experiment log.':none?'Some selected runs have no data for this metric.':distinct.size>1?'Different data, tasks or splits selected. Treat these curves as descriptive only.':selected[0].kind==='language'?'Language corpora may differ. These curves are descriptive only.':'Selected runs share the same dataset, task, target, split settings and seed.');
      }
      function renderRuns(){
        $('run-count').hidden=!runs.length;setOutput('run-count',runs.length);
        setOutput('history-note',runs.length?(persistence?'Up to 30 runs are kept in this browser. ':'History is in memory only. ')+'Select rows to compare. Reuse restores tabular settings. Save the weights separately in Model files.':'Your completed runs will appear here. The bundled reference model is excluded.');
        const out=$('runs-list');out.replaceChildren();
        if(runs.length){
          const table=document.createElement('table');
          const row=table.createTHead().insertRow();
          ['Compare','Run','Data / model','Task','Architecture','Epochs','Score','Backend','Settings'].forEach(s=>row.append(textEl('th',s)));
          const body=table.createTBody();
          runs.forEach((r,i)=>{
            const tr=body.insertRow();
            const box=document.createElement('input');box.type='checkbox';box.checked=checkedRuns.has(r.id);box.setAttribute('aria-label','Compare '+r.title+' run '+(runs.length-i));
            box.onchange=()=>{
              if(box.checked&&checkedRuns.size>=6){box.checked=false;toast('Compare up to six runs at once.');return;}
              box.checked?checkedRuns.add(r.id):checkedRuns.delete(r.id);compareRuns();
            };
            tr.insertCell().append(box);
            const config=r.config,metrics=r.metrics;
            const score=metrics?metrics.split+' '+(metrics.metric==='accuracy'?tabPercent(metrics.score)+' accuracy':tabNumber(metrics.score)+' MAE'):'Loss '+tabNumber(r.history.at(-1)?.loss);
            for(const str of ['#'+(runs.length-i)+' · '+new Date(r.date).toLocaleString(),r.title,config.taskType,config.architecture||'MoE',r.history.length,score,r.backend])tr.insertCell().textContent=str;
            const cell=tr.insertCell();
            if(r.kind==='tabular'){
              const b=textEl('button','Reuse');
              b.onclick=()=>protect(async()=>{
                if(r.hash!==state.tableHash){
                  if(!Object.hasOwn(samples,r.source))throw Error('Import the original CSV before restoring settings.');
                  await selectDataset(r.source);
                }
                if(r.hash!==state.tableHash)throw Error('The dataset has changed.');
                restoreConfig(config);configureAxes();await drawFeatures();updateQualityOutput();setActiveTab('tabular-section');
                toast('Settings restored. Train model to repeat the experiment.');
              });
              cell.append(b);
            }else cell.textContent='Seed '+config.seed;
          });
          out.append(table);
        }
        compareRuns();
      }
