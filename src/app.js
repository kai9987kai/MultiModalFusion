      // Shell controls, interaction locking, run lifecycle and runtime diagnostics
      let currentJob=null, toastTimer;
      function toast(message,type='info'){
        const el=$('toast');
        (document.querySelector('dialog[open]')||document.body).append(el);
        el.textContent=message;
        el.dataset.type=type;el.hidden=false;
        clearTimeout(toastTimer);
        toastTimer=setTimeout(()=>el.hidden=true,type==='bad'?6500:3650);
      }
      const on=(id,fn,event='click')=>$(id).addEventListener(event,fn);
      const reportError=err=>{
        const message=err?.message||String(err);
        appendLog(message,'bad');toast(message,'bad');
      };
      async function protect(action,title='',unit='Epoch'){
        if(currentJob){toast('Wait for the active operation to finish.');return;}
        const job=currentJob={paused:false,stopped:false,title,unit};
        const targets=[...document.querySelectorAll('.config input,.config select,.config button,#advanced input,#advanced select,#language-section :is(input,textarea,button,select),#datasets button,#datasets input,.analysis :is(input,select,button:not([data-panel])),#train-tabular-btn,#files-btn,#files button:not([data-close]),#model-input,#backend-btn,#clear-all-btn,#export-history-btn,#axes-btn')].filter(el=>!el.disabled);
        targets.forEach(el=>el.disabled=true);
        document.body.dataset.busy='true';
        if(title){
          $('run-status').hidden=false;setOutput('run-title',title);setOutput('epoch-label','Starting…');
          $('pause').disabled=$('stop').disabled=false;pauseUI();
        }
        try{return await action();}
        catch(err){reportError(err);}
        finally{
          targets.forEach(el=>el.disabled=false);
          $('run-status').hidden=true;currentJob=null;
          document.body.dataset.busy='false';
          updateStats();
        }
      }
      function pauseUI(){
        const paused=currentJob?.paused;
        $('pause').querySelector('use').setAttribute('href',paused?'#i-play':'#i-pause');
        $('pause').lastChild.nodeValue=paused?'Resume':'Pause';
      }
      async function runCheckpoint(step,total){
        const job=currentJob;
        if(!job)return true;
        setOutput('epoch-label',job.unit+' '+step+' / '+total);
        if(job.title==='Tabular training')setOutput('trace-status','Epoch '+step+' of '+total);
        if(job.title!=='Tabular training')await tf.nextFrame();
        if(job.paused&&!job.stopped){
          setOutput('run-title','Paused');
          await new Promise(resolve=>job.wake=resolve);
          job.wake=null;
        }
        setOutput('run-title',job.stopped?'Finishing…':job.title);
        return !job.stopped;
      }
      on('pause',()=>{
        if(!currentJob)return;
        currentJob.paused=!currentJob.paused;
        setOutput('run-title',currentJob.paused?'Pausing…':currentJob.title);
        if(!currentJob.paused)currentJob.wake?.();
        pauseUI();
      });
      on('stop',()=>{
        if(!currentJob)return;
        currentJob.stopped=true;currentJob.wake?.();
        setOutput('run-title','Stopping…');
        $('pause').disabled=$('stop').disabled=true;
      });
      function updateStats(){
        const mem=tf.memory(),t=state.tabularModel,l=state.languageModel;
        const ram=(mem.numBytes/1048576).toFixed(2)+' MB';
        setOutput('backend-stat',tf.getBackend()?.toUpperCase()||'Starting');
        setOutput('engine-name',tf.getBackend()||'Starting');setOutput('engine-ram',ram);
        setOutput('tensor-stat',mem.numTensors.toLocaleString());setOutput('memory-hint',ram+' tracked');
        setOutput('backend-hint','TensorFlow.js '+tf.version.tfjs);
        for(const [id,model] of [['lm',l],['tabular',t]])setOutput(id+'-stat',model?model.countParams().toLocaleString()+' params':'None');
        setOutput('lm-hint',l?state.languageMeta.vocab.length+' tokens':'No vocabulary yet');
        setOutput('tabular-hint',t?state.tabularMeta.taskType+' · '+state.tabularMeta.vectorNames.length+' features':'No weights loaded');
        setOutput('lm-file-state',l?$('lm-stat').textContent+' · '+$('lm-hint').textContent:'No active model.');
        setOutput('tab-file-state',t?$('tabular-stat').textContent+' · '+$('tabular-hint').textContent+(referenceActive?' · bundled reference':''):'No active model.');
        setOutput('diagnostics',JSON.stringify({
          backend:tf.getBackend(),tfjs:tf.version.tfjs,memory:mem,
          languageModel:l?{params:l.countParams(),layers:l.layers.length}:null,
          tabularModel:t?{params:t.countParams(),layers:t.layers.length,trainingSource:state.tabularMeta.tableHash,reference:referenceActive}:null,
          imageExtractorCached:!!state.mobileNet,rowsLoaded:state.rows.length,dataset:state.tableHash,
          holdoutRows:state.lastHoldout?.y?.length||0,uncertainty:state.tabularMeta?.uncertainty?.type||null
        },null,2));
      }
      function prepareWasm(){
        if(!tf.wasm||typeof WebAssembly==='undefined')return false;
        const resource=id=>URL.createObjectURL(new Blob([fromBase64($(id).textContent)],{type:'application/wasm'}));
        const base=resource('tfjs-backend-wasm.wasm'),simd=resource('tfjs-backend-wasm-simd.wasm');
        tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT',false);
        tf.wasm.setWasmPaths({'tfjs-backend-wasm.wasm':base,'tfjs-backend-wasm-simd.wasm':simd,'tfjs-backend-wasm-threaded-simd.wasm':simd});
        return true;
      }
      let wasmAvailable=false;
      async function switchBackend(){
        const current=tf.getBackend(),backends=wasmAvailable?['cpu','wasm','webgl']:['cpu','webgl'];
        const skipped=[];
        for(let i=1;i<=backends.length;i++){
          const next=backends[(backends.indexOf(current)+i)%backends.length];
          try{
            if(!await tf.setBackend(next))throw Error('Backend unavailable.');
            await tf.ready();
            tf.tidy(()=>tf.ones([1]).square().dataSync());
            const message=(skipped.length?'Skipped '+skipped.join(', ')+'. ':'')+'Active backend · '+next.toUpperCase();
            toast(message);appendLog(message,'good');return;
          }catch(err){
            skipped.push(next);
            appendLog('Could not use '+next+'. '+err.message,'warn');
          }
        }
        throw Error('No working backend found. Reload the lab.');
      }
      async function trainLanguageWithFallback(mode){
        // Embedding gradients require UnsortedSegmentSum, unavailable on TF.js WASM 4.22.
        const wasWasm=tf.getBackend()==='wasm';
        if(wasWasm){
          appendLog('Using CPU for language embedding gradients. WASM will resume after training.');
          await tf.setBackend('cpu');await tf.ready();updateStats();
        }
        try{await trainLanguage(mode);}
        finally{if(wasWasm){await tf.setBackend('wasm');await tf.ready();}}
      }
      function menu(open){
        document.body.classList.toggle('menu',open);$('shade').hidden=!open;
        $('open-side').setAttribute('aria-expanded',open);
        if(open)$('close-side').focus();
      }
      const tabNames={'tabular-section':'Training lab','language-section':'Language & image','history-section':'Run history','logs-section':'Diagnostics'};
      function setActiveTab(id){
        menu(false);
        document.querySelectorAll('.tab-btn').forEach(b=>{
          b.classList.toggle('active',b.dataset.tab===id);b.setAttribute('aria-pressed',b.dataset.tab===id);
        });
        document.querySelectorAll('.section').forEach(sec=>sec.classList.toggle('active',sec.id===id));
        setOutput('page-title',tabNames[id]);
        $('breadcrumb').hidden=$('train-tabular-btn').hidden=id!=='tabular-section';
        $('files-btn').hidden=id==='history-section'||id==='logs-section';
        if(id==='tabular-section'){scatter.resize();chartView();}
        if(id==='history-section')renderRuns();
        if(id==='logs-section'){$('logs').scrollTop=$('logs').scrollHeight;updateStats();}
        window.scrollTo(0,0);
      }
      function switchPanel(id){
        document.querySelectorAll('[data-panel]').forEach(b=>{
          b.classList.toggle('active',b.dataset.panel===id);
          b.setAttribute('aria-pressed',b.dataset.panel===id);
          $('panel-'+b.dataset.panel).hidden=b.dataset.panel!==id;
        });
      }
      function theme(mode){
        document.body.dataset.theme=mode;
        $('theme-btn').querySelector('use').setAttribute('href',mode==='dark'?'#i-sun':'#i-moon');
        setPref('observatory.theme',mode);recolourCharts();
      }
      function updateSplit(){
        const parts=['val-split','calibration-split','test-split'].map(id=>Number($(id).value));
        const remaining=1-parts.reduce((a,b)=>a+b,0);
        const el=$('split-bar');el.replaceChildren();
        const labels=['train','validation','calibration','test'];
        const summary=[remaining,...parts].map((f,i)=>{
          const span=document.createElement('span');
          span.style.cssText='background:'+palette[i]+';width:'+Math.max(0,f*100)+'%';
          el.append(span);
          return +(f*100).toFixed(2)+'% '+labels[i];
        });
        const valid=remaining>1e-8&&parts.every(v=>v>=0&&v<=.8);
        setOutput('split-summary',valid?summary.join(' · '):'Choose fractions between 0 and 0.8 and leave some rows for training.');
        $('split-summary').style.color=valid?'':'var(--bad)';
        return valid;
      }
      function copyString(str){
        if(!str)return;
        return (async()=>{
          try{await navigator.clipboard.writeText(str);}
          catch{
            const area=document.createElement('textarea');document.body.append(area);
            area.value=str;area.select();const success=document.execCommand('copy');area.remove();
            if(!success)throw Error('Clipboard permission denied. Select the text and copy it manually.');
          }
          toast('Copied to clipboard.');
        })().catch(reportError);
      }
      document.querySelectorAll('.tab-btn').forEach(b=>b.onclick=()=>setActiveTab(b.dataset.tab));
      document.querySelectorAll('[data-panel]').forEach(b=>b.onclick=()=>switchPanel(b.dataset.panel));
      document.querySelectorAll('[data-source]').forEach(b=>b.onclick=()=>protect(()=>selectDataset(b.dataset.source)));
      on('theme-btn',()=>theme(document.body.dataset.theme==='light'?'dark':'light'));
      on('open-side',()=>menu(true));on('close-side',()=>menu(false));on('shade',()=>menu(false));
      document.addEventListener('keydown',e=>{
        if(e.key!=='Escape'||document.querySelector('dialog[open]'))return;
        if($('viewer').classList.contains('expanded'))toggleExpanded();else menu(false);
      });
      document.querySelectorAll('[data-close]').forEach(b=>b.onclick=()=>b.closest('dialog').close());
      on('settings-btn',()=>setActiveTab('logs-section'));
      on('help-btn',()=>{menu(false);$('guide').showModal();});
      on('files-btn',()=>{updateStats();$('files').showModal();});
      on('advanced-btn',()=>{updateSplit();$('advanced').showModal();});
      on('leak-warning',()=>{$('advanced-btn').click();$('feature-choices').scrollIntoView({block:'center'});});
      on('select-all-features',()=>{state.omittedColumns=[];updateInputSelection();});
      on('advanced',updateSplit,'input');
      on('advanced-done',()=>{if(updateSplit())$('advanced').close();});
      on('default-config',()=>{
        document.querySelectorAll('#advanced input,#advanced select').forEach(el=>{
          if(el.type==='checkbox')el.checked=el.defaultChecked;
          else if(el.tagName==='SELECT')el.value=[...el.options].find(opt=>opt.defaultSelected).value;
          else el.value=el.defaultValue;
        });state.omittedColumns=[];updateInputSelection();updateSplit();
      });
      let priorView;
      on('axes-btn',()=>{
        priorView=[...axisInputs,$('color-mode')].map(el=>el.value);
        $('axes').showModal();
      });
      on('axes',()=>{
        if(priorView)[...axisInputs,$('color-mode')].forEach((el,i)=>el.value=priorView[i]);
      },'close');
      on('axes-apply',()=>protect(async()=>{
        await drawFeatures();priorView=null;
        $('axes').close();showTable(false);
      }));
      on('snapshot',()=>{
        const link=document.createElement('a');link.href=scatter.snapshot(sourceName+' · '+$('color-mode').selectedOptions[0].text,legendItems);
        link.download='Observatory-plot.png';link.click();
      });
      on('expand',toggleExpanded);
      on('view-3d',()=>showTable(false));on('view-table',()=>showTable(true));
      on('orbit',()=>$('orbit').setAttribute('aria-pressed',scatter.rotate()));
      on('zoom-in',()=>scatter.zoom(1.2));on('zoom-out',()=>scatter.zoom(1/1.2));
      on('reset-view',()=>{if($('orbit').getAttribute('aria-pressed')==='true')$('orbit').click();scatter.reset();});
      on('search-rows',filterRows,'input');on('prev-page',()=>{tablePage--;showRows();});on('next-page',()=>{tablePage++;showRows();});
      on('upload-btn',()=>$('csv-input').click());
      on('csv-input',e=>{const f=e.target.files[0];e.target.value='';if(f)protect(()=>importCSV(f));},'change');
      document.addEventListener('dragover',e=>{
        if(!e.dataTransfer?.types.includes('Files'))return;
        e.preventDefault();
        if($('tabular-section').classList.contains('active')&&!currentJob&&!document.querySelector('dialog[open]'))$('drop-mask').hidden=false;
      });
      document.addEventListener('dragleave',e=>{if(!e.relatedTarget)$('drop-mask').hidden=true;});
      document.addEventListener('drop',e=>{
        if(e.target.id==='image-input'||e.target.id==='model-input')return;
        e.preventDefault();$('drop-mask').hidden=true;
        const f=e.dataTransfer?.files?.[0];
        if(!f||!$('tabular-section').classList.contains('active')||document.querySelector('dialog[open]'))return;
        if(!/\.(csv|tsv)$/i.test(f.name))return toast('Choose a CSV or TSV file.','bad');
        protect(()=>importCSV(f));
      });
      ['task-type','label-column'].forEach(id=>on(id,()=>protect(async()=>{
        if(id==='label-column')state.omittedColumns=[];
        configureAxes();await drawFeatures();updateQualityOutput();updateInputSelection();
        if(!state.tabularModel)updateChartTitles($('task-type').value);
      }),'change'));
      on('metric-view',chartView,'change');
      on('train-tabular-btn',()=>protect(async()=>{
        updateChartTitles($('task-type').value);
        $('trace-status').dataset.live='true';setOutput('trace-status','Starting…');
        switchPanel('evaluation');
        try{await trainTabularModel();}
        finally{updateChartTitles(state.tabularMeta?.taskType||$('task-type').value);showTrace();}
      },'Tabular training'));
      on('smart-suggest-btn',()=>protect(()=>{if(!state.rows.length)throw Error('Choose a dataset first.');smartSuggestSettings();toast('Suggested settings applied.');}));
      on('predict-tabular-btn',()=>protect(predictTabular));
      on('random-row',()=>protect(()=>useRow()));
      on('sweep-btn',()=>protect(sweepFeature));
      on('dataset-csv',()=>{if(state.rows.length)downloadText('Observatory-data.csv',Papa.unparse(state.rows,{escapeFormulae:true}),'text/csv');else toast('No rows loaded.');});
      on('pretrain-btn',()=>protect(()=>trainLanguageWithFallback('pre'),'Pre-training'));
      on('finetune-btn',()=>protect(()=>trainLanguageWithFallback('fine'),'Fine-tuning'));
      on('generate-btn',()=>protect(generateResponse,'Generating','Token'));
      on('rebuild-language-btn',()=>{if(!state.languageModel||confirm('Clear the active language model to start with a fresh vocabulary?')){clearLanguageModel();appendLog('Language model reset.','warn');}});
      on('copy-response',()=>copyString($('response').textContent));
      on('model-input',e=>{
        const files=[...e.target.files];e.target.value='';$('files').close();protect(()=>importModel(files));
      },'change');
      for(const kind of ['language','tabular']){
        const language=kind==='language';
        const operations={
          save:language?saveLanguageModel:saveTabularModel,
          load:async()=>{await (language?loadLanguageModel():loadTabularModel());await afterLoad(kind);},
          download:language?downloadLanguageModel:downloadTabularModel,
          bundle:()=>downloadBundle(kind)
        };
        for(const [verb,action] of Object.entries(operations))on(verb+'-'+kind+(verb==='bundle'?'':'-btn'),()=>{$('files').close();protect(action);});
      }
      for(const [id,fn] of Object.entries({'inspect-language':inspectLanguageModel,'inspect-tabular':inspectTabularModel,
        importance:computePermutationImportance,anomaly:scanAnomalies,'export-history':exportTrainingHistory,
        'export-predictions':exportPredictionsCSV,'clear-all':resetLab,backend:switchBackend}))
        on(id+'-btn',()=>protect(fn));
      on('memory-btn',()=>{updateStats();toast('Memory counters refreshed.');});
      on('log-filter',()=>{
        const q=$('log-filter').value.toLowerCase();
        for(const entry of $('logs').children)entry.hidden=!entry.textContent.toLowerCase().includes(q);
      },'input');
      on('copy-logs-btn',()=>copyString(state.logs.join('\n')));
      on('clear-logs-btn',()=>{state.logs=[];$('logs').replaceChildren();$('log-filter').value='';appendLog('Logs cleared.');});
      on('download-logs-btn',()=>downloadText('Observatory-logs.txt',state.logs.join('\n')));
      on('export-runs',()=>downloadText('Observatory-runs.json',JSON.stringify(runs,null,2),'application/json'));
      on('forget-runs',()=>{
        if(runs.length&&confirm('Delete the stored experiment summaries? Saved models are unaffected.')){
          runs=[];checkedRuns.clear();persistence=setPref(historyKey,[]);renderRuns();
          if(!persistence)toast('Browser storage could not be cleared.','bad');
        }
      });
      on('compare-metric',compareRuns,'change');
      try{wasmAvailable=prepareWasm();}catch(err){appendLog('WASM unavailable. '+err.message,'warn');}
      await tf.setBackend('cpu');
      await tf.ready();
      await document.fonts.ready;
      if(getPref('observatory.theme','dark')==='light')theme('light');
      appendLog('TensorFlow.js '+tf.version.tfjs+' ready on '+tf.getBackend()+'.','good');
      renderRuns();
      switchPanel('evaluation');
      await protect(()=>selectDataset('helix'));
      if($('reference')&&!state.tabularModel)appendLog('Reference unavailable. Training remains available.', 'warn');
      updateStats();setInterval(updateStats,5000);
      document.body.dataset.ready='true';
    })().catch(err=>{
      const log=document.getElementById('logs');
      if(log)log.textContent+='Startup error: '+err.message;
      const message=document.getElementById('toast');
      message.hidden=false;message.textContent='Unable to start the lab. '+err.message;
      console.error(err);
    });
