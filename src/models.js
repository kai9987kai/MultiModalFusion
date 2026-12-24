      let referenceActive=false;
      function disposeModel(model) {
        if(!model)return;
        const optimizer=model.optimizer;
        model.dispose();
        optimizer?.dispose();
      }
      function toBase64(buf){
        const data=new Uint8Array(buf),arr=[];
        for(let i=0;i<data.length;i+=32768)arr.push(String.fromCharCode(...data.subarray(i,i+32768)));
        return btoa(arr.join(''));
      }
      function fromBase64(data){
        const str=atob(data),raw=new Uint8Array(str.length);
        for(let i=0;i<str.length;i++)raw[i]=str.charCodeAt(i);
        return raw.buffer;
      }
      async function modelPackage(kind){
        const model=state[kind+'Model'];
        if(!model)throw Error('Train or load a '+kind+' model first.');
        let packed;
        await model.save(tf.io.withSaveHandler(async artifacts=>{
          const {modelTopology,weightSpecs,weightData}=artifacts;
          const raw=Array.isArray(weightData)?await new Blob(weightData).arrayBuffer():weightData;
          packed={format:'Observatory.v5',kind,modelTopology,weightSpecs,weights:toBase64(raw),meta:state[kind+'Meta']};
          return {modelArtifactsInfo:tf.io.getModelArtifactsInfoForJSON(artifacts)};
        }));
        return packed;
      }
      async function downloadBundle(kind){
        downloadText('Observatory-'+kind+'.json',JSON.stringify(await modelPackage(kind)),'application/json');
        appendLog('Portable '+kind+' model exported.','good');
      }
      async function unpackModel(data){
        if(data?.format!=='Observatory.v5'||!['tabular','language'].includes(data.kind)||!data.meta||!data.modelTopology||!Array.isArray(data.weightSpecs)||typeof data.weights!=='string')
          throw Error('Select an Observatory portable file, or a TF.js model with its weights and metadata.');
        const weightData=fromBase64(data.weights);
        const expected=data.weightSpecs.reduce((n,s)=>n+4*s.shape.reduce((a,b)=>a*b,1),0);
        if(expected!==weightData.byteLength)throw Error('The model weights are incomplete or unsupported.');
        return tf.loadLayersModel(tf.io.fromMemory({modelTopology:data.modelTopology,weightSpecs:data.weightSpecs,weightData}));
      }
      async function importModel(files){
        if(!files.length)return;
        const json=await Promise.all(files.filter(f=>/\.json$/i.test(f.name)).map(async f=>JSON.parse(await f.text())));
        const bin=files.filter(f=>/\.bin$/i.test(f.name));
        let model,meta,kind;
        try{
          if(json.length===1&&!bin.length){
            const data=json[0];
            model=await unpackModel(data);meta=data.meta;kind=data.kind;
          }else{
            const artifact=json.find(v=>v.modelTopology&&v.weightsManifest);
            if(!artifact||bin.length!==1||json.length>2||artifact.weightsManifest.length!==1)
              throw Error('Choose one model JSON, one BIN file and its metadata JSON.');
            meta=json.find(v=>v!==artifact)||artifact.userDefinedMetadata?.tabularMeta||artifact.userDefinedMetadata?.languageMeta;
            if(!meta)throw Error('Missing model metadata. Include the matching metadata JSON file.');
            const embedded=artifact.userDefinedMetadata?.languageMeta||artifact.userDefinedMetadata?.tabularMeta;
            if(embedded&&JSON.stringify(meta)!==JSON.stringify(embedded))throw Error('The supplied metadata differs from the model metadata.');
            kind=meta.vocab?'language':'tabular';
            model=await tf.loadLayersModel(tf.io.fromMemory({modelTopology:artifact.modelTopology,weightSpecs:artifact.weightsManifest[0].weights,weightData:await bin[0].arrayBuffer()}));
          }
          if(kind==='language')adoptLanguageModel(model,meta);
          else adoptTabularModel(model,meta);
          await afterLoad(kind);
          toast('Imported '+kind+' model.','good');
        }catch(err){
          if(model&&model!==state.tabularModel&&model!==state.languageModel)disposeModel(model);
          throw err;
        }
      }
      async function afterLoad(kind,reference=false){
        if(kind==='language'){setActiveTab('language-section');return;}
        referenceActive=reference;
        if(!reference)setActiveTab('tabular-section');
        const meta=state.tabularMeta;
        restoreConfig(meta);
        if(state.rows.length){configureAxes();await drawFeatures();updateQualityOutput();}
        updateChartTitles(meta.taskType);
        populateSweep();showTrace();
      }
      async function loadReference(){
        const data=JSON.parse($('reference').textContent);
        if(data.meta.tableHash!==state.tableHash)throw Error('The reference model does not match the current data.');
        const model=await unpackModel(data);
        try{adoptTabularModel(model,data.meta);}catch(err){if(state.tabularModel!==model)disposeModel(model);throw err;}
        await afterLoad('tabular',true);
        appendLog('Loaded the bundled Triple helix CPU reference model and its recorded training curves.','good');
      }
      function clearTabular(){
        disposeModel(state.tabularModel);
        state.tabularModel=state.tabularMeta=window.tabularModel=null;
        state.lastTrainingVectors=state.lastHoldout=state.lastImportance=state.groupedImportance=null;
        referenceActive=false;
        resetTrainingObservatory();setProgress('progress-bar',0);
        setOutput('report-output','Your training summary will appear here.');
        setOutput('evaluation-output','Train a model to compare its results with a baseline.');
        setOutput('uncertainty-output','Choose a calibration split under Advanced settings.');
        setOutput('predict-output','No prediction yet.');
        setOutput('feature-order','Choose a trained model first.');
        setOutput('importance-output','Train a model to analyse the importance of each input.');
        $('predict-input').placeholder='Train a model to see the feature order.';
        populateSweep();showTrace();
      }
      function resetLab(){
        if(!confirm('Clear in-memory models, images, datasets and charts? Saved models and run history will remain.'))return;
        if($('orbit').getAttribute('aria-pressed')==='true')$('orbit').click();
        clearLanguageModel();clearLanguageImage();state.mobileNet?.model?.dispose();state.mobileNet=null;
        clearTabular();
        source='';sourceName='';state.rows=[];state.omittedColumns=[];state.possibleLeaks=[];state.columns=[];state.tableHash=null;uploaded=null;
        $('custom-dataset').hidden=true;$('csv-input').value='';
        populateLabelSelect([]);configureAxes();updateInputSelection();
        setOutput('profile-output','No data loaded.');setOutput('quality-output','Import a CSV or select a dataset.');
        $('source-name').textContent='Choose a dataset';$('legend').replaceChildren();legendItems=[];scatter.set([]);
        document.querySelectorAll('[data-source]').forEach(el=>{el.classList.remove('selected');el.setAttribute('aria-pressed','false');});
        $('search-rows').value=''; filterRows();showTable(false);
        updateStats();appendLog('In-memory lab reset.','good');toast('In-memory models and datasets cleared.');
      }
