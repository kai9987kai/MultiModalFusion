      const samples={
        helix:{title:'Triple helix',task:'classification',rows:makeSpiralRows},
        iris:{title:'Iris flowers',task:'classification',rows:()=>parseCSVText(sampleClassificationCSV)},
        house:{title:'House prices',task:'regression',rows:()=>parseCSVText(sampleRegressionCSV)}
      };
      let source='',sourceName='',uploaded=null,tablePage=0,filteredRows=[],legendItems=[],highlighted=null;
      const axisInputs=['axis-x','axis-y','axis-z'].map($);
      const padLabel=v=>isMissing(v)?'Missing':String(v).trim();
      function showTable(table) {
        $('plot-area').hidden=table;
        $('table-area').hidden=!table;
        for(const id of ['view-3d','view-table']){
          const yes=table===(id==='view-table');
          $(id).classList.toggle('chosen',yes);$(id).setAttribute('aria-pressed',yes);
        }
        if(table)showRows();else scatter.resize();
      }
      function filterRows(){
        const q=$('search-rows').value.toLowerCase().trim();
        filteredRows=q?state.rows.filter(row=>Object.values(row).some(v=>String(v).toLowerCase().includes(q))):state.rows;
        tablePage=0;showRows();
      }
      function showRows(){
        const pages=Math.max(1,Math.ceil(filteredRows.length/30));
        tablePage=Math.max(0,Math.min(pages-1,tablePage));
        renderPreview(filteredRows.slice(tablePage*30,tablePage*30+30),state.columns);
        setOutput('page-label',(tablePage+1)+' / '+pages);
        $('prev-page').disabled=!tablePage;$('next-page').disabled=tablePage+1>=pages;
        $('dataset-preview').scrollTop=0;
      }
      function configureAxes(){
        const features=state.columns.filter(x=>x!==$('label-column').value);
        const types=detectColumnTypes(state.rows,features);
        const choices=features.filter(c=>types[c]==='numeric').concat(features.filter(c=>types[c]!=='numeric'));
        axisInputs.forEach((el,i)=>{
          el.replaceChildren(new Option('Flat',''));
          choices.forEach(name=>el.add(new Option(name+(types[name]==='numeric'?'':' (category)'),name)));
          el.value=choices[i]||'';
        });
        $('color-mode').value='actual';
        const target=$('label-column').value;
        const cls=$('task-type').value==='classification';
        setOutput('n-rows',state.rows.length.toLocaleString());
        setOutput('n-features',features.length);
        setOutput('n-classes',!state.rows.length?0:cls?new Set(state.rows.map(r=>r[target]).filter(v=>!isMissing(v)).map(padLabel)).size:'1');
        setOutput('class-unit',cls?'classes':'target');
        $('n-features').nextSibling.nodeValue=features.length===1?' feature':' features';
        setOutput('plot-note','Plotted axes use raw numbers or category indices. Missing coordinates are omitted. '+(state.rows.length>4500?'For speed, the plot samples 4,500 evenly spaced rows. ':'')+'Prediction colours use the active model on displayed rows, including training examples.');
      }
      async function drawFeatures(){
        const axes=axisInputs.map(e=>e.value);
        const types=detectColumnTypes(state.rows,axes.filter(Boolean));
        const levels=axes.map(a=>!a||types[a]==='numeric'?null:new Map([...new Set(state.rows.map(r=>padLabel(r[a])))].sort().map((v,i)=>[v,i])));
        const label=$('label-column').value;
        const mode=$('color-mode').value;
        const meta=state.tabularMeta;
        const size=Math.min(state.rows.length,4500);
        const idx=Array.from({length:size},(_,i)=>Math.floor(i*state.rows.length/size));
        const rows=idx.map(i=>state.rows[i]);
        const numeric=$('task-type').value==='regression';
        const values=rows.map(r=>numeric?isMissing(r[label])?NaN:+r[label]:padLabel(r[label]));
        if(mode!=='actual'){
          if(!meta || meta.taskType!==$('task-type').value||meta.labelCol!==label||meta.featureCols.some(c=>!state.columns.includes(c)))
            throw Error('Train or load a model matching these features, task and target.');
          const preds=await predictArray(state.tabularModel,normalizeMatrix(rows.map(r=>vectorizeRow(r,meta)),meta));
          preds.forEach((p,i)=>{
            const estimated=numeric?p[0]:meta.reverseLabelMap[p.reduce((best,v,j)=>v>p[best]?j:best,0)];
            values[i]=mode==='predicted'?estimated:isMissing(rows[i][label])?(numeric?NaN:'Missing'):numeric?Math.abs(values[i]-estimated):values[i]===estimated?'Correct':'Incorrect';
          });
        }
        let keys=[],project;
        if(numeric){
          const finite=values.filter(Number.isFinite),min=Math.min(...finite),max=Math.max(...finite);
          const breaks=[min,(min+max)/2,max];
          keys=finite.length?breaks.map((v,i)=>({label:String(+v.toPrecision(4)),color:palette[i]})):[];
          if(min===max)keys=keys.slice(0,1);
          project=v=>Number.isFinite(v)?keys.reduce((k,e,i)=>Math.abs(v-breaks[i])<Math.abs(v-breaks[k])?i:k,0):-1;
        }else{
          const names=[...new Set(values)].sort(),many=names.length>8;
          keys=names.slice(0,many?7:8).map((v,i)=>({label:v,color:mode==='errors'?(v==='Correct'?palette[1]:v==='Incorrect'?palette[2]:'#8a93a9'):palette[i]}));
          if(many)keys.push({label:'Other ('+(names.length-7)+')',color:palette[7]});
          project=v=>Math.min(7,names.indexOf(v));
        }
        const points=rows.map((row,i)=>{
          const [x,y,z]=axes.map((a,k)=>!a?0:isMissing(row[a])?NaN:levels[k]?levels[k].get(padLabel(row[a])):Number(row[a]));
          const color=keys[project(values[i])]?.color||'#8a93a9';
          const text=mode==='actual'?label:mode==='predicted'?'Prediction':numeric?'Absolute error':'Outcome';
          return {x,y,z,color,index:idx[i]+1,label:text+' · '+(numeric?Number.isFinite(values[i])?String(+values[i].toPrecision(6)):'Missing':values[i])};
        });
        scatter.set(points,axes);
        legendItems=keys;highlighted=null;
        const legend=$('legend');legend.replaceChildren();
        if(mode!=='actual'||numeric)legend.append(textEl('span',mode==='actual'?'Target ≈':mode==='errors'?numeric?'Error ≈':'Outcome':'Predicted'+(numeric?' ≈':''),'hint'));
        for(const {label,color} of keys){
          const button=document.createElement('button');
          const dot=document.createElement('i'); dot.style.setProperty('--dot',color);
          button.append(dot,textEl('span',label));
          button.title='Highlight '+label;button.setAttribute('aria-pressed','false');
          button.onclick=()=>{
            highlighted=highlighted===color?null:color;
            scatter.visible(highlighted);
            legend.querySelectorAll('button').forEach(item=>{
              item.classList.toggle('dim',!!highlighted&&item!==button);
              item.setAttribute('aria-pressed',!!highlighted&&item===button);
            });
          };
          legend.append(button);
        }
      }
      function updateInputSelection(){
        const features=state.columns.filter(c=>c!==$('label-column').value);
        const omitted=state.omittedColumns||[];
        const leaks=(state.possibleLeaks||[]).filter(c=>features.includes(c));
        const selected=features.length-omitted.filter(c=>features.includes(c)).length;
        const flag=leaks.find(c=>!omitted.includes(c));
        setOutput('input-note',selected+' of '+features.length+' selected. The plot and table still show all columns.');
        setOutput('feature-count',omitted.length?selected+' inputs':'');
        $('leak-warning').hidden=!flag;
        if(flag)setOutput('leak-warning','Review inputs · '+flag+' identifies every label');
        const holder=$('feature-choices');holder.replaceChildren();
        for(const c of features){
          const label=textEl('label','');
          const box=document.createElement('input');
          box.type='checkbox';box.checked=!omitted.includes(c);
          box.value=c;
          box.onchange=()=>{
            if(!box.checked && selected<=1){box.checked=true;toast('Keep at least one model input.','bad');return;}
            state.omittedColumns=box.checked?omitted.filter(n=>n!==c):omitted.concat(c);
            const scroll=holder.scrollTop;
            updateInputSelection();holder.scrollTop=scroll;
            [...holder.querySelectorAll('input')].find(item=>item.value===c)?.focus({preventScroll:true});
          };
          label.append(box,textEl('span',c));
          if(leaks.includes(c))label.append(textEl('small','Label match','warn'));
          holder.append(label);
        }
      }
      async function onDatasetChange(title){
        sourceName=title;setOutput('source-name',sourceName);
        document.querySelectorAll('[data-source]').forEach(b=>{
          b.classList.toggle('selected',b.dataset.source===source);
          b.setAttribute('aria-pressed',b.dataset.source===source);
        });
        $('search-rows').value='';filterRows();configureAxes();
        if(!state.tabularModel)updateChartTitles($('task-type').value);
        updateInputSelection();scatter.reset();showTable(false);
        await drawFeatures();updateStats();
        showTrace();
      }
      async function selectDataset(which){
        const ds=which==='custom'?uploaded:samples[which];
        if(!ds)return;
        source=which;
        if($('viewer').classList.contains('expanded'))toggleExpanded();
        $('task-type').value=ds.task;
        setActiveTab('tabular-section');
        if(referenceActive&&which!=='helix')clearTabular();
        await loadRows(ds.rows(),ds.title);
        if(which==='helix'&&!state.tabularModel&&$('reference'))await loadReference();
      }
      async function importCSV(file){
        if(!file)return;
        const rows=await parseCSVFile(file);
        const target=Object.keys(rows[0]).at(-1);
        const numeric=detectColumnTypes(rows,[target])[target]==='numeric';
        const task=numeric&&new Set(rows.map(r=>r[target])).size>12?'regression':'classification';
        uploaded={title:file.name,task,rows:()=>rows};
        $('custom-dataset').hidden=false;
        $('custom-dataset').querySelector('span').textContent=file.name;
        await selectDataset('custom');
        toast('CSV loaded. Check the target column and task before training.');
      }
      function toggleExpanded(){
        const expanded=$('viewer').classList.toggle('expanded');
        $('expand').setAttribute('aria-pressed',expanded);
        $('expand').title=expanded?'Exit expanded view':'Expand view';
        $('expand').setAttribute('aria-label',$('expand').title);
        $('expand').querySelector('use').setAttribute('href',expanded?'#i-x':'#i-expand');
        document.querySelectorAll('main > :not(#tabular-section),#tabular-section > :not(.workbench),.config,aside').forEach(el=>el.inert=expanded);
        scatter.resize();
      }
      function populateSweep(){
        const meta=state.tabularMeta;
        const names=meta?.featureCols.filter(c=>meta.colTypes[c]==='numeric')||[];
        $('sweep-feature').replaceChildren(...names.map(n=>new Option(n,n)));
        setOutput('sweep-note',names.length?'':'This view needs a trained model with numeric features.');
        sweepChart.data.datasets=[];resetChart(sweepChart);
        setOutput('model-inspection','Inspect the current model for layer details.');
        $('predict-input').value='';
        if(meta&&meta.featureCols.every(c=>state.columns.includes(c)))useRow(0);
      }
      function useRow(index){
        const meta=state.tabularMeta;
        if(!meta||!state.rows.length||!meta.featureCols.every(c=>state.columns.includes(c)))throw Error('Load the matching dataset and model first.');
        const row=state.rows[index??Math.floor(Math.random()*state.rows.length)];
        $('predict-input').value=Papa.unparse([meta.featureCols.map(c=>row[c])]);
      }
      async function sweepFeature(){
        const m=state.tabularMeta,feature=$('sweep-feature').value;
        if(!m||!feature)throw Error('Choose a trained model with a numeric input.');
        const row=parsePredictInput(m);
        const {min,max}=m.numericStats[feature];
        if(min===max)throw Error('This feature is constant in the training data.');
        const values=Array.from({length:41},(_,i)=>min+(max-min)*i/40);
        const matrix=values.map(v=>vectorizeRow({...row,[feature]:v},m));
        const predictions=await predictArray(state.tabularModel,normalizeMatrix(matrix,m));
        const cls=m.taskType==='classification',n=predictions[0].length;
        const columns=Array.from({length:n},(_,i)=>i).sort((a,b)=>mean(predictions.map(p=>p[b]))-mean(predictions.map(p=>p[a]))).slice(0,6);
        sweepChart.data.labels=values.map(v=>String(+v.toPrecision(4)));
        sweepChart.data.datasets=columns.map((j,i)=>({...lineSeries(cls?m.reverseLabelMap[j]:m.labelCol,i),data:predictions.map(p=>p[j])}));
        sweepChart.update();
        setOutput('sweep-note',feature+' from '+min+' to '+max+' · '+(cls?(n>6?'Top six classes by mean probability':'Class probabilities'):'Predicted '+m.labelCol)+' · 41 evaluations');
      }
