      // Training charts. Hidden chart datasets keep recording with no per-epoch repaint.
      const css = name => getComputedStyle(document.body).getPropertyValue('--' + name).trim();
      const charts = new Map();
      const palette = ['#ad91ff','#41dfcb','#ff996b','#68b5ff','#f48db6','#edce61','#7996ff','#8bcc75'];
      const chartColor = i => (document.body.dataset.theme==='light' ? ['#7348da','#008d85','#d56027','#3775ca','#b13d7a','#b47a16'] : palette)[i%6];
      const textEl = (tag, text, cls='') => {
        const el = document.createElement(tag);
        if (cls) el.className=cls;
        el.textContent=text;
        return el;
      };
      function newChart(key,labels,zero=true, colors=[0,1], basic=false) {
        const canvas=$(key+'-chart');
        const chart = new Chart(canvas,{
          type:'line',
          data:{labels:[],datasets:labels.map((name,i)=>lineSeries(name,colors[i],i===0 && !basic))},
          options:{
            animation:false, responsive:true, maintainAspectRatio:false,normalized:true,
            interaction:{mode:'index',intersect:false},
            layout:{padding:{right:6,top:4}},
            plugins:{
              legend:{display:basic,position:'bottom',labels:{usePointStyle:true,pointStyle:'line',color:css('muted'),font:{size:11,family:'Inter'}}},
              tooltip:{displayColors:true,boxWidth:8,boxHeight:8,padding:10,callbacks:{
                title:items=>(key==='sweep'?$('sweep-feature').value+' · ':'Epoch ')+(items[0]?.label??''),
                label:item=>item.dataset.label+'  '+fmtGraph(key,item.parsed.y)
              }}
            },
            scales:{
              x:{border:{display:false},grid:{display:false},ticks:{color:css('subtle'),maxTicksLimit:8,maxRotation:0,padding:7,font:{size:11,family:'Inter'}}},
              y:{border:{display:false},beginAtZero:zero,grid:{color:css('grid'),drawTicks:false},ticks:{color:css('subtle'),maxTicksLimit:6,padding:9,font:{size:11,family:'Inter'},callback:v=>fmtGraph(key,v)}}
            }
          }
        });
        charts.set(key,chart);
        if(!basic) buildKey(key);
        return chart;
      }
      function fmtGraph(key,v) {
        if(!Number.isFinite(v))return '—';
        if(key==='metric'&&$('metric-title').textContent==='Accuracy')return +(v*100).toFixed(1)+'%';
        return Math.abs(v)>0 && Math.abs(v)<.0001 ? v.toExponential(1) : String(+v.toPrecision(4));
      }
      function lineSeries(name,c=0,fill=false) {
        return {label:name,data:[],seriesColour:c, borderColor:chartColor(c), backgroundColor(ctx){
          const a=ctx.chart.chartArea, colour=chartColor(c);
          if(!fill||!a)return colour+'18';
          const gradient=ctx.chart.ctx.createLinearGradient(0,a.top,0,a.bottom);
          gradient.addColorStop(0,colour+'33');gradient.addColorStop(1,colour+'02');
          return gradient;
        },borderWidth:2.2,fill:fill?'origin':false,pointRadius:ctx=>ctx.dataset.data.length===1?3:0,
        pointHoverRadius:4,pointHoverBorderWidth:1.5,pointHoverBackgroundColor:'#fff',tension:.28,cubicInterpolationMode:'monotone',spanGaps:false};
      }
      function buildKey(key) {
        const chart=charts.get(key), legend=$(key+'-legend');
        if(!legend)return;
        legend.replaceChildren();
        chart.data.datasets.forEach((ds,i)=>{
          const btn=textEl('button',ds.label,'chart-key');
          const dot=document.createElement('i');
          dot.style.setProperty('--dot',ds.borderColor);
          btn.prepend(dot);
          const active=chart.isDatasetVisible(i);
          btn.classList.toggle('dim',!active);
          btn.setAttribute('aria-pressed',active);
          btn.onclick=()=>{
            chart.setDatasetVisibility(i,!chart.isDatasetVisible(i));
            btn.classList.toggle('dim',!chart.isDatasetVisible(i));
            btn.setAttribute('aria-pressed',chart.isDatasetVisible(i));
            chart.update('none');
          };
          legend.append(btn);
        });
      }
      function recolourCharts() {
        charts.forEach((ch,id)=>{
          for(const axis of ['x','y'])ch.options.scales[axis].ticks.color=css('subtle');
          ch.options.scales.y.grid.color=css('grid');
          ch.options.plugins.legend.labels.color=css('muted');
          ch.data.datasets.forEach(ds=>ds.borderColor=chartColor(ds.seriesColour));
          buildKey(id);ch.update('none');
        });
      }
      const tabLossChart=newChart('loss',['Training','Validation']);
      const metricChart=newChart('metric',['Training','Validation']);
      const gapChart=newChart('gap',['Validation − training'],false,[2]);
      const lrChart=newChart('lr',['Step size']);
      const speedChart=newChart('speed',['Rows/s','Epoch ms'],true,[1,2]);
      speedChart.setDatasetVisibility(1,false); buildKey('speed');
      const memoryChart=newChart('memory',['Tensors','MB']);
      const holdoutChart=newChart('holdout',['Accuracy','Confidence']);
      const driftChart=newChart('drift',['Change from initial weights'],true,[1]);
      const lmChart=newChart('language',['Training','Validation'],true,[0,1],true);
      const sweepChart=newChart('sweep',[],false,[],true);
      const compareChart=newChart('compare',[],false,[],true);
      function resetChart(chart) {
        chart.data.labels=[];
        chart.data.datasets.forEach(ds=>ds.data=[]);
        chart.update('none');
      }
      function pushChart(chart,label,values) {
        chart.data.labels.push(label);
        values.forEach((v,i)=>chart.data.datasets[i].data.push(Number.isFinite(v)?v:null));
        if(chart.canvas.offsetWidth && (chart.data.labels.length<90 || chart.data.labels.length%3===0))chart.update('none');
      }
      function resetTrainingObservatory() {
        [tabLossChart,metricChart,gapChart,lrChart,speedChart,memoryChart,holdoutChart,driftChart].forEach(resetChart);
        ['live-best-loss','live-gap','live-lr','live-speed'].forEach(id=>setOutput(id,'—'));
      }
      function updateChartTitles(task) {
        const cls=task==='classification';
        setOutput('metric-title',cls?'Accuracy':'Mean absolute error');
        holdoutChart.data.datasets.forEach((d,i)=>d.label=(cls?['Accuracy','Confidence']:['MAE','Residual SD'])[i]);
        buildKey('holdout');
        metricChart.update('none');
      }
      function chartView() {
        const group=$('metric-view').value;
        document.querySelectorAll('[data-group]').forEach(card=>{
          card.hidden=group!=='all'&&card.dataset.group!==group;
          if(!card.hidden){
            const ch=Chart.getChart(card.querySelector('canvas'));
            ch.resize();ch.update('none');
          }
        });
      }
