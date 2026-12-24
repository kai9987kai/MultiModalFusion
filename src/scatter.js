      // Three noisy helices. Reproducible, balanced and nonlinear, with no class ID among the features.
      function makeSpiralRows() {
        let seed = 937;
        const random = () => (seed = (Math.imul(1664525, seed) + 1013904223) >>> 0) / 4294967296;
        const jitter = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
        const round = n => Number(n.toFixed(6));
        const rows = [];
        for (let i = 0; i < 240; i++) {
          for (let arm = 0; arm < 3; arm++) {
            const t = (i + random()) / 240;
            // Every fifth triplet has extra phase noise, creating ambiguous regions
            // that can be inspected with the prediction error layer.
            const phase = 2 * Math.PI * (0.82 * t + arm / 3) + 0.38 + (i % 5 === 0 ? 0.88 * jitter() : 0);
            const x = 2 * t - 1;
            rows.push({
              x: round(x + 0.04026 * jitter()),
              y: round(Math.cos(phase) * (0.77 + 0.33 * x * x) + 0.122 * jitter()),
              z: round(Math.sin(phase) + 0.122 * jitter()),
              class: ['Class A', 'Class B', 'Class C'][arm]
            });
          }
        }
        return rows;
      }

      // Canvas-based 3D feature viewer. Normalisation is display-only and never enters the training data.
      const scatter = (() => {
        const canvas = $('scatter'), tip = $('scatter-tip');
        let ctx = canvas.getContext('2d');
        const clamp = (x, low, high) => Math.max(low, Math.min(high, x));
        const keys = ['x','y','z'];
        let points = [], names = keys, domains = [], highlight = null, projected = [];
        let yaw = 0.45, pitch = 0.28, scale = 1, orbiting = false, lastTime = 0, raf = 0;
        let w = 0, h = 0, dpr = 1, hover = null, background = '#14151b';
        const pointers = new Map(), sprites = new Map();
        canvas.style.touchAction = 'none';
        canvas.style.cursor = 'grab';
        canvas.tabIndex = 0;
        tip.style.pointerEvents = 'none';
        tip.style.whiteSpace = 'pre-line';

        function domain(key) {
          let lo = Infinity, hi = -Infinity;
          for (const p of points) { lo = Math.min(lo, p[key]); hi = Math.max(hi, p[key]); }
          if (lo === hi) return { norm: () => 0, ticks: [{value:lo, pos:0}] };
          const mid = lo / 2 + hi / 2, half = hi / 2 - lo / 2 || 1;
          const norm = v => (v - mid) / half;
          // Use "nice" tick steps, with bounded iteration for large offsets and tiny intervals.
          const rawStep = half / (key === 'z' ? 1.3 : 2.4), base = 10 ** Math.floor(Math.log10(rawStep));
          const step = base * ([1, 2, 2.5, 5, 10].find(n => n * base >= rawStep) || 10);
          const ticks = [];
          for (let i = 0; i < 10; i++) {
            const value = (Math.ceil(lo / step) + i) * step;
            if (!Number.isFinite(value) || norm(value) > 1.0001) break;
            ticks.push({value, pos:norm(value)});
          }
          return {norm, ticks};
        }

        // Pre-render each point material once to avoid hundreds of per-frame shadow blurs.
        function sprite(color) {
          if (sprites.has(color)) return sprites.get(color);
          // The regression colour ramp may contain thousands of different shades.
          // Revert to flat points after the first 128 cached materials.
          if (sprites.size >= 128) return null;
          const node = document.createElement('canvas');
          node.width = node.height = 72;
          const c = node.getContext('2d');
          c.fillStyle = color;
          const hex = /^#[0-9a-f]{6}$/i.test(c.fillStyle) ? c.fillStyle : '#ad91ff';
          const halo = c.createRadialGradient(36,36,8,36,36,36);
          halo.addColorStop(0,hex+'4c'); halo.addColorStop(.29,hex+'19'); halo.addColorStop(1,hex+'00');
          c.fillStyle = halo; c.fillRect(0,0,72,72);
          c.beginPath(); c.arc(36,36,10,0,2*Math.PI); c.fillStyle = color; c.fill();
          const shine = c.createRadialGradient(33,32,2,36,36,10);
          shine.addColorStop(0,'#ffffff73'); shine.addColorStop(.9,'#ffffff00');
          c.fillStyle = shine; c.fill();
          sprites.set(color,node);
          return node;
        }

        function scene() {
          const ax = Math.cos(yaw), az = Math.sin(yaw), el = Math.sin(pitch), eh = Math.cos(pitch);
          const dx = clamp(w/h*1.2,1.6,4), dy = 1, dz = 1.4;
          let sx = 1, sy = 1, ox = 0, oy = 0;
          // Rotate, then project with a camera distance relative to the plot width.
          function project(x,y,z) {
            const u = x*dx*ax - z*dz*az, v = x*dx*az + z*dz*ax;
            const distance = 1.8*dx+3.4, depth = y*dy*el - v*eh, k = distance/(distance-depth);
            return {x:ox+sx*u*k, y:oy-sy*(y*dy*eh+v*el)*k, depth, k};
          }
          const corners = [];
          for (const a of [-1,1]) for (const b of [-1,1]) for (const c of [-1,1]) corners.push(project(a,b,c));
          const us = corners.map(p => p.x), vs = corners.map(p => p.y);
          const x1 = Math.min(...us), x2 = Math.max(...us), y1 = Math.min(...vs), y2 = Math.max(...vs);
          const areaW = Math.max(80,w-28), areaH = Math.max(70,h-10);
          sy = (areaH-42)/(y2-y1)*scale;
          sx = Math.min((areaW-(w < 450 ? 52 : 76))/(x2-x1)*scale, sy*1.55);
          sy = Math.min(sy,sx*1.32);
          ox = areaW/2+4-(x2+x1)/2*sx;
          oy = areaH/2+6-(y2+y1)/2*sy;
          return {project, side:ax < 0 ? -1 : 1, turn:az < 0 ? -1 : 1};
        }

        function grid({project:P,side,turn}, light) {
          function line(a,b,color,width=1) {
            ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
            ctx.moveTo(a.x,a.y); ctx.lineTo(b.x,b.y); ctx.stroke();
          }
          const floor = light ? '#55678335' : '#929abd31', wall = light ? '#6271911b' : '#a9aeeb17';
          const edge = light ? '#65718aa1' : '#8e99b489';
          const ink = light ? '#4d5971' : '#959eb5', strong = light ? '#29324a' : '#c5cde0';
          const zRear = side, zFront = -side, xLeft = -side, out = -turn*side;
          for (let i = -10; i <= 10; i++) {
            const t = i/10;
            line(P(t,-1,-1),P(t,-1,1),floor);
            if (i % 2 === 0) {
              line(P(-1,-1,t),P(1,-1,t),floor);
              line(P(-1,t,zRear),P(1,t,zRear),wall);
              line(P(turn,t,-1),P(turn,t,1),wall);
            }
          }
          const boxes = [];
          function label(text,x,y,bold=false) {
            ctx.font = (bold ? '600 12px' : '10px') + ' Arial,sans-serif';
            const width = ctx.measureText(text).width;
            const l = x-width/2, r = x+width/2;
            if (l < 1 || r > w-4 || y < 7 || y > h-7) return;
            if (boxes.some(b => Math.abs(b.y-y) < 13 && b.r > l-5 && b.l < r+5)) return;
            boxes.push({l,r,y});
            ctx.fillStyle = bold ? strong : ink;
            ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.fillText(text,x,y);
          }
          const axes = [
            {at:t=>P(t,-1,zFront), dx:0, dy:1},
            {at:t=>P(xLeft,t,turn), dx:-1, dy:0},
            {at:t=>P(-turn,-1,t), dx:out, dy:.15}
          ];
          for (let i=0;i<3;i++) {
            const {at,dx,dy} = axes[i], a = at(-1), b = at(1);
            line(a,b,edge);
            if (!names[i]) continue;
            const text = names[i].length === 1 ? names[i].toUpperCase() : names[i].slice(0,16);
            const end = i === 0 ? at(turn) : i === 1 ? b : at(zFront);
            const offset = i === 0 ? -out*16 : i === 2 ? out*21 : 0;
            const left = Math.min(64,text.length*3.4+3);
            label(text,clamp(end.x+offset,left,w-left-30),end.y+(i===1?-12:12),true);
            for (const tick of domains[i].ticks) {
              const p = at(tick.pos);
              line(p,{x:p.x+dx*4,y:p.y+dy*4},edge);
              const s = String(Number(tick.value.toPrecision(4)));
              label(s,p.x+dx*(9+s.length*3),p.y+dy*13);
            }
          }
        }

        function draw() {
          if (!w || !h) return;
          const light = document.body.dataset.theme === 'light';
          background = light ? '#fafbff' : '#14151b';
          ctx.setTransform(dpr,0,0,dpr,0,0);
          ctx.clearRect(0,0,w,h);
          if (!points.length) {
            ctx.fillStyle = light ? '#627091' : '#aeb5cc';
            ctx.font = '13px Arial'; ctx.textAlign = 'center'; ctx.fillText('Load data to explore features',w/2,h/2);
            projected = [];
            return;
          }
          const model = scene();
          grid(model,light);
          const size = clamp(Math.sqrt(w*h/217000),.63,1.2) * clamp(Math.sqrt(720/points.length),.55,1.6);
          projected = points.map(p => {
            const screen = model.project(p.nx,p.ny,p.nz);
            const radius = clamp(3 * size * Math.pow(screen.k,1.7) * Math.sqrt(scale),1.3,8);
            return {...screen,p,radius};
          }).sort((a,b)=>a.depth-b.depth);
          for (const {p,x,y,depth,radius} of projected) {
            if (x < -20 || y < -20 || x > w+20 || y > h+20) continue;
            const active = highlight == null || highlight === p.color;
            ctx.globalAlpha = active ? clamp(.8+depth*.19,.43,1) : .09;
            const r = 3.6*radius;
            if (p.tile) ctx.drawImage(p.tile,x-r,y-r,2*r,2*r);
            else {
              ctx.fillStyle = p.color; ctx.beginPath();
              ctx.arc(x,y,radius,0,Math.PI*2); ctx.fill();
            }
          }
          ctx.globalAlpha = 1;
          if (hover) {
            ctx.strokeStyle = light ? '#1b2742' : '#ffffff'; ctx.lineWidth = 1.5;
            ctx.beginPath(); ctx.arc(hover.x,hover.y,hover.radius+3,0,Math.PI*2); ctx.stroke();
          }
        }

        function frame(time) {
          raf = 0;
          if (orbiting && !pointers.size && w && h && canvas.getClientRects().length) {
            if (lastTime) yaw += Math.min(60,time-lastTime)*.00024;
            lastTime = time;
            request();
          } else lastTime = 0;
          draw();
        }
        function request() { if (!raf) raf = requestAnimationFrame(frame); }
        function hideTip() {
          if (hover) request();
          hover = null; tip.hidden = true; tip.style.display = 'none';
        }
        function resize() {
          w = canvas.clientWidth; h = canvas.clientHeight;
          dpr = clamp(window.devicePixelRatio || 1,1,2.5);
          if (w && h) {
            if (canvas.width !== Math.round(w*dpr)) canvas.width = Math.round(w*dpr);
            if (canvas.height !== Math.round(h*dpr)) canvas.height = Math.round(h*dpr);
          }
          hideTip(); request();
        }
        function reset() { yaw = .45; pitch = .28; scale = 1; hideTip(); request(); }
        function zoom(factor) {
          if (Number.isFinite(factor) && factor>0) scale = clamp(scale*factor,.46,4.5);
          hideTip(); request();
        }
        function set(data, axisNames=keys) {
          names = keys.map((_,i)=>String(axisNames[i] ?? ''));
          sprites.clear(); highlight = null; projected = [];
          points = data.filter(p=>keys.every(key=>Number.isFinite(p[key]))).map(p=>({...p}));
          if (points.length) {
            domains = keys.map(domain);
            for (const p of points) {
              p.nx=domains[0].norm(p.x); p.ny=domains[1].norm(p.y); p.nz=domains[2].norm(p.z);
              p.color = p.color || '#ad91ff';
              p.tile = sprite(p.color);
            }
          }
          canvas.setAttribute('aria-label','3D scatter plot of '+names.filter(Boolean).join(', ')+'. '+points.length+' points. Use arrow keys to orbit, plus or minus to zoom, Home to reset. Switch to Table for exact values.');
          resize();
        }
        function visible(color) { highlight = color; hideTip(); request(); }
        function rotate() { orbiting = !orbiting; hideTip(); lastTime = 0; request(); return orbiting; }
        // Export with the same camera even when the table hides the on-screen canvas.
        function snapshot(title='', legend=[]) {
          const copy = document.createElement('canvas'), plot = document.createElement('canvas');
          const prev = {ctx,w,h,dpr,projected,hover};
          try {
            w = w || 840; h = h || 360; hover = null;
            dpr = Math.min(Math.max(2,dpr),4000/w,3000/h);
            plot.width = Math.round(w*dpr); plot.height = Math.round(h*dpr);
            ctx = plot.getContext('2d');
            draw();
            const items = Array.isArray(legend) ? legend.slice(0,8) : [];
            const cols = Math.max(1,Math.floor(w/150));
            const footer = items.length ? Math.ceil(items.length/cols)*23 + 20 : 0;
            const header = title ? 38 : 0;
            copy.width = plot.width; copy.height = plot.height + Math.round((header+footer)*dpr);
            const c = copy.getContext('2d');
            c.fillStyle = background; c.fillRect(0,0,copy.width,copy.height);
            c.drawImage(plot,0,Math.round(header*dpr));
            c.scale(dpr,dpr);
            const ink = document.body.dataset.theme==='light' ? '#202438' : '#e6e7f4';
            c.fillStyle = ink; c.font = '600 16px Arial,sans-serif';
            if (title) c.fillText(String(title).slice(0,92),20,28,w-40);
            c.font = '13px Arial,sans-serif';
            items.forEach((item,i) => {
              const x = 24+(i%cols)*w/cols, y = h+header+16+Math.floor(i/cols)*23;
              c.fillStyle=item.color; c.beginPath(); c.arc(x,y,4,0,Math.PI*2); c.fill();
              c.fillStyle=ink; c.fillText(String(item.label).slice(0,35),x+11,y+4,w/cols-42);
            });
            return copy.toDataURL('image/png');
          } finally {
            ({ctx,w,h,dpr,projected,hover}=prev);
          }
        }
        function pick(e) {
          if (orbiting) return;
          const box = canvas.getBoundingClientRect(), x = e.clientX-box.left, y = e.clientY-box.top;
          let closest = null, best = e.pointerType === 'touch' ? 19 : 9;
          for (let i=projected.length-1;i>=0;i--) {
            const pt = projected[i];
            if (highlight != null && highlight !== pt.p.color) continue;
            const distance = Math.hypot(pt.x-x,pt.y-y);
            if (distance < best) { best = distance; closest = pt; }
          }
          if (!closest) { hideTip(); return; }
          if (hover?.p === closest.p) return;
          hover = closest;
          const p = closest.p;
          const fields = keys.map((key,i) => names[i] && names[i].slice(0,30)+'   '+Number(p[key].toPrecision(6))).filter(Boolean);
          tip.textContent = ['Row '+p.index+'  ·  '+String(p.label ?? '').slice(0,40), ...fields].join('\n');
          tip.hidden = false; tip.style.display = 'block';
          const xx = closest.x+tip.offsetWidth+56 < w ? closest.x+14 : closest.x-tip.offsetWidth-14;
          tip.style.left = Math.max(4,xx)+canvas.offsetLeft+'px';
          tip.style.top = Math.max(3,Math.min(h-tip.offsetHeight-4,closest.y-tip.offsetHeight/2))+canvas.offsetTop+'px';
          request();
        }
        function move(dx,dy) {
          yaw += dx; pitch = clamp(pitch+dy,.045,Math.PI*.49); hideTip(); request();
        }
        canvas.addEventListener('pointerdown', e => {
          if (e.button !== 0) return;
          canvas.setPointerCapture(e.pointerId);
          pointers.set(e.pointerId,{x:e.clientX,y:e.clientY,moved:0});
          canvas.style.cursor = 'grabbing'; hideTip();
        });
        canvas.addEventListener('pointermove', e => {
          const prev = pointers.get(e.pointerId);
          if (!prev) { if (!pointers.size && e.pointerType !== 'touch') pick(e); return; }
          const dx=e.clientX-prev.x, dy=e.clientY-prev.y;
          if (pointers.size===1) move(dx*.009,dy*.008);
          else {
            const other = [...pointers.values()].find(p=>p!==prev);
            const old = Math.hypot(other.x-prev.x,other.y-prev.y);
            if (old > 1) zoom(Math.hypot(other.x-e.clientX,other.y-e.clientY)/old);
            other.moved = 10;
          }
          prev.x=e.clientX; prev.y=e.clientY; prev.moved+=Math.hypot(dx,dy);
        });
        function release(e) {
          const prev = pointers.get(e.pointerId);
          if (!prev) return;
          pointers.delete(e.pointerId);
          if (!pointers.size) {
            canvas.style.cursor='grab';
            if (e.type==='pointerup' && prev.moved<4) pick(e);
            request();
          }
        }
        ['pointerup','pointercancel','lostpointercapture'].forEach(name=>canvas.addEventListener(name,release));
        canvas.addEventListener('pointerleave',e=>{ if (e.pointerType !== 'touch') hideTip(); });
        canvas.addEventListener('dblclick',reset);
        canvas.addEventListener('wheel',e=>{
          if (e.ctrlKey || e.metaKey) return;
          e.preventDefault();
          zoom(Math.exp(clamp(-e.deltaY*(e.deltaMode ? .04 : .0014),-.45,.45)));
        }, {passive:false});
        canvas.addEventListener('keydown',e=>{
          const commands = {
            ArrowLeft:()=>move(-.13,0), ArrowRight:()=>move(.13,0),
            ArrowDown:()=>move(0,-.1), ArrowUp:()=>move(0,.1),
            Home:reset, '+':()=>zoom(1.2), '=':()=>zoom(1.2), '-':()=>zoom(1/1.2), Escape:hideTip
          };
          if (e.ctrlKey || e.metaKey || !Object.hasOwn(commands,e.key)) return;
          commands[e.key](); e.preventDefault();
        });
        if (typeof ResizeObserver !== 'undefined') new ResizeObserver(resize).observe(canvas);
        window.addEventListener('resize',resize);
        new MutationObserver(request).observe(document.body,{attributes:true,attributeFilter:['data-theme']});
        resize();
        return {set,reset,zoom,resize,visible,rotate,snapshot};
      })();
