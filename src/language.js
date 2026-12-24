      // ---------- Custom MoE layer ----------
      class MoELayer extends tf.layers.Layer {
        static get className() { return 'MoELayer'; }
        constructor(config = {}) {
          super(config);
          this.numExperts = config.numExperts || 4;
          this.units = config.units || 128;
        }
        build(inputShape) {
          const inputDim = inputShape[inputShape.length - 1];
          this.inputDim = inputDim;
          this.expertKernels = [];
          this.expertBiases = [];
          for (let i = 0; i < this.numExperts; i++) {
            this.expertKernels.push(this.addWeight(`expert_kernel_${i}`, [inputDim, this.units], 'float32', tf.initializers.glorotNormal()));
            this.expertBiases.push(this.addWeight(`expert_bias_${i}`, [this.units], 'float32', tf.initializers.zeros()));
          }
          this.gateKernel = this.addWeight('gate_kernel', [inputDim, this.numExperts], 'float32', tf.initializers.glorotNormal());
          this.gateBias = this.addWeight('gate_bias', [this.numExperts], 'float32', tf.initializers.zeros());
          super.build(inputShape);
        }
        call(inputs) {
          return tf.tidy(() => {
            const x = Array.isArray(inputs) ? inputs[0] : inputs;
            const gate = tf.softmax(x.matMul(this.gateKernel.read()).add(this.gateBias.read()), -1);
            // Only retain the routing vector for the current generation step.
            if (this.captureRouting) this.lastRouting = tf.keep(gate.clone());
            const experts = this.expertKernels.map((kernel, i) => x.matMul(kernel.read()).add(this.expertBiases[i].read()).relu());
            const stacked = tf.stack(experts, 1);
            return stacked.mul(gate.expandDims(-1)).sum(1);
          });
        }
        computeOutputShape(inputShape) {
          return [inputShape[0], this.units];
        }
        getConfig() {
          const base = super.getConfig();
          return Object.assign(base, { numExperts: this.numExperts, units: this.units });
        }
      }
      tf.serialization.registerClass(MoELayer);

      // ---------- Language/Image model ----------
      const LM = {
        maxTextLength: 18,
        embeddingDim: 32,
        imageFeatureDim: 1280,
        hiddenDim: 128,
        vocabCap: 220,
        special: ['<pad>', '<unk>', '<bos>', '<eos>']
      };

      // Presets append text, so selecting one cannot erase a custom corpus.
      const languagePresets = {
        'Research notes': `hello world from a tiny ai interface
debug logging makes experiments easier to understand
multimodal models can connect images and words
tabular models can classify and regress csv data
mixture of experts can route examples to specialist pathways
private browser side learning is small but useful`,
        'Night train': `the last train crosses the river at midnight
the last train leaves the harbour under a silver sky
a lantern sways above the silent platform
at midnight a lantern shines beside the river
behind the platform the city opens like a golden map
the river carries the silver light out to sea
the last train carries the moon across the city`,
        'Game worlds': `beyond the gate a small blue dragon sleeps
beyond the bridge a clockwork forest grows
each door hides a different world
the dragon wakes when the bells ring twice
a silver key opens the gate in the forest
each world hides a different silver key
beyond the forest the bells ring twice`,
        'Coastal weather': `the tide rises under the chalk cliffs
the tide falls and leaves a shining shore
the wind carries the scent of the sea
the wind turns and grey clouds gather
the morning sun warms the sand
morning light turns the sea to gold
the tide rises and the gulls return`
      };
      const languagePreset = $('lm-preset');
      languagePreset.replaceChildren(new Option('Add a preset…', ''), ...Object.keys(languagePresets).map(k => new Option(k, k)));
      languagePreset.addEventListener('change', () => {
        const text = languagePresets[languagePreset.value];
        if (!text) return;
        const corpus = $('language-corpus');
        corpus.value = [corpus.value.trimEnd(), text].filter(Boolean).join('\n');
        corpus.dispatchEvent(new Event('input', { bubbles: true }));
        corpus.scrollTop = corpus.scrollHeight;
        appendLog('Added corpus preset · ' + languagePreset.value);
        languagePreset.value = '';
      });

      function lmNumber(id, fallback, min, max) {
        const n = $(id).valueAsNumber;
        return Number.isFinite(n) ? Math.max(min, Math.min(max, n)) : fallback;
      }

      function splitTokens(text) {
        return String(text || '').normalize('NFC').toLowerCase().replace(/[’]/g, "'")
          .match(/[\p{L}\p{N}\p{M}]+(?:['-][\p{L}\p{N}\p{M}]+)*|[,;:]/gu) || [];
      }

      function languageSentences(text) {
        return String(text).split(/[\n.!?。！？]+/u).map(splitTokens).filter(s => s.length);
      }

      function buildVocabulary(sentences, existing = LM.special) {
        const counts = new Map();
        const seen = new Set(existing);
        for (const sentence of sentences) for (const token of sentence) {
          if (!seen.has(token)) counts.set(token, (counts.get(token) || 0) + 1);
        }
        const added = [...counts].sort((a,b) => b[1] - a[1]).slice(0, Math.max(0, LM.vocabCap - existing.length));
        const vocab = [...existing, ...added.map(pair => pair[0])];
        const tokenToId = Object.fromEntries(vocab.map((token, i) => [token, i]));
        if (counts.size > added.length) {
          const msg = `Vocabulary limit reached. ${counts.size - added.length} less frequent token types map to <unk>.`;
          appendLog(msg, 'warn');
          toast(msg, 'warn');
        }
        return { vocab, tokenToId };
      }

      function encodeTokens(tokens, tokenToId) {
        const context = tokens.slice(-LM.maxTextLength);
        return Array(LM.maxTextLength - context.length).fill(0).concat(
          context.map(t => Object.hasOwn(tokenToId, t) ? tokenToId[t] : 1)
        );
      }

      function decodeIds(ids, vocab) {
        return ids.map(id => vocab[id]).filter(t => t && !LM.special.includes(t)).join(' ').replace(/ ([,;:])/g, '$1');
      }

      function createLanguageSamples(sentences, tokenToId) {
        const samples = [];
        for (const sentence of sentences) {
          const tokens = ['<bos>', ...sentence, '<eos>'];
          for (let i = 1; i < tokens.length; i++) {
            const context = tokens.slice(Math.max(0, i - LM.maxTextLength), i);
            const target = Object.hasOwn(tokenToId, tokens[i]) ? tokenToId[tokens[i]] : 1;
            samples.push({ x: encodeTokens(context, tokenToId), y: target });
          }
        }
        return samples;
      }

      function buildLanguageModel(vocabSize) {
        const textInput = tf.input({ shape: [LM.maxTextLength], dtype: 'int32', name: 'text_tokens' });
        const imageInput = tf.input({ shape: [LM.imageFeatureDim], name: 'image_embedding' });

        const embedding = tf.layers.embedding({ inputDim: vocabSize, outputDim: LM.embeddingDim, name: 'token_embedding' }).apply(textInput);
        const flatText = tf.layers.flatten().apply(embedding);
        const textProj = tf.layers.dense({ units: LM.hiddenDim, activation: 'relu', name: 'text_projection' }).apply(flatText);
        const textNorm = tf.layers.layerNormalization({ name: 'text_layer_norm' }).apply(textProj);

        const imageProj = tf.layers.dense({ units: LM.hiddenDim, activation: 'relu', name: 'image_projection' }).apply(imageInput);
        const imageNorm = tf.layers.layerNormalization({ name: 'image_layer_norm' }).apply(imageProj);

        const fused = tf.layers.concatenate({ name: 'text_image_fusion' }).apply([textNorm, imageNorm]);
        const h1 = tf.layers.dense({ units: LM.hiddenDim * 2, activation: 'relu', name: 'fusion_dense_1' }).apply(fused);
        const drop = tf.layers.dropout({ rate: 0.12 }).apply(h1);
        const h2 = tf.layers.dense({ units: LM.hiddenDim, activation: 'relu', name: 'fusion_dense_2' }).apply(drop);
        const moe = new MoELayer({ numExperts: 4, units: LM.hiddenDim, name: 'mixture_of_experts' }).apply(h2);
        const residual = tf.layers.add({ name: 'moe_residual' }).apply([h2, moe]);
        const norm = tf.layers.layerNormalization({ name: 'final_norm' }).apply(residual);
        const output = tf.layers.dense({ units: vocabSize, activation: 'softmax', name: 'next_token' }).apply(norm);

        const model = tf.model({ inputs: [textInput, imageInput], outputs: output, name: 'enhanced_multimodal_toy_lm' });
        return model;
      }

      // All token IDs are append-only. When vocabulary grows, copy the old rows of the
      // embedding and old columns of the output head, leaving fresh weights for new words.
      function transferLanguageWeights(previous, next) {
        tf.tidy(() => {
          const source = previous.getWeights();
          const target = next.getWeights();
          if (source.length !== target.length) throw Error('Unexpected layer layout in the loaded language model.');
          const weights = source.map((old, i) => {
            const fresh = target[i];
            const axes = old.shape.flatMap((size, axis) => size !== fresh.shape[axis] ? [axis] : []);
            if (!axes.length) return old;
            const axis = axes[0];
            if (axes.length !== 1 || old.shape[axis] > fresh.shape[axis]) throw Error('Incompatible model dimensions.');
            const from = fresh.shape.map((size, j) => j === axis ? old.shape[j] : 0);
            return tf.concat([old, fresh.slice(from)], axis);
          });
          next.setWeights(weights);
        });
      }

      async function loadMobileNet() {
        if (state.mobileNet) return state.mobileNet;
        appendLog('Loading bundled MobileNet v2 weights.');
        try {
          const artifacts = JSON.parse($('mobilenet-v2').textContent);
          artifacts.weightData = fromBase64(artifacts.weightData);
          state.mobileNet = await mobilenet.load({ version: 2, alpha: 1.0, inputRange: [0, 1], modelUrl: tf.io.fromMemory(artifacts) });
        } catch (err) {
          throw Error('MobileNet could not load. Try the colour and edge mode. ' + err.message);
        }
        appendLog('MobileNet v2 is ready.', 'good');
        return state.mobileNet;
      }

      function readImageElement(file) {
        return new Promise((resolve, reject) => {
          const image = new Image();
          const url = URL.createObjectURL(file);
          image.onload = () => { URL.revokeObjectURL(url); resolve(image); };
          image.onerror = () => { URL.revokeObjectURL(url); reject(Error('Could not decode the selected image. Try PNG or JPEG.')); };
          image.src = url;
        });
      }

      // Offline conditioning. A 16 × 16 grid of RGB and signed horizontal/vertical
      // luminance differences supplies 1,280 values. These descriptors have no semantics.
      function localImageFeatures(img) {
        const canvas = document.createElement('canvas');
        canvas.width = canvas.height = 16;
        const context = canvas.getContext('2d');
        context.fillStyle = '#ffffff';
        context.fillRect(0, 0, 16, 16);
        context.drawImage(img, 0, 0, 16, 16);
        const rgba = context.getImageData(0, 0, 16, 16).data;
        const out = new Float32Array(1280);
        const luminance = i => (0.2126 * rgba[4*i] + 0.7152 * rgba[4*i+1] + 0.0722 * rgba[4*i+2]) / 255;
        for (let i = 0; i < 256; i++) {
          for (let c = 0; c < 3; c++) out[5*i+c] = rgba[4*i+c] / 127.5 - 1;
          out[5*i+3] = i % 16 ? luminance(i) - luminance(i-1) : 0;
          out[5*i+4] = i >= 16 ? luminance(i) - luminance(i-16) : 0;
        }
        return tf.tensor2d(out, [1, 1280]);
      }

      let imagePreviewUrl = '';
      function invalidateLanguageImage() {
        state.imageEmbedding?.dispose();
        state.imageEmbedding = null;
        state.imageCacheKey = null;
      }

      function clearLanguageImage() {
        invalidateLanguageImage();
        $('image-input').value = '';
        if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
        imagePreviewUrl = '';
        $('image-preview').removeAttribute('src');
        $('image-preview').style.display = 'none';
        $('clear-image-btn').hidden = true;
      }

      $('clear-image-btn').addEventListener('click', () => {
        clearLanguageImage();
        updateStats();
      });
      $('clear-image-btn').hidden = true;
      $('image-mode').addEventListener('change', invalidateLanguageImage);
      $('image-input').addEventListener('change', () => {
        const file = $('image-input').files[0];
        if (!file) return clearLanguageImage();
        invalidateLanguageImage();
        const img = $('image-preview');
        if (imagePreviewUrl) URL.revokeObjectURL(imagePreviewUrl);
        imagePreviewUrl = URL.createObjectURL(file);
        img.src = imagePreviewUrl;
        img.style.display = 'block';
        $('clear-image-btn').hidden = false;
        appendLog(`Selected image · ${file.name}`);
        updateStats();
      });

      async function getImageEmbedding2D() {
        const file = $('image-input').files[0];
        if (!file) return tf.zeros([1, LM.imageFeatureDim]);
        const mode = $('image-mode').value;
        if (state.imageEmbedding && state.imageCacheKey?.file === file && state.imageCacheKey.mode === mode) {
          return state.imageEmbedding.clone();
        }
        const img = await readImageElement(file);
        const net = mode === 'mobilenet' ? await loadMobileNet() : null;
        // MobileNet.infer normalises its own 0–255 pixels and will resize a rank-3 input.
        const tensor = net ? tf.tidy(() => net.infer(img, true).reshape([1, LM.imageFeatureDim])) : localImageFeatures(img);
        if ($('image-input').files[0] !== file || mode !== $('image-mode').value) {
          tensor.dispose();
          throw Error('Image changed during extraction. Retry with the chosen image.');
        }
        invalidateLanguageImage();
        state.imageCacheKey = { file, mode };
        state.imageEmbedding = tensor;
        appendLog(`${net ? 'MobileNet v2' : 'Local colour and edge grid'} · ${tensor.size} image features.`, 'good');
        return tensor.clone();
      }

      function clearLanguageVisuals() {
        $('token-inspector').replaceChildren();
        $('token-inspector').hidden = true;
      }

      function clearLanguageModel() {
        if (state.languageModel) disposeModel(state.languageModel);
        state.languageModel = window.languageModel = state.languageMeta = null;
        clearLanguageVisuals();
        resetChart(lmChart);
        setProgress('lm-progress-bar', 0);
        setOutput('response', 'Pre-train or load a model to start generating.');
        setOutput('language-details', 'No predictions yet.');
        updateStats();
      }

      function adoptLanguageModel(model, meta, keepChart = false) {
        if (!model || !Array.isArray(meta?.vocab) || meta.vocab.length > LM.vocabCap ||
            !meta.vocab.every(t => typeof t === 'string') || new Set(meta.vocab).size !== meta.vocab.length ||
            !LM.special.every((t, i) => meta.vocab[i] === t) || model.inputs.length !== 2 ||
            model.inputs[0].shape[1] !== LM.maxTextLength || model.inputs[1].shape[1] !== LM.imageFeatureDim ||
            model.outputs.length !== 1 || model.outputs[0].shape[1] !== meta.vocab.length ||
            !model.layers.some(l => l.getClassName() === 'MoELayer')) {
          throw Error('The language model and vocabulary do not match the supported format.');
        }
        const tokenToId = Object.fromEntries(meta.vocab.map((t, i) => [t, i]));
        const old = state.languageModel;
        state.languageModel = window.languageModel = model;
        state.languageMeta = { ...meta, tokenToId };
        if (old && old !== model) disposeModel(old);
        if (['local','mobilenet'].includes(meta.imageMode) && $('image-mode').value !== meta.imageMode) {
          toast('The saved model used ' + (meta.imageMode === 'local' ? 'local features' : 'MobileNet') + '. Check image mode before generating.', 'warn');
        }
        if (!keepChart) resetChart(lmChart);
        clearLanguageVisuals();
        setProgress('lm-progress-bar', 0);
        setOutput('response', 'Model ready. Generate a response or fine-tune on your prompt.');
        setOutput('language-details', `${meta.vocab.length} tokens · ${model.countParams().toLocaleString()} parameters\n${meta.vocab.slice(0,40).join(' ')}`);
        updateStats();
      }

      // Tile the single conditioning vector only inside the current batch. Memory cost
      // for image features therefore stays constant as a longer text corpus is supplied.
      async function languageEpoch(model, samples, image, vocabSize, training, epoch, epochs) {
        let total = 0, lastPaint = performance.now();
        const chunk = training ? 16 : 64;
        for (let start = 0; start < samples.length; start += chunk) {
          const batch = samples.slice(start, start + chunk);
          const [x, vision, y] = tf.tidy(() => [
            tf.tensor2d(batch.map(s => s.x), [batch.length, LM.maxTextLength], 'int32'),
            image.tile([batch.length, 1]),
            tf.oneHot(tf.tensor1d(batch.map(s => s.y), 'int32'), vocabSize)
          ]);
          try {
            let loss;
            if (training) {
              const result = await model.trainOnBatch([x, vision], y);
              loss = Array.isArray(result) ? result[0] : result;
            } else {
              const result = model.evaluate([x, vision], y, { batchSize: batch.length });
              try { loss = (await (Array.isArray(result) ? result[0] : result).data())[0]; }
              finally { tf.dispose(result); }
            }
            if (!Number.isFinite(loss)) throw Error('Language loss was not finite. The previous model is unchanged.');
            total += loss * batch.length;
          } finally {
            tf.dispose([x, vision, y]);
          }
          if (performance.now() - lastPaint > 100) {
            // Allow cancellation without waiting for a very large epoch to finish.
            if (samples.length > 128 && start + chunk < samples.length) {
              if (await runCheckpoint(epoch, epochs) === false) return null;
            } else await tf.nextFrame();
            lastPaint = performance.now();
          }
        }
        return total / samples.length;
      }

      async function trainLanguage(mode) {
        const fine = mode === 'fine';
        const prior = fine && state.languageModel ? state.languageMeta : null;
        const prompt = languageSentences($('text-input').value);
        if (fine && !prompt.length) throw Error('Enter prompt text to fine-tune.');
        const seed = Math.trunc(lmNumber('lm-seed', 2026, 1, 4294967295));
        const epochs = Math.trunc(lmNumber('lm-epochs', 12, 1, 200));
        const source = fine ? [] : languageSentences($('language-corpus').value);
        if (!source.length && !prompt.length) throw Error('Add a prompt or a training corpus.');
        // Reserve entire corpus sentences before deriving the training vocabulary.
        // The prompt is always part of the training set. Its duplicate lines stay out of validation.
        const held = [], train = [...prompt];
        const promptSet = new Set(prompt.map(sentence => sentence.join(' ')));
        const groups = new Map();
        for (const sentence of source) {
          const key = sentence.join(' ');
          if (!groups.has(key)) groups.set(key, []);
          groups.get(key).push(sentence);
        }
        const nVal = groups.size >= 5 ? Math.round(groups.size * 0.15) : 0;
        for (const [key, lines] of shuffleInPlace([...groups], seed)) {
          if (held.length < nVal && !promptSet.has(key)) held.push(...lines);
          else train.push(...lines);
        }
        const pack = buildVocabulary(train, prior?.vocab);
        const samples = createLanguageSamples(train, pack.tokenToId);
        const validation = createLanguageSamples(held, pack.tokenToId);
        if (!samples.some(s => s.y >= LM.special.length)) throw Error('No recognised target words. Pre-train to refresh the vocabulary.');
        const unknownVal = validation.filter(example => example.y === 1).length;
        const validationNote = unknownVal ? ` (${unknownVal} unknown targets)` : '';
        const image = await getImageEmbedding2D();
        const imageMode = $('image-input').files.length ? $('image-mode').value : null;
        let model, lastComplete, adopted = false;
        const history = [];
        const action = fine ? (prior ? 'Fine-tuning' : 'Prompt training') : 'Pre-training';
        try {
          model = buildLanguageModel(pack.vocab.length);
          if (prior) {
            transferLanguageWeights(state.languageModel, model);
            appendLog(`Continuing from learned weights · ${pack.vocab.length - prior.vocab.length} new tokens. Optimiser moments restarted.`);
          }
          model.compile({ optimizer: tf.train.adam(prior ? 0.00075 : 0.002), loss: 'categoricalCrossentropy' });
          clearLanguageVisuals();
          resetChart(lmChart);
          setProgress('lm-progress-bar', 0);
          setOutput('response', `${action} on ${samples.length} examples…`);
          appendLog(`${action} · ${samples.length} training / ${validation.length} validation examples${validationNote}. One shared image vector per run.`);
          for (let epoch = 1; epoch <= epochs; epoch++) {
            // Roll back incomplete epochs on large, cancellable runs. Subsequent fine-tuning
            // starts a fresh optimiser, so only model weights need a snapshot.
            if (epoch > 1 && (samples.length > 128 || validation.length > 128)) lastComplete = cloneWeights(model);
            const loss = await languageEpoch(model, shuffleInPlace(samples, seed + epoch), image, pack.vocab.length, true, epoch, epochs);
            if (loss === null) break;
            const valLoss = validation.length ? await languageEpoch(model, validation, image, pack.vocab.length, false, epoch, epochs) : null;
            if (validation.length && valLoss === null) break;
            disposeWeights(lastComplete);
            lastComplete = null;
            history.push({ epoch, loss, valLoss });
            pushChart(lmChart, String(epoch), [loss, valLoss]);
            setProgress('lm-progress-bar', epoch / epochs * 100);
            const metrics = `Loss ${loss.toFixed(4)}${valLoss == null ? '' : ' · Validation ' + valLoss.toFixed(4)}`;
            setOutput('response', `${action} · Epoch ${epoch} of ${epochs}\n${metrics}`);
            appendLog(`LM epoch ${epoch}/${epochs} · ${metrics}`);
            if (await runCheckpoint(epoch, epochs) === false) break;
          }
          if (lastComplete) model.setWeights(lastComplete);
          if (!history.length) {
            setOutput('response', 'Stopped during the first epoch. No model was replaced.');
            appendLog('Stopped before the first complete epoch.', 'warn');
            return;
          }
          const meta = {
            createdAt: prior?.createdAt || new Date().toISOString(), updatedAt: new Date().toISOString(),
            ...pack, maxTextLength: LM.maxTextLength, imageFeatureDim: LM.imageFeatureDim,
            imageMode, seed, epochs: history.length, trainExamples: samples.length, validationExamples: validation.length, validationUnknown: unknownVal,
            note: 'One image conditions the whole corpus. This is a toy next-token model.'
          };
          adoptLanguageModel(model, meta, true);
          adopted = true;
          const stopped = history.length < epochs;
          setProgress('lm-progress-bar', 100 * history.length / epochs);
          const completion = `${action} ${stopped ? 'stopped' : 'complete'} · ${history.length} epoch${history.length === 1 ? '' : 's'} · ${samples.length} examples`;
          setOutput('response', completion + '\nTry a short prompt, then generate a response.');
          setOutput('language-details', `${pack.vocab.length} vocabulary entries · ${validation.length} validation examples${validationNote}\n${pack.vocab.slice(0,40).join(' ')}`);
          appendLog(completion, stopped ? 'warn' : 'good');
          onLanguageResult(history, mode);
        } catch (err) {
          setOutput('response', err.message);
          throw err;
        } finally {
          disposeWeights(lastComplete);
          if (model && !adopted) disposeModel(model);
          image.dispose();
          updateStats();
        }
      }

      function languageRandom(seed) {
        let s = seed >>> 0;
        return () => {
          s ^= s << 13;
          s ^= s >>> 17;
          s ^= s << 5;
          return (s >>> 0) / 4294967296;
        };
      }

      function sampleFromProbs(ranked, temperature, topK, random, first) {
        // Do not emit padding, unknown, or start markers. Permit <eos> after at least one word.
        const options = ranked.filter(v => v.id > (first ? 3 : 2)).slice(0, topK);
        if (!options.length || !Number.isFinite(options[0].p)) throw Error('Invalid language probabilities.');
        const values = options.map(v => Math.pow(Math.max(1e-20, v.p), 1 / temperature));
        let threshold = random() * values.reduce((a,b) => a+b, 0);
        for (let i = 0; i < values.length; i++) if ((threshold -= values[i]) <= 0) return options[i];
        return options[0];
      }

      // All labels and tokens use textContent, including text from imported vocabularies.
      function renderLanguageTrace(trace, seed, temp, topK) {
        const container = $('token-inspector');
        container.replaceChildren();
        if (!trace.length) { clearLanguageVisuals(); return; }
        container.hidden = false;
        const title = document.createElement('label');
        title.htmlFor = 'lm-trace-step';
        title.textContent = 'Inspect a generated step';
        const pick = document.createElement('select');
        pick.id = 'lm-trace-step';
        trace.forEach((row, i) => pick.add(new Option(`${i+1} · ${row.selected.token} (${(100 * row.selected.p).toFixed(1)}%)`, String(i))));
        const detail = document.createElement('div');
        detail.style.cssText = 'display:grid;gap:7px;margin:12px 0;font-size:12px;font-variant-numeric:tabular-nums';
        function addBar(name, p, colour) {
          const row = document.createElement('div');
          row.style.cssText = 'display:grid;grid-template-columns:minmax(60px,30%) 1fr 54px;align-items:center;gap:8px';
          const label = document.createElement('span');
          label.textContent = label.title = name;
          label.style.cssText = 'overflow:hidden;white-space:nowrap;text-overflow:ellipsis';
          const track = document.createElement('div');
          track.style.cssText = 'background:var(--card-strong);height:7px;border-radius:4px;overflow:hidden';
          const bar = document.createElement('div');
          bar.style.cssText = `background:var(--${colour});width:${p*100}%;height:100%;border-radius:4px`;
          track.appendChild(bar);
          const value = document.createElement('span');
          value.textContent = (100*p).toFixed(1) + '%';
          value.style.textAlign = 'right';
          row.append(label, track, value);
          detail.appendChild(row);
        }
        function renderStep() {
          detail.replaceChildren();
          const step = trace[Number(pick.value)];
          const label = document.createElement('strong');
          label.textContent = `Raw probabilities · ${step.entropy.toFixed(2)} bits of entropy`;
          detail.appendChild(label);
          for (const option of step.top) addBar(option.token, option.p, option.id === step.selected.id ? 'good' : 'accent');
          if (step.routing.length) {
            const routing = document.createElement('strong');
            routing.style.marginTop = '6px';
            routing.textContent = 'Mixture of experts · routing weights';
            detail.appendChild(routing);
            step.routing.forEach((p,i) => addBar('Expert ' + (i+1), p, 'accent'));
          }
          if (step.contrast) {
            const heading = document.createElement('strong');
            heading.style.marginTop = '6px';
            heading.textContent = 'Image effect on “' + step.selected.token + '”';
            detail.appendChild(heading);
            addBar('Text only', step.contrast.plain, 'accent');
            addBar('With image', step.selected.p, 'good');
            const info = document.createElement('span');
            info.style.cssText = 'line-height:1.5;color:var(--muted)';
            info.textContent = `Holding text fixed, ${(step.contrast.distance * 100).toFixed(1)}% of probability mass shifted across the vocabulary. This measures sensitivity, not image understanding.`;
            detail.appendChild(info);
          }
          const note = document.createElement('p');
          note.style.cssText = 'color:var(--muted);line-height:1.5;margin:5px 0 0';
          note.textContent = `Seed ${seed} · Top ${topK} · Temperature ${temp}. Probabilities precede sampling. Special tokens are masked except for the end marker after step one.`;
          detail.appendChild(note);
        }
        pick.addEventListener('change', renderStep);
        container.append(title, pick, detail);
        renderStep();
      }

      async function generateResponse() {
        if (!state.languageModel || !state.languageMeta) throw Error('Pre-train or load a language model first.');
        const { vocab, tokenToId } = state.languageMeta;
        const prompt = splitTokens($('text-input').value);
        const generated = ['<bos>', ...prompt];
        const ids = [];
        const seed = Math.trunc(lmNumber('lm-seed', 2026, 1, 4294967295));
        const random = languageRandom(seed);
        const maxNew = Math.trunc(lmNumber('lm-tokens', 18, 1, 80));
        const temp = lmNumber('lm-temperature', .85, .1, 2);
        const topK = Math.trunc(lmNumber('lm-top-k', 8, 1, LM.vocabCap));
        const image = await getImageEmbedding2D();
        const compare = Boolean($('image-input').files.length);
        const trace = [];
        const gate = state.languageModel.layers.find(layer => layer.getClassName() === 'MoELayer');
        try {
          clearLanguageVisuals();
          if (gate) gate.captureRouting = true;
          for (let i = 0; i < maxNew; i++) {
            const next = tf.tidy(() => {
              const context = tf.tensor2d([encodeTokens(generated, tokenToId)], [1, LM.maxTextLength], 'int32');
              // Evaluate both rows together so only the image features change between them.
              if (compare) return state.languageModel.predict([context.tile([2,1]), tf.concat([image, tf.zerosLike(image)], 0)]);
              return state.languageModel.predict([context, image]);
            });
            let scores, routing, plain;
            try {
              const data = await next.data();
              scores = Array.from(data.subarray(0, vocab.length));
              plain = compare ? data.subarray(vocab.length) : null;
              routing = gate?.lastRouting ? Array.from((await gate.lastRouting.data()).subarray(0, gate.numExperts)) : [];
            } finally {
              next.dispose();
              if (gate) { gate.lastRouting?.dispose(); gate.lastRouting = null; }
            }
            const ranked = scores.map((p,id) => ({ p,id,token:vocab[id] })).sort((a,b) => b.p-a.p);
            const selected = sampleFromProbs(ranked, temp, topK, random, !i);
            const entropy = scores.reduce((sum, p) => p > 0 ? sum - p*Math.log2(p) : sum, 0);
            const contrast = plain ? {
              plain: plain[selected.id],
              distance: 0.5 * scores.reduce((sum, p, j) => sum + Math.abs(p - plain[j]), 0)
            } : null;
            trace.push({ selected, top: ranked.slice(0,5), entropy, routing, contrast });
            if (selected.id !== 3) {
              generated.push(selected.token);
              ids.push(selected.id);
              setOutput('response', [prompt.join(' '), decodeIds(ids, vocab)].filter(Boolean).join(' '));
            }
            if (await runCheckpoint(i + 1, maxNew) === false || selected.id === 3) break;
          }
          renderLanguageTrace(trace, seed, temp, topK);
          const topLines = trace.map((step, i) => `${i+1}. ${step.top.map(t => t.token + ' ' + (t.p*100).toFixed(1) + '%').join(' · ')}`);
          setOutput('language-details', `${vocab.length} vocabulary entries · ${ids.length} generated tokens\nTop predictions by step\n${topLines.join('\n')}`);
          appendLog(`Generated ${ids.length} tokens · seed ${seed}, top ${topK}, temperature ${temp}.`, 'good');
        } finally {
          if (gate) { gate.captureRouting = false; gate.lastRouting?.dispose(); gate.lastRouting = null; }
          image.dispose();
          updateStats();
        }
      }

      const languageStore = 'indexeddb://enhanced-ai-pro-language-model-v5';
      const languageLegacyStore = 'localstorage://enhanced-ai-pro-language-model';

      async function saveLanguageModel() {
        if (!state.languageModel || !state.languageMeta) throw Error('Train a language model before saving.');
        state.languageModel.setUserDefinedMetadata({ languageMeta: state.languageMeta });
        await state.languageModel.save(languageStore);
        appendLog('Language model and vocabulary saved together in IndexedDB.', 'good');
        toast('Language model saved on this device.', 'good');
      }

      async function loadLanguageModel() {
        let model;
        try {
          let meta;
          try {
            model = await tf.loadLayersModel(languageStore);
            meta = model.getUserDefinedMetadata()?.languageMeta;
          } catch (e) {
            if (model) throw e;
            const legacy = localStorage.getItem(LS.languageMeta);
            if (!legacy) throw Error('No saved language model is available in this browser.');
            meta = JSON.parse(legacy);
            model = await tf.loadLayersModel(languageLegacyStore);
          }
          adoptLanguageModel(model, meta);
          appendLog('Language model and vocabulary loaded.', 'good');
          toast('Language model loaded.', 'good');
        } catch (err) {
          if (model && model !== state.languageModel) disposeModel(model);
          throw err;
        }
      }

      async function downloadLanguageModel() {
        if (!state.languageModel || !state.languageMeta) throw Error('Train or load a model first.');
        state.languageModel.setUserDefinedMetadata({ languageMeta: state.languageMeta });
        await state.languageModel.save('downloads://enhanced-ai-pro-language-model');
        downloadText('enhanced-ai-pro-language-meta.json', JSON.stringify(state.languageMeta, null, 2), 'application/json');
        appendLog('Language model download started.', 'good');
      }

      function inspectLanguageModel() {
        if (!state.languageModel) return setOutput('language-details', 'No language model currently built.');
        const lines = [];
        state.languageModel.layers.forEach((layer, i) => {
          lines.push(`${i + 1}. ${layer.name} | ${layer.getClassName()} | output=${JSON.stringify(layer.outputShape)}`);
        });
        lines.push(`\nParameters: ${state.languageModel.countParams().toLocaleString()}`);
        if (state.languageMeta) lines.push(`Vocabulary: ${state.languageMeta.vocab.length} tokens`);
        setOutput('language-details', lines.join('\n'));
      }
