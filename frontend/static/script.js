// ==========================================
// ADVANCED CONFIG SCHEMA — mirrors stt_config.yaml / tts_config.yaml / llm_config.yaml
// ==========================================
const PIPELINE_SCHEMA = {
    stt: {
        label: "STT", icon: "fa-microphone", color: "#2563eb",
        dataset: [
            { key: "train_split", label: "Train Split", type: "text", default: "train", group: "Splits" },
            { key: "test_split", label: "Test Split", type: "text", default: "test", group: "Splits" },
            { key: "val_size", label: "Validation Size", type: "number", default: 300, group: "Splits" },
            { key: "max_samples", label: "Max Samples (debug limit)", type: "number", default: null, group: "Splits" },

            { key: "audio_column", label: "Audio Column", type: "text", default: "audio", group: "Columns" },
            { key: "text_column", label: "Text Column", type: "text", default: "transcript", group: "Columns" },

            { key: "min_duration", label: "Min Duration (s)", type: "number", step: "0.1", default: 1.0, group: "Filtering" },
            { key: "max_duration", label: "Max Duration (s)", type: "number", step: "0.1", default: 20.0, group: "Filtering" },
            { key: "min_words_per_second", label: "Min Words/Second", type: "number", step: "0.1", default: 0.3, group: "Filtering" },
            { key: "max_words_per_second", label: "Max Words/Second", type: "number", step: "0.1", default: 8.0, group: "Filtering" },
            { key: "clipping_threshold", label: "Clipping Threshold", type: "number", step: "0.01", default: 0.99, group: "Filtering" },
            { key: "clipping_ratio_limit", label: "Clipping Ratio Limit", type: "number", step: "0.01", default: 0.01, group: "Filtering" },

            { key: "lowercase", label: "Lowercase Text", type: "boolean", default: true, group: "Text Cleaning" },
            { key: "remove_punctuation", label: "Remove Punctuation", type: "boolean", default: true, group: "Text Cleaning" },
            { key: "clean_regex", label: "Clean Regex", type: "text", default: '[,\\?\\.\\!\\-\\;\\:\\"\\%""]', group: "Text Cleaning", fullWidth: true },
            { key: "fix_encoding", label: "Fix Encoding (ftfy)", type: "boolean", default: true, group: "Text Cleaning" },

            { key: "deduplicate", label: "Deduplicate (audio hash)", type: "boolean", default: true, group: "Filtering" },

            { key: "streaming", label: "Streaming Mode", type: "boolean", default: false, group: "Audio Setup" },
            { key: "sampling_rate", label: "Sampling Rate (Hz)", type: "number", default: 16000, group: "Audio Setup" },
            { key: "audio_base_dir", label: "Audio Base Directory (local sources)", type: "text", default: "", group: "Audio Setup", fullWidth: true },
        ],
        model: [
            { key: "model_id", label: "Model ID", type: "text", default: "openai/whisper-small" },
            { key: "language", label: "Language", type: "text", default: "ar" },
            { key: "task", label: "Task", type: "text", default: "transcribe" },
            { key: "max_label_length", label: "Max Label Length", type: "number", default: 448 },
            { key: "use_flash_attention_2", label: "Use Flash Attention 2", type: "boolean", default: false },
        ]
    },

    tts: {
        label: "TTS", icon: "fa-volume-up", color: "#16a34a",
        dataset: [
            { key: "train_split", label: "Train Split", type: "text", default: "train", group: "Splits" },
            { key: "val_size", label: "Validation Size", type: "number", default: 300, group: "Splits" },
            { key: "max_samples", label: "Max Samples (debug limit)", type: "number", default: null, group: "Splits" },

            { key: "audio_column", label: "Audio Column", type: "text", default: "audio", group: "Columns" },
            { key: "text_column", label: "Text Column", type: "text", default: "tgt_text_without_diacritization", group: "Columns" },

            { key: "target_sample_rate", label: "Target Sample Rate (Hz)", type: "number", default: 22050, group: "Audio Setup" },
            { key: "audio_base_dir", label: "Audio Base Directory (local sources)", type: "text", default: "", group: "Audio Setup", fullWidth: true },

            { key: "min_duration", label: "Min Duration (s)", type: "number", step: "0.1", default: 1.0, group: "Filtering" },
            { key: "max_duration", label: "Max Duration (s)", type: "number", step: "0.1", default: 20.0, group: "Filtering" },
            { key: "deduplicate", label: "Deduplicate (audio hash)", type: "boolean", default: true, group: "Filtering" },

            { key: "clean_text", label: "Clean Text (whitespace, keeps punctuation)", type: "boolean", default: true, group: "Text Cleaning" },
            { key: "fix_encoding", label: "Fix Encoding (ftfy)", type: "boolean", default: true, group: "Text Cleaning" },
        ],
        model: [
            { key: "model_id", label: "Model ID", type: "text", default: "facebook/mms-tts-ara" },
            { key: "task", label: "Task", type: "text", default: "text-to-speech" },
            { key: "use_flash_attention_2", label: "Use Flash Attention 2", type: "boolean", default: false },
        ]
    },

    llm: {
        label: "LLM", icon: "fa-brain", color: "#dc2626",
        dataset: [
            { key: "train_split", label: "Train Split", type: "text", default: "train", group: "Splits" },
            { key: "test_split", label: "Test Split", type: "text", default: "test", group: "Splits" },
            { key: "val_size", label: "Validation Size", type: "number", default: 300, group: "Splits" },
            { key: "max_samples", label: "Max Samples (debug limit)", type: "number", default: null, group: "Splits" },

            { key: "format_style", label: "Format Style", type: "text", default: "chatml", group: "Formatting" },
            { key: "max_seq_length", label: "Max Sequence Length", type: "number", default: 2048, group: "Formatting" },

            { key: "remove_extra_spaces", label: "Remove Extra Spaces", type: "boolean", default: true, group: "Text Cleaning" },
            { key: "lowercase", label: "Lowercase Text", type: "boolean", default: false, group: "Text Cleaning" },
            { key: "fix_encoding", label: "Fix Encoding (ftfy)", type: "boolean", default: true, group: "Text Cleaning" },

            { key: "min_response_words", label: "Min Response Words", type: "number", default: 2, group: "Quality Filtering" },
            { key: "max_words_without_punctuation", label: "Max Words w/o Punctuation", type: "number", default: 150, group: "Quality Filtering" },
            { key: "min_unique_word_ratio", label: "Min Unique Word Ratio", type: "number", step: "0.05", default: 0.3, group: "Quality Filtering" },
            { key: "deduplicate", label: "Deduplicate (exact prompt+response)", type: "boolean", default: true, group: "Quality Filtering" },
        ],
        model: [
            { key: "model_id", label: "Model ID", type: "text", default: "Qwen/Qwen2-7B-Instruct" },
            { key: "task", label: "Task", type: "text", default: "causal-lm" },
            { key: "trust_remote_code", label: "Trust Remote Code", type: "boolean", default: true },
            { key: "use_flash_attention_2", label: "Use Flash Attention 2", type: "boolean", default: true },
        ]
    }
};
// ==========================================
// DYNAMIC ADVANCED CONFIG — render + collect
// ==========================================
function renderField(field, section) {
    const id = `cfg_${section}_${field.key}`;
    const widthStyle = field.fullWidth ? 'grid-column: 1 / -1;' : '';

    if (field.type === 'boolean') {
        return `
        <div style="${widthStyle} display:flex; align-items:center;">
            <label style="font-size: 13px; color: #334155; display: flex; align-items: center; gap: 8px; cursor: pointer; user-select: none;">
                <input type="checkbox" id="${id}" ${field.default ? 'checked' : ''} style="width:16px; height:16px; cursor:pointer;">
                ${field.label}
            </label>
        </div>`;
    }

    const inputType = field.type === 'number' ? 'number' : 'text';
    const stepAttr = field.step ? `step="${field.step}"` : '';
    return `
        <div style="${widthStyle}">
            <label style="font-size: 12px; font-weight: 600; color: #64748b; display: block; margin-bottom: 4px;">${field.label}</label>
            <input type="${inputType}" ${stepAttr} id="${id}" value="${field.default}" style="padding: 8px; border: 1px solid #cbd5e1; border-radius: 4px; width: 100%; font-size: 13px; box-sizing: border-box;">
        </div>`;
}

function renderConfigSection(fields, section) {
    let html = '';
    let lastGroup = null;
    fields.forEach(field => {
        if (field.group && field.group !== lastGroup) {
            html += `<div style="grid-column: 1 / -1; font-size: 11px; font-weight: 700; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; margin-top: ${lastGroup ? '6px' : '0'};">${field.group}</div>`;
            lastGroup = field.group;
        }
        html += renderField(field, section);
    });
    return html;
}

function renderAdvancedConfig() {
    const pipelineType = document.getElementById('pipeline-type').value;
    const schema = PIPELINE_SCHEMA[pipelineType];
    if (!schema) return;

    document.getElementById('adv-config-title').textContent = schema.label + ' Parameters';
    document.getElementById('adv-config-icon').className = 'fas ' + schema.icon;
    document.getElementById('adv-config-heading').style.color = schema.color;

    document.getElementById('dataset-config-fields').innerHTML = renderConfigSection(schema.dataset, 'dataset');
    document.getElementById('model-config-fields').innerHTML = renderConfigSection(schema.model, 'model');
}

function collectAdvancedConfig() {
    const pipelineType = document.getElementById('pipeline-type').value;
    const schema = PIPELINE_SCHEMA[pipelineType];
    if (!schema) return { dataset: {}, model: {} };

    const config = { dataset: {}, model: {} };

    ['dataset', 'model'].forEach(section => {
        schema[section].forEach(field => {
            const el = document.getElementById(`cfg_${section}_${field.key}`);
            if (!el) return;
            let value;
            if (field.type === 'boolean') {
                value = el.checked;
            } else if (field.type === 'number') {
                value = parseFloat(String(el.value).replace(',', '.'));
                if (isNaN(value)) value = field.default;
            } else {
                value = el.value;
            }
            config[section][field.key] = value;
        });
    });

    return config;
}

// ==========================================
// LORA & QUANTIZATION (PHASE 2) — unlike PIPELINE_SCHEMA above, presets,
// environment profiles, and the target-module candidate list are NOT
// hardcoded here. They're fetched from GET /api/config/{model_type}, which
// serves them straight from src/base/config_manager.py — one source of
// truth, matching the stated Phase 2 priority ("UI must fetch these
// defaults dynamically").
// ==========================================
let loraConfigCache = {};        // { llm: {...last GET response...}, stt: {...}, tts: {...} }
let loraSelectedPreset = null;   // "conservative" | "dialect_adapted" | "aggressive" | null (= Custom)

// TRAINING_SCHEMA — the training: block, per pipeline type. Reuses the SAME
// renderField()/renderConfigSection() functions already defined above for
// PIPELINE_SCHEMA (§9 "shared logic, not duplicated" — no new renderer
// written for this). Field lists differ for real reasons, not copy-paste
// drift: LLM uses warmup_ratio + lr_scheduler_type; STT/TTS use warmup_steps
// instead (matches the actual yaml keys, confirmed against all 3 files).
// fp16/bf16 are NOT here — they're the single "Precision" selector in the
// Memory & Optimization card instead (#lora-precision), since HF's
// TrainingArguments doesn't want both true at once. output_dir and
// evaluation_strategy are deliberately excluded too — not really per-run
// tunables (see config.html's card description for why).
const TRAINING_SCHEMA = {
    llm: [
        { key: "num_train_epochs", label: "Epochs", type: "number", default: 3, group: "Schedule" },
        { key: "per_device_train_batch_size", label: "Train Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "per_device_eval_batch_size", label: "Eval Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "gradient_accumulation_steps", label: "Grad. Accumulation Steps", type: "number", default: 8, group: "Schedule" },
        { key: "learning_rate", label: "Learning Rate", type: "number", step: "0.00001", default: 0.0002, group: "Schedule" },
        { key: "warmup_ratio", label: "Warmup Ratio", type: "number", step: "0.01", default: 0.1, group: "Schedule" },
        { key: "lr_scheduler_type", label: "LR Scheduler", type: "text", default: "cosine", group: "Schedule" },

        { key: "eval_steps", label: "Eval Steps", type: "number", default: 200, group: "Checkpointing & Eval" },
        { key: "save_steps", label: "Save Steps", type: "number", default: 200, group: "Checkpointing & Eval" },
        { key: "logging_steps", label: "Logging Steps", type: "number", default: 50, group: "Checkpointing & Eval" },
        { key: "save_total_limit", label: "Save Total Limit", type: "number", default: 3, group: "Checkpointing & Eval" },

        { key: "load_best_model_at_end", label: "Load Best Model at End", type: "boolean", default: true, group: "Best Model Selection" },
        { key: "metric_for_best_model", label: "Metric for Best Model", type: "text", default: "eval_loss", group: "Best Model Selection" },
        { key: "greater_is_better", label: "Greater is Better", type: "boolean", default: false, group: "Best Model Selection" },
    ],
    stt: [
        { key: "num_train_epochs", label: "Epochs", type: "number", default: 3, group: "Schedule" },
        { key: "per_device_train_batch_size", label: "Train Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "per_device_eval_batch_size", label: "Eval Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "gradient_accumulation_steps", label: "Grad. Accumulation Steps", type: "number", default: 8, group: "Schedule" },
        { key: "learning_rate", label: "Learning Rate", type: "number", step: "0.000001", default: 0.00001, group: "Schedule" },
        { key: "warmup_steps", label: "Warmup Steps", type: "number", default: 100, group: "Schedule" },

        { key: "eval_steps", label: "Eval Steps", type: "number", default: 500, group: "Checkpointing & Eval" },
        { key: "save_steps", label: "Save Steps", type: "number", default: 500, group: "Checkpointing & Eval" },
        { key: "logging_steps", label: "Logging Steps", type: "number", default: 50, group: "Checkpointing & Eval" },
        { key: "save_total_limit", label: "Save Total Limit", type: "number", default: 2, group: "Checkpointing & Eval" },

        { key: "load_best_model_at_end", label: "Load Best Model at End", type: "boolean", default: true, group: "Best Model Selection" },
        { key: "metric_for_best_model", label: "Metric for Best Model", type: "text", default: "wer", group: "Best Model Selection" },
        { key: "greater_is_better", label: "Greater is Better", type: "boolean", default: false, group: "Best Model Selection" },
    ],
    tts: [
        { key: "num_train_epochs", label: "Epochs", type: "number", default: 3, group: "Schedule" },
        { key: "per_device_train_batch_size", label: "Train Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "per_device_eval_batch_size", label: "Eval Batch Size", type: "number", default: 2, group: "Schedule" },
        { key: "gradient_accumulation_steps", label: "Grad. Accumulation Steps", type: "number", default: 4, group: "Schedule" },
        { key: "learning_rate", label: "Learning Rate", type: "number", step: "0.00001", default: 0.0001, group: "Schedule" },
        { key: "warmup_steps", label: "Warmup Steps", type: "number", default: 100, group: "Schedule" },

        { key: "eval_steps", label: "Eval Steps", type: "number", default: 200, group: "Checkpointing & Eval" },
        { key: "save_steps", label: "Save Steps", type: "number", default: 200, group: "Checkpointing & Eval" },
        { key: "logging_steps", label: "Logging Steps", type: "number", default: 50, group: "Checkpointing & Eval" },
        { key: "save_total_limit", label: "Save Total Limit", type: "number", default: 2, group: "Checkpointing & Eval" },

        { key: "load_best_model_at_end", label: "Load Best Model at End", type: "boolean", default: true, group: "Best Model Selection" },
        { key: "metric_for_best_model", label: "Metric for Best Model", type: "text", default: "eval_loss", group: "Best Model Selection" },
        { key: "greater_is_better", label: "Greater is Better", type: "boolean", default: false, group: "Best Model Selection" },
    ],
};

function renderLoraTrainingFields(pipelineType) {
    const container = document.getElementById('lora-training-fields');
    const fields = TRAINING_SCHEMA[pipelineType] || [];
    container.innerHTML = renderConfigSection(fields, 'training');

    // Event delegation, attached once: renderField() (shared with the Data
    // Pipeline tab's Advanced Config panel) doesn't wire per-field onchange
    // handlers, so without this the summary bar wouldn't reflect edits to
    // e.g. Epochs until some OTHER field was also touched. Attached on the
    // container (survives innerHTML resets on re-render) rather than on
    // renderField() itself, to avoid changing shared code for a LoRA-tab-only need.
    if (!container.dataset.listenerAttached) {
        container.addEventListener('input', updateLoraSummary);
        container.addEventListener('change', updateLoraSummary);
        container.dataset.listenerAttached = 'true';
    }
}

function hydrateLoraTrainingFields(pipelineType, trainingCfg) {
    const fields = TRAINING_SCHEMA[pipelineType] || [];
    fields.forEach(field => {
        const el = document.getElementById(`cfg_training_${field.key}`);
        if (!el || trainingCfg[field.key] === undefined) return; // leave schema default rendered
        if (field.type === 'boolean') el.checked = !!trainingCfg[field.key];
        else el.value = trainingCfg[field.key];
    });
}

function collectLoraTrainingFields(pipelineType) {
    const fields = TRAINING_SCHEMA[pipelineType] || [];
    const collected = {};
    fields.forEach(field => {
        const el = document.getElementById(`cfg_training_${field.key}`);
        if (!el) return;
        if (field.type === 'boolean') collected[field.key] = el.checked;
        else if (field.type === 'number') {
            const v = parseFloat(String(el.value).replace(',', '.'));
            collected[field.key] = isNaN(v) ? field.default : v;
        } else {
            collected[field.key] = el.value;
        }
    });
    return collected;
}

async function initLoraTab() {
    const pipelineType = document.getElementById('lora-pipeline-type').value;
    await loadLoraConfig(pipelineType);
}

async function onLoraPipelineTypeChange() {
    await loadLoraConfig(document.getElementById('lora-pipeline-type').value);
}

function onLoraEnvironmentChange() {
    // Re-render from the ALREADY-FETCHED config (no need to re-hit the API —
    // environments/presets/model defaults for this pipeline_type don't change,
    // only which environment's profile we're reading from).
    const pipelineType = document.getElementById('lora-pipeline-type').value;
    const data = loraConfigCache[pipelineType];
    if (data) renderLoraForm(pipelineType, data);
}

async function loadLoraConfig(pipelineType) {
    const statusEl = document.getElementById('lora-status-text');
    try {
        const [configRes, runsRes] = await Promise.all([
            fetch(`/api/config/${pipelineType}`),
            fetch(`/api/training/runs/${pipelineType}`),
        ]);
        const data = await configRes.json();
        const runsData = await runsRes.json();

        if (data.status !== 'success') {
            statusEl.innerHTML = "❌ " + (data.message || "Could not load config");
            statusEl.style.color = "#dc2626";
            return;
        }

        loraConfigCache[pipelineType] = data;
        renderLoraForm(pipelineType, data);
        renderRunOptions(runsData && runsData.status === 'success' ? runsData.runs : []);
        statusEl.innerHTML = "";
    } catch (err) {
        statusEl.innerHTML = "❌ Connection failed: " + err.message;
        statusEl.style.color = "#dc2626";
    }
}

function renderRunOptions(runs) {
    const select = document.getElementById('lora-run-id');
    select.innerHTML = '';

    if (!runs || runs.length === 0) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'No Gold runs found — run the Data Pipeline first';
        select.appendChild(opt);
        return;
    }

    // Backend already sorts newest-first (by directory mtime), so the
    // default selection below (runs[0]) is the most recent run.
    runs.forEach(run => {
        const opt = document.createElement('option');
        opt.value = run.run_id;
        const when = new Date(run.created_at).toLocaleString();
        const modelBit = run.model_id ? ` · ${run.model_id}` : '';
        const snapshotBit = run.has_config_snapshot ? ' ✓ configured' : '';
        opt.textContent = `${run.run_id} — ${when}${modelBit}${snapshotBit}`;
        select.appendChild(opt);
    });

    select.value = runs[0].run_id;
}

function renderLoraForm(pipelineType, data) {
    const environment = document.getElementById('lora-environment').value || 'local';
    const envProfile = (data.environments && data.environments[environment]) || {};

    // Model ID — environment profile wins on (re-)hydrate; still a free-text
    // input below, so any HF id can be typed in afterward (§ "extreme
    // reusability" priority — this isn't locked to a fixed model list).
    document.getElementById('lora-model-id').value = envProfile.model_id || data.model.model_id || '';

    renderLoraPresets(data.presets || {});
    renderLoraTargetModules(data.available_target_modules || [], (data.peft && data.peft.target_modules) || []);

    document.getElementById('lora-rank').value = data.peft.lora_r;
    document.getElementById('lora-alpha').value = data.peft.lora_alpha;
    const dropoutPct = Math.round((data.peft.lora_dropout ?? 0.05) * 100);
    document.getElementById('lora-dropout').value = dropoutPct;
    document.getElementById('lora-dropout-label').textContent = (dropoutPct / 100).toFixed(2);

    document.getElementById('lora-use-4bit').checked = envProfile.use_4bit ?? data.peft.use_4bit ?? true;
    document.getElementById('lora-gradient-checkpointing').checked = data.training.gradient_checkpointing ?? true;
    document.getElementById('lora-flash-attn').checked = data.model.use_flash_attention_2 ?? false;
    document.getElementById('lora-precision').value = data.training.bf16 ? 'bf16' : (data.training.fp16 ? 'fp16' : 'fp32');

    // NEW: Training Hyperparameters card. Re-rendered (not just re-hydrated)
    // on every call since LLM/STT/TTS have different field sets. Batch size
    // and grad-accum-steps specifically get the ENVIRONMENT profile's values
    // where present, not just the yaml's — matching what
    // ConfigManager.apply_environment() actually overwrites server-side, so
    // this card previews the real post-merge values before you even click
    // Launch, not a stale yaml snapshot.
    renderLoraTrainingFields(pipelineType);
    const trainingForDisplay = Object.assign({}, data.training);
    if (envProfile.per_device_train_batch_size !== undefined) {
        trainingForDisplay.per_device_train_batch_size = envProfile.per_device_train_batch_size;
    }
    if (envProfile.gradient_accumulation_steps !== undefined) {
        trainingForDisplay.gradient_accumulation_steps = envProfile.gradient_accumulation_steps;
    }
    hydrateLoraTrainingFields(pipelineType, trainingForDisplay);

    loraSelectedPreset = null; // fresh hydrate = nothing "active" until clicked
    highlightActivePreset();
    updateLoraSummary();
}

function renderLoraPresets(presets) {
    const container = document.getElementById('lora-presets');
    container.innerHTML = '';

    Object.entries(presets).forEach(([key, preset]) => {
        const tag = document.createElement('span');
        tag.className = 'tag preset-tag';
        tag.textContent = preset.label;
        tag.dataset.presetKey = key;
        tag.onclick = () => applyLoraPreset(key, preset);
        container.appendChild(tag);
    });

    // "Custom" — clears the active preset highlight without touching values,
    // for after you've hand-edited a field.
    const customTag = document.createElement('span');
    customTag.className = 'tag preset-tag';
    customTag.textContent = 'Custom';
    customTag.dataset.presetKey = '';
    customTag.onclick = () => { loraSelectedPreset = null; highlightActivePreset(); updateLoraSummary(); };
    container.appendChild(customTag);
}

function applyLoraPreset(key, preset) {
    document.getElementById('lora-rank').value = preset.lora_r;
    document.getElementById('lora-alpha').value = preset.lora_alpha;
    document.querySelectorAll('#lora-target-modules .tag').forEach(t => {
        t.classList.toggle('active', preset.target_modules.includes(t.dataset.module));
    });
    loraSelectedPreset = key;
    highlightActivePreset();
    updateLoraSummary();
}

function highlightActivePreset() {
    document.querySelectorAll('#lora-presets .tag').forEach(t => {
        t.classList.toggle('active', t.dataset.presetKey === (loraSelectedPreset || ''));
    });
}

function renderLoraTargetModules(available, active) {
    const container = document.getElementById('lora-target-modules');
    container.innerHTML = '';
    available.forEach(mod => {
        const tag = document.createElement('span');
        tag.className = 'tag' + (active.includes(mod) ? ' active' : '');
        tag.textContent = mod;
        tag.dataset.module = mod;
        tag.onclick = () => {
            tag.classList.toggle('active');
            loraSelectedPreset = null; // manual edit -> no longer exactly "that" preset
            highlightActivePreset();
            updateLoraSummary();
        };
        container.appendChild(tag);
    });
}

function collectLoraTargetModules() {
    return Array.from(document.querySelectorAll('#lora-target-modules .tag.active')).map(t => t.dataset.module);
}

function stepLoraField(id, delta) {
    const el = document.getElementById(id);
    const next = Math.max(1, (parseInt(el.value, 10) || 0) + delta);
    el.value = next;
    onLoraFieldEdited();
}

function onLoraFieldEdited() {
    loraSelectedPreset = null;
    highlightActivePreset();
    updateLoraSummary();
}

function onLoraDropoutInput(rawValue) {
    document.getElementById('lora-dropout-label').textContent = (rawValue / 100).toFixed(2);
    updateLoraSummary();
}

function updateLoraSummary() {
    const r = document.getElementById('lora-rank').value;
    const alpha = document.getElementById('lora-alpha').value;
    const modules = collectLoraTargetModules();
    const use4bit = document.getElementById('lora-use-4bit').checked;
    const precisionEl = document.getElementById('lora-precision');
    const precision = precisionEl ? precisionEl.value : '';
    // Read from the live field (post-edit, post-environment-override), not
    // the original cached fetch — this reflects whatever's actually about
    // to be sent to POST /api/training/start.
    const epochsEl = document.getElementById('cfg_training_num_train_epochs');
    const epochs = epochsEl ? epochsEl.value : '?';

    document.getElementById('lora-config-summary').innerHTML =
        `Config: <strong>r=${r} · α=${alpha} · ${modules.length} modules · ${epochs} epochs · ${precision} · ${use4bit ? '4-bit NF4' : 'no quantization'}</strong>`;
}

async function launchTraining(event) {
    event.preventDefault();

    const pipelineType = document.getElementById('lora-pipeline-type').value;
    const runId = document.getElementById('lora-run-id').value.trim();
    const statusEl = document.getElementById('lora-status-text');

    if (!runId) {
        alert("No Gold Run ID selected — run the Data Pipeline for this pipeline type first, then reopen this tab.");
        return;
    }

    const precision = document.getElementById('lora-precision').value; // 'bf16' | 'fp16' | 'fp32'

    const overrides = {
        model: {
            model_id: document.getElementById('lora-model-id').value,
            use_flash_attention_2: document.getElementById('lora-flash-attn').checked,
        },
        peft: {
            lora_r: parseInt(document.getElementById('lora-rank').value, 10),
            lora_alpha: parseInt(document.getElementById('lora-alpha').value, 10),
            lora_dropout: parseInt(document.getElementById('lora-dropout').value, 10) / 100,
            target_modules: collectLoraTargetModules(),
            use_4bit: document.getElementById('lora-use-4bit').checked,
        },
        training: Object.assign(
            {
                gradient_checkpointing: document.getElementById('lora-gradient-checkpointing').checked,
                bf16: precision === 'bf16',
                fp16: precision === 'fp16',
            },
            collectLoraTrainingFields(pipelineType), // epochs, batch sizes, lr, warmup, eval/save cadence, etc.
        ),
    };

    statusEl.innerHTML = "⏳ Validating & snapshotting config...";
    statusEl.style.color = "#3b82f6";

    try {
        const res = await fetch(`/api/training/start/${pipelineType}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                run_id: runId,
                environment: document.getElementById('lora-environment').value,
                preset: loraSelectedPreset,
                overrides,
            }),
        });
        const data = await res.json();

        if (data.status === "success") {
            statusEl.innerHTML = `✅ Config validated & snapshotted → <code>${data.snapshot_path}</code>`;
            statusEl.style.color = "#16a34a";
            // Phase 3 will replace startTrainingSim() with real step/loss
            // polling against the now-persisted snapshot — same tab switch,
            // no frontend change needed when that lands.
            switchTab('training');
            startTrainingSim();
        } else {
            statusEl.innerHTML = "❌ " + data.message;
            statusEl.style.color = "#dc2626";
        }
    } catch (err) {
        statusEl.innerHTML = "❌ Connection failed: " + err.message;
        statusEl.style.color = "#dc2626";
    }
}
// ==========================================
// 1. GESTION DES ONGLETS (NAVIGATION)
// ==========================================
const pageTitles = {
    'overview': '<i class="fas fa-chart-pie"></i> Executive Overview',
    'pipeline': '<i class="fas fa-database"></i> Data Pipeline & Formats',
    'config': '<i class="fas fa-cog"></i> LoRA Config & Quantization',
    'training': '<i class="fas fa-rocket"></i> Active Training Monitor',
    'chatbot': '<i class="fas fa-comment-dots"></i> Voice Chatbot Playground',
    'benchmarking': '<i class="fas fa-balance-scale"></i> Models Benchmarking'
};

function switchTab(tabId) {
    // 1. Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
        tab.style.display = 'none';
    });
    
    // 2. Remove active class from all menu buttons
    document.querySelectorAll('.menu-btn').forEach(btn => {
        btn.classList.remove('active');
        let dot = btn.querySelector('.active-dot');
        if(dot) dot.remove();
    });

    // 3. Show selected tab (kenha mawjouda fil DOM)
    const selectedTab = document.getElementById('page-' + tabId);
    if (selectedTab) {
        selectedTab.classList.add('active');
        selectedTab.style.display = 'block';
    }

    // NEW (Phase 2): hydrate the LoRA & Quantization form from the backend
    // every time it's opened — same trigger point renderAdvancedConfig() uses
    // for the Data Pipeline tab's pipeline-type dropdown, just fired on tab-open
    // instead, since config.html has no dropdown wired at page-load time.
    if (tabId === 'config') {
        initLoraTab();
    }

    // 4. Highlight clicked button (kenu mawjoud)
    const activeBtn = document.querySelector(`.menu-btn[onclick="switchTab('${tabId}')"]`);
    if (activeBtn) {
        activeBtn.classList.add('active');
        activeBtn.innerHTML += '<span class="active-dot"></span>';
    }
    
    // 5. Update page title
    const titles = {
        'overview': '<i class="fas fa-chart-pie"></i> Executive Overview',
        'pipeline': '<i class="fas fa-database"></i> Data Pipeline',
        'config': '<i class="fas fa-cog"></i> LoRA & Quantization',
        'training': '<i class="fas fa-rocket"></i> Active Training',
        'chatbot': '<i class="fas fa-comment-dots"></i> Voice Chatbot',
        'benchmarking': '<i class="fas fa-balance-scale"></i> Benchmarking',
        'user-management': '<i class="fas fa-users-cog"></i> User Management'
    };
    
    const pageTitle = document.getElementById('page-title');
    if (pageTitle && titles[tabId]) {
        pageTitle.innerHTML = titles[tabId];
    }
}

function updatePlaceholder() {
    const source = document.getElementById('dataset-source').value;
    const input = document.getElementById('dataset-path');
    
    if (source === 'huggingface') input.placeholder = "ex: linagora/linto-dataset-audio-ar-tn";
    else if (source === 'jsonl') input.placeholder = "ex: data/train.jsonl";
    else if (source === 'csv') input.placeholder = "ex: data/train.csv";
    else if (source === 'parquet') input.placeholder = "ex: data/dataset.parquet";
    else if (source === 'audio_folder') input.placeholder = "ex: data/audio_wavs/";
}

// ==========================================
// 2. SIMULATION DE L'ENTRAÎNEMENT (COURBES CHART.JS)
// ==========================================
let lossChart, valChart;
let trainingSimInterval;

// Initialiser les graphiques Chart.js
function initCharts() {
    const ctxLoss = document.getElementById('lossChart').getContext('2d');
    const ctxVal = document.getElementById('valChart').getContext('2d');

    // Chart de la Loss d'entraînement
    lossChart = new Chart(ctxLoss, {
        type: 'line',
        data: {
            labels: [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550],
            datasets: [{
                label: 'Training Loss',
                data: [3.5, 2.8, 2.4, 2.1, 1.8, 1.5, 1.4, 1.3, 1.25, 1.2, 1.15, 2.5],
                borderColor: '#ED1C24',
                borderWidth: 2,
                pointRadius: 0,
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { min: 1.2, max: 3.6, grid: { color: '#E2E8F0' } },
                x: { grid: { display: false } }
            }
        }
    });

    // Chart de la validation
    valChart = new Chart(ctxVal, {
        type: 'line',
        data: {
            labels: [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 550],
            datasets: [
                {
                    label: 'Val Loss',
                    data: [3.9, 3.2, 2.8, 2.5, 2.3, 2.1, 1.9, 1.7, 1.6, 1.5, 1.4, 1.35],
                    borderColor: '#3B82F6',
                    borderWidth: 2,
                    pointRadius: 0,
                    tension: 0.4
                },
                {
                    label: 'Learning Rate',
                    data: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], // Ligne pointillée bas
                    borderColor: '#8B5CF6',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    pointRadius: 0
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: { legend: { display: false } },
            scales: {
                y: { min: -1.3, max: 3.9, grid: { color: '#E2E8F0' } },
                x: { grid: { display: false } }
            }
        }
    });
}

function startTrainingSim() {
    if(lossChart) lossChart.destroy();
    if(valChart) valChart.destroy();
    initCharts();

    let step = 127;
    let maxSteps = 500;
    let loss = 1.4087;

    clearInterval(trainingSimInterval);
    const consoleBox = document.getElementById('term-console');
    
    trainingSimInterval = setInterval(() => {
        step += 2;
        loss = (loss - 0.005) + (Math.random() * 0.02 - 0.01);
        if(loss < 1.1) loss = 1.1 + Math.random() * 0.1;
        
        const pct = ((step / maxSteps) * 100).toFixed(1);

        // Update UI
        if(step <= maxSteps) {
            document.getElementById('current-step').innerText = step;
            document.getElementById('current-loss').innerText = loss.toFixed(4);
            document.getElementById('chart-loss-badge').innerText = loss.toFixed(4);
            document.getElementById('prog-pct').innerText = pct + '%';
            document.getElementById('main-prog-bar').style.width = pct + '%';

            // Add console log
            const now = new Date();
            const timeStr = now.toTimeString().split(' ')[0];
            const newLog = document.createElement('div');
            newLog.className = 'highlight';
            newLog.innerText = `[${timeStr}] [STEP ${step}] loss=${loss.toFixed(4)} | grad_norm=0.790 | lr=1.87e-4`;
            
            // Retirer l'ancien highlight
            const prev = consoleBox.querySelectorAll('.highlight');
            prev.forEach(el => el.classList.remove('highlight'));
            
            consoleBox.appendChild(newLog);
            consoleBox.scrollTop = consoleBox.scrollHeight;
        } else {
            clearInterval(trainingSimInterval);
        }
    }, 2000);
}

// Initialisation au chargement
window.onload = () => {
    initCharts();
    
    // Interactions pour les tags (Modules LoRA)
    document.querySelectorAll('.tag').forEach(tag => {
        tag.addEventListener('click', () => tag.classList.toggle('active'));
    });
};

// ==========================================
// 3. RUN AUTOMATED PIPELINES (STT / LLM / TTS)
// ==========================================
async function runPipeline(event) {
    event.preventDefault();
    
    // 1. Nejbdou les valeurs mel interface
    const pipelineType = document.getElementById('pipeline-type').value;
    const datasetSource = document.getElementById('dataset-source').value;
    const datasetPath = document.getElementById('dataset-path').value;
    const statusText = document.getElementById('pipeline-status-text');
    
    if (!datasetPath) {
        alert("Please enter a dataset path!");
        return;
    }

    // --- JDID: Nejbdou les valeurs mtaa l'Advanced Settings ---
    const advancedConfig = collectAdvancedConfig();

    statusText.innerHTML = "⏳ Processing... Please wait.";
    statusText.style.color = "#3b82f6";
    
    // 2. Nbadlou l'URL 
    let apiUrl = "";
    if (pipelineType === "llm") {
        apiUrl = "/api/pipeline/llm/process";
    } else if (pipelineType === "stt") {
        apiUrl = "/api/pipeline/stt/process";
    } else if (pipelineType === "tts") { 
        apiUrl = "/api/pipeline/tts/process";
    }

    try {
        // 3. Nab3thou l'requête dynamique lel Backend
        const response = await fetch(apiUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ 
                source: datasetSource,
                dataset_path: datasetPath,
                advanced_config: advancedConfig // <-- Zidna hethi
            })
        });

        const data = await response.json();
        
        if (data.status === "success") {
            // Mise à jour des Statistiques dans les 3 couches
            document.getElementById('stat-train-raw').innerText = data.dataset.train_raw;
            document.getElementById('stat-test-raw').innerText = data.dataset.test_raw;
            document.getElementById('stat-train-silver').innerText = data.dataset.train_silver;
            document.getElementById('stat-val-silver').innerText = data.dataset.val_silver;
            document.getElementById('stat-train-gold').innerText = data.dataset.train_gold;
            document.getElementById('stat-val-gold').innerText = data.dataset.val_gold;
            
            statusText.innerHTML = data.run_id
                ? `✅ Pipeline executed successfully! <span style="color:#64748b; font-weight:400;">Gold saved as <code>${data.run_id}</code></span>`
                : "✅ Pipeline executed successfully! <span style=\"color:#f59e0b; font-weight:400;\">(Gold dataset was not persisted — check server logs)</span>";
            statusText.style.color = "#16a34a";

            // 4. Affichage dynamique mtaa les amthla (Samples)
            const samplesSection = document.getElementById('samples-section');
            const samplesContainer = document.getElementById('samples-container');
            
            if (data.samples && data.samples.length > 0) {
                samplesContainer.innerHTML = ''; 
                samplesSection.style.display = 'block'; 

                data.samples.forEach((sample, index) => {
                    // Ken el Pipeline fih Audio (STT wela TTS)
                    if (pipelineType === 'stt' || pipelineType === 'tts') {
                        const labelText = (pipelineType === 'stt') ? 'Transcript:' : 'Target Text:';
                        
                        samplesContainer.innerHTML += `
                            <div style="background: #f8fafc; padding: 15px; border-radius: 8px; border: 1px solid #cbd5e1; display: flex; align-items: center; gap: 20px; margin-bottom: 10px;">
                                <div style="min-width: 35px; font-weight: bold; color: #94a3b8; font-size: 18px;">#${index + 1}</div>
                                <audio controls src="${sample.audio}" style="height: 40px; width: 260px; outline: none;"></audio>
                                <div style="flex-grow: 1; font-size: 15px; color: #334155; padding-left: 15px; border-left: 2px solid #e2e8f0;">
                                    <strong style="color: #64748b; font-size: 12px; text-transform: uppercase;">${labelText}</strong><br>
                                    <span style="font-weight: 600;" dir="rtl">${sample.text}</span>
                                </div>
                            </div>
                        `;
                    } 
                    // Ken el Pipeline fih text barka (LLM)
                    else if (pipelineType === 'llm') {
                        samplesContainer.innerHTML += `
                            <div style="background: #f8fafc; padding: 15px; border-radius: 8px; border: 1px solid #cbd5e1; display: flex; flex-direction: column; gap: 10px; margin-bottom: 10px;">
                                <div style="font-weight: bold; color: #94a3b8; font-size: 16px;">Sample #${index + 1}</div>
                                <div style="font-size: 14px; color: #334155; background: #e2e8f0; padding: 10px; border-radius: 6px;">
                                    <strong style="color: #1e293b;">👤 User (Prompt):</strong><br>
                                    <span dir="auto">${sample.prompt}</span>
                                </div>
                                <div style="font-size: 14px; color: #15803d; background: #dcfce7; padding: 10px; border-radius: 6px;">
                                    <strong style="color: #166534;">🤖 Assistant (Response):</strong><br>
                                    <span dir="auto">${sample.response}</span>
                                </div>
                            </div>
                        `;
                    }
                });
            }

        } else {
            alert("Error: " + data.message);
            statusText.innerHTML = "❌ Pipeline failed.";
            statusText.style.color = "#dc2626";
        }
    } catch (error) {
        alert("Connection error: " + error.message);
        statusText.innerHTML = "❌ Connection failed.";
        statusText.style.color = "#dc2626";
    }

}
// ==========================================
// 4. AUTH & LOGOUT (PROTECTION DU DASHBOARD)
// ==========================================

function checkAuth() {
    const userRole = localStorage.getItem("userRole");
    if (!userRole) {
        // replace تفسخ الـ Dashboard من تاريخ المتصفح باش ما يرجعش بالـ precedent
        window.location.replace("/login"); 
    }
}

// تخدم أول ما تتحل الصفحة
document.addEventListener("DOMContentLoaded", () => {
    const userRole = localStorage.getItem("userRole");
    
    // Ken l'utilisateur mouch connecté, nraj3ouh lel login
    if (!userRole) {
        window.location.replace("/login");
        return; // نقصو التنفيذ هنا باش ما يكملش يقرا الباقي
    }

    console.log("Bienvenue ! Role actuel :", userRole);
    
    // ==========================================
    // 🚨 التغييرات الجديدة: قراءة الداتا وتعمير الـ Dashboard
    // ==========================================
    const userName = localStorage.getItem("userName"); 
    const userDept = localStorage.getItem("userDept");
    const userSubDept = localStorage.getItem("userSubDept");

    // تبديل الاسم والحروف (Avatar)
    if(userName) {
        const sidebarName = document.getElementById("sidebar-name");
        if(sidebarName) sidebarName.innerText = userName;
        
        // ناخذو أول زوز حروف ونردوهم Majuscule
        const initials = userName.substring(0, 2).toUpperCase();
        
        const sidebarAvatar = document.getElementById("sidebar-avatar");
        const navAvatar = document.getElementById("nav-avatar");
        
        if(sidebarAvatar) sidebarAvatar.innerText = initials;
        if(navAvatar) navAvatar.innerText = initials;
    }

    // تبديل الـ Role والقسم
    if(userRole && userDept) {
        let roleText = `${userRole} · ${userDept}`;
        if(userSubDept && userSubDept.trim() !== "") {
            roleText += ` (${userSubDept})`;
        }
        const sidebarRole = document.getElementById("sidebar-role");
        if(sidebarRole) sidebarRole.innerText = roleText;
    }
    // ==========================================
    
    // كان السيد مدير، نظهرو الـ panel ونجيبو الـ data
    if (userRole === "Administrateur" || userRole === "admin") {
        const panel = document.getElementById('admin-approval-panel');
        if (panel) {
            panel.style.display = 'block';
            fetchPendingUsers();
        }
    }
});

// تخدم حتى كي يرجع لتالي بالـ Back button (BFCache Support)
window.addEventListener('pageshow', (event) => {
    checkAuth();
});

// Fonction de Déconnexion
function logout() {
    // Fassa5 les données mel navigateur
    localStorage.removeItem("userRole");
    localStorage.removeItem("userEmail");
    // 🚨 زدنا فسخنا الداتا الجديدة
    localStorage.removeItem("userName");
    localStorage.removeItem("userDept");
    localStorage.removeItem("userSubDept");
    
    // Raja3 l'utilisateur lel page login
    window.location.replace("/login");
}

// Fonction bech tjib les requêtes mel backend
async function fetchPendingUsers() {
    const res = await fetch('/api/admin/pending', {
        headers: {
            'X-User-Email': localStorage.getItem("userEmail")
        }
    });
    
    if (res.status === 403 || res.status === 401) {
        console.log("Accès refusé. Vous n'êtes pas Admin.");
        return;
    }
    
    const data = await res.json();
    const container = document.getElementById('pending-users-list');
    
    if (data.pending_users.length === 0) {
        container.innerHTML = "<p style='color: #64748b; font-size: 14px; margin: 0;'>Aucune demande en attente.</p>";
        return;
    }

    let html = '<table style="width: 100%; text-align: left; border-collapse: collapse; margin-top: 10px;">';
    data.pending_users.forEach(u => {
        html += `
            <tr style="border-bottom: 1px solid #e2e8f0;">
                <td style="padding: 10px;"><strong>${u.email}</strong></td>
                <td style="padding: 10px;"><span style="background: #e2e8f0; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: bold;">${u.role}</span></td>
                <td style="padding: 10px; text-align: right;">
                    <button onclick="handleApproval('${u.email}', 'accept')" style="background: #16a34a; color: white; border: none; padding: 6px 12px; border-radius: 4px; cursor: pointer; margin-right: 5px; font-weight: bold;"><i class="fas fa-check"></i> Accepter</button>
                    <button onclick="handleApproval('${u.email}', 'reject')" style="background: #dc2626; color: white; border: none; padding: 6px 12px; border-radius: 4px; cursor: pointer; font-weight: bold;"><i class="fas fa-times"></i> Refuser</button>
                </td>
            </tr>
        `;
    });
    html += '</table>';
    container.innerHTML = html;
}

// Fonction bech tab3eth l'approbation lel backend
async function handleApproval(email, action) {
    const data = new FormData();
    data.append('email', email);
    data.append('action', action);

    const res = await fetch('/api/admin/approve', { 
        method: 'POST', 
        body: data, 
        headers: { 
            'X-User-Email': localStorage.getItem("userEmail") 
        } 
    });
    
    const result = await res.json();
    alert(result.message); // Y5arej popup feha "Compte activé"
    fetchPendingUsers(); // Ya3mel mise à jour lel liste instantanément
}


// Fonction باش تجيب الداتا وتعمر الجداول
async function loadUserManagement() {
    try {
        const res = await fetch('/api/users');
        const data = await res.json();
        
        if(data.status === 'success') {
            const users = data.users;
            
            // نقسمو المستعملين حسب الـ Status
            const pendingUsers = users.filter(u => u.status === 'pending');
            const activeUsers = users.filter(u => u.status === 'active');
            
            // 1. تبديل الأرقام الفوق (Metrics)
            document.getElementById('total-users-count').innerText = users.length;
            document.getElementById('pending-users-count').innerText = pendingUsers.length;
            
            // 2. تعمير جدول الـ Demandes en attente
            const pendingTbody = document.getElementById('admin-pending-users');
            pendingTbody.innerHTML = ''; // نفرغو الجدول قبل ما نعمروه
            
            if(pendingUsers.length === 0) {
                pendingTbody.innerHTML = '<tr><td colspan="4" style="text-align:center;">Aucune demande en attente</td></tr>';
            } else {
                pendingUsers.forEach(user => {
                    pendingTbody.innerHTML += `
                        <tr>
                            <td><strong>${user.name}</strong><br><small style="color:gray">${user.email}</small></td>
                            <td>${user.department}</td>
                            <td>${user.role}</td>
                            <td>
                                <button onclick="updateUserStatus('${user.email}', 'active')" class="btn-primary" style="padding: 5px 10px; font-size: 12px; margin-right: 5px; cursor: pointer;">
                                    <i class="fas fa-check"></i> Accepter
                                </button>
                                <button onclick="updateUserStatus('${user.email}', 'rejected')" class="btn-outline" style="padding: 5px 10px; font-size: 12px; color: #ef4444; border-color: #ef4444; cursor: pointer;">
                                    <i class="fas fa-times"></i> Refuser
                                </button>
                            </td>
                        </tr>
                    `;
                });
            }

            // 3. تعمير جدول الـ Utilisateurs Actifs
            const activeTbody = document.getElementById('admin-active-users');
            activeTbody.innerHTML = '';
            
            activeUsers.forEach(user => {
    activeTbody.innerHTML += `
        <tr>
            <td><strong>${user.name}</strong><br><small style="color:gray">${user.email}</small></td>
            <td>${user.department}</td>
            <td>${user.role}</td>
            <td><span style="color: #10b981; font-weight: 600;"><i class="fas fa-circle" style="font-size: 8px; margin-right: 5px;"></i>Actif</span></td>
            <td>
                <!-- بطونة التبديل -->
                <button onclick="editUserRole('${user.email}', '${user.role}')" class="btn-outline" style="padding: 5px 10px; font-size: 12px; color: #3b82f6; border-color: #3b82f6; cursor: pointer; margin-right: 5px;">
                    <i class="fas fa-edit"></i> Modifier
                </button>
                <!-- بطونة الفسخان -->
                <button onclick="deleteUserRecord('${user.email}')" class="btn-outline" style="padding: 5px 10px; font-size: 12px; color: #ef4444; border-color: #ef4444; cursor: pointer;">
                    <i class="fas fa-trash"></i> Supprimer
                </button>
            </td>
        </tr>
    `;
});
        }
    } catch(err) {
        console.error("Erreur lors du chargement des utilisateurs:", err);
    }
}

// Fonction باش نقبلو أو نرفضو مستعمل
async function updateUserStatus(email, newStatus) {
    // كان باش نفسخوه، نعملو Confirmation صغيرة
    if(newStatus === 'rejected' && !confirm(`Voulez-vous vraiment refuser l'accès à ${email} ?`)) {
        return;
    }

    try {
        const res = await fetch('/api/users/status', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: email, status: newStatus })
        });
        
        if(res.ok) {
            // كي تنجح العملية، نعيطو للـ loadUserManagement باش الجدول يتعملو Refresh أوتوماتيكياً
            loadUserManagement();
        }
    } catch(err) {
        console.error("Erreur:", err);
    }
}

// نعيطو للـ Fonction هذي أول ما تتحل الباج (أو كي ينزل الـ Admin على تبويبة User Management)
document.addEventListener('DOMContentLoaded', () => {
    // كان الـ Role متاعو Admin، شرجي الداتا
    if (localStorage.getItem('userRole') === 'Administrateur' || localStorage.getItem('userRole') === 'admin') {
        loadUserManagement();
    }
});

// Fonction متاع التبديل (Modification du Rôle) avec Liste Déroulante
async function editUserRole(email, currentRole) {
    // 1. نخرجو Popup SweetAlert فيها Select 
    const { value: newRole } = await Swal.fire({
        title: 'Modifier le rôle',
        html: `Sélectionnez le nouveau rôle pour <br><b>${email}</b> :`,
        input: 'select',
        inputOptions: {
            'Administrateur': 'Administrateur',
            'MLOps Engineer': 'MLOps Engineer'
        },
        inputValue: currentRole, // باش يحطلو الـ Role الحالي par défaut
        showCancelButton: true,
        confirmButtonText: '<i class="fas fa-save"></i> Enregistrer',
        cancelButtonText: 'Annuler',
        confirmButtonColor: '#ED1C24', // لون الفلسة يمشي مع الـ Ooredoo Theme
    });
    
    // 2. كان نزل Annuler ولا ما بدل شيء، نقصو العملية
    if (!newRole || newRole === currentRole) {
        return;
    }

    // 3. نبعثو الـ Rôle الجديد للـ Backend
    try {
        const res = await fetch('/api/users/edit', {
            method: 'PUT',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email: email, new_role: newRole })
        });
        
        if (res.ok) {
            // ميساج مزيان يقولو راهي تبدلت بنجاح
            Swal.fire({
                title: 'Succès!',
                text: 'Le rôle a été mis à jour avec succès.',
                icon: 'success',
                timer: 2000,
                showConfirmButton: false
            });
            // نرفرشيو الجدول باش يظهر التغيير
            loadUserManagement();
        } else {
            Swal.fire('Erreur', 'Erreur lors de la modification depuis le serveur.', 'error');
        }
    } catch(err) {
        console.error("Erreur:", err);
        Swal.fire('Erreur', 'Problème de connexion avec le serveur.', 'error');
    }
}


// Fonction متاع الفسخان (Suppression d'un utilisateur) avec SweetAlert2
async function deleteUserRecord(email) {
    // 1. عوضنا الـ confirm() بـ Popup SweetAlert2 مزيانة
    const result = await Swal.fire({
        title: 'Êtes-vous sûr ?',
        html: `Voulez-vous vraiment supprimer l'utilisateur <br><b>${email}</b> définitivement ?`,
        icon: 'warning',
        showCancelButton: true,
        confirmButtonColor: '#ED1C24', // لون Ooredoo
        cancelButtonColor: '#6c757d',
        confirmButtonText: '<i class="fas fa-trash"></i> Oui, supprimer',
        cancelButtonText: 'Annuler',
        reverseButtons: true
    });

    // 2. كان المستعمل نزل "Oui, supprimer"
    if (result.isConfirmed) {
        try {
            // 3. خلينا الـ fetch "المصححة" متاعك كيما هي بالضبط
            const res = await fetch('/api/users/delete', {
                method: 'DELETE',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ email: email }) // بعثنا الداتا كـ JSON
            });
            
            if (res.ok) {
                // ميساج نجاح مزيان في بلاصة ما يصير شي
                Swal.fire({
                    title: 'Supprimé !',
                    text: 'L\'utilisateur a été supprimé avec succès.',
                    icon: 'success',
                    timer: 2000,
                    showConfirmButton: false
                });
                loadUserManagement(); // تحديث الجدول
            } else {
                const data = await res.json();
                // عوضنا الـ alert() القديمة بـ Erreur SweetAlert
                Swal.fire('Erreur', data.detail || data.message || "Erreur lors de la suppression", 'error');
            }
        } catch(err) {
            console.error("Erreur:", err);
            // عوضنا الـ alert() متع الكونكسيون زادة
            Swal.fire('Erreur', 'Erreur de connexion au serveur', 'error');
        }
    }
}
// Model Configuration is always visible now (moved directly under the pipeline
// controls). Only the Dataset Configuration ("Advanced Configuration") panel
// below it is still toggled, closed by default.
document.addEventListener('DOMContentLoaded', () => {
    if (document.getElementById('pipeline-type')) {
        renderAdvancedConfig();
    }
});

function toggleAdvancedSettings() {
    const panel = document.getElementById('advanced-settings-panel');
    const icon = document.getElementById('adv-icon');

    if (panel.style.display === 'none') {
        panel.style.display = 'block';
        icon.classList.remove('fa-chevron-down');
        icon.classList.add('fa-chevron-up');
    } else {
        panel.style.display = 'none';
        icon.classList.remove('fa-chevron-up');
        icon.classList.add('fa-chevron-down');
    }
}