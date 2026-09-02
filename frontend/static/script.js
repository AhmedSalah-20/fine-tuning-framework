// ==========================================
// FIXED (OI-14): server-side role checks (backend/app.py's require_role())
// need to see who's calling — patched globally onto window.fetch, once,
// here, instead of editing every individual fetch() call site across this
// file (~25 of them). Any call that doesn't already send X-User-Email gets
// it added automatically from the same localStorage.userEmail login.html
// already sets; a call that sets its own X-User-Email is left alone. Public
// routes (login, signup, health) ignore the extra header harmlessly.
// ==========================================
(function () {
    const realFetch = window.fetch;
    window.fetch = function (input, init) {
        const email = localStorage.getItem("userEmail");
        if (email) {
            init = init || {};
            const headers = new Headers(init.headers || {});
            if (!headers.has("X-User-Email")) {
                headers.set("X-User-Email", email);
            }
            init.headers = headers;
        }
        return realFetch(input, init);
    };
})();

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
            { key: "fix_encoding", label: "Fix Encoding (ftfy)", type: "boolean", default: true, group: "Text Cleaning" },

            { key: "deduplicate", label: "Deduplicate (audio hash)", type: "boolean", default: true, group: "Filtering" },
            { key: "drop_empty_columns", label: "Drop Empty Columns", type: "boolean", default: false, group: "Filtering" },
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
            { key: "drop_empty_columns", label: "Drop Empty Columns", type: "boolean", default: false, group: "Filtering" },

            { key: "clean_text", label: "Clean Text (whitespace, keeps punctuation)", type: "boolean", default: true, group: "Text Cleaning" },
            { key: "fix_encoding", label: "Fix Encoding (ftfy)", type: "boolean", default: true, group: "Text Cleaning" },
        ],
        model: [
            { key: "architecture", label: "Architecture", type: "select", default: "chatterbox",
              options: [
                  { value: "chatterbox", label: "Chatterbox (MIT, proven on Kaggle)" },
                  { value: "speecht5", label: "SpeechT5 (permissive, untested — OI-34)" },
              ] },
            // FIXED (2026-08-15): was "facebook/mms-tts-ara" — MMS was fully
            // deleted from this project for a licence conflict (§10 P5.1).
            // Harmless for Chatterbox until now (its gold() branch never
            // reads model_id), but _gold_speecht5() does — a real crash
            // waiting on the first UI-driven SpeechT5 run. Kept in sync with
            // the architecture select via wireTtsArchitectureSync() below,
            // not just a static default that only matches one architecture.
            { key: "model_id", label: "Model ID", type: "text", default: "ResembleAI/chatterbox" },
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
            { key: "drop_empty_columns", label: "Drop Empty Columns", type: "boolean", default: false, group: "Quality Filtering" },
        ],
        model: [
            { key: "model_id", label: "Model ID", type: "text", default: "Qwen/Qwen2.5-7B-Instruct" },
            { key: "task", label: "Task", type: "text", default: "causal-lm" },
            { key: "trust_remote_code", label: "Trust Remote Code", type: "boolean", default: true },
            { key: "use_flash_attention_2", label: "Use Flash Attention 2", type: "boolean", default: false },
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

    // NEW (2026-08-15): "select" type — first use is PIPELINE_SCHEMA.tts.model's
    // architecture field, but written generically (field.options = [{value,label}])
    // so any future schema entry can use it — same "shared renderer, not a
    // one-off" reasoning as boolean/number/text above.
    if (field.type === 'select') {
        const opts = (field.options || []).map(o =>
            `<option value="${o.value}" ${o.value === field.default ? 'selected' : ''}>${o.label || o.value}</option>`
        ).join('');
        return `
        <div style="${widthStyle}">
            <label style="font-size: 12px; font-weight: 600; color: #64748b; display: block; margin-bottom: 4px;">${field.label}</label>
            <select id="${id}" style="padding: 8px; border: 1px solid #cbd5e1; border-radius: 4px; width: 100%; font-size: 13px; box-sizing: border-box; background: white;">
                ${opts}
            </select>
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

    if (pipelineType === 'tts') {
        wireTtsArchitectureSync();
    }
}

// NEW (2026-08-15): keeps model_id and target_sample_rate in sync with
// whichever architecture is selected. Confirmed real crash otherwise, not
// theoretical: SpeechT5's feature extractor hard-validates sampling_rate
// and raises ValueError on mismatch (16000 expected, 22050 is the shared
// pipeline default); _gold_speecht5() would also try to load whatever
// model_id was left over from Chatterbox. Not wired through renderField()/
// collectAdvancedConfig() (shared with every other pipeline) — scoped to
// this one TTS-specific need, same targeted-listener pattern
// renderLoraTrainingFields() already uses for the LoRA tab.
const TTS_ARCHITECTURE_DEFAULTS = {
    chatterbox: { model_id: "ResembleAI/chatterbox", target_sample_rate: 22050 },
    speecht5:   { model_id: "microsoft/speecht5_tts", target_sample_rate: 16000 },
};

function wireTtsArchitectureSync() {
    const archEl = document.getElementById('cfg_model_architecture');
    if (!archEl || archEl.dataset.syncWired) return;
    archEl.dataset.syncWired = 'true';
    archEl.addEventListener('change', () => {
        const defaults = TTS_ARCHITECTURE_DEFAULTS[archEl.value];
        if (!defaults) return;
        const modelIdEl = document.getElementById('cfg_model_model_id');
        const sampleRateEl = document.getElementById('cfg_dataset_target_sample_rate');
        if (modelIdEl) modelIdEl.value = defaults.model_id;
        if (sampleRateEl) sampleRateEl.value = defaults.target_sample_rate;
    });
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
            statusEl.innerHTML = "❌ " + (data.detail || data.message || "Could not load config");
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
        opt.textContent = 'No Gold runs found — run Data & Model Setup first';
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

// NOUVEAU Phase 2.1 — extrait de l'intérieur de launchTraining() tel quel
// (mêmes lectures DOM, même forme d'objet), pour que Grid Search puisse
// construire le MÊME overrides "de base" sans dupliquer cette logique.
// launchTraining() ci-dessous ne fait plus QUE l'appeler — comportement du
// lancement simple strictement inchangé, refactor pur.
function collectBaseOverrides(pipelineType) {
    const precision = document.getElementById('lora-precision').value; // 'bf16' | 'fp16' | 'fp32'
    return {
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
}

async function launchTraining(event) {
    event.preventDefault();

    const pipelineType = document.getElementById('lora-pipeline-type').value;
    const runId = document.getElementById('lora-run-id').value.trim();
    const trainingRunName = document.getElementById('training-run-name')?.value.trim() || '';  // NEW: custom training name
    const statusEl = document.getElementById('lora-status-text');

    if (!runId) {
        alert("No Gold Run ID selected — run Data & Model Setup for this pipeline type first, then reopen this tab.");
        return;
    }

    const precision = document.getElementById('lora-precision').value; // 'bf16' | 'fp16' | 'fp32'
    const overrides = collectBaseOverrides(pipelineType); // CHANGÉ: appelle le helper extrait, même résultat qu'avant

    statusEl.innerHTML = "⏳ Validating & snapshotting config...";
    statusEl.style.color = "#3b82f6";

    // Capturé ici plutôt que re-interrogé depuis startRealTrainingStream():
    // ces valeurs sont déjà réunies dans `overrides` à cet instant précis,
    // pas besoin de deviner les id des champs de collectLoraTrainingFields().
    // SEULE incertitude: `num_train_epochs` comme clé exacte retournée par
    // collectLoraTrainingFields() — pas vu cette fonction, inféré du fait que
    // TRAINING_SCHEMA rend les vrais noms de clé yaml (CLAUDE.md §6). Dégrade
    // proprement si faux: "Epoch 2" au lieu de planter sur "Epoch 2 / undefined".
    currentRunMeta = {
        run_id: runId,
        model_id: overrides.model.model_id,
        environment: document.getElementById('lora-environment').value,
        precision,
        lora_r: overrides.peft.lora_r,
        lora_alpha: overrides.peft.lora_alpha,
        use_4bit: overrides.peft.use_4bit,
        num_train_epochs: overrides.training.num_train_epochs,
        gpu_device: null,   // rempli plus tard par le 1er event `gpu`, pas connu avant l'entraînement
    };

    try {
        const res = await fetch(`/api/training/start/${pipelineType}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                run_id: runId,
                training_run_name: trainingRunName,  // NEW: custom name
                environment: document.getElementById('lora-environment').value,
                preset: loraSelectedPreset,
                overrides,
            }),
        });
        const data = await res.json();

        if (data.status === "success") {
            statusEl.innerHTML = `✅ Config validated & snapshotted → <code>${data.snapshot_path}</code>`;
            statusEl.style.color = "#16a34a";
            // Phase 3, Step 5: real stream instead of the setInterval mock.
            switchTab('training');
            startRealTrainingStream(pipelineType);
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
// PHASE 2.1 — GRID SEARCH (frontend)
// ==========================================
// Panneau ADDITIF, pas un retrofit des champs existants. #lora-rank et le
// champ Learning Rate rendu par TRAINING_SCHEMA (id cfg_training_learning_rate,
// confirmé dans collectLoraTrainingFields() ci-dessus) restent le lancement
// simple normal, inchangés. Les 2 nouveaux champs ci-dessous sont des AXES DE
// SWEEP OPTIONNELS superposés par-dessus — vide = pas de sweep sur cet axe,
// la valeur du champ simple au-dessus fait foi (ConfigManager.apply_*() ne
// fait que COMBLER les clés absentes, jamais écraser une clé présente — même
// logique déjà en place pour presets/environment, §6.1).

let gridSearchPollHandle = null;
let gridSearchLastSeenCellId = null;

function parseGridValues(rawText, isFloat) {
    if (!rawText || !rawText.trim()) return null; // null = "pas de sweep, utilise la valeur unique"
    return rawText.split(',')
        .map(s => s.trim())
        .filter(Boolean)
        .map(s => isFloat ? parseFloat(s) : parseInt(s, 10))
        .filter(v => !isNaN(v));
}

// Construit UNIQUEMENT les axes explicitement remplis — le backend
// (expand_grid) traite un axe absent comme "garde la valeur de base_overrides",
// donc pas besoin d'envoyer un axe à une seule valeur ici.
function collectGridAxes() {
    const axes = {};
    const rValues = parseGridValues(document.getElementById('grid-values-lora_r').value, false);
    if (rValues && rValues.length) axes['peft.lora_r'] = rValues;
    const lrValues = parseGridValues(document.getElementById('grid-values-learning_rate').value, true);
    if (lrValues && lrValues.length) axes['training.learning_rate'] = lrValues;
    // OI-16: two more real axes -- expand_grid() (backend) already supported
    // any number of axes; the UI was the only thing hardcoded to exactly 2.
    const alphaValues = parseGridValues(document.getElementById('grid-values-lora_alpha').value, false);
    if (alphaValues && alphaValues.length) axes['peft.lora_alpha'] = alphaValues;
    const dropoutValues = parseGridValues(document.getElementById('grid-values-lora_dropout').value, true);
    if (dropoutValues && dropoutValues.length) axes['peft.lora_dropout'] = dropoutValues;
    return axes;
}

// Aperçu CÔTÉ FRONTEND uniquement, pour un compteur réactif dans l'UI — ce
// N'EST PAS le calcul qui compte: le backend recalcule le produit cartésien
// lui-même dans expand_grid() et c'est CE résultat qui est réellement lancé.
function previewGridComboCount() {
    const axes = collectGridAxes();
    const counts = Object.values(axes).map(v => v.length);
    return counts.length ? counts.reduce((a, b) => a * b, 1) : 1;
}

function onGridSearchToggle() {
    const enabled = document.getElementById('grid-search-enabled').checked;
    document.getElementById('grid-search-fields').style.opacity = enabled ? '1' : '0.5';
    document.querySelectorAll('#grid-search-fields input').forEach(el => { el.disabled = !enabled; });
    document.getElementById('single-launch-btn').style.display = enabled ? 'none' : 'inline-flex';
    document.getElementById('grid-search-launch-btn').style.display = enabled ? 'inline-flex' : 'none';
    // Hide Optuna card when Grid Search is enabled
    const optunaCard = document.getElementById('optuna-card');
    if (optunaCard) optunaCard.style.display = 'none';
    updateGridSearchSummary();
}

// ==========================================
// OPTUNA OPTIMIZATION (Phase 6, 2026-08-08)
// ==========================================

let optunaPollHandle = null;
let optunaLastSeenCellId = null;

function onOptunaToggle() {
    // Switch the active sweep mode between Grid Search and Optuna.
    // Only one can be shown at a time — they share the single-runner
    // constraint enforced by the backend.
    const enabled = document.getElementById('optuna-enabled') &&
                    document.getElementById('optuna-enabled').checked;

    // If grid-search-enabled exists, uncheck it when Optuna is enabled
    const gsToggle = document.getElementById('grid-search-enabled');
    if (enabled && gsToggle) {
        gsToggle.checked = false;
        onGridSearchToggle();
    }

    const optunaCard = document.getElementById('optuna-card');
    if (optunaCard) optunaCard.style.display = enabled ? 'block' : 'none';

    // Show/hide the appropriate launch buttons
    const singleBtn = document.getElementById('single-launch-btn');
    if (singleBtn) singleBtn.style.display = enabled ? 'none' : 'inline-flex';
    const optunaBtn = document.getElementById('optuna-launch-btn');
    if (optunaBtn) optunaBtn.style.display = enabled ? 'inline-flex' : 'none';
}

async function launchOptuna(event) {
    event.preventDefault();

    const pipelineType = document.getElementById('lora-pipeline-type').value;
    const runId = document.getElementById('lora-run-id').value.trim();
    const trainingRunName = document.getElementById('training-run-name')?.value.trim() || '';  // NEW
    const statusEl = document.getElementById('lora-status-text');

    if (!runId) {
        alert("No Gold Run ID selected — run Data & Model Setup first.");
        return;
    }

    const nTrials = parseInt(document.getElementById('optuna-n-trials')?.value || '10', 10);
    const metric = document.getElementById('optuna-metric')?.value || 'eval_loss';

    if (nTrials < 2 || nTrials > 60) {
        alert("n_trials must be between 2 and 60.");
        return;
    }

    if (!confirm(`Launch Optuna optimization — ${nTrials} trials, optimizing ${metric}?\n\nEach trial is a full training run. This will take ${nTrials} × the time of one run.`)) {
        return;
    }

    const baseOverrides = collectBaseOverrides(pipelineType);
    statusEl.innerHTML = `⏳ Launching Optuna sweep (${nTrials} trials)...`;
    statusEl.style.color = "#7C3AED";

    try {
        const res = await fetch(`/api/training/optuna/start/${pipelineType}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                run_id: runId,
                training_run_name: trainingRunName,  // NEW
                base_overrides: baseOverrides,
                n_trials: nTrials,
                metric: metric,
                direction: metric === 'eval_wer' || metric === 'eval_loss' ? 'minimize' : 'minimize',
            }),
        });
        const data = await res.json();

        if (res.status === 202) {
            statusEl.innerHTML = `🔬 Optuna running — <strong>${nTrials}</strong> trials, metric: <strong>${metric}</strong>`;
            statusEl.style.color = "#7C3AED";

            optunaLastSeenCellId = null;
            startRealTrainingStream(pipelineType);  // reuse the existing SSE connection
            startOptunaPollling(pipelineType, nTrials);
        } else {
            statusEl.innerHTML = `❌ ${data.detail || data.message || 'Failed to start Optuna.'}`;
            statusEl.style.color = "#dc2626";
        }
    } catch (err) {
        statusEl.innerHTML = `❌ Connection error: ${err.message}`;
        statusEl.style.color = "#dc2626";
    }
}

function startOptunaPollling(pipelineType, totalTrials) {
    if (optunaPollHandle) clearInterval(optunaPollHandle);

    optunaPollHandle = setInterval(async () => {
        try {
            const res = await fetch(`/api/training/optuna/status/${pipelineType}`);
            const data = await res.json();

            const progressEl = document.getElementById('optuna-progress');
            const bestEl = document.getElementById('optuna-best');

            if (!data.active) {
                clearInterval(optunaPollHandle);
                optunaPollHandle = null;
                const statusEl = document.getElementById('lora-status-text');
                if (statusEl) {
                    if (data.crashed) {
                        // CHANGED (2026-08-10): was previously indistinguishable
                        // from success — a dead thread from a real crash and a
                        // genuinely finished sweep both showed "complete" before
                        // this check existed.
                        statusEl.innerHTML = `❌ Optuna crashed: ${data.error || 'unknown error'}`;
                        statusEl.style.color = "#dc2626";
                    } else {
                        const best = data.best_value;
                        statusEl.innerHTML = best != null
                            ? `✅ Optuna complete — best value: <strong>${best.toFixed(4)}</strong>`
                            : `⚠️ Optuna finished with no successful trials.`;
                        statusEl.style.color = best != null ? "#16a34a" : "#dc2626";
                    }
                }
                if (progressEl) {
                    progressEl.textContent = data.crashed
                        ? `Stopped early — ${(data.results || []).length}/${totalTrials} trials actually completed.`
                        : `${(data.results || []).length}/${totalTrials} trials done.`;
                }
                return;
            }

            // Update progress display
            const done = data.completed_trials || 0;
            if (progressEl) {
                progressEl.innerHTML = `Trial <strong>${done + 1}</strong> / ${totalTrials} running...`;
            }
            if (bestEl && data.best_value != null) {
                bestEl.innerHTML = `Best so far: <strong>${data.best_value.toFixed(4)}</strong>`;
            }

            // Reconnect SSE stream when trial changes, exactly like Grid Search polling
            const currentCellId = data.current_training_run_id;
            if (currentCellId && currentCellId !== optunaLastSeenCellId) {
                optunaLastSeenCellId = currentCellId;
                if (optunaLastSeenCellId !== null) {
                    startRealTrainingStream(pipelineType);
                }
            }
        } catch { /* polling errors are transient */ }
    }, 3000);
}

async function stopOptuna(pipelineType) {
    const res = await fetch(`/api/training/optuna/stop/${pipelineType}`, { method: 'POST' });
    const data = await res.json();
    const statusEl = document.getElementById('lora-status-text');
    if (statusEl) {
        statusEl.innerHTML = `⏹ ${data.detail || data.message || 'Optuna stopped.'}`;
        statusEl.style.color = "#6b7280";
    }
}

function updateGridSearchSummary() {
    const enabled = document.getElementById('grid-search-enabled').checked;
    const summaryEl = document.getElementById('grid-search-summary');
    if (!enabled) { summaryEl.textContent = ''; return; }
    const count = previewGridComboCount();
    summaryEl.innerHTML = count > 1
        ? `<strong>${count}</strong> run(s) queued — sequential, one at a time.`
        : `Fill in at least one axis with 2+ comma-separated values to sweep — currently just 1 run.`;
}

async function launchGridSearch(event) {
    event.preventDefault();

    const pipelineType = document.getElementById('lora-pipeline-type').value;
    const runId = document.getElementById('lora-run-id').value.trim();
    const trainingRunName = document.getElementById('training-run-name')?.value.trim() || '';  // NEW
    const statusEl = document.getElementById('lora-status-text');

    if (!runId) {
        alert("No Gold Run ID selected — run Data & Model Setup for this pipeline type first, then reopen this tab.");
        return;
    }

    const gridAxes = collectGridAxes();
    const previewCount = previewGridComboCount();
    if (previewCount < 2) {
        alert("Grid Search needs at least 2 combinations — give at least one axis 2+ comma-separated values, or use the normal Launch Training button for a single run.");
        return;
    }
    if (previewCount > 20 && !confirm(`${previewCount} runs queued — sequential on the GTX 1050, this could take a while. Continue?`)) {
        return;
    }

    const baseOverrides = collectBaseOverrides(pipelineType);

    statusEl.innerHTML = `⏳ Queuing grid search (${previewCount} combination(s))...`;
    statusEl.style.color = "#3b82f6";

    try {
        const res = await fetch(`/api/training/grid-search/start/${pipelineType}`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                run_id: runId,
                training_run_name: trainingRunName,  // NEW
                environment: document.getElementById('lora-environment').value,
                preset: loraSelectedPreset,
                base_overrides: baseOverrides,
                grid_axes: gridAxes,
            }),
        });
        const data = await res.json();

        if (data.status === "success") {
            statusEl.innerHTML = `✅ Grid search queued — <code>${data.sweep_id}</code>, ${data.total} run(s)`;
            statusEl.style.color = "#16a34a";
            switchTab('training');
            gridSearchLastSeenCellId = null;
            startRealTrainingStream(pipelineType); // cellule 1 — même chemin qu'un lancement simple
            startGridSearchPolling(pipelineType);
        } else {
            statusEl.innerHTML = "❌ " + data.message;
            statusEl.style.color = "#dc2626";
        }
    } catch (err) {
        statusEl.innerHTML = "❌ Connection failed: " + err.message;
        statusEl.style.color = "#dc2626";
    }
}

// ⚠️ Je n'ai pas vu le corps de startRealTrainingStream() dans cette session
// — seulement ses appels. Je ne sais donc pas avec certitude si elle ferme
// déjà une connexion EventSource précédente avant d'en ouvrir une nouvelle.
// Design volontairement robuste aux deux cas: si elle le fait déjà, cet appel
// répété à chaque changement de cellule est juste redondant, jamais un bug.
// Si elle ne le fait PAS, c'est une propriété préexistante de cette fonction
// (pas quelque chose que ce patch introduit) — à vérifier/renforcer une fois
// script.js relu en entier pour cette fonction précise.
function startGridSearchPolling(pipelineType) {
    if (gridSearchPollHandle) clearInterval(gridSearchPollHandle);

    gridSearchPollHandle = setInterval(async () => {
        try {
            const res = await fetch(`/api/training/grid-search/status/${pipelineType}`);
            const data = await res.json();
            if (!data.active) {
                clearInterval(gridSearchPollHandle);
                gridSearchPollHandle = null;
                return;
            }

            // Nouvelle cellule détectée depuis le dernier poll -> reconnecter
            // le flux SSE pour suivre CETTE cellule en direct.
            //
            // BUG CORRIGÉ: la toute PREMIÈRE observation ne doit JAMAIS
            // reconnecter. launchGridSearch() a déjà ouvert le stream pour la
            // cellule 1 directement, quelques lignes plus haut — avant ce
            // correctif, gridSearchLastSeenCellId valait encore `null` au 1er
            // poll (~3s après le lancement), donc l'id de la cellule 1 semblait
            // "nouveau" et déclenchait un reconnect (close+reopen) d'une
            // connexion qui venait TOUT JUSTE de s'ouvrir — bien avant le
            // premier vrai step (26s+ dans un run STT typique). Le close
            // client-side ne tue pas instantanément le générateur SSE
            // server-side (is_disconnected() n'est vérifié qu'une fois par
            // itération de boucle), donc pendant cette fenêtre les deux
            // générateurs pouvaient se disputer runner.queue.get_nowait() sur
            // la MÊME queue — exactement le risque déjà documenté en §8
            // ("SSE live tail is single-reader... deux lecteurs se partagent
            // les frames"), sauf que cette fois provoqué par CE code, pas par
            // un 2e onglet navigateur. Résultat observé: stream mort, "Stream
            // connection interrupted — retrying...", plus aucune frame après,
            // alors que l'entraînement continuait normalement côté serveur.
            //
            // Fix: la 1ère observation ENREGISTRE seulement — aucun appel à
            // startRealTrainingStream(). Seul un changement RÉEL d'id (une
            // vraie transition de cellule) reconnecte désormais.
            if (data.current_training_run_id) {
                if (gridSearchLastSeenCellId === null) {
                    gridSearchLastSeenCellId = data.current_training_run_id;
                } else if (data.current_training_run_id !== gridSearchLastSeenCellId) {
                    gridSearchLastSeenCellId = data.current_training_run_id;
                    startRealTrainingStream(pipelineType);
                }
            }

            const terminal = ['completed', 'stopped', 'error'].includes(data.status);
            if (terminal) {
                clearInterval(gridSearchPollHandle);
                gridSearchPollHandle = null;
                const statusEl = document.getElementById('lora-status-text');
                if (statusEl) {
                    statusEl.innerHTML = `Grid search ${data.status} — ${data.completed}/${data.total} run(s) finished.`;
                }
            }
        } catch (err) {
            // Un poll raté isolé ne doit pas arrêter le suivi — la prochaine
            // itération réessaiera dans 3s. Mêmes principes de robustesse
            // réseau que le stream SSE existant (§10 P3 bug C).
        }
    }, 3000);
}

async function stopGridSearch() {
    const pipelineType = document.getElementById('lora-pipeline-type').value;
    try {
        const res = await fetch(`/api/training/grid-search/stop/${pipelineType}`, { method: "POST" });
        const data = await res.json();
        const statusEl = document.getElementById('lora-status-text');
        if (statusEl) {
            statusEl.innerHTML = data.status === "success" ? "⏳ " + data.message : "❌ " + data.message;
        }
    } catch (err) {
        alert("Connection failed: " + err.message);
    }
}
// ==========================================
// 1. GESTION DES ONGLETS (NAVIGATION)
// ==========================================
const pageTitles = {
    'overview': '<i class="fas fa-chart-pie"></i> Executive Overview',
    'pipeline': '<i class="fas fa-database"></i> Data & Model Setup',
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
    // for the Data & Model Setup tab's pipeline-type dropdown, just fired on tab-open
    // instead, since config.html has no dropdown wired at page-load time.
    if (tabId === 'config') {
        initLoraTab();
    }

    // NEW (Phase 4): hydrate Benchmarking every time it's opened, same
    // trigger pattern as the config tab above.
    if (tabId === 'benchmarking') {
        initBenchmarkingTab();
    }

    // NEW (§5.6, 2026-08-XX): wire up the chatbot's buttons the first time
    // this tab opens. Not fetching server data like config/benchmarking do —
    // just attaching event listeners — but initChatbotTab() guards against
    // double-binding, so it's safe to call every time this tab is opened,
    // same as the two above.
    if (tabId === 'chatbot') {
        initChatbotTab();
    }
    if (tabId === 'overview') {
       initOverviewTab();
    }

    // NEW (Inference Test, per l'encadrant): hydrate the run list every time
    // this tab opens, same trigger pattern as config/benchmarking above.
    if (tabId === 'inference-test') {
        initInferenceTestTab();
    }

    // NEW (Evaluation, per l'encadrant): initialize evaluation tab
    if (tabId === 'evaluation') {
        // Tab opens blank - user selects model type and run
        document.getElementById('eval-results-container').style.display = 'none';
        document.getElementById('eval-error').style.display = 'none';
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
        'pipeline': '<i class="fas fa-database"></i> Data & Model Setup',
        'config': '<i class="fas fa-cog"></i> LoRA & Quantization',
        'training': '<i class="fas fa-rocket"></i> Active Training',
        'chatbot': '<i class="fas fa-comment-dots"></i> Voice Chatbot',
        'benchmarking': '<i class="fas fa-balance-scale"></i> Benchmarking',
        'user-management': '<i class="fas fa-users-cog"></i> User Management',
        'inference-test': '<i class="fas fa-vial"></i> Inference Test',
        'evaluation': '<i class="fas fa-chart-line"></i> Evaluation'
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
    else if (source === 'kaggle') input.placeholder = "ex: owner/dataset-slug (or owner/dataset-slug/subfolder)";
}

// ==========================================
// 2. SIMULATION DE L'ENTRAÎNEMENT (COURBES CHART.JS)
// ==========================================
let lossChart, valChart;

// Initialiser les graphiques Chart.js
function initCharts() {
    const ctxLoss = document.getElementById('lossChart').getContext('2d');
    const ctxVal = document.getElementById('valChart').getContext('2d');

    // Chart de la Loss d'entraînement
    // FIXED: les tableaux labels/data étaient des données MOCK en dur (restes
    // du simulateur) — ratés lors du passage "zéro donnée statique". Vides
    // maintenant: startRealTrainingStream() les remplit avec du vrai.
    lossChart = new Chart(ctxLoss, {
        type: 'line',
        data: {
            labels: [],
            datasets: [{
                label: 'Training Loss',
                data: [],
                borderColor: '#ED1C24',
                borderWidth: 2,
                pointRadius: 3,   // FIXED: était 0 -> un run court (6 points) restait invisible
                tension: 0.4
            }]
        },
        options: {
            responsive: true,
            // FIXED: maintainAspectRatio:false + conteneur sans hauteur = canvas
            // qui s'étire à l'infini (les cards géantes dans l'UI). aspectRatio
            // borne la hauteur sans toucher au CSS.
            maintainAspectRatio: true,
            aspectRatio: 2,
            plugins: { legend: { display: false } },
            scales: {
                // FIXED: y était figé min:1.2 max:3.6 (échelle du mock). Tes
                // vraies loss (1.25-1.67) s'écrasaient tout en bas. Auto-scale.
                y: { grid: { color: '#E2E8F0' } },
                x: { grid: { display: false }, title: { display: true, text: 'step' } }
            }
        }
    });

    // Chart de la validation
    valChart = new Chart(ctxVal, {
        type: 'line',
        data: {
            labels: [],
            datasets: [
                {
                    label: 'Val Loss',
                    data: [],
                    borderColor: '#3B82F6',
                    borderWidth: 2,
                    pointRadius: 3,
                    tension: 0.4,
                    yAxisID: 'y'
                },
                {
                    label: 'Learning Rate',
                    data: [],
                    borderColor: '#8B5CF6',
                    borderWidth: 2,
                    borderDash: [5, 5],
                    pointRadius: 3,
                    // FIXED: le LR (~1e-5) et l'eval_loss (~1.3) partageaient le
                    // MÊME axe -> le LR était une ligne plate collée à zéro,
                    // illisible. Axe secondaire à droite, avec sa propre échelle.
                    yAxisID: 'y1'
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: true,
            aspectRatio: 2,
            plugins: { legend: { display: true, labels: { boxWidth: 12, font: { size: 10 } } } },
            scales: {
                y: { position: 'left', grid: { color: '#E2E8F0' },
                     title: { display: true, text: 'eval_loss' } },
                y1: { position: 'right', grid: { drawOnChartArea: false },
                      title: { display: true, text: 'learning rate' } },
                x: { grid: { display: false }, title: { display: true, text: 'step' } }
            }
        }
    });
}

// ==========================================
// 2bis. PHASE 3 STEP 5 — VRAI STREAM
// ==========================================
let trainingEventSource = null;
let activeStreamModelType = null;
let lastKnownLR = null;   // rafraîchi à chaque `log`, échantillonné dans valChart à chaque `eval`
let firstStepSeen = false;   // conditionne la transition de phase loading -> training
let bestWer = null;          // meilleur (= plus bas) WER vu sur ce run — miroir de
                             // metric_for_best_model="wer" / greater_is_better=False
let currentRunMeta = {   // capturé au moment du lancement (launchTraining) + complété par le 1er event `gpu`
    run_id: null, model_id: null, environment: null, precision: null,
    lora_r: null, lora_alpha: null, use_4bit: null, num_train_epochs: null, gpu_device: null,
};
let streamConnectTime = null;   // Date.now() au lancement du stream -> alimente le timer ELAPSED
let trainStartTime = null;      // Date.now() au 1er `log` (pas au 1er event) -> alimente STEPS/SEC, exclut le temps de download
let elapsedTimerHandle = null;  // setInterval handle

function startRealTrainingStream(modelType) {
    if (trainingEventSource) {
        trainingEventSource.close();
    }
    activeStreamModelType = modelType;
    lastKnownLR = null;
    firstStepSeen = false;
    bestWer = null;
    trainStartTime = null;
    setTrainingPhase('Connecting to training stream...');

    hydrateRunHeader();
    startElapsedTimer();

    // Repart de zéro à chaque nouveau run — sinon un ancien step/loss/pct
    // resterait affiché avant que la première vraie frame n'arrive.
    document.getElementById('current-step').innerText = '0';
    document.getElementById('max-steps-text').innerText = '—';
    document.getElementById('epoch-text').innerText = '—';
    document.getElementById('current-loss').innerText = '—';
    document.getElementById('chart-loss-badge').innerText = '—';
    document.getElementById('steps-per-sec-text').innerText = '—';
    document.getElementById('eta-text').innerText = '—';
    document.getElementById('prog-pct').innerText = '0%';
    document.getElementById('main-prog-bar').style.width = '0%';
    const valLossBadge = document.getElementById('val-loss-badge');
    if (valLossBadge) valLossBadge.innerText = 'val_loss —';
    const werBadgeReset = document.getElementById('wer-badge');
    if (werBadgeReset) {
        werBadgeReset.innerText = 'WER —';
        werBadgeReset.title = '';
        // Re-caché: il ne réapparaît que si ce run remonte vraiment un WER.
        werBadgeReset.style.display = 'none';
    }

    // Charts à vide pour les vraies données — pas la fausse courbe pré-remplie
    // du mock. Même pattern destroy()+initCharts() que startTrainingSim().
    if (lossChart) lossChart.destroy();
    if (valChart) valChart.destroy();
    initCharts();
    lossChart.data.labels = [];
    lossChart.data.datasets[0].data = [];
    valChart.data.labels = [];
    valChart.data.datasets[0].data = [];
    valChart.data.datasets[1].data = [];
    lossChart.update();
    valChart.update();

    const consoleBox = document.getElementById('term-console');
    if (consoleBox) consoleBox.innerHTML = '';
    resetStopButton();

    // FIXED (OI-14): EventSource can't set custom headers at all, so the
    // backend's require_mlops() check for this route falls back to a
    // ?user_email= query param instead of X-User-Email for this one call.
    const authedEmail = encodeURIComponent(localStorage.getItem("userEmail") || "");
    trainingEventSource = new EventSource(`/api/training/stream/${modelType}?user_email=${authedEmail}`);

    // 'open' = la connexion HTTP est établie (avant même la première frame de
    // données) — c'est le signal le plus rapide possible pour "on est connecté".
    // Garde contre firstStepSeen: 'open' refire aussi sur une RECONNEXION
    // automatique d'EventSource après une coupure réseau EN PLEIN milieu d'un
    // training déjà avancé — sans cette garde, le texte reviendrait à
    // "Downloading..." alors que l'entraînement tourne depuis 10 minutes.
    trainingEventSource.addEventListener('open', () => {
        if (!firstStepSeen) {
            setTrainingPhase('Downloading model weights & initializing...');
        }
    });

    // CORRECTIF: le serveur envoie la frame ENTIÈRE ({seq,event,ts,run_id,
    // model_type,data:{...}}), pas seulement son .data — _sse_frame() sérialise
    // tout le frame pour pouvoir en extraire seq pour le id: SSE. Sans le
    // ".data" ici, chaque handler recevait l'enveloppe au lieu du payload et
    // AUCUN champ (data.step, data.loss, data.status, data.cuda...) n'a jamais
    // matché — c'est la cause du "frozen UI", indépendante des 3 pistes
    // évoquées avant (download en cours / JS caché / éléments jamais câblés).
    trainingEventSource.addEventListener('log', (e) => onTrainingLog(JSON.parse(e.data).data));
    trainingEventSource.addEventListener('eval', (e) => onTrainingEval(JSON.parse(e.data).data));
    trainingEventSource.addEventListener('status', (e) => onTrainingStatus(JSON.parse(e.data).data));
    trainingEventSource.addEventListener('gpu', (e) => onTrainingGpu(JSON.parse(e.data).data));
    trainingEventSource.addEventListener('end', (e) => onTrainingEnd(JSON.parse(e.data).data));
    // FIXED: 'train_end' était câblé sur onTrainingEnd — deux bugs d'un coup.
    // (1) son payload (TrainingProgressCallback.on_train_end) n'a PAS de champ
    //     `status` -> `Training ${data.status}.` affichait "Training undefined."
    // (2) il n'est PAS terminal: la boucle HF est finie, mais _save_adapter(),
    //     _write_result_file() et le statut final arrivent APRÈS. En fermant
    //     l'EventSource ici, on ratait status:saving, l'event `saved`, le
    //     statut final ET le vrai `end` (celui qui porte status + duration_s).
    // Seul `end`, poussé dans le finally de _run(), est terminal.
    trainingEventSource.addEventListener('train_end', (e) => {
        const d = JSON.parse(e.data).data;
        const best = d.best_metric != null ? ` · best_metric=${d.best_metric}` : '';
        logToConsole(`[TRAIN_END] boucle terminée au step ${d.step}${best}`);
        setTrainingPhase('Training loop finished — saving adapter...');
    });

    // IMPORTANT: 'error' est un nom réservé du navigateur (coupure de connexion
    // EventSource native) ET le nom qu'on a choisi pour la vraie frame serveur
    // `event: error`. Les deux arrivent sous le MÊME listener ici. On les
    // distingue par e.data: une vraie frame serveur est un MessageEvent (a
    // .data), une coupure réseau est un Event brut (.data === undefined).
    // Sans cette distinction, JSON.parse(undefined) plante le handler pile
    // au moment où EventSource essaie de se reconnecter tout seul.
    trainingEventSource.addEventListener('error', (e) => {
        if (e.data) {
            onTrainingError(JSON.parse(e.data).data);
        } else {
            logToConsole('Stream connection interrupted — retrying...');
        }
    });

    // Pas demandés explicitement mais poussés par TrainingRunner — affichés
    // dans la console pour ne rien perdre silencieusement.
    ['start', 'dataset', 'saved', 'warning', 'stop_requested', 'stopping'].forEach((evt) => {
        trainingEventSource.addEventListener(evt, (e) => {
            const data = JSON.parse(e.data).data;
            logToConsole(`[${evt.toUpperCase()}] ${data.message || JSON.stringify(data)}`);
            if (evt === 'stop_requested' || evt === 'stopping') {
                setStopButtonState('stopping');
            }
        });
    });
}

function onTrainingLog(data) {
    if (!firstStepSeen) {
        firstStepSeen = true;
        trainStartTime = Date.now();   // démarre APRÈS le download — steps/sec ne compte que le vrai temps d'entraînement
        setTrainingPhase('Training in progress...');
    }

    if (typeof data.step === 'number') {
        document.getElementById('current-step').innerText = data.step;
    }
    if (typeof data.max_steps === 'number' && data.max_steps > 0) {
        document.getElementById('max-steps-text').innerText = data.max_steps;
    }
    if (typeof data.epoch === 'number') {
        const epochNum = Math.floor(data.epoch) + 1;
        const total = currentRunMeta.num_train_epochs;
        // Dégrade proprement si num_train_epochs est absent/faux plutôt que
        // d'afficher "Epoch 2 / undefined" (voir la note sur cette clé plus haut).
        document.getElementById('epoch-text').innerText = `Epoch ${epochNum}${total ? ' / ' + total : ''}`;
    }
    if (typeof data.loss === 'number') {
        document.getElementById('current-loss').innerText = data.loss.toFixed(4);
        document.getElementById('chart-loss-badge').innerText = data.loss.toFixed(4);
        lossChart.data.labels.push(data.step);
        lossChart.data.datasets[0].data.push(data.loss);
        lossChart.update('none');   // 'none' = pas d'animation à chaque point, plus fluide en live
    }
    if (typeof data.learning_rate === 'number') {
        lastKnownLR = data.learning_rate;
    }
    if (data.pct !== null && data.pct !== undefined) {
        document.getElementById('prog-pct').innerText = data.pct + '%';
        document.getElementById('main-prog-bar').style.width = data.pct + '%';
    }

    updateStepsAndEta(data);

    const parts = [`STEP ${data.step}`];
    if (typeof data.loss === 'number') parts.push(`loss=${data.loss.toFixed(4)}`);
    if (typeof data.learning_rate === 'number') parts.push(`lr=${data.learning_rate.toExponential(2)}`);
    logToConsole(`[${parts.join(' | ')}]`, true);
}

function onTrainingEval(data) {
    // eval_loss alimente valChart's dataset 0 ("Val Loss"); on échantillonne
    // le dernier learning_rate connu (venu des events `log`) dans le dataset 1
    // ("Learning Rate") au même point x — log et eval n'arrivent pas au même
    // pas (logging_steps != eval_steps), donc pas de labels partagés possible
    // entre lossChart et valChart ici, chacun garde son propre axe.
    if (typeof data.eval_loss === 'number') {
        valChart.data.labels.push(data.step);
        valChart.data.datasets[0].data.push(data.eval_loss);
        valChart.data.datasets[1].data.push(lastKnownLR ?? 0);
        valChart.update('none');
    }

    // --- Badges "Validation Metrics" ---
    if (typeof data.eval_loss === 'number') {
        const lossBadge = document.getElementById('val-loss-badge');
        if (lossBadge) lossBadge.innerText = `val_loss ${data.eval_loss.toFixed(4)}`;
    }

    // WER: affiché SEULEMENT quand la métrique est réellement dans le payload,
    // pas selon le pipeline type. Data-driven exprès — un run LLM n'affichera
    // jamais un badge WER vide, et si un jour TTS remonte un WER il apparaîtra
    // tout seul sans toucher à ce code.
    if (typeof data.eval_wer === 'number') {
        if (bestWer === null || data.eval_wer < bestWer) {
            bestWer = data.eval_wer;
        }
        const werBadge = document.getElementById('wer-badge');
        if (werBadge) {
            werBadge.style.display = '';
            // WER est un RATIO (evaluate.load("wer") ne renvoie pas de %).
            // Convention ASR: on l'affiche en pourcentage. Peut légitimement
            // dépasser 100% — les insertions ne sont pas bornées (ton run à
            // 1.4902 = 149.02%, normal pour un modèle quasi pas entraîné).
            werBadge.innerText = `WER ${(data.eval_wer * 100).toFixed(2)}%`;
            werBadge.title = `WER ${data.eval_wer.toFixed(4)} · meilleur jusqu'ici: ${(bestWer * 100).toFixed(2)}%`;
        }
    }

    const parts = [`EVAL step=${data.step}`];
    if (typeof data.eval_loss === 'number') parts.push(`eval_loss=${data.eval_loss.toFixed(4)}`);
    if (typeof data.eval_wer === 'number') {
        parts.push(`wer=${data.eval_wer.toFixed(4)} (${(data.eval_wer * 100).toFixed(2)}%)`);
    }
    if (typeof data.eval_cer === 'number') {
        // Le backend forwarde déjà eval_cer (on_evaluate); STTTrainer.compute_metrics()
        // ne renvoie que "wer" aujourd'hui, donc ça ne se déclenche pas encore —
        // mais si tu ajoutes CER aux métriques, il s'affichera sans autre changement.
        parts.push(`cer=${data.eval_cer.toFixed(4)} (${(data.eval_cer * 100).toFixed(2)}%)`);
    }
    logToConsole(`[${parts.join(' | ')}]`, true);
}

function onTrainingStatus(data) {
    logToConsole(`[STATUS] ${data.status}${data.error ? ' — ' + data.error : ''}`);
    if (data.status === 'loading_model' && !firstStepSeen) {
        setTrainingPhase('Downloading model weights & initializing...');
    } else if (data.status === 'saving') {
        setTrainingPhase('Saving model checkpoint...');
    }
    const dot = document.querySelector('#page-training .status-dot');
    if (dot) {
        dot.classList.toggle('pulsing', !['completed', 'stopped', 'error'].includes(data.status));
    }
}

function onTrainingGpu(data) {
    if (data.cuda) {
        if (!currentRunMeta.gpu_device) {
            currentRunMeta.gpu_device = data.device;   // 1ère fois qu'on connaît le VRAI GPU détecté (torch.cuda.get_device_name)
            hydrateRunHeader();                         // rafraîchit la ligne modèle/config avec le nom réel, plus "Local"/"Kaggle" générique
        }
        logToConsole(`[GPU] ${data.label}: ${data.allocated_mb} MB used / ${data.total_mb} MB total (${data.device})`);
    }
}

function onTrainingError(data) {
    stopElapsedTimer();
    logToConsole(`ERROR: ${data.error}`);
    // Le backend envoyait déjà `data.traceback` depuis le Step 1 — jamais
    // affiché nulle part jusqu'ici. Découpé ligne par ligne pour que la stack
    // trace reste lisible dans la console au lieu d'un seul bloc collé.
    if (data.traceback) {
        data.traceback.split('\n').forEach((line) => {
            if (line.trim()) logToConsole(line);
        });
    }
    setTrainingPhase('Training failed — see console below');
    // 'ended', pas 'idle': le thread est mort, cliquer Stop ferait un 409.
    setStopButtonState('ended');
    const dot = document.querySelector('#page-training .status-dot');
    if (dot) dot.classList.remove('pulsing');
}

function onTrainingEnd(data) {
    stopElapsedTimer();
    logToConsole(`Finished — status=${data.status}${data.duration_s ? ' (' + Math.round(data.duration_s) + 's)' : ''}`);
    setTrainingPhase(data.status === 'completed' ? 'Training complete.' : `Training ${data.status}.`);
    // Ferme explicitement — sinon EventSource considère toute fermeture
    // (même propre, côté serveur) comme une coupure et tente de se
    // reconnecter tout seul après ~3s, en boucle, contre un run déjà fini.
    if (trainingEventSource) {
        trainingEventSource.close();
        trainingEventSource = null;
    }
    // Même raisonnement que onTrainingError: complété OU stoppé, le thread
    // n'existe plus — 'idle' rendait le bouton cliquable pour rien (même 409).
    setStopButtonState('ended');
    const dot = document.querySelector('#page-training .status-dot');
    if (dot) dot.classList.remove('pulsing');
}

function setTrainingPhase(text) {
    const el = document.getElementById('training-phase-text');
    if (el) el.innerText = text;
}

// ---- Header hydration (run id / model / LoRA / precision / hardware) ----
function hydrateRunHeader() {
    const runIdEl = document.getElementById('run-id-text');
    if (runIdEl) runIdEl.innerText = currentRunMeta.run_id || '—';

    const consoleRunIdEl = document.getElementById('console-run-id-text');
    if (consoleRunIdEl) consoleRunIdEl.innerText = currentRunMeta.run_id || '—';

    const configEl = document.getElementById('model-config-text');
    if (configEl) {
        const parts = [];
        if (currentRunMeta.model_id) parts.push(currentRunMeta.model_id);
        if (currentRunMeta.lora_r != null && currentRunMeta.lora_alpha != null) {
            parts.push(`LoRA r=${currentRunMeta.lora_r} α=${currentRunMeta.lora_alpha}`);
        }
        parts.push(currentRunMeta.use_4bit ? 'NF4 4-bit' : 'no quantization');
        if (currentRunMeta.precision) parts.push(currentRunMeta.precision);
        // GPU réel (du 1er event `gpu`) dès qu'on l'a; sinon fallback générique
        // sur l'environnement choisi au lancement — jamais "Kaggle T4" en dur.
        parts.push(currentRunMeta.gpu_device || (currentRunMeta.environment === 'kaggle' ? 'Kaggle' : 'Local'));
        configEl.innerText = parts.filter(Boolean).join(' · ');
    }
}

// ---- Elapsed timer (vrai setInterval, indépendant des frames SSE) ----
function startElapsedTimer() {
    stopElapsedTimer();
    streamConnectTime = Date.now();
    const el = document.getElementById('elapsed-text');
    if (el) el.innerText = '0s';
    elapsedTimerHandle = setInterval(() => {
        const liveEl = document.getElementById('elapsed-text');
        if (liveEl) liveEl.innerText = formatDuration((Date.now() - streamConnectTime) / 1000);
    }, 1000);
}

function stopElapsedTimer() {
    if (elapsedTimerHandle) {
        clearInterval(elapsedTimerHandle);
        elapsedTimerHandle = null;
    }
}

// ---- Steps/sec + ETA — recalculés à chaque `log`, formule demandée:
// (total_steps - current_step) / steps_per_sec ----
function updateStepsAndEta(data) {
    if (!trainStartTime || typeof data.step !== 'number' || data.step <= 0) return;

    const elapsedTrainSec = (Date.now() - trainStartTime) / 1000;
    const stepsPerSec = elapsedTrainSec > 0 ? data.step / elapsedTrainSec : 0;

    const stepsEl = document.getElementById('steps-per-sec-text');
    if (stepsEl) stepsEl.innerText = stepsPerSec > 0 ? stepsPerSec.toFixed(2) : '—';

    const etaEl = document.getElementById('eta-text');
    if (!etaEl) return;
    if (stepsPerSec > 0 && typeof data.max_steps === 'number' && data.max_steps > data.step) {
        const etaSeconds = (data.max_steps - data.step) / stepsPerSec;
        etaEl.innerText = '~' + formatDuration(etaSeconds);
    } else {
        etaEl.innerText = '—';
    }
}

function formatDuration(totalSeconds) {
    if (!isFinite(totalSeconds) || totalSeconds < 0) return '—';
    const m = Math.floor(totalSeconds / 60);
    const s = Math.round(totalSeconds % 60);
    return m === 0 ? `${s}s` : `${m}m ${s}s`;
}

function logToConsole(text, highlight) {
    const consoleBox = document.getElementById('term-console');
    if (!consoleBox) return;
    const timeStr = new Date().toTimeString().split(' ')[0];
    const line = document.createElement('div');
    if (highlight) {
        consoleBox.querySelectorAll('.highlight').forEach((el) => el.classList.remove('highlight'));
        line.className = 'highlight';
    }
    line.innerText = `[${timeStr}] ${text}`;
    consoleBox.appendChild(line);
    consoleBox.scrollTop = consoleBox.scrollHeight;
}

// ---- Stop button (Step 4 wiring) ----
function stopTraining() {
    if (!activeStreamModelType) return;
    setStopButtonState('stopping');

    fetch(`/api/training/stop/${activeStreamModelType}`, { method: 'POST' })
        .then((res) => res.json())
        .then((data) => {
            if (data.status !== 'success') {
                logToConsole(`Stop request failed: ${data.message}`);
                setStopButtonState('idle');   // échec net -> on laisse réessayer
            }
            // Succès -> on RESTE en 'stopping'. C'est l'event `end`, quand
            // l'arrêt est réellement effectif au step suivant, qui repasse
            // le bouton à 'idle' — pas cette réponse HTTP elle-même.
        })
        .catch((err) => {
            logToConsole(`Stop request error: ${err.message}`);
            setStopButtonState('idle');
        });
}

function setStopButtonState(state) {
    const btn = document.getElementById('stop-training-btn');
    if (!btn) return;
    if (state === 'stopping') {
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Stopping...';
    } else if (state === 'ended') {
        btn.disabled = true;
        btn.innerHTML = '<i class="fas fa-stop"></i> Training Ended';
    } else {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-stop"></i> Stop Training';
    }
}

function resetStopButton() {
    setStopButtonState('idle');
}

// Initialisation au chargement
window.onload = () => {
    initCharts();
    initOverviewTab();
    
    // Interactions pour les tags (Modules LoRA)
    document.querySelectorAll('.tag').forEach(tag => {
        tag.addEventListener('click', () => tag.classList.toggle('active'));
    });
};

// ==========================================
// 3. RUN AUTOMATED PIPELINES (STT / LLM / TTS)
// ==========================================

// Global variables to track ongoing pipeline request
let currentPipelineRequest = null;
let currentPipelineType = null;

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

    // Get custom dataset name (optional)
    const datasetName = document.getElementById('dataset-name')?.value.trim() || '';

    // --- JDID: Nejbdou les valeurs mtaa l'Advanced Settings ---
    const advancedConfig = collectAdvancedConfig();

    // Toggle buttons: Hide Start, Show Stop
    document.getElementById('btn-start-pipeline').style.display = 'none';
    document.getElementById('btn-stop-pipeline').style.display = 'inline-block';
    
    // Store current pipeline type
    currentPipelineType = pipelineType;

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
        // Use AbortController for cancellation
        const controller = new AbortController();
        currentPipelineRequest = controller;
        
        const response = await fetch(apiUrl, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ 
                source: datasetSource,
                dataset_path: datasetPath,
                dataset_name: datasetName,  // NEW: custom name
                advanced_config: advancedConfig // <-- Zidna hethi
            }),
            signal: controller.signal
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
        if (error.name === 'AbortError') {
            statusText.innerHTML = '⚠️ Pipeline stopped by user.';
            statusText.style.color = '#f59e0b';
        } else {
        alert("Connection error: " + error.message);
        statusText.innerHTML = "❌ Connection failed.";
        statusText.style.color = "#dc2626";
        }
    } finally {
        document.getElementById('btn-start-pipeline').style.display = 'inline-block';
        document.getElementById('btn-stop-pipeline').style.display = 'none';
        currentPipelineRequest = null;
        currentPipelineType = null;
    }
}

async function stopPipeline(event) {
    try {
        event.preventDefault();
        
        console.log('Stop button clicked');
        console.log('currentPipelineType:', currentPipelineType);
        console.log('currentPipelineRequest:', currentPipelineRequest);
        
        if (!currentPipelineType) {
            alert('No pipeline is currently running');
            return;
        }

        if (!confirm('Are you sure you want to stop the preprocessing?')) {
            return;
        }

        const statusText = document.getElementById('pipeline-status-text');
        statusText.innerHTML = '⏳ Stopping pipeline...';
        statusText.style.color = '#f59e0b';

        // Call the backend stop endpoint
        try {
            const response = await fetch(`/api/pipeline/${currentPipelineType}/stop`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' }
            });
            
            const result = await response.json();
            
            if (response.ok) {
                statusText.innerHTML = '❌ Pipeline stopped by user';
                statusText.style.color = '#dc2626';
                console.log('Pipeline stop successful:', result);
            } else {
                statusText.innerHTML = `⚠️ Stop failed: ${result.message || 'Unknown error'}`;
                statusText.style.color = '#f59e0b';
            }
        } catch (stopError) {
            console.error('Error calling stop endpoint:', stopError);
            statusText.innerHTML = '⚠️ Stop request failed';
            statusText.style.color = '#f59e0b';
        }
        
        // Also abort the fetch request on the frontend
        if (currentPipelineRequest) {
            currentPipelineRequest.abort();
        }
        
        // Reset buttons
        document.getElementById('btn-start-pipeline').style.display = 'inline-block';
        document.getElementById('btn-stop-pipeline').style.display = 'none';
        currentPipelineRequest = null;
        currentPipelineType = null;
    } catch (error) {
        console.error('Error in stopPipeline:', error);
        alert('Error stopping pipeline: ' + error.message);
    }
}

// Make it globally accessible for inline onclick
window.stopPipeline = stopPipeline;


// ==========================================
// VOICE CHATBOT (§5.6, NEW 2026-08-XX)
// ==========================================
// Real as of this section: mic recording -> POST /api/stt/transcribe (now a
// real Whisper call, not the old hardcoded stub — see app.py).
// NOT real yet, clearly marked below: getBotReply() (no /api/llm/chat route
// exists yet) and TTS playback on the bot's audio-play-btn (no tts_engine.py
// yet either). Both are one-function swaps once those backend pieces exist
// — same shape as sendChatMessage()'s real fetch() call below, not a
// rewrite.

let chatMediaRecorder = null;
let chatAudioChunks = [];
let chatIsRecording = false;

function escapeHtml(text) {
    const div = document.createElement('div');
    div.textContent = text;
    return div.innerHTML;
}

function addChatMessage(text, sender) {
    // sender: 'user' or 'bot'. Mirrors the exact bubble markup already in
    // chatbot.html's static mock messages, so a real message looks
    // identical to the mock ones did.
    const messagesContainer = document.querySelector('#page-chatbot .chat-messages');
    if (!messagesContainer) return null;

    const messageDiv = document.createElement('div');
    messageDiv.className = `message ${sender}`;

    if (sender === 'user') {
        messageDiv.innerHTML = `
            <div class="msg-bubble">${escapeHtml(text)}</div>
            <div class="msg-icon"><i class="far fa-user"></i></div>
        `;
    } else {
        messageDiv.innerHTML = `
            <div class="msg-icon"><img src="/static/logo-ooredoo.png" alt="bot"></div>
            <div class="msg-bubble">
                ${escapeHtml(text)}
                <button class="audio-play-btn"><i class="fas fa-volume-up"></i></button>
            </div>
        `;
    }
    messagesContainer.appendChild(messageDiv);
    messagesContainer.scrollTop = messagesContainer.scrollHeight;
    return messageDiv;
}

// FIXED (2026-08-23): the three GENERATION CONFIG sliders (Temperature/
// Top-P/Max New Tokens) had no id, no oninput handler, and their displayed
// numbers were hardcoded static text — dragging them did nothing, and
// getBotReply() never read them, so every real chat request silently used
// the backend's own hardcoded defaults regardless of what the sidebar
// showed. Mirrors onLoraDropoutInput()'s own raw-slider-to-real-value
// convention (temperature/top_p: 0-100 -> 0.00-1.00; max tokens: direct).
function readChatGenerationConfig() {
    const tempEl = document.getElementById('chat-temperature');
    const topPEl = document.getElementById('chat-top-p');
    const maxTokensEl = document.getElementById('chat-max-tokens');
    return {
        temperature: tempEl ? Number(tempEl.value) / 100 : 0.7,
        top_p: topPEl ? Number(topPEl.value) / 100 : 0.9,
        max_new_tokens: maxTokensEl ? Number(maxTokensEl.value) : 256,
    };
}

function onChatGenerationConfigInput() {
    const cfg = readChatGenerationConfig();
    const tempLabel = document.getElementById('chat-temperature-label');
    const topPLabel = document.getElementById('chat-top-p-label');
    const maxTokensLabel = document.getElementById('chat-max-tokens-label');
    if (tempLabel) tempLabel.textContent = cfg.temperature.toFixed(2);
    if (topPLabel) topPLabel.textContent = cfg.top_p.toFixed(2);
    if (maxTokensLabel) maxTokensLabel.textContent = String(cfg.max_new_tokens);

    const footer = document.getElementById('chat-generation-config-footer');
    if (footer) {
        footer.textContent = `Temperature ${cfg.temperature.toFixed(2)} · Top-P ${cfg.top_p.toFixed(2)} · `
            + `Max ${cfg.max_new_tokens} tokens · Press Enter to send`;
    }
}

async function getBotReply(userText) {
    // REAL as of §5.6 continued — was a placeholder returning a fixed
    // string. Same fetch/status-check shape as every other real call in
    // this file (see runPipeline() for the reference pattern this matches).
    try {
        const response = await fetch('/api/llm/chat', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message: userText, ...readChatGenerationConfig() })
        });
        const data = await response.json();
        if (data.status === 'success') {
            return data.reply;
        } else {
            return `[Error: ${data.message}]`;
        }
    } catch (error) {
        return `[Connection error: ${error.message}]`;
    }
}

async function synthesizeSpeech(text) {
    // NEW (§5.6, 2026-08-07) — first real TTS call from the frontend.
    // Returns null on failure rather than throwing: a broken TTS call
    // shouldn't take down a text reply that already succeeded, it should
    // just mean no audio is available for this one message.
    try {
        const response = await fetch('/api/tts/synthesize', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: text })
        });
        const data = await response.json();
        if (data.status === 'success') {
            return data.audio_path;
        }
        console.error('TTS synthesis failed:', data.message);
        return null;
    } catch (error) {
        console.error('TTS connection error:', error);
        return null;
    }
}

async function sendChatMessage() {
    const chatInput = document.querySelector('#page-chatbot .input-wrapper input[type="text"]');
    if (!chatInput) return;
    const text = chatInput.value.trim();
    if (!text) return;

    addChatMessage(text, 'user');
    chatInput.value = '';

    const botText = await getBotReply(text);
    const botMessageDiv = addChatMessage(botText, 'bot');

    // NEW (2026-08-08): a real pending state on the play button — CPU TTS
    // generation is now confirmed, from the service's own logs, to take
    // roughly 7 minutes per message on this hardware. Leaving the button
    // silent and inert for that long would look identical to something
    // broken. This makes the real wait visible instead.
    const playBtn = botMessageDiv ? botMessageDiv.querySelector('.audio-play-btn') : null;
    if (playBtn) {
        const icon = playBtn.querySelector('i');
        if (icon) icon.className = 'fas fa-spinner fa-spin';
        playBtn.title = 'Generating audio — this can take several minutes on this hardware';
        playBtn.disabled = true;
    }

    synthesizeSpeech(botText).then((audioPath) => {
        if (!playBtn) return;
        const icon = playBtn.querySelector('i');
        if (audioPath) {
            if (icon) icon.className = 'fas fa-volume-up';
            playBtn.title = '';
            playBtn.disabled = false;
            playBtn.addEventListener('click', () => {
                new Audio(audioPath).play();
            });
        } else {
            // TTS failed — a distinct icon instead of a spinner that never
            // resolves, so a real failure looks different from "still working".
            if (icon) icon.className = 'fas fa-exclamation-triangle';
            playBtn.title = 'Audio generation failed';
        }
    });
}

function updateMicButtonState(recording) {
    const micBtn = document.querySelector('#page-chatbot .mic-btn');
    if (!micBtn) return;
    const icon = micBtn.querySelector('i');
    if (recording) {
        micBtn.classList.add('recording');
        if (icon) icon.className = 'fas fa-stop';
    } else {
        micBtn.classList.remove('recording');
        if (icon) icon.className = 'fas fa-microphone';
    }
}

async function toggleMicRecording() {
    if (!chatIsRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            chatMediaRecorder = new MediaRecorder(stream);
            chatAudioChunks = [];
            chatMediaRecorder.ondataavailable = (event) => chatAudioChunks.push(event.data);
            chatMediaRecorder.onstop = handleRecordingStop;
            chatMediaRecorder.start();
            chatIsRecording = true;
            updateMicButtonState(true);
        } catch (error) {
            alert("Microphone access denied or unavailable: " + error.message);
        }
    } else {
        chatMediaRecorder.stop();
        chatIsRecording = false;
        updateMicButtonState(false);
    }
}

async function handleRecordingStop() {
    // Release the mic regardless of what happens next — holding it open
    // after the recording ends would leave the browser's mic indicator on.
    chatMediaRecorder.stream.getTracks().forEach(track => track.stop());

    const audioBlob = new Blob(chatAudioChunks, { type: 'audio/webm' });
    const chatInput = document.querySelector('#page-chatbot .input-wrapper input[type="text"]');
    const originalPlaceholder = chatInput ? chatInput.placeholder : '';
    if (chatInput) chatInput.placeholder = "Transcribing...";

    try {
        const formData = new FormData();
        formData.append('file', audioBlob, 'recording.webm');

        const response = await fetch('/api/stt/transcribe', {
            method: 'POST',
            body: formData
        });
        const data = await response.json();

        if (data.status === 'success') {
            if (chatInput) chatInput.value = data.transcription;
        } else {
            alert("Transcription failed: " + data.message);
        }
    } catch (error) {
        alert("Connection error: " + error.message);
    } finally {
        if (chatInput) chatInput.placeholder = originalPlaceholder;
    }
}

function initChatbotTab() {
    const sendBtn = document.querySelector('#page-chatbot .send-btn');
    const chatInput = document.querySelector('#page-chatbot .input-wrapper input[type="text"]');
    const micBtn = document.querySelector('#page-chatbot .mic-btn');
    const clearBtn = document.querySelector('#page-chatbot .btn-outline');

    // dataset.wired guards against double-binding — switchTab('chatbot')
    // fires initChatbotTab() every time this tab is opened, not just once.
    if (sendBtn && !sendBtn.dataset.wired) {
        sendBtn.addEventListener('click', sendChatMessage);
        sendBtn.dataset.wired = 'true';
    }
    if (chatInput && !chatInput.dataset.wired) {
        chatInput.addEventListener('keypress', (e) => {
            if (e.key === 'Enter') sendChatMessage();
        });
        chatInput.dataset.wired = 'true';
    }
    if (micBtn && !micBtn.dataset.wired) {
        micBtn.addEventListener('click', toggleMicRecording);
        micBtn.dataset.wired = 'true';
    }
    if (clearBtn && !clearBtn.dataset.wired) {
        clearBtn.addEventListener('click', () => {
            const messagesContainer = document.querySelector('#page-chatbot .chat-messages');
            if (messagesContainer) messagesContainer.innerHTML = '';
        });
        clearBtn.dataset.wired = 'true';
    }

    // NEW (2026-08-08): unlike the button wiring above, this runs every
    // time the tab opens, on purpose, no dataset.wired guard — it should
    // always reflect whatever's actually deployed right now, including a
    // deploy made from Benchmarking since the last time this tab was open.
    loadActiveModelPanel();
}

// NEW (2026-08-08): replaces the fake "ACTIVE MODEL" dropdown that showed
// the same static label since the very first mockup — real data from the
// same /api/deploy/status endpoint deployment_service.py's own tests
// already proved correct.
async function loadActiveModelPanel() {
    const panel = document.getElementById('active-model-panel');
    if (!panel) return;

    try {
        const response = await fetch('/api/deploy/status');
        const data = await response.json();
        if (data.status !== 'success') {
            panel.innerHTML = `<div class="status-pill"><span class="dot"></span> Could not load status</div>`;
            return;
        }

        const labels = { stt: 'STT', llm: 'LLM', tts: 'TTS' };
        panel.innerHTML = Object.entries(labels).map(([key, label]) => {
            const info = data.deployments[key] || {};
            const dotClass = info.deployed ? 'green' : 'red';
            const text = info.deployed
                ? (info.run_id ? escapeHtml(info.run_id) : 'Deployed (manual path)')
                : 'Untrained (no adapter)';
            return `<div class="status-pill" style="margin-bottom:6px;" title="${escapeHtml(info.adapter_path || '')}">
                <span class="dot ${dotClass}"></span> ${label}: ${text}
            </div>`;
        }).join('');
    } catch (error) {
        panel.innerHTML = `<div class="status-pill"><span class="dot"></span> Connection error</div>`;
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
// ==========================================
// PHASE 4 — BENCHMARKING
// ==========================================
// Ce module entier était absent du fichier — pas juste le hook dans
// switchTab() (déjà réinséré plus haut). Réinstallé ici tel qu'il avait été
// vérifié à l'origine: backend en lecture seule, invariant §10 P4 appliqué
// côté serveur (benchmark_service.py), le frontend ne fait qu'afficher ce
// que l'API renvoie.

const BM_PALETTE = [
    '#ED1C24', '#2563EB', '#059669', '#D97706', '#7C3AED',
    '#DB2777', '#0891B2', '#65A30D', '#DC2626', '#4F46E5',
    '#0F766E', '#9333EA'
];

const benchmarkState = {
    modelType: 'stt',
    runs: [],
    selected: [],
    comparison: null,
    sort: { key: null, dir: 'asc' },
    charts: [],
    loading: false
};

function bmEsc(value) {
    return String(value ?? '').replace(/[&<>"']/g,
        c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function bmColor(runId) {
    const i = benchmarkState.selected.indexOf(runId);
    return BM_PALETTE[(i < 0 ? 0 : i) % BM_PALETTE.length];
}

async function initBenchmarkingTab() {
    const select = document.getElementById('bm-pipeline-type');
    if (select) benchmarkState.modelType = select.value || 'stt';
    await loadBenchmarkRuns();
}

async function onBenchmarkPipelineChange() {
    benchmarkState.modelType = document.getElementById('bm-pipeline-type').value;
    benchmarkState.selected = [];
    benchmarkState.comparison = null;
    benchmarkState.sort = { key: null, dir: 'asc' };
    await loadBenchmarkRuns();
}

async function loadBenchmarkRuns() {
    const list = document.getElementById('bm-run-list');
    if (!list) return;

    benchmarkState.loading = true;
    list.innerHTML = `<div class="bm-empty" style="padding:32px 16px;">
        <i class="fas fa-spinner fa-spin"></i><p>Lecture de outputs/gold/${bmEsc(benchmarkState.modelType)}/…</p></div>`;

    try {
        const res = await fetch(`/api/benchmarking/runs/${benchmarkState.modelType}`);
        const data = await res.json();
        if (data.status !== 'success') throw new Error(data.detail || data.message || 'Réponse inattendue');

        benchmarkState.runs = data.runs || [];
        if (benchmarkState.selected.length === 0) {
            benchmarkState.selected = benchmarkState.runs
                .filter(r => r.eligible).slice(0, 2).map(r => r.run_id);
        }
        renderBenchmarkRunList();
        await refreshBenchmarkComparison();
    } catch (err) {
        list.innerHTML = `<div class="bm-empty" style="padding:32px 16px;">
            <i class="fas fa-triangle-exclamation"></i>
            <h4>Lecture impossible</h4>
            <p>${bmEsc(err.message)}</p></div>`;
    } finally {
        benchmarkState.loading = false;
    }
}

function renderBenchmarkRunList() {
    const list = document.getElementById('bm-run-list');
    const counter = document.getElementById('bm-run-count');
    if (!list) return;

    const query = (document.getElementById('bm-search')?.value || '').toLowerCase().trim();
    const showAll = (document.getElementById('bm-filter-status')?.value || 'eligible') === 'all';

    const visible = benchmarkState.runs.filter(run => {
        if (!showAll && !run.eligible) return false;
        if (!query) return true;
        const hp = run.hyperparams || {};
        const haystack = [
            run.run_id, run.status, hp.model_id, hp.environment, hp.preset,
            hp.lora_r != null ? `r=${hp.lora_r}` : '',
            hp.learning_rate != null ? `lr=${hp.learning_rate}` : ''
        ].join(' ').toLowerCase();
        return haystack.includes(query);
    });

    if (counter) {
        const eligible = benchmarkState.runs.filter(r => r.eligible).length;
        counter.textContent = `${eligible}/${benchmarkState.runs.length}`;
    }

    if (!visible.length) {
        list.innerHTML = `<div class="bm-empty" style="padding:32px 16px;">
            <i class="fas fa-inbox"></i>
            <h4>${benchmarkState.runs.length ? 'Aucun run ne correspond' : 'Aucun run entraîné'}</h4>
            <p>${benchmarkState.runs.length
                ? 'Élargis le filtre ou passe l\u2019affichage sur « Tous ».'
                : 'Lance un entraînement dans l\u2019onglet Active Training : le résultat apparaîtra ici.'}</p>
            </div>`;
        return;
    }

    list.innerHTML = visible.map(run => {
        const hp = run.hyperparams || {};
        const isSelected = benchmarkState.selected.includes(run.run_id);
        const classes = ['bm-run',
            isSelected ? 'is-selected' : '',
            run.eligible ? '' : 'is-blocked'].filter(Boolean).join(' ');

        const bits = [];
        if (hp.lora_r != null) bits.push(`r=${hp.lora_r}`);
        if (hp.lora_alpha != null) bits.push(`α=${hp.lora_alpha}`);
        if (hp.learning_rate != null) bits.push(`lr=${hp.learning_rate}`);
        if (hp.effective_batch_size != null) bits.push(`bs=${hp.effective_batch_size}`);
        if (run.metrics?.steps != null) bits.push(`${run.metrics.steps} steps`);

        let chip = '<span class="bm-chip bm-chip-ok">Comparable</span>';
        if (!run.eligible) chip = '<span class="bm-chip bm-chip-bad">Rejeté</span>';
        else if ((run.warnings || []).includes('run_stopped')) chip = '<span class="bm-chip bm-chip-warn">Arrêté</span>';

        const swatch = isSelected
            ? `<span class="bm-swatch" style="background:${bmColor(run.run_id)}"></span>` : '';

        return `
        <div class="${classes}" onclick="${run.eligible ? `toggleBenchmarkRun('${bmEsc(run.run_id)}')` : ''}">
            <input type="checkbox" ${isSelected ? 'checked' : ''} ${run.eligible ? '' : 'disabled'}
                   onclick="event.stopPropagation(); ${run.eligible ? `toggleBenchmarkRun('${bmEsc(run.run_id)}')` : ''}">
            <div style="flex:1; min-width:0;">
                <div class="bm-run-id">${swatch}${bmEsc(run.run_id)}</div>
                <div class="bm-run-meta">
                    ${chip}
                    ${hp.model_id ? ` · ${bmEsc(hp.model_id)}` : ''}
                    ${hp.environment ? ` · ${bmEsc(hp.environment)}` : ''}
                    ${bits.length ? `<br>${bmEsc(bits.join(' · '))}` : ''}
                    ${run.has_history ? '' : '<br><span style="color:#B45309;">pas de courbe enregistrée</span>'}
                </div>
                ${(run.reason_labels || []).length
                    ? `<div class="bm-run-why">${run.reason_labels.map(bmEsc).join('<br>')}</div>` : ''}
            </div>
        </div>`;
    }).join('');
}

function toggleBenchmarkRun(runId) {
    const i = benchmarkState.selected.indexOf(runId);
    if (i >= 0) benchmarkState.selected.splice(i, 1);
    else {
        if (benchmarkState.selected.length >= 12) {
            alert('12 runs maximum : au-delà, les courbes superposées deviennent illisibles.');
            return;
        }
        benchmarkState.selected.push(runId);
    }
    renderBenchmarkRunList();
    refreshBenchmarkComparison();
}

async function refreshBenchmarkComparison() {
    const empty = document.getElementById('bm-empty-state');
    const panel = document.getElementById('bm-comparison');
    const exportBtn = document.getElementById('bm-export-btn');
    if (!panel || !empty) return;

    if (!benchmarkState.selected.length) {
        panel.style.display = 'none';
        empty.style.display = 'block';
        if (exportBtn) exportBtn.disabled = true;
        bmDestroyCharts();
        return;
    }

    try {
        const url = `/api/benchmarking/compare/${benchmarkState.modelType}`
                  + `?run_ids=${encodeURIComponent(benchmarkState.selected.join(','))}`;
        const res = await fetch(url);
        const data = await res.json();
        if (data.status !== 'success') throw new Error(data.detail || data.message || 'Comparaison impossible');

        benchmarkState.comparison = data;
        empty.style.display = 'none';
        panel.style.display = 'block';
        if (exportBtn) exportBtn.disabled = data.rows.length === 0;

        renderBenchmarkNotes(data);
        renderBenchmarkKpis(data);
        renderBenchmarkTable(data);
        renderBenchmarkCharts(data);
    } catch (err) {
        panel.style.display = 'none';
        empty.style.display = 'block';
        empty.innerHTML = `<i class="fas fa-triangle-exclamation"></i>
            <h4>Comparaison impossible</h4><p>${bmEsc(err.message)}</p>`;
    }
}

function renderBenchmarkNotes(data) {
    const host = document.getElementById('bm-notes');
    if (!host) return;
    let html = '';

    if ((data.rejected || []).length) {
        html += `<div class="bm-note bm-note-bad">
            <i class="fas fa-ban" style="margin-top:2px;"></i>
            <div><strong>${data.rejected.length} run(s) écarté(s) de la comparaison.</strong>
            <ul>${data.rejected.map(r =>
                `<li><code>${bmEsc(r.run_id)}</code> — ${r.reason_labels.map(bmEsc).join(', ')}</li>`
            ).join('')}</ul></div></div>`;
    }
    if ((data.notes || []).length) {
        html += `<div class="bm-note bm-note-warn">
            <i class="fas fa-circle-info" style="margin-top:2px;"></i>
            <div><ul style="margin-left:16px;">${data.notes.map(n => `<li>${bmEsc(n)}</li>`).join('')}</ul></div>
        </div>`;
    }
    host.innerHTML = html;
}

function renderBenchmarkKpis(data) {
    const host = document.getElementById('bm-kpis');
    if (!host) return;

    const primary = data.primary_metric || {};
    const cards = [];

    const kpi = (label, value, sub) => `
        <div class="bm-kpi">
            <div class="bm-kpi-label">${bmEsc(label)}</div>
            <div class="bm-kpi-value">${value}</div>
            <div class="bm-kpi-sub">${bmEsc(sub || '')}</div>
        </div>`;

    cards.push(kpi('Runs comparés', data.compared,
        data.rejected.length ? `${data.rejected.length} écarté(s)` : 'aucun rejet'));

    if (primary.key) {
        const winnerId = data.best[primary.key];
        const winnerRow = data.rows.find(r => r.run_id === winnerId);
        const col = data.columns.find(c => c.key === primary.key);
        cards.push(kpi(
            primary.label,
            winnerRow ? bmFormat(winnerRow.values[primary.key], col) : '—',
            winnerId || 'un seul run — pas de gagnant'
        ));
    } else {
        cards.push(kpi('Métrique principale', '—', primary.label || 'non disponible'));
    }

    const speedWinner = data.best['steps_per_sec'];
    const speedRow = data.rows.find(r => r.run_id === speedWinner);
    cards.push(kpi('Débit le plus élevé',
        speedRow ? bmFormat(speedRow.values['steps_per_sec'], { decimals: 3 }) + ' st/s' : '—',
        speedWinner || '—'));

    const vramWinner = data.best['peak_vram_mb'];
    const vramRow = data.rows.find(r => r.run_id === vramWinner);
    cards.push(kpi('Empreinte VRAM la plus faible',
        vramRow ? bmFormat(vramRow.values['peak_vram_mb'], { decimals: 0 }) + ' MB' : '—',
        vramWinner || 'non mesuré sur ces runs'));

    host.innerHTML = cards.join('');
}

function bmFormat(value, col) {
    if (value === null || value === undefined || value === '') return '—';
    if (typeof value === 'boolean') return value ? 'oui' : 'non';
    if (typeof value !== 'number') return bmEsc(value);

    const decimals = col?.decimals ?? 3;
    if (value !== 0 && Math.abs(value) < 0.001) return value.toExponential(1);
    if (Math.abs(value) >= 1e6) return value.toExponential(2);
    return value.toFixed(decimals);
}

function renderBenchmarkTable(data) {
    const head = document.getElementById('bm-table-head');
    const body = document.getElementById('bm-table-body');
    if (!head || !body) return;

    head.innerHTML = `<th onclick="sortBenchmarkTable('run_id')">Run
            <span class="bm-sort">↕</span></th>`
        + data.columns.map(col => {
            const sorted = benchmarkState.sort.key === col.key;
            const arrow = sorted ? (benchmarkState.sort.dir === 'asc' ? '↑' : '↓') : '↕';
            const unit = col.unit ? ` (${col.unit})` : '';
            return `<th class="${sorted ? 'is-sorted' : ''}" onclick="sortBenchmarkTable('${col.key}')"
                        title="${col.direction === 'lower' ? 'plus bas = mieux'
                              : col.direction === 'higher' ? 'plus haut = mieux' : ''}">
                    ${bmEsc(col.label)}${bmEsc(unit)}<span class="bm-sort">${arrow}</span></th>`;
        }).join('');

    const rows = bmSortedRows(data);
    // NEW (2026-08-08): which run wins on this modality's own headline
    // metric, per PRIMARY_METRIC in benchmark_service.py — TTS has no key
    // here at all (no automatic quality number exists for it), so this is
    // naturally empty for TTS rather than needing a special case.
    const primaryKey = data.primary_metric && data.primary_metric.key;

    body.innerHTML = rows.map(row => {
        const warn = (row.warning_labels || []).length
            ? `<span class="bm-chip bm-chip-warn" title="${bmEsc(row.warning_labels.join(' · '))}">!</span>` : '';
        const cells = data.columns.map(col => {
            const value = row.values[col.key];
            const isWin = data.best[col.key] === row.run_id && data.rows.length > 1;
            const empty = (value === null || value === undefined);
            return `<td class="${isWin ? 'bm-win' : ''} ${empty ? 'bm-cell-empty' : ''}">${bmFormat(value, col)}</td>`;
        }).join('');

        const isPrimaryWinner = primaryKey && data.best[primaryKey] === row.run_id && data.rows.length > 1;
        const winnerBadge = isPrimaryWinner
            ? `<div style="font-size:11px;color:#16A34A;margin-top:3px;">🏆 Best by ${bmEsc(data.primary_metric.label)}</div>`
            : '';

        return `<tr>
            <td>
                <span class="bm-swatch" style="background:${bmColor(row.run_id)}"></span>
                <span style="font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12px;">${bmEsc(row.run_id)}</span>
                ${warn}
                <div style="font-size:11px;color:#64748B;margin-top:3px;">
                    ${bmEsc(row.model_id || '—')}${row.environment ? ' · ' + bmEsc(row.environment) : ''}
                </div>
                ${winnerBadge}
                <button onclick="deployBenchmarkRun('${bmEsc(benchmarkState.modelType)}', '${bmEsc(row.run_id)}')"
                        style="margin-top:6px;font-size:11px;padding:3px 10px;border:1px solid #CBD5E1;
                               border-radius:4px;background:#fff;cursor:pointer;">
                    Deploy
                </button>
            </td>${cells}</tr>`;
    }).join('');
}

// NEW (2026-08-08): the actual Deploy action — one explicit click, one run,
// matching deployment_service.py's own design (see its header for why this
// isn't automatic). Confirms first, since this changes what's actually
// live, not a reversible UI-only action.
async function deployBenchmarkRun(modelType, runId) {
    const confirmed = confirm(
        `Deploy "${runId}" as the live ${modelType.toUpperCase()} model?\n\n`
        + `This updates configs/inference_config.yaml. The relevant server `
        + `needs a restart afterward for it to actually take effect.`
    );
    if (!confirmed) return;

    try {
        const response = await fetch(`/api/deploy/${modelType}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ run_id: runId })
        });
        const data = await response.json();
        if (data.status === 'success') {
            alert(`Deployed.\n\n${data.note}`);
        } else {
            alert(`Deploy failed: ${data.message}`);
        }
    } catch (error) {
        alert(`Connection error: ${error.message}`);
    }
}

function bmSortedRows(data) {
    const { key, dir } = benchmarkState.sort;
    const rows = [...data.rows];
    if (!key) return rows;
    const sign = dir === 'asc' ? 1 : -1;
    return rows.sort((a, b) => {
        const va = key === 'run_id' ? a.run_id : a.values[key];
        const vb = key === 'run_id' ? b.run_id : b.values[key];
        if (va == null && vb == null) return 0;
        if (va == null) return 1;
        if (vb == null) return -1;
        if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * sign;
        return String(va).localeCompare(String(vb)) * sign;
    });
}

function sortBenchmarkTable(key) {
    const s = benchmarkState.sort;
    s.dir = (s.key === key && s.dir === 'asc') ? 'desc' : 'asc';
    s.key = key;
    if (benchmarkState.comparison) renderBenchmarkTable(benchmarkState.comparison);
}

function bmDestroyCharts() {
    benchmarkState.charts.forEach(c => { try { c.destroy(); } catch (e) { /* déjà détruit */ } });
    benchmarkState.charts = [];
}

function renderBenchmarkCharts(data) {
    const host = document.getElementById('bm-charts');
    if (!host) return;
    bmDestroyCharts();

    const available = (data.chart_series || []).filter(s => (data.series[s.key] || []).length);

    if (!available.length) {
        const anyRow = data.rows.length > 0;
        host.innerHTML = `<div class="bm-chart-card"><div class="bm-empty" style="padding:32px 16px;">
            <i class="fas fa-chart-line"></i>
            <h4>Aucune courbe à afficher</h4>
            <p>${anyRow
                ? 'Ces runs sont antérieurs à Phase 4 : leur historique par step n\u2019a jamais été écrit sur disque. Les prochains runs en auront un.'
                : 'Sélectionne des runs comparables pour afficher leurs courbes.'}</p>
        </div></div>`;
        return;
    }

    host.innerHTML = available.map(s => `
        <div class="bm-chart-card">
            <div class="bm-chart-title">${bmEsc(s.label)} — superposition</div>
            <canvas id="bm-chart-${bmEsc(s.key)}"></canvas>
        </div>`).join('');

    available.forEach(spec => {
        const canvas = document.getElementById(`bm-chart-${spec.key}`);
        if (!canvas) return;

        const datasets = (data.series[spec.key] || []).map(entry => ({
            label: entry.label,
            data: entry.points,
            borderColor: bmColor(entry.run_id),
            backgroundColor: bmColor(entry.run_id),
            borderWidth: 2,
            pointRadius: 2,
            pointHoverRadius: 5,
            tension: 0.25,
            spanGaps: true
        }));

        const chart = new Chart(canvas.getContext('2d'), {
            type: 'line',
            data: { datasets },
            options: {
                responsive: true,
                maintainAspectRatio: true,
                aspectRatio: 1.8,
                interaction: { mode: 'nearest', intersect: false },
                plugins: {
                    legend: { position: 'bottom', labels: { boxWidth: 12, font: { size: 10 } } },
                    tooltip: { callbacks: { title: items => `step ${items[0].parsed.x}` } }
                },
                scales: {
                    x: { type: 'linear', title: { display: true, text: 'step' },
                         grid: { display: false }, ticks: { precision: 0 } },
                    y: { title: { display: true, text: spec.y_label }, grid: { color: '#E2E8F0' } }
                }
            }
        });
        benchmarkState.charts.push(chart);
    });
}

function exportBenchmarkCsv() {
    if (!benchmarkState.selected.length) return;
    const url = `/api/benchmarking/export/${benchmarkState.modelType}`
              + `?run_ids=${encodeURIComponent(benchmarkState.selected.join(','))}`;
    window.location.href = url;
}









// === Executive Overview — real data (2026-08-20) =========================
// Mirrors loadBenchmarkRuns()'s own fetch/loading/error pattern exactly —
// same shape already proven for the Benchmarking tab, not a new style.

function ovEsc(value) {
    return String(value ?? '').replace(/[&<>"']/g,
        c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function initOverviewTab() {
    // Guard: only run if this page actually has the Executive Overview
    // panel in its DOM. Called unconditionally from window.onload below
    // (this tab is the default, pre-active one — not reached via
    // switchTab() on first load the way other tabs are), so this needs to
    // be safe to call even if a different role's dashboard doesn't have
    // these elements at all.
    if (!document.getElementById('ov-dataset-list')) return;
    await loadSystemOverview();
}

async function loadSystemOverview() {
    const datasetList = document.getElementById('ov-dataset-list');
    const repoTree = document.getElementById('ov-repo-tree');

    try {
        const res = await fetch('/api/system/overview');
        const data = await res.json();
        if (data.status !== 'success') throw new Error(data.detail || data.message || 'Réponse inattendue');

        renderHardware(data.hardware);
        renderDatasetList(data.datasets);
        renderRepoTree(data.repo_tree);
    } catch (err) {
        if (datasetList) {
            datasetList.innerHTML = `<div class="bm-empty" style="padding:16px;">
                <i class="fas fa-triangle-exclamation"></i>
                <p>${ovEsc(err.message)}</p></div>`;
        }
        if (repoTree) {
            repoTree.innerHTML = `<p style="padding:8px;color:#999;">${ovEsc(err.message)}</p>`;
        }
    }
}

function renderHardware(hw) {
    // Defensive: bail cleanly if these elements aren't on the current
    // page rather than throwing on a null getElementById() result.
    if (!document.getElementById('ov-vram-value')) return;

    // VRAM — a real "not available" state (no GPU, or torch.cuda not
    // available) is shown honestly rather than a fake number, since the
    // mock's own always-full-looking bar was never true for this hardware.
    if (hw.vram && hw.vram.available) {
        document.getElementById('ov-vram-value').innerHTML =
            `<strong>${hw.vram.used_gb}</strong> / ${hw.vram.total_gb} GB`;
        document.getElementById('ov-vram-fill').style.width = hw.vram.pct + '%';
        document.getElementById('ov-vram-pct').textContent = hw.vram.pct + '% utilized';
        document.getElementById('ov-vram-free').textContent =
            (hw.vram.total_gb - hw.vram.used_gb).toFixed(1) + ' GB free';
    } else {
        document.getElementById('ov-vram-value').innerHTML = '<strong>—</strong> no CUDA GPU detected';
        document.getElementById('ov-vram-pct').textContent = 'n/a';
        document.getElementById('ov-vram-free').textContent = '';
    }

    document.getElementById('ov-ram-value').innerHTML =
        `<strong>${hw.ram.used_gb}</strong> / ${hw.ram.total_gb} GB`;
    document.getElementById('ov-ram-fill').style.width = hw.ram.pct + '%';
    document.getElementById('ov-ram-pct').textContent = hw.ram.pct + '% utilized';
    document.getElementById('ov-ram-free').textContent =
        (hw.ram.total_gb - hw.ram.used_gb).toFixed(1) + ' GB free';

    document.getElementById('ov-disk-value').innerHTML =
        `<strong>${hw.disk.used_gb}</strong> / ${hw.disk.total_gb} GB`;
    document.getElementById('ov-disk-fill').style.width = hw.disk.pct + '%';
    document.getElementById('ov-disk-pct').textContent = hw.disk.pct + '% utilized';
    document.getElementById('ov-disk-free').textContent =
        (hw.disk.total_gb - hw.disk.used_gb).toFixed(1) + ' GB free';
}

function renderDatasetList(datasets) {
    const el = document.getElementById('ov-dataset-list');
    if (!el) return;

    el.innerHTML = datasets.map(d => {
        if (!d.found) {
            return `<div class="stat-box"><p>${d.model_type.toUpperCase()}</p><h4 style="color:#999;">No Gold dataset yet</h4></div>`;
        }
        const split = (d.split_pct != null) ? `${d.split_pct}% / ${(100 - d.split_pct).toFixed(1)}%` : '—';
        const rows = (d.val_rows != null) ? `${d.train_rows} / ${d.val_rows}` : `${d.train_rows ?? '—'}`;
        return `<div class="stat-box">
            <p>${ovEsc(d.model_type.toUpperCase())} — TRAIN/VAL ROWS</p>
            <h4>${ovEsc(String(rows))}</h4>
            <p style="margin-top:4px;font-size:11px;color:#999;">
                Split ${ovEsc(split)} · built ${ovEsc(d.built_at)} · <code>${ovEsc(d.run_id)}</code>
            </p>
        </div>`;
    }).join('');
}

const OV_FILE_ICONS = {
    py: 'fab fa-python', json: 'far fa-file-code', yaml: 'far fa-file-alt', yml: 'far fa-file-alt',
    js: 'far fa-file-code', html: 'far fa-file-code', css: 'far fa-file-code', md: 'far fa-file-alt',
};

function ovFileIcon(name) {
    const ext = name.includes('.') ? name.split('.').pop().toLowerCase() : '';
    return OV_FILE_ICONS[ext] || 'far fa-file';
}

function renderRepoTree(tree) {
    const container = document.getElementById('ov-repo-tree');
    const badge = document.getElementById('ov-repo-badge');
    if (!container) return;

    function countModules(node) {
        if (!node.children) return 0;
        return node.children.filter(c => c.type === 'dir').length +
            node.children.reduce((sum, c) => sum + countModules(c), 0);
    }
    if (badge) badge.textContent = `${countModules(tree)} modules`;

    function renderNode(node) {
        if (node.type === 'file') {
            return `<li><i class="${ovFileIcon(node.name)}"></i> ${ovEsc(node.name)}</li>`;
        }
        const children = (node.children || []).map(renderNode).join('');
        return `<li><i class="fas fa-chevron-down"></i> <i class="far fa-folder-open"></i> ${ovEsc(node.name)}/
            <ul>${children}</ul></li>`;
    }

    container.innerHTML = `<ul>${renderNode(tree)}</ul>`;
}

// ==========================================
// INFERENCE TEST — per l'encadrant's request: try a SPECIFIC completed run's
// own adapter directly, separate from Deploy (which changes the shared,
// live inference_config.yaml the Voice Chatbot's resident engines read).
// Available to both roles — index.html includes this tab unconditionally.
// ==========================================
const itState = {
    modality: 'llm',
    runs: [],
    selectedRunId: null,
    mediaRecorder: null,
    audioChunks: [],
    isRecording: false,
    recordedBlob: null,
};

function itEsc(value) {
    return String(value ?? '').replace(/[&<>"']/g,
        c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

async function initInferenceTestTab() {
    await loadInferenceTestRuns();
}

async function onInferenceTestModalityChange(modality) {
    itState.modality = modality;
    itState.selectedRunId = null;

    document.querySelectorAll('#page-inference-test .it-modality-tab').forEach(tab => {
        tab.classList.toggle('is-active', tab.dataset.modality === modality);
    });
    document.querySelectorAll('#page-inference-test .it-panel').forEach(panel => {
        panel.classList.toggle('is-active', panel.id === `it-panel-${modality}`);
    });
    itSetRunButtonsDisabled(true);
    itHideOutput();

    await loadInferenceTestRuns();
}

function itSetRunButtonsDisabled(disabled) {
    ['it-llm-run-btn', 'it-stt-run-btn', 'it-tts-run-btn'].forEach(id => {
        const btn = document.getElementById(id);
        if (btn) btn.disabled = disabled;
    });
}

async function loadInferenceTestRuns() {
    const list = document.getElementById('it-run-list');
    if (!list) return;

    list.innerHTML = `<div class="it-empty"><i class="fas fa-spinner fa-spin"></i><p>Chargement des runs…</p></div>`;

    try {
        const res = await fetch(`/api/benchmarking/runs/${itState.modality}?eligible_only=true`);
        const data = await res.json();
        if (data.status !== 'success') throw new Error(data.detail || data.message || 'Réponse inattendue');

        itState.runs = data.runs || [];
        renderInferenceTestRunList();
    } catch (err) {
        list.innerHTML = `<div class="it-empty"><i class="fas fa-triangle-exclamation"></i><p>${itEsc(err.message)}</p></div>`;
    }
}

function renderInferenceTestRunList() {
    const list = document.getElementById('it-run-list');
    if (!list) return;

    if (!itState.runs.length) {
        list.innerHTML = `<div class="it-empty">
            <i class="fas fa-inbox"></i>
            <p>Aucun run testable pour cette modalité — lance un entraînement dans Active Training d'abord.</p>
            </div>`;
        return;
    }

    const primaryMetric = { llm: 'best_perplexity', stt: 'best_eval_wer_pct', tts: null }[itState.modality];

    list.innerHTML = itState.runs.map(run => {
        const hp = run.hyperparams || {};
        const isSelected = itState.selectedRunId === run.run_id;
        const metricValue = primaryMetric ? run.metrics?.[primaryMetric] : null;

        const bits = [];
        if (hp.model_id) bits.push(itEsc(hp.model_id));
        if (metricValue != null) bits.push(`${primaryMetric}=${itEsc(metricValue)}`);

        return `
        <div class="it-run ${isSelected ? 'is-selected' : ''}" onclick="selectInferenceTestRun('${itEsc(run.run_id)}')">
            <div class="it-run-id">${itEsc(run.run_id)}</div>
            <div class="it-run-meta">${bits.join(' · ') || 'Aucune métadonnée'}</div>
        </div>`;
    }).join('');
}

function selectInferenceTestRun(runId) {
    itState.selectedRunId = runId;
    renderInferenceTestRunList();
    itSetRunButtonsDisabled(false);
    itHideOutput();
}

function itHideOutput() {
    const pill = document.getElementById('it-status-pill');
    const resolved = document.getElementById('it-resolved');
    const result = document.getElementById('it-result');
    if (pill) pill.style.display = 'none';
    if (resolved) resolved.style.display = 'none';
    if (result) result.style.display = 'none';
}

function itSetStatus(kind, text) {
    const pill = document.getElementById('it-status-pill');
    const label = document.getElementById('it-status-text');
    if (!pill || !label) return;
    pill.style.display = 'flex';
    pill.classList.remove('is-error', 'is-busy');
    if (kind === 'error') pill.classList.add('is-error');
    if (kind === 'busy') pill.classList.add('is-busy');
    label.textContent = text;
}

function itShowResolved(resolved) {
    const el = document.getElementById('it-resolved');
    if (!el || !resolved) return;
    const lines = [
        `run_id: ${resolved.run_id}`,
        `base_model_id: ${resolved.base_model_id || '(config default)'}`,
        `adapter_path: ${resolved.adapter_path}`,
    ];
    if (resolved.architecture) lines.push(`architecture: ${resolved.architecture}`);
    el.textContent = lines.join('\n');
    el.style.display = 'block';
}

// Shared by all three run*InferenceTest() functions below — same 409/400
// error-shape handling this project's error-message fix already established
// (data.detail is FastAPI's own HTTPException shape; data.message is this
// project's own JSONResponse shape — check both, never just one).
async function itHandleResponse(res, onSuccess) {
    const data = await res.json();
    if (data.status !== 'success') {
        // On a 409, data.active/data.active_sweep (from GpuBusyError's own
        // payload) carry the conflicting run's status_dict() — the message
        // text alone already names it, so nothing further to extract here.
        const reason = data.detail || data.message || 'Réponse inattendue';
        itSetStatus(res.status === 409 ? 'busy' : 'error', reason);
        return;
    }
    onSuccess(data);
}

async function runLlmInferenceTest() {
    if (!itState.selectedRunId) return;
    const input = document.getElementById('it-llm-input');
    const message = input ? input.value.trim() : '';
    if (!message) { itSetStatus('error', 'Écris un message avant de lancer le test.'); return; }

    itHideOutput();
    itSetStatus('loading', 'Chargement du modèle et génération en cours…');

    try {
        const res = await fetch(`/api/inference-test/llm/${itState.selectedRunId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ message }),
        });
        await itHandleResponse(res, (data) => {
            itSetStatus('success', 'Terminé');
            itShowResolved(data.resolved);
            const result = document.getElementById('it-result');
            if (result) { result.textContent = data.reply; result.style.display = 'block'; }
        });
    } catch (err) {
        itSetStatus('error', 'Erreur de connexion : ' + err.message);
    }
}

async function itToggleMicRecording() {
    const micBtn = document.getElementById('it-mic-btn');
    const micStatus = document.getElementById('it-mic-status');

    if (!itState.isRecording) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
            itState.mediaRecorder = new MediaRecorder(stream);
            itState.audioChunks = [];
            itState.mediaRecorder.ondataavailable = (event) => itState.audioChunks.push(event.data);
            itState.mediaRecorder.onstop = () => {
                itState.mediaRecorder.stream.getTracks().forEach(track => track.stop());
                itState.recordedBlob = new Blob(itState.audioChunks, { type: 'audio/webm' });
                if (micStatus) micStatus.textContent = 'Extrait enregistré — prêt à tester';
            };
            itState.mediaRecorder.start();
            itState.isRecording = true;
            if (micBtn) micBtn.classList.add('is-recording');
            if (micStatus) micStatus.textContent = 'Enregistrement… clique pour arrêter';
        } catch (error) {
            itSetStatus('error', 'Micro inaccessible : ' + error.message);
        }
    } else {
        itState.mediaRecorder.stop();
        itState.isRecording = false;
        if (micBtn) micBtn.classList.remove('is-recording');
    }
}

async function runSttInferenceTest() {
    if (!itState.selectedRunId) return;
    if (!itState.recordedBlob) { itSetStatus('error', 'Enregistre un extrait audio avant de lancer le test.'); return; }

    itHideOutput();
    itSetStatus('loading', 'Chargement du modèle et transcription en cours…');

    try {
        const formData = new FormData();
        formData.append('file', itState.recordedBlob, 'recording.webm');
        const res = await fetch(`/api/inference-test/stt/${itState.selectedRunId}`, {
            method: 'POST',
            body: formData,
        });
        await itHandleResponse(res, (data) => {
            itSetStatus('success', 'Terminé');
            itShowResolved(data.resolved);
            const result = document.getElementById('it-result');
            if (result) { result.textContent = data.transcription; result.style.display = 'block'; }
        });
    } catch (err) {
        itSetStatus('error', 'Erreur de connexion : ' + err.message);
    }
}

async function runTtsInferenceTest() {
    if (!itState.selectedRunId) return;
    const input = document.getElementById('it-tts-input');
    const text = input ? input.value.trim() : '';
    if (!text) { itSetStatus('error', 'Écris un texte avant de lancer le test.'); return; }

    itHideOutput();
    itSetStatus('loading', 'Chargement du modèle et synthèse en cours… (peut prendre plusieurs minutes sur CPU)');

    try {
        const res = await fetch(`/api/inference-test/tts/${itState.selectedRunId}`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text }),
        });
        await itHandleResponse(res, (data) => {
            itSetStatus('success', 'Terminé');
            itShowResolved(data.resolved);
            const result = document.getElementById('it-result');
            if (result) {
                result.innerHTML = `<audio controls src="${itEsc(data.audio_path)}"></audio>`;
                result.style.display = 'block';
            }
        });
    } catch (err) {
        itSetStatus('error', 'Erreur de connexion : ' + err.message);
    }
}


// ============================================================================
// EVALUATION Interface Functions - SIMPLE VERSION
// Just show training metrics when model is selected
// ============================================================================

let currentTrainedModels = [];

/**
 * Load trained models for selected model type
 */
async function loadTrainedModels() {
    const modelType = document.getElementById('eval-model-type').value;
    const trainedModelSelect = document.getElementById('eval-trained-model');
    
    // Reset
    trainedModelSelect.innerHTML = '<option value="">-- Sélectionner un modèle --</option>';
    document.getElementById('eval-results-container').style.display = 'none';
    currentTrainedModels = [];
    
    if (!modelType) return;
    
    try {
        const response = await fetch(`/api/evaluation/trained-models/${modelType}`);
        const data = await response.json();
        
        if (data.status === 'success' && data.trained_models.length > 0) {
            currentTrainedModels = data.trained_models;
            
            data.trained_models.forEach((model, index) => {
                const option = document.createElement('option');
                option.value = index;  // Use index to reference the model
                option.textContent = model.run_id;
                trainedModelSelect.appendChild(option);
            });
        } else {
            trainedModelSelect.innerHTML = '<option value="">Aucun modèle entrainé trouvé</option>';
        }
        
    } catch (error) {
        console.error('Error loading trained models:', error);
        showEvaluationError('Erreur lors du chargement des modèles: ' + error.message);
    }
}

/**
 * Show metrics when model is selected
 */
function showModelMetrics() {
    const modelIndex = document.getElementById('eval-trained-model').value;
    
    if (!modelIndex || modelIndex === '') {
        document.getElementById('eval-results-container').style.display = 'none';
        return;
    }
    
    const model = currentTrainedModels[parseInt(modelIndex)];
    if (!model) return;
    
    const metrics = model.metrics || {};
    const modelType = model.model_type;
    
    // Show main metrics
    const mainMetricsHtml = [];
    
    // Add metrics based on what's available
    if (metrics.accuracy !== undefined) {
        mainMetricsHtml.push(createMetricCard('Accuracy', metrics.accuracy, '%', 'success'));
    }
    if (metrics.precision !== undefined) {
        mainMetricsHtml.push(createMetricCard('Precision', metrics.precision, '%', 'success'));
    }
    if (metrics.recall !== undefined) {
        mainMetricsHtml.push(createMetricCard('Recall', metrics.recall, '%', 'success'));
    }
    if (metrics.f1_score !== undefined) {
        mainMetricsHtml.push(createMetricCard('F1-Score', metrics.f1_score, '%', 'success'));
    }
    if (metrics.wer !== undefined) {
        mainMetricsHtml.push(createMetricCard('WER', metrics.wer, '%', 'warning'));
    }
    if (metrics.cer !== undefined) {
        mainMetricsHtml.push(createMetricCard('CER', metrics.cer, '%', 'warning'));
    }
    if (metrics.perplexity !== undefined) {
        mainMetricsHtml.push(createMetricCard('Perplexity', metrics.perplexity, '', 'info'));
    }
    if (metrics.eval_loss !== undefined) {
        mainMetricsHtml.push(createMetricCard('Eval Loss', metrics.eval_loss, '', 'info'));
    }
    if (metrics.mel_loss !== undefined) {
        mainMetricsHtml.push(createMetricCard('Mel Loss', metrics.mel_loss, '', 'info'));
    }
    
    // If no metrics, show message
    if (mainMetricsHtml.length === 0) {
        mainMetricsHtml.push(`
            <div class="alert alert-info" style="grid-column: 1 / -1;">
                <i class="fas fa-info-circle"></i>
                <div>
                    <strong>Aucune métrique trouvée</strong>
                    <p>Les métriques d'entraînement n'ont pas été sauvegardées pour ce modèle.</p>
                </div>
            </div>
        `);
    }
    
    document.getElementById('eval-main-metrics').innerHTML = mainMetricsHtml.join('');
    
    // Show model info
    const detailedMetricsHtml = [];
    detailedMetricsHtml.push(`<div class="metric-item"><strong>Modèle:</strong> ${model.run_id}</div>`);
    detailedMetricsHtml.push(`<div class="metric-item"><strong>Type:</strong> ${modelType.toUpperCase()}</div>`);
    detailedMetricsHtml.push(`<div class="metric-item"><strong>Chemin adapter:</strong> ${model.adapter_path}</div>`);
    
    if (metrics.best_checkpoint) {
        detailedMetricsHtml.push(`<div class="metric-item"><strong>Meilleur checkpoint:</strong> ${metrics.best_checkpoint}</div>`);
    }
    
    if (metrics.note) {
        detailedMetricsHtml.push(`<div class="metric-item" style="grid-column: 1 / -1; color: #e67e22;"><strong>Note:</strong> ${metrics.note}</div>`);
    }
    
    document.getElementById('eval-detailed-metrics').innerHTML = detailedMetricsHtml.join('');
    
    // Hide samples section
    document.getElementById('eval-samples-container').innerHTML = `
        <p style="color: #7f8c8d; text-align: center; padding: 20px;">
            <i class="fas fa-info-circle"></i><br><br>
            Les métriques d'entraînement sont affichées ci-dessus.<br>
            Pour voir les prédictions détaillées, lancez une évaluation complète avec un jeu de test.
        </p>
    `;
    
    // Show results
    document.getElementById('eval-results-container').style.display = 'block';
}

/**
 * Create metric card HTML
 */
function createMetricCard(label, value, unit, type = '') {
    return `
        <div class="metric-card ${type}">
            <div class="metric-label">${label}</div>
            <div>
                <span class="metric-value">${value.toFixed(2)}</span>
                <span class="metric-unit">${unit}</span>
            </div>
        </div>
    `;
}

/**
 * Show evaluation error
 */
function showEvaluationError(message) {
    document.getElementById('eval-error-message').textContent = message;
    document.getElementById('eval-error').style.display = 'flex';
}

/**
 * Export evaluation results as JSON
 */
function exportEvaluationJSON() {
    if (!currentEvaluationResult) {
        alert('Aucun résultat à exporter');
        return;
    }
    
    const dataStr = JSON.stringify(currentEvaluationResult, null, 2);
    const dataBlob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(dataBlob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `evaluation_${currentEvaluationResult.model_type}_${currentEvaluationResult.trained_model_run_id}_${Date.now()}.json`;
    link.click();
    URL.revokeObjectURL(url);
}

/**
 * Export evaluation metrics as CSV
 */
function exportEvaluationCSV() {
    if (!currentEvaluationResult) {
        alert('Aucun résultat à exporter');
        return;
    }
    
    const metrics = currentEvaluationResult.metrics;
    let csv = 'Metric,Value\n';
    
    for (const [key, value] of Object.entries(metrics)) {
        if (typeof value === 'number') {
            csv += `${key},${value}\n`;
        }
    }
    
    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `metrics_${currentEvaluationResult.model_type}_${currentEvaluationResult.trained_model_run_id}_${Date.now()}.csv`;
    link.click();
    URL.revokeObjectURL(url);
}
