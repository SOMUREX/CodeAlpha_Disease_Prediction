// Aegis Clinical Classification Engine Data Schemas (Simulator Fallback Weights)
const modelDatasets = {
    heart: {
        title: "Heart Disease (UCI Cleaveland)",
        entropy: 0.284,
        precision: "89.4%",
        attributes: [
            { id: "age", name: "Age", min: 20, max: 80, val: 54, step: 1, unit: "yrs", weight: 0.04 },
            { id: "trestbps", name: "Resting Blood Pressure", min: 90, max: 200, val: 130, step: 2, unit: "mmHg", weight: 0.015 },
            { id: "chol", name: "Serum Cholesterol", min: 120, max: 560, val: 240, step: 5, unit: "mg/dl", weight: 0.008 },
            { id: "thalach", name: "Max Heart Rate Achieved", min: 70, max: 220, val: 150, step: 2, unit: "bpm", weight: -0.03 },
            { id: "oldpeak", name: "ST Depression (oldpeak)", min: 0.0, max: 6.2, val: 1.0, step: 0.1, unit: "", weight: 0.4 },
            { id: "cp", name: "Chest Pain Type", min: 0, max: 3, val: 1, step: 1, unit: "lvl", weight: 0.45 },
            { id: "exang", name: "Exercise Induced Angina", min: 0, max: 1, val: 0, step: 1, unit: "0/1", weight: 0.6 }
        ],
        bias: -1.2
    },
    diabetes: {
        title: "Diabetes (UCI Pima Indians)",
        entropy: 0.358,
        precision: "86.2%",
        attributes: [
            { id: "glucose", name: "Plasma Glucose Concentration", min: 40, max: 200, val: 120, step: 2, unit: "mg/dL", weight: 0.035 },
            { id: "bmi", name: "Body Mass Index (BMI)", min: 15.0, max: 67.0, val: 32.0, step: 0.5, unit: "kg/m²", weight: 0.08 },
            { id: "bp", name: "Diastolic Blood Pressure", min: 40, max: 122, val: 70, step: 2, unit: "mmHg", weight: 0.008 },
            { id: "pedigree", name: "Diabetes Pedigree Function", min: 0.08, max: 2.42, val: 0.47, step: 0.01, unit: "", weight: 1.8 },
            { id: "age", name: "Age", min: 21, max: 81, val: 33, step: 1, unit: "yrs", weight: 0.02 },
            { id: "pregnancies", name: "Pregnancies", min: 0, max: 17, val: 3, step: 1, unit: "", weight: 0.12 }
        ],
        bias: -6.8
    },
    cancer: {
        title: "Breast Cancer (UCI Wisconsin)",
        entropy: 0.114,
        precision: "98.2%",
        attributes: [
            { id: "mean_radius", name: "Mean Radius", min: 6.0, max: 28.0, val: 14.0, step: 0.1, unit: "mm", weight: 0.45 },
            { id: "mean_texture", name: "Mean Texture", min: 9.0, max: 39.0, val: 19.0, step: 0.2, unit: "", weight: 0.18 },
            { id: "mean_perimeter", name: "Mean Perimeter", min: 43.0, max: 188, val: 90, step: 1, unit: "mm", weight: 0.08 },
            { id: "mean_area", name: "Mean Area", min: 143, max: 2501, val: 650, step: 10, unit: "px", weight: 0.004 },
            { id: "mean_smoothness", name: "Mean Smoothness", min: 0.05, max: 0.16, val: 0.09, step: 0.01, unit: "", weight: 12.0 },
            { id: "mean_concavity", name: "Mean Concavity", min: 0.0, max: 0.43, val: 0.08, step: 0.01, unit: "", weight: 15.0 }
        ],
        bias: -18.5
    }
};

// Global App State
let activeModelKey = 'heart';
let activeAlgorithm = 'svm';
const inputsState = {};
let isBackendActive = false;
let backendMetrics = null;

const BACKEND_URL = "http://127.0.0.1:5000";

// On Boot: Check server status, then initialize
document.addEventListener("DOMContentLoaded", async () => {
    await checkBackendStatus();
    loadModel(activeModelKey);
});

// Check if Python Flask server is active
async function checkBackendStatus() {
    const badge = document.getElementById("connection-status-badge");
    try {
        const response = await fetch(`${BACKEND_URL}/health`, { method: 'GET' });
        if (response.ok) {
            isBackendActive = true;
            badge.innerText = "LIVE ML ACTIVE";
            badge.style.backgroundColor = "rgba(52, 211, 153, 0.15)";
            badge.style.color = "var(--color-emerald)";
            badge.style.borderColor = "rgba(52, 211, 153, 0.3)";
            
            // Load live validation metrics
            await loadBackendMetrics();
            console.log("Aegis Backend successfully linked on port 5000.");
        } else {
            throw new Error("Server health check failed");
        }
    } catch (e) {
        isBackendActive = false;
        badge.innerText = "SIMULATOR FALLBACK";
        badge.style.backgroundColor = "rgba(255, 255, 255, 0.05)";
        badge.style.color = "var(--color-zinc-text)";
        badge.style.borderColor = "var(--border-glass)";
        console.warn("Aegis Flask Server offline. Initializing fallback client-side simulation.");
    }
}

// Fetch metrics from backend
async function loadBackendMetrics() {
    try {
        const response = await fetch(`${BACKEND_URL}/metrics`);
        if (response.ok) {
            backendMetrics = await response.json();
        }
    } catch (e) {
        console.error("Failed to load real model metrics from backend:", e);
    }
}

// Load the selected model schema
function loadModel(modelKey) {
    activeModelKey = modelKey;
    const model = modelDatasets[modelKey];
    
    // Clear and build sliders
    const container = document.getElementById("sliders-container");
    container.innerHTML = "";
    
    // Initialize input values in local state
    model.attributes.forEach(attr => {
        inputsState[attr.id] = attr.val;
        
        // Build slider elements
        const wrapper = document.createElement("div");
        wrapper.className = "slider-wrapper";
        
        wrapper.innerHTML = `
            <div class="slider-label-row">
                <span class="slider-name">${attr.name}</span>
                <span class="slider-val-box" id="val-display-${attr.id}">${attr.val} ${attr.unit}</span>
            </div>
            <input type="range" 
                   id="slider-input-${attr.id}" 
                   class="console-range-input" 
                   min="${attr.min}" 
                   max="${attr.max}" 
                   value="${attr.val}" 
                   step="${attr.step}" 
                   oninput="updateSliderValue('${attr.id}', this.value, '${attr.unit}')">
        `;
        container.appendChild(wrapper);
    });

    // Update selectors
    document.getElementById("model-selector").value = modelKey;

    // Update metrics headers (from live backend if active, else fallback defaults)
    if (isBackendActive && backendMetrics && backendMetrics[modelKey] && backendMetrics[modelKey][activeAlgorithm]) {
        const stats = backendMetrics[modelKey][activeAlgorithm];
        document.getElementById("entropy-val").innerText = model.entropy; // Keep default entropy index or mock
        document.getElementById("precision-val").innerText = `${(stats.precision * 100).toFixed(1)}%`;
        
        // Update feature importance displays dynamically based on live training metrics
        updateFeatureImportancesUI(stats.feature_importances);
    } else {
        document.getElementById("entropy-val").innerText = model.entropy;
        document.getElementById("precision-val").innerText = model.precision;
    }

    // Highlight step guide
    setStepGuideActive(1);
    
    // Refresh JSON view and run initial inference
    updateTelemetryJSON();
    runClassifierInference();
}

// Update the right-side feature importance progress bars based on ML weights
function updateFeatureImportancesUI(importances) {
    if (!importances) return;
    
    const progressBars = document.querySelectorAll(".floating-analysis-card .progress-bar");
    const statRows = document.querySelectorAll(".floating-analysis-card .analysis-stat-row");
    
    // Sort importance features to map them to the 3 visual progress bars
    const sorted = Object.entries(importances).sort((a, b) => b[1] - a[1]);
    
    // Bar 1: Highest Importance
    if (sorted[0] && statRows[0] && progressBars[0]) {
        statRows[0].querySelector("span:first-child").innerText = `Primary feature (${sorted[0][0]})`;
        statRows[0].querySelector(".value-text").innerText = sorted[0][1].toFixed(3);
        progressBars[0].style.width = `${sorted[0][1] * 100}%`;
    }
    // Bar 2: Secondary Importance
    if (sorted[1] && statRows[1] && progressBars[1]) {
        statRows[1].querySelector("span:first-child").innerText = `Secondary feature (${sorted[1][0]})`;
        statRows[1].querySelector(".value-text").innerText = `READY (${sorted[1][1].toFixed(3)})`;
        progressBars[1].style.width = `${sorted[1][1] * 100}%`;
    }
    // Bar 3: Third feature
    if (sorted[2] && statRows[2] && progressBars[2]) {
        statRows[2].querySelector("span:first-child").innerText = `Tertiary feature (${sorted[2][0]})`;
        statRows[2].querySelector(".value-text").innerText = sorted[2][1].toFixed(3);
        progressBars[2].style.width = `${sorted[2][1] * 100}%`;
    }
}

// Switch algorithm
function switchAlgorithm(algoKey, element) {
    activeAlgorithm = algoKey;
    
    // Update active class on buttons
    document.querySelectorAll(".algo-pill").forEach(pill => {
        pill.classList.remove("active");
    });
    element.classList.add("active");

    setStepGuideActive(3);

    // Refresh model accuracy displays if backend active
    if (isBackendActive && backendMetrics && backendMetrics[activeModelKey] && backendMetrics[activeModelKey][algoKey]) {
        const stats = backendMetrics[activeModelKey][algoKey];
        document.getElementById("precision-val").innerText = `${(stats.precision * 100).toFixed(1)}%`;
        updateFeatureImportancesUI(stats.feature_importances);
    }

    // Run inference calculation
    runClassifierInference();
}

// Handles switching model from dropdown
function switchModel(modelKey) {
    loadModel(modelKey);
}

// Handles switching model from bento grid click
function loadModelFromBento(modelKey) {
    loadModel(modelKey);
    // Smooth scroll to sandbox
    const sandboxEl = document.getElementById("sandbox");
    if (sandboxEl) {
        sandboxEl.scrollIntoView({ behavior: 'smooth' });
    }
}

// Handle Slider Input Adjustments
function updateSliderValue(id, value, unit) {
    inputsState[id] = parseFloat(value);
    document.getElementById(`val-display-${id}`).innerText = `${value} ${unit}`;
    
    setStepGuideActive(2);
    updateTelemetryJSON();
    runClassifierInference(); // Run instantly on drag for responsiveness
}

// Update JSON panel code view
function updateTelemetryJSON() {
    const codeElement = document.getElementById("json-payload-view");
    codeElement.innerText = JSON.stringify(inputsState, null, 2);
}

// Copy JSON output
function copyTelemetryPayload() {
    const copyText = JSON.stringify(inputsState, null, 2);
    navigator.clipboard.writeText(copyText).then(() => {
        const btn = document.querySelector(".copy-payload-btn");
        btn.innerText = "Copied!";
        setTimeout(() => {
            btn.innerText = "Copy";
        }, 1500);
    });
}

// Set step progress UI indicator
function setStepGuideActive(stepNumber) {
    document.querySelectorAll(".step-guide-item").forEach((item, index) => {
        if (index + 1 <= stepNumber) {
            item.classList.add("active");
        } else {
            item.classList.remove("active");
        }
    });
}

// MAIN INFERENCE CONTROLLER (FLASK FETCH / SIMULATOR FALLBACK)
async function runClassifierInference() {
    let percent = 0;
    
    // Status text trigger
    const statusText = document.querySelector(".status-tag-text");
    const indicatorDot = document.querySelector(".status-indicator-dot");
    statusText.innerText = "COMPUTING INFERENCE...";
    indicatorDot.style.backgroundColor = "#eab308"; // yellow computation dot

    if (isBackendActive) {
        try {
            const response = await fetch(`${BACKEND_URL}/predict`, {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    model: activeModelKey,
                    algorithm: activeAlgorithm,
                    features: inputsState
                })
            });
            
            if (response.ok) {
                const resData = await response.json();
                percent = Math.round(resData.probability * 100);
            } else {
                throw new Error("Backend response error");
            }
        } catch (e) {
            console.error("Backend prediction request failed, falling back to simulator:", e);
            percent = runSimulatorInference();
        }
    } else {
        percent = runSimulatorInference();
    }

    // Render results on UI
    updateResultUI(percent);

    // Reset status bar dot
    setTimeout(() => {
        statusText.innerText = "ENGINE SYNCHRONIZED";
        indicatorDot.style.backgroundColor = "var(--color-emerald)";
    }, 400);
}

// Fallback: Local Client-side Simulator Inference
function runSimulatorInference() {
    const model = modelDatasets[activeModelKey];
    
    // Calculate linear decision score
    let score = model.bias;
    model.attributes.forEach(attr => {
        const currentVal = inputsState[attr.id];
        score += currentVal * attr.weight;
    });

    // Map score using Sigmoid (0 to 1 probability)
    let probability = 1 / (1 + Math.exp(-score));

    // Modulate probability based on algorithm characteristics
    if (activeAlgorithm === 'svm') {
        if (probability > 0.5) {
            probability = 0.5 + 0.5 * Math.pow((probability - 0.5) * 2, 0.7);
        } else {
            probability = 0.5 - 0.5 * Math.pow((0.5 - probability) * 2, 0.7);
        }
    } else if (activeAlgorithm === 'randomforest') {
        probability = Math.round(probability * 10) / 10;
    } else if (activeAlgorithm === 'xgboost') {
        probability = probability + 0.05 * Math.sin(probability * Math.PI * 2);
        probability = Math.min(Math.max(probability, 0.01), 0.99);
    }

    return Math.min(Math.max(Math.round(probability * 100), 0), 100);
}

// Render inference results on the UI Elements
function updateResultUI(percent) {
    const gaugeFill = document.getElementById("gauge-fill-circle");
    const resultValText = document.getElementById("prediction-result-val");
    const riskBadge = document.getElementById("risk-badge");
    const riskBadgeText = document.getElementById("risk-badge-text");
    const iconWrapper = document.getElementById("risk-badge-icon-wrapper");

    // Gauge circle radius is 40, circumference is 251.2
    const offset = 251.2 - (percent / 100) * 251.2;
    gaugeFill.style.strokeDashoffset = offset;
    resultValText.innerText = `${percent}%`;

    // Trigger gauge path glowing based on risk level
    if (percent > 50) {
        gaugeFill.style.stroke = "#ef4444"; // red warning glow
    } else {
        gaugeFill.style.stroke = "var(--color-emerald)"; // emerald stable glow
    }

    // Update Verdict Badge styling & dynamic icon swaps
    if (percent >= 50) {
        riskBadge.className = "risk-verdict-badge high-risk";
        riskBadgeText.innerText = "Elevated Risk / Action Req.";
        iconWrapper.innerHTML = '<i data-lucide="alert-triangle" class="badge-icon"></i>';
    } else {
        riskBadge.className = "risk-verdict-badge low-risk";
        riskBadgeText.innerText = "Normal / Low Risk";
        iconWrapper.innerHTML = '<i data-lucide="check-circle" class="badge-icon"></i>';
    }
    
    // Remap newly inserted icons safely
    lucide.createIcons();
}
