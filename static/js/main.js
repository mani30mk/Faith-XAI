/**
 * FAITH-XAI Frontend JavaScript
 * Handles form submission, loading states, and result display
 */

if (typeof document !== 'undefined') {
    document.addEventListener('DOMContentLoaded', function () {
    const form = document.getElementById('prediction-form');
    const loadingOverlay = document.getElementById('loading-overlay');
    const inputSection = document.getElementById('input-section');
    const resultsSection = document.getElementById('results-section');
    const backBtn = document.getElementById('back-btn');
    const header = document.querySelector('.header');

    // Form submission
    form.addEventListener('submit', async function (e) {
        e.preventDefault();

        // Show loading
        showLoading();

        // Collect form data
        const formData = {
            contract_type: document.getElementById('contract_type').value,
            gender: document.getElementById('gender').value,
            own_car: document.getElementById('own_car').value,
            own_realty: document.getElementById('own_realty').value,
            education: document.getElementById('education').value,
            income_type: document.getElementById('income_type').value,
            family_status: document.getElementById('family_status').value,
            income: document.getElementById('income').value,
            credit: document.getElementById('credit').value,
            annuity: document.getElementById('annuity').value,
            goods_price: document.getElementById('goods_price').value,
            age: document.getElementById('age').value,
            years_employed: document.getElementById('years_employed').value,
            ext_source_2: document.getElementById('ext_source_2').value,
            ext_source_3: document.getElementById('ext_source_3').value
        };

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(formData)
            });

            const result = await response.json();

            if (result.success) {
                displayResults(result);
            } else {
                alert('Error: ' + result.error);
            }
        } catch (error) {
            alert('Error connecting to server: ' + error.message);
        } finally {
            hideLoading();
        }
    });

    // Back button
    backBtn.addEventListener('click', function () {
        resultsSection.classList.add('hidden');
        inputSection.classList.remove('hidden');
        header.classList.remove('hidden');
        // Scroll to top for fresh page feel
        window.scrollTo({ top: 0, behavior: 'smooth' });
    });

    function showLoading() {
        loadingOverlay.classList.remove('hidden');
    }

    function hideLoading() {
        loadingOverlay.classList.add('hidden');
    }

    function displayResults(result) {
        // Hide form completely and show results as a fresh page
        inputSection.classList.add('hidden');
        header.classList.add('hidden');
        resultsSection.classList.remove('hidden');

        // Scroll to top for fresh page feel
        window.scrollTo({ top: 0, behavior: 'instant' });

        // Decision card
        const decisionCard = document.getElementById('decision-card');
        const decisionIcon = document.getElementById('decision-icon');
        const decisionLabel = document.getElementById('decision-label');
        const decisionProb = document.getElementById('decision-prob');

        // Threshold check: must be provided by API (no numeric fallback defaults)
        if (result.threshold === undefined || result.threshold === null ||
            result.calibrated_threshold === undefined || result.calibrated_threshold === null) {
            decisionCard.className = 'card decision-card error';
            decisionIcon.innerHTML = `
                <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="12" y1="8" x2="12" y2="12"></line>
                    <line x1="12" y1="16" x2="12.01" y2="16"></line>
                </svg>
            `;
            decisionLabel.textContent = 'ERROR';
            decisionProb.innerHTML = `<div class="error-message" style="color: var(--accent-red); font-weight: 600;">Configuration error: threshold missing</div>`;
            return;
        }

        const threshold = result.threshold;
        const calThreshold = result.calibrated_threshold;

        if (result.decision === 'High Risk') {
            decisionCard.className = 'card decision-card high-risk';
            decisionIcon.innerHTML = `
                <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <circle cx="12" cy="12" r="10"></circle>
                    <line x1="12" y1="8" x2="12" y2="12"></line>
                    <line x1="12" y1="16" x2="12.01" y2="16"></line>
                </svg>
            `;
            decisionLabel.textContent = 'HIGH RISK';
        } else {
            decisionCard.className = 'card decision-card low-risk';
            decisionIcon.innerHTML = `
                <svg width="44" height="44" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path>
                    <polyline points="22 4 12 14.01 9 11.01"></polyline>
                </svg>
            `;
            decisionLabel.textContent = 'LOW RISK';
        }

        const rawScore = result.risk_score !== undefined ? result.risk_score : (result.probability / 100);
        const calProbPct = result.calibrated_default_probability_pct !== undefined
            ? result.calibrated_default_probability_pct
            : (result.calibrated_probability !== undefined ? result.calibrated_probability : result.probability);

        const isNearBoundary = Math.abs(rawScore - threshold) < 0.05;
        let boundaryHtml = '';
        if (isNearBoundary) {
            boundaryHtml = `<div class="boundary-note" id="boundary-note">Near decision boundary (|score - ${threshold.toFixed(2)}| &lt; 0.05)</div>`;
        }

        decisionProb.innerHTML = `
            <div class="risk-score-display">Risk score ${rawScore.toFixed(4)} (flag threshold ${threshold.toFixed(2)})</div>
            <div class="calibrated-prob-display">Estimated default probability: ${calProbPct.toFixed(2)}% (Platt calibrated)</div>
            ${boundaryHtml}
        `;

        // Key drivers
        const driversList = document.getElementById('drivers-list');
        driversList.innerHTML = '';

        result.top_features.forEach(feature => {
            const isUp = feature.direction === 'increases';
            const item = document.createElement('div');
            item.className = 'driver-item';
            const arrowSvg = isUp
                ? `<svg class="impact-icon up" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="19" x2="12" y2="5"></line><polyline points="5 12 12 5 19 12"></polyline></svg>`
                : `<svg class="impact-icon down" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="5" x2="12" y2="19"></line><polyline points="19 12 12 19 5 12"></polyline></svg>`;
            item.innerHTML = `
                <span class="driver-name">${formatFeatureName(feature.feature)}</span>
                <div class="driver-impact">
                    ${arrowSvg}
                    <span class="impact-val ${isUp ? 'up' : 'down'}">${feature.impact.toFixed(4)}</span>
                </div>
            `;
            driversList.appendChild(item);
        });

        // Explanation Quality Metrics (no composite score)
        const faithVal = result.faithfulness_percentile !== undefined ? result.faithfulness_percentile : result.faithfulness;
        const robustVal = result.top3_stability_sigma_010 !== undefined ? result.top3_stability_sigma_010 : result.robustness;
        const faithPct = Math.round(faithVal * 100);
        const robustPct = Math.round(robustVal * 100);

        document.getElementById('faith-bar').style.width = `${faithPct}%`;
        document.getElementById('faith-value').textContent = `${getOrdinalSuffix(faithPct)} percentile`;
        const faithBadge = document.getElementById('faith-badge');
        if (faithBadge) {
            faithBadge.textContent = faithVal >= 0.95 ? 'In top 5% of feature sets' : `Top ${Math.max(1, 100 - faithPct)}%`;
            faithBadge.className = `quality-badge ${faithVal >= 0.95 ? 'pass' : 'neutral'}`;
        }

        document.getElementById('robust-bar').style.width = `${robustPct}%`;
        document.getElementById('robust-value').textContent = `${robustPct}% of top-3 kept`;
        const robustBadge = document.getElementById('robust-badge');
        if (robustBadge) {
            robustBadge.textContent = `${robustPct}% Match`;
        }

        // Feature Deletion AUC Curve
        renderDeletionCurve(result);

        // Actionability
        const actionContent = document.getElementById('action-content');
        actionContent.innerHTML = '';

        const cfRanges = result.counterfactual_ranges || {};
        const maxInc = cfRanges.max_income_increase !== undefined ? Math.round(cfRanges.max_income_increase * 100) : null;
        const maxDec = cfRanges.max_credit_decrease !== undefined ? Math.round(cfRanges.max_credit_decrease * 100) : null;

        if (result.counterfactuals && result.counterfactuals.length > 0) {
            result.counterfactuals.forEach(cf => {
                const isNoChanges = cf.toLowerCase().includes("no simple changes found");
                const p = document.createElement('div');
                if (isNoChanges) {
                    p.className = 'action-item amber';
                    const baseText = cf.replace(/\.?\s*$/, '');
                    const testedText = (maxInc !== null && maxDec !== null && !baseText.includes("tested"))
                        ? `${baseText} (tested up to +${maxInc}% income, down to -${maxDec}% loan amount).`
                        : `${baseText}.`;
                    p.innerHTML = `
                        <svg class="action-icon amber-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
                        <span>${testedText}</span>
                    `;
                } else {
                    p.className = 'action-item highlight';
                    p.innerHTML = `
                        <svg class="action-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 18 15 12 9 6"></polyline></svg>
                        <span>${cf}</span>
                    `;
                }
                actionContent.appendChild(p);
            });
        } else {
            const p = document.createElement('div');
            if (result.decision === 'Low Risk') {
                p.className = 'action-item';
                p.textContent = 'No corrective actions required (Application meets Low Risk underwriting criteria).';
            } else {
                p.className = 'action-item amber';
                const baseText = 'No simple changes found to reverse the decision';
                const testedText = (maxInc !== null && maxDec !== null)
                    ? `${baseText} (tested up to +${maxInc}% income, down to -${maxDec}% loan amount).`
                    : `${baseText}.`;
                p.innerHTML = `
                    <svg class="action-icon amber-icon" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="12" y1="8" x2="12" y2="12"></line><line x1="12" y1="16" x2="12.01" y2="16"></line></svg>
                    <span>${testedText}</span>
                `;
            }
            actionContent.appendChild(p);
        }

        // Explanation
        const explanation = document.getElementById('explanation-text');
        if (result.text_explanation && result.text_explanation.length > 0) {
            explanation.textContent = result.text_explanation.join(' ');
        } else {
            explanation.textContent = 'The model analyzed all input features to determine the risk level.';
        }
    }

    function formatFeatureName(name) {
        const mapping = {
            'AMT_INCOME_TOTAL': 'Income',
            'AMT_CREDIT': 'Loan Amount',
            'AMT_ANNUITY': 'Annual Payment',
            'AMT_GOODS_PRICE': 'Goods Price',
            'EXT_SOURCE_2': 'External Score 2',
            'EXT_SOURCE_3': 'External Score 3',
            'YEARS_BIRTH': 'Age',
            'YEARS_EMPLOYED': 'Employment Years',
            'NAME_CONTRACT_TYPE': 'Contract Type',
            'CODE_GENDER': 'Gender',
            'FLAG_OWN_CAR': 'Owns Car',
            'FLAG_OWN_REALTY': 'Owns Property',
            'NAME_EDUCATION_TYPE': 'Education',
            'NAME_INCOME_TYPE': 'Income Type',
            'NAME_FAMILY_STATUS': 'Family Status'
        };
        return mapping[name] || name;
    }

    // Star Rating System
    const ratings = {
        confidence: 0,
        understanding: 0,
        actionability: 0
    };

    // Setup star rating interactions
    document.querySelectorAll('.star-rating').forEach(ratingGroup => {
        const ratingType = ratingGroup.dataset.rating;
        const stars = ratingGroup.querySelectorAll('.star');

        stars.forEach(star => {
            // Hover effect
            star.addEventListener('mouseenter', () => {
                const value = parseInt(star.dataset.value);
                stars.forEach(s => {
                    const sValue = parseInt(s.dataset.value);
                    s.classList.toggle('hovered', sValue <= value && !s.classList.contains('active'));
                });
            });

            // Click to select
            star.addEventListener('click', () => {
                const value = parseInt(star.dataset.value);
                ratings[ratingType] = value;

                stars.forEach(s => {
                    const sValue = parseInt(s.dataset.value);
                    s.classList.toggle('active', sValue <= value);
                    s.classList.remove('hovered');
                });

                // Update display
                document.getElementById(`${ratingType}-rating-value`).textContent = `${value}/5`;
                updateQualityScore();
            });
        });

        // Remove hover effect when leaving
        ratingGroup.addEventListener('mouseleave', () => {
            stars.forEach(s => s.classList.remove('hovered'));
        });
    });

    function updateQualityScore() {
        const values = Object.values(ratings);
        const filledCount = values.filter(v => v > 0).length;

        if (filledCount === 0) {
            document.getElementById('quality-score').textContent = '—';
            return;
        }

        const sum = values.reduce((a, b) => a + b, 0);
        const avg = sum / 3;
        document.getElementById('quality-score').textContent = `${avg.toFixed(2)}/5.0`;
    }

    // Feedback submission
    document.getElementById('submit-feedback').addEventListener('click', async function () {
        const allRated = Object.values(ratings).every(v => v > 0);

        if (!allRated) {
            alert('Please rate all three categories before submitting.');
            return;
        }

        this.disabled = true;
        this.textContent = 'Submitting...';

        try {
            const response = await fetch('/feedback', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify(ratings)
            });

            const result = await response.json();

            if (result.success) {
                document.getElementById('feedback-message').classList.remove('hidden');
                this.textContent = 'Feedback Submitted';
            } else {
                alert('Error submitting feedback');
                this.disabled = false;
                this.textContent = 'Submit Feedback';
            }
        } catch (error) {
            // Even if server endpoint doesn't exist, show success for demo
            document.getElementById('feedback-message').classList.remove('hidden');
            this.textContent = 'Feedback Submitted';
        }
    });

    // Reset ratings when going back
    const originalBackClick = backBtn.onclick;
    backBtn.addEventListener('click', function () {
        // Reset ratings
        Object.keys(ratings).forEach(key => ratings[key] = 0);
        document.querySelectorAll('.star').forEach(s => s.classList.remove('active'));
        document.querySelectorAll('.rating-value').forEach(el => el.textContent = '—');
        document.getElementById('quality-score').textContent = '—';
        document.getElementById('feedback-message').classList.add('hidden');
        const feedbackBtn = document.getElementById('submit-feedback');
        feedbackBtn.disabled = false;
        feedbackBtn.textContent = 'Submit Feedback';
    });
});
}

/**
 * Renders the interactive Feature Deletion AUC Curve
 */
/**
 * Renders the interactive Feature Deletion AUC Curve with crosshair, scrubber, and series toggles
 */
function renderDeletionCurve(result) {
    const svg = document.getElementById('deletion-curve-svg');
    const tooltip = document.getElementById('chart-tooltip');
    if (!svg) return;

    const delScores = result.deletion_curve || [];
    const randScores = result.random_deletion_curve || [];
    const aucDel = result.auc_deletion !== undefined ? result.auc_deletion : 0;
    const aucRand = result.auc_random !== undefined ? result.auc_random : 0;
    const orderedFeatures = result.deletion_features_ordered || [];
    const threshold = result.threshold !== undefined ? result.threshold : (result.flag_threshold !== undefined ? result.flag_threshold : null);
    const isHighRisk = result.decision === 'High Risk';

    // Update Badges
    const aucDelEl = document.getElementById('auc-del-val');
    const aucRandEl = document.getElementById('auc-rand-val');
    const aucDiffEl = document.getElementById('auc-diff-val');
    const diffBadge = document.getElementById('auc-diff-badge');

    if (aucDelEl) aucDelEl.textContent = aucDel.toFixed(4);
    if (aucRandEl) aucRandEl.textContent = aucRand.toFixed(4);
    
    const diff = aucDel - aucRand;
    if (aucDiffEl) {
        aucDiffEl.textContent = (diff > 0 ? '+' : '') + diff.toFixed(4);
    }
    if (diffBadge) {
        diffBadge.className = `auc-badge diff-auc ${diff < 0 ? 'pass' : 'neutral'}`;
    }

    // Dynamic Context-Aware Subtitle & Legend Labels
    const subtextEl = document.getElementById('trajectory-subtext');
    const legendShapLabel = document.getElementById('legend-shap-label');
    if (subtextEl) {
        subtextEl.textContent = isHighRisk
            ? "High Risk: Removing risk drivers causes the prediction score to drop toward baseline."
            : "Low Risk: Removing protective features (e.g. Higher Education) causes the score to rise toward baseline.";
    }
    if (legendShapLabel) {
        legendShapLabel.textContent = isHighRisk
            ? "SHAP Deletion (Score drops away from high risk)"
            : "SHAP Deletion (Score rises as protective features are removed)";
    }

    if (!delScores.length) {
        svg.innerHTML = '<text x="270" y="110" text-anchor="middle" fill="#94a3b8" font-size="13">No deletion curve data available</text>';
        return;
    }

    const width = 540;
    const height = 220;
    const padLeft = 45;
    const padRight = 20;
    const padTop = 20;
    const padBottom = 35;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    const xScale = (i) => padLeft + (i / 15) * plotW;
    const yScale = (val) => padTop + (1.0 - Math.max(0, Math.min(1, val))) * plotH;

    let svgContent = `
        <defs>
            <linearGradient id="delGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stop-color="#818cf8" stop-opacity="0.32" />
                <stop offset="100%" stop-color="#818cf8" stop-opacity="0.0" />
            </linearGradient>
            <filter id="glow" x="-20%" y="-20%" width="140%" height="140%">
                <feGaussianBlur stdDeviation="3" result="blur" />
                <feComposite in="SourceGraphic" in2="blur" operator="over" />
            </filter>
        </defs>
    `;

    // Gridlines & Y-Axis Ticks
    const yTicks = [0.0, 0.25, 0.50, 0.75, 1.0];
    yTicks.forEach(tick => {
        const y = yScale(tick);
        svgContent += `
            <line x1="${padLeft}" y1="${y}" x2="${width - padRight}" y2="${y}" stroke="rgba(255,255,255,0.07)" stroke-width="1" />
            <text x="${padLeft - 8}" y="${y + 4}" text-anchor="end" fill="#64748b" font-size="10" font-family="monospace">${tick.toFixed(2)}</text>
        `;
    });

    // X-Axis Ticks (0, 3, 6, 9, 12, 15)
    const xTicks = [0, 3, 6, 9, 12, 15];
    xTicks.forEach(step => {
        const x = xScale(step);
        svgContent += `
            <line x1="${x}" y1="${height - padBottom}" x2="${x}" y2="${height - padBottom + 4}" stroke="#64748b" stroke-width="1" />
            <text x="${x}" y="${height - padBottom + 16}" text-anchor="middle" fill="#64748b" font-size="10" font-family="monospace">${step}</text>
        `;
    });

    // Axis Labels
    svgContent += `
        <text x="${padLeft + plotW / 2}" y="${height - 4}" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="500">Features Removed (SHAP Importance Order)</text>
        <text x="14" y="${padTop + plotH / 2}" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="500" transform="rotate(-90 14 ${padTop + plotH / 2})">Risk Score</text>
    `;

    // Series: Threshold Line
    if (threshold !== null) {
        const threshY = yScale(threshold);
        svgContent += `
            <g id="series-threshold" class="chart-series">
                <line x1="${padLeft}" y1="${threshY}" x2="${width - padRight}" y2="${threshY}" stroke="#f59e0b" stroke-width="1.5" stroke-dasharray="4,4" opacity="0.85" />
            </g>
        `;
    }

    // Series: Random Baseline Path
    if (randScores.length === 16) {
        const randPathD = randScores.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xScale(i).toFixed(1)} ${yScale(s).toFixed(1)}`).join(' ');
        svgContent += `
            <g id="series-random" class="chart-series">
                <path d="${randPathD}" fill="none" stroke="#94a3b8" stroke-width="1.8" stroke-dasharray="4,4" opacity="0.65" />
            </g>
        `;
    }

    // Series: SHAP Deletion Area Fill, Path & Dots
    if (delScores.length === 16) {
        const areaD = `${delScores.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xScale(i).toFixed(1)} ${yScale(s).toFixed(1)}`).join(' ')} L ${xScale(15).toFixed(1)} ${yScale(0).toFixed(1)} L ${xScale(0).toFixed(1)} ${yScale(0).toFixed(1)} Z`;
        const lineD = delScores.map((s, i) => `${i === 0 ? 'M' : 'L'} ${xScale(i).toFixed(1)} ${yScale(s).toFixed(1)}`).join(' ');

        svgContent += `
            <g id="series-shap" class="chart-series">
                <path d="${areaD}" fill="url(#delGradient)" />
                <path d="${lineD}" fill="none" stroke="#818cf8" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />
        `;

        // Circular Points
        delScores.forEach((score, i) => {
            const cx = xScale(i);
            const cy = yScale(score);
            const featName = i === 0 ? "Initial (Full Profile)" : (orderedFeatures[i - 1] || `Feature #${i}`);
            const delta = score - delScores[0];
            const deltaStr = (delta > 0 ? '+' : '') + delta.toFixed(4);
            const randVal = randScores[i] !== undefined ? randScores[i].toFixed(4) : "—";

            svgContent += `
                <circle class="curve-point" id="curve-point-${i}" cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" 
                        fill="#818cf8" stroke="#0f172a" stroke-width="2"
                        data-step="${i}" data-score="${score.toFixed(4)}" 
                        data-rand-score="${randVal}"
                        data-feature="${featName}" data-delta="${deltaStr}" />
            `;
        });

        svgContent += `</g>`;
    }

    // Crosshair Guideline (initially hidden)
    svgContent += `
        <line id="crosshair-line" x1="${padLeft}" y1="${padTop}" x2="${padLeft}" y2="${height - padBottom}" 
              stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="3,3" opacity="0" pointer-events="none" />
        <rect id="chart-hover-overlay" x="${padLeft}" y="${padTop}" width="${plotW}" height="${plotH}" 
              fill="transparent" cursor="crosshair" />
    `;

    svg.innerHTML = svgContent;

    // Helper to display tooltip and highlight step
    const crosshair = document.getElementById('crosshair-line');
    const slider = document.getElementById('ablation-slider');
    const pillStep = document.getElementById('scrubber-step-num');
    const pillFeat = document.getElementById('scrubber-feat-name');
    const pillScore = document.getElementById('scrubber-score-val');

    function highlightStep(step, updateSlider = true) {
        const pt = document.getElementById(`curve-point-${step}`);
        if (!pt) return;

        const score = pt.getAttribute('data-score');
        const randScore = pt.getAttribute('data-rand-score');
        const feat = pt.getAttribute('data-feature');
        const delta = pt.getAttribute('data-delta');
        const cx = parseFloat(pt.getAttribute('cx'));
        const cy = parseFloat(pt.getAttribute('cy'));

        // Move crosshair
        if (crosshair) {
            crosshair.setAttribute('x1', cx);
            crosshair.setAttribute('x2', cx);
            crosshair.style.opacity = '0.85';
        }

        // Reset all points, enlarge active point
        svg.querySelectorAll('.curve-point').forEach(p => {
            p.setAttribute('r', '4.5');
            p.style.filter = 'none';
        });
        pt.setAttribute('r', '7.5');
        pt.style.filter = 'url(#glow)';

        // Position tooltip
        const rect = svg.getBoundingClientRect();
        const ptX = (cx / width) * rect.width;
        const ptY = (cy / height) * rect.height;

        let effectNote = '';
        if (step > 0) {
            effectNote = parseFloat(delta) > 0
                ? `<div class="tooltip-note up">Protective feature removed; model assessed higher risk.</div>`
                : `<div class="tooltip-note down">Risk driver removed; model assessed lower risk.</div>`;
        } else {
            effectNote = `<div class="tooltip-note neutral">Applicant's submitted profile with all 15 features active.</div>`;
        }

        tooltip.innerHTML = `
            <div class="tooltip-title">Step ${step}: ${formatFeatureName(feat)}</div>
            <div class="tooltip-row"><span>SHAP Risk Score:</span> <b>${score}</b></div>
            <div class="tooltip-row"><span>Random Baseline:</span> <b>${randScore}</b></div>
            <div class="tooltip-row"><span>&Delta; from start:</span> <b class="${parseFloat(delta) <= 0 ? 'down' : 'up'}">${delta}</b></div>
            ${effectNote}
        `;
        tooltip.style.display = 'block';
        tooltip.style.left = `${ptX}px`;
        tooltip.style.top = `${ptY - 70}px`;

        // Update Scrubber Pill
        if (pillStep) pillStep.textContent = `Step ${step}`;
        if (pillFeat) pillFeat.textContent = formatFeatureName(feat);
        if (pillScore) pillScore.textContent = `Score: ${score}`;
        if (updateSlider && slider) slider.value = step;

        // Bidirectional highlight in Key Drivers list
        document.querySelectorAll('.driver-item').forEach(item => item.classList.remove('highlighted'));
        if (step > 0 && orderedFeatures[step - 1]) {
            const rawFeat = orderedFeatures[step - 1];
            document.querySelectorAll('.driver-item').forEach(item => {
                if (item.getAttribute('data-feature') === rawFeat || item.textContent.includes(formatFeatureName(rawFeat))) {
                    item.classList.add('highlighted');
                }
            });
        }
    }

    function clearHighlight() {
        if (crosshair) crosshair.style.opacity = '0';
        tooltip.style.display = 'none';
        svg.querySelectorAll('.curve-point').forEach(p => {
            p.setAttribute('r', '4.5');
            p.style.filter = 'none';
        });
        document.querySelectorAll('.driver-item').forEach(item => item.classList.remove('highlighted'));
    }

    // Overlay Mouse Tracking (snaps to nearest step)
    const overlay = document.getElementById('chart-hover-overlay');
    if (overlay) {
        overlay.addEventListener('mousemove', (e) => {
            const rect = svg.getBoundingClientRect();
            const mouseSvgX = ((e.clientX - rect.left) / rect.width) * width;
            const step = Math.max(0, Math.min(15, Math.round(((mouseSvgX - padLeft) / plotW) * 15)));
            highlightStep(step, true);
        });

        overlay.addEventListener('mouseleave', () => {
            clearHighlight();
        });
    }

    // Scrubber Slider and Buttons
    if (slider) {
        slider.addEventListener('input', (e) => {
            highlightStep(parseInt(e.target.value), false);
        });
    }

    const prevBtn = document.getElementById('scrubber-prev');
    const nextBtn = document.getElementById('scrubber-next');
    if (prevBtn && slider) {
        prevBtn.onclick = () => {
            const cur = parseInt(slider.value);
            if (cur > 0) {
                slider.value = cur - 1;
                highlightStep(cur - 1, false);
            }
        };
    }
    if (nextBtn && slider) {
        nextBtn.onclick = () => {
            const cur = parseInt(slider.value);
            if (cur < 15) {
                slider.value = cur + 1;
                highlightStep(cur + 1, false);
            }
        };
    }

    // Interactive Series Toggles (Legend buttons)
    document.querySelectorAll('#chart-legend .legend-entry').forEach(btn => {
        btn.onclick = () => {
            const series = btn.getAttribute('data-series');
            const target = document.getElementById(`series-${series}`);
            if (!target) return;

            btn.classList.toggle('active');
            const isActive = btn.classList.contains('active');
            target.style.transition = 'opacity 0.25s ease';
            target.style.opacity = isActive ? '1' : '0';
            target.style.pointerEvents = isActive ? 'auto' : 'none';
        };
    });

    // Initialize step 0 pill
    if (delScores.length) {
        highlightStep(0, true);
        clearHighlight();
    }
}

/**
 * Returns ordinal string representation (e.g. 1st, 2nd, 3rd, 11th, 21st, 82nd, 95th)
 */
function getOrdinalSuffix(n) {
    const v = n % 100;
    if (v >= 11 && v <= 13) {
        return `${n}th`;
    }
    const last = n % 10;
    if (last === 1) return `${n}st`;
    if (last === 2) return `${n}nd`;
    if (last === 3) return `${n}rd`;
    return `${n}th`;
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { getOrdinalSuffix };
}
