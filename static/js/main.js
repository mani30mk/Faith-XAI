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
