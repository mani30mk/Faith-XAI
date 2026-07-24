/**
 * FAITH-XAI Frontend JavaScript
 * Handles form submission, loading states, and result display
 */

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

        if (result.decision === 'High Risk') {
            decisionCard.className = 'card decision-card high-risk';
            decisionIcon.textContent = '⚠️';
            decisionLabel.textContent = 'HIGH RISK';
        } else {
            decisionCard.className = 'card decision-card low-risk';
            decisionIcon.textContent = '✓';
            decisionLabel.textContent = 'LOW RISK';
        }

        decisionProb.textContent = `Risk Probability: ${result.probability}%`;

        // Key drivers
        const driversList = document.getElementById('drivers-list');
        driversList.innerHTML = '';

        result.top_features.forEach(feature => {
            const isUp = feature.direction === 'increases';
            const item = document.createElement('div');
            item.className = 'driver-item';
            item.innerHTML = `
                <span class="driver-name">${formatFeatureName(feature.feature)}</span>
                <div class="driver-impact">
                    <span class="impact-arrow ${isUp ? 'up' : 'down'}">${isUp ? '↑' : '↓'}</span>
                    <span>${feature.impact.toFixed(4)}</span>
                </div>
            `;
            driversList.appendChild(item);
        });

        // Trust score
        document.getElementById('trust-value').textContent = result.trust_score.toFixed(2);
        document.getElementById('trust-label').textContent = result.trust_label;
        document.getElementById('faith-bar').style.width = `${result.faithfulness * 100}%`;
        document.getElementById('faith-value').textContent = result.faithfulness.toFixed(2);
        document.getElementById('robust-bar').style.width = `${result.robustness * 100}%`;
        document.getElementById('robust-value').textContent = result.robustness.toFixed(2);

        // Actionability
        const actionContent = document.getElementById('action-content');
        actionContent.innerHTML = '';

        if (result.counterfactuals && result.counterfactuals.length > 0) {
            result.counterfactuals.forEach(cf => {
                const p = document.createElement('p');
                p.className = 'highlight';
                p.textContent = '→ ' + cf;
                actionContent.appendChild(p);
            });
        } else {
            const p = document.createElement('p');
            p.textContent = result.decision === 'Low Risk'
                ? '✓ No actions needed (Already Low Risk)'
                : '— No simple changes found to reverse this decision.';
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
            'EXT_SOURCE_2': 'Credit Score 2',
            'EXT_SOURCE_3': 'Credit Score 3',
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
        trust: 0,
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
            document.getElementById('quality-score').textContent = '0.00/5.0';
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
        document.querySelectorAll('.rating-value').forEach(el => el.textContent = '0/5');
        document.getElementById('quality-score').textContent = '0.00/5.0';
        document.getElementById('feedback-message').classList.add('hidden');
        const feedbackBtn = document.getElementById('submit-feedback');
        feedbackBtn.disabled = false;
        feedbackBtn.textContent = 'Submit Feedback';
    });
});
