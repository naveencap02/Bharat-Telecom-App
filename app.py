"""
Bharat Telecom Churn Predictor — E2E Streamlit App
cd bharat_telecom_app
pip install -r requirements.txt
Run with: streamlit run app.py
Required files in same folder:
  - catboost_churn_model.cbm
  - label_encoders.pkl
  - feature_names.pkl
  - feature_defaults.pkl
  - satellite_circle_threat_matrix.csv
  - satellite_global_country_performance.csv
  - quarterly_timeseries_trends.csv
  - complaint_image_metadata_cv.csv
  
The Streamlit app converts the notebook model into a business-facing churn risk tool.
A business user can enter customer profile, network experience, behavioral signals, and satellite competition indicators.
The app enriches the input with circle-level satellite risk, time-series trends, and complaint metadata,
then predicts churn probability using the deployed CatBoost model. It also shows risk category, key risk factors,
and recommended retention action.
"""

import streamlit as st

st.set_page_config(page_title="Bharat Telecom Churn Predictor", layout="wide", page_icon="📡")

import pandas as pd
import numpy as np
import joblib
from catboost import CatBoostClassifier
import plotly.graph_objects as go
import warnings, os
from pathlib import Path
warnings.filterwarnings('ignore')

# Paths relative to this file (works locally and on Streamlit Community Cloud,
# where the working directory is the repo root, not this folder)
BASE_DIR = Path(__file__).resolve().parent


def _find(name):
    """Prefer a file next to app.py; fall back to ../datasets (original layout)."""
    candidate = BASE_DIR / name
    if candidate.exists():
        return candidate
    fallback = BASE_DIR.parent / "datasets" / name
    return fallback if fallback.exists() else candidate


# ── Load all artifacts once (cached) ─────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = CatBoostClassifier()
    model.load_model(str(_find('catboost_churn_model.cbm')))
    le_dict        = joblib.load(_find('label_encoders.pkl'))
    feature_names  = joblib.load(_find('feature_names.pkl'))
    defaults       = joblib.load(_find('feature_defaults.pkl'))
    df_circle      = pd.read_csv(_find('satellite_circle_threat_matrix.csv'))
    df_global      = pd.read_csv(_find('satellite_global_country_performance.csv'))
    df_ts          = pd.read_csv(_find('quarterly_timeseries_trends.csv'))
    df_cv          = pd.read_csv(_find('complaint_image_metadata_cv.csv'))
    return model, le_dict, feature_names, defaults, df_circle, df_global, df_ts, df_cv

try:
    model, le_dict, feature_names, defaults, df_circle, df_global, df_ts, df_cv = load_artifacts()
    LOAD_OK = True
except Exception as e:
    LOAD_OK = False
    LOAD_ERR = str(e)

st.title("📡 Bharat Telecom — Customer Churn Predictor")
st.caption("Traditional Operators vs Emerging Satellite Competitors  |  Deployed Model: CatBoost (AUC 0.857)")

if not LOAD_OK:
    st.error(f"Could not load model artifacts. Make sure all required files are in this folder.\n\nError: {LOAD_ERR}")
    st.stop()

metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
metric_col1.metric("Deployed Model", "CatBoost")
metric_col2.metric("AUC-ROC", "0.857")
metric_col3.metric("F1 Score", "0.734")
metric_col4.metric("Critical Risk", "70%+")

tab1, tab2, tab3 = st.tabs(["🎯 Predict Churn", "📊 Model Performance", "🛰️ Satellite Threat Map"])

# ════════════════════════════════════════════════════════════════════════
# TAB 1: CHURN PREDICTOR
# ════════════════════════════════════════════════════════════════════════
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Customer Profile")
        operator = st.selectbox("Operator", ["Reliance Jio", "Bharti Airtel", "Vodafone Idea", "BSNL"])
        telecom_circle = st.selectbox("Telecom Circle", sorted(df_circle['telecom_circle'].unique()))
        zone_type = st.selectbox("Zone Type", sorted(df_circle['zone_type'].unique()))
        tenure_months = st.slider("Tenure (months)", 1, 200, 24)
        monthly_arpu_inr = st.number_input("Monthly ARPU (₹)", 40, 1300, 175)
        network_satisfaction_score = st.slider("Network Satisfaction (1=Low, 5=High)", 1.0, 5.0, 3.0, 0.1)
        complaints_last_6m = st.number_input("Complaints (last 6 months)", 0, 10, 0)
        mnp_requests_last_12m = st.number_input("MNP / Port Requests (last 12 months)", 0, 5, 0)

    with col2:
        st.subheader("Behavioral Signals (Strongest Predictors)")
        dropped_calls_last_30d = st.slider("Dropped Calls (last 30 days)", 0, 30, 2)
        support_sentiment_score = st.slider("Support Sentiment (1=Negative, 5=Positive)", 1.0, 5.0, 3.0, 0.05)
        competitor_offer_count_90d = st.number_input("Competitor Offers Seen (90 days)", 0, 10, 0)
        payment_failures_6m = st.number_input("Payment Failures (6 months)", 0, 6, 0)
        app_engagement_score = st.slider("App Engagement Score (0=Low, 1=High)", 0.0, 1.0, 0.6, 0.05)
        network_ticket_reopen_count = st.number_input("Network Ticket Reopens", 0, 5, 0)
        port_out_search_flag = st.checkbox("Customer searched 'how to port my number' recently?")
        recent_plan_downgrade_flag = st.checkbox("Recently downgraded their plan?")

    st.caption("Risk bands: Low <35% | Medium 35-55% | High 55-70% | Critical 70%+")
    predict_btn = st.button("🔮 Predict Churn Risk", type="primary", use_container_width=True)

    if predict_btn:
        row = defaults.copy()

        # ── Circle-level enrichment (replicates notebook Step 1 join) ──
        circle_row = df_circle[df_circle.telecom_circle == telecom_circle].iloc[0]
        for c in ['composite_disruption_index', 'coverage_gap_pct', 'unserved_population_pct',
                  'addressable_satellite_users_per_lakh', 'govt_digital_india_priority',
                  'high_priority_satellite_zone', 'bsnl_sat_churn_risk', 'vi_sat_churn_risk',
                  'starlink_price_to_arpu_ratio', 'jiospacefiber_price_to_arpu_ratio']:
            if c in row:
                row[c] = circle_row[c]

        india = df_global[df_global.country == 'India'].iloc[0]
        row['global_india_sat_threat'] = float(india['satellite_churn_threat_score'])
        row['global_india_afford_burden'] = float(india['affordability_burden_index'])
        row['global_india_median_dl'] = float(india['median_dl_speed_mbps'])

        ts_match = df_ts[(df_ts.operator == operator) & (df_ts.zone_type == zone_type)]
        if len(ts_match):
            row['ts_trend_5g'] = float(ts_match['fiveg_penetration_pct'].iloc[-1])
            row['ts_avg_fwa'] = float(ts_match['fwa_penetration_pct'].mean())
            row['ts_avg_sat_adoption'] = float(ts_match['satellite_adoption_rate'].mean())
            row['ts_peak_sat'] = float(ts_match['satellite_adoption_rate'].max())

        cv_match = df_cv[df_cv.telecom_circle == telecom_circle]
        if len(cv_match):
            row['circle_complaint_vol'] = len(cv_match)
            row['circle_sat_relevance'] = float(cv_match['satellite_relevance_score'].mean())
            row['circle_severity_avg'] = float(cv_match['severity_score'].mean())
            row['circle_rural_complaints'] = float(cv_match['is_rural_complaint'].mean())

        # ── User-provided raw inputs ──
        row['tenure_months'] = tenure_months
        row['monthly_arpu_inr'] = monthly_arpu_inr
        row['network_satisfaction_score'] = network_satisfaction_score
        row['complaints_last_6m'] = complaints_last_6m
        row['mnp_requests_last_12m'] = mnp_requests_last_12m
        row['dropped_calls_last_30d'] = dropped_calls_last_30d
        row['support_sentiment_score'] = support_sentiment_score
        row['competitor_offer_count_90d'] = competitor_offer_count_90d
        row['payment_failures_6m'] = payment_failures_6m
        row['app_engagement_score'] = app_engagement_score
        row['network_ticket_reopen_count'] = network_ticket_reopen_count
        row['port_out_search_flag'] = int(port_out_search_flag)
        row['recent_plan_downgrade_flag'] = int(recent_plan_downgrade_flag)
        row['rural_flag'] = 1 if zone_type in ['Rural', 'Mountain', 'Island', 'Marine'] else 0
        row['underserved_district'] = 1 if circle_row['coverage_gap_pct'] > 0.3 else 0
        row['satellite_disruption_risk_score'] = float(circle_row['composite_disruption_index'])
        row['starlink_price_ratio'] = 8600 / max(monthly_arpu_inr, 1)

        # ── Engineered features (must match notebook engineer_features() exactly) ──
        row['arpu_x_tenure'] = monthly_arpu_inr * np.log1p(tenure_months)
        row['complaint_x_mnp'] = complaints_last_6m * (mnp_requests_last_12m + 1)
        row['sat_risk_x_rural'] = row['satellite_disruption_risk_score'] * row['rural_flag']
        row['sat_risk_x_underserved'] = row['satellite_disruption_risk_score'] * row['underserved_district']
        row['qos_x_sat_risk'] = (network_satisfaction_score / 5) * (1 - row['satellite_disruption_risk_score'])
        row['starlink_affordable'] = 1 if row['starlink_price_ratio'] < 5 else 0
        row['log_arpu'] = np.log1p(monthly_arpu_inr)
        row['operator_risk'] = {'Vodafone Idea': 1.0, 'BSNL': 0.85,
                                 'Reliance Jio': 0.35, 'Bharti Airtel': 0.30}[operator]
        row['behavioral_risk_score'] = (
            0.25 * port_out_search_flag +
            0.20 * ((5 - support_sentiment_score) / 4) +
            0.20 * min(competitor_offer_count_90d / 5, 1) +
            0.15 * min(payment_failures_6m / 3, 1) +
            0.10 * min(network_ticket_reopen_count / 3, 1) +
            0.10 * (1 - app_engagement_score)
        )
        row['support_distress_score'] = min(dropped_calls_last_30d / 20, 1) * 0.5 + 0.15
        row['competitor_pressure'] = min(competitor_offer_count_90d / 5, 1) * 0.6 + 0.12
        row['churn_risk_composite'] = (
            0.25 * row['satellite_disruption_risk_score'] +
            0.20 * (1 - network_satisfaction_score / 5) +
            0.20 * min(complaints_last_6m / 6, 1) +
            0.15 * min(mnp_requests_last_12m / 3, 1) +
            0.10 * row['underserved_district'] +
            0.10 * (1 - min(tenure_months / 60, 1))
        )

        # ── Encode the 3 live categorical dropdowns ──
        def safe_encode(le, value, fallback=0):
            try:
                return int(le.transform([value])[0])
            except Exception:
                return fallback

        row['operator_enc'] = safe_encode(le_dict['operator'], operator)
        row['telecom_circle_enc'] = safe_encode(le_dict['telecom_circle'], telecom_circle)
        row['zone_type_enc'] = safe_encode(le_dict['zone_type'], zone_type)

        # ── Build final feature vector in correct column order ──
        X_input = pd.DataFrame([[row.get(f, 0) for f in feature_names]], columns=feature_names)

        prob = float(model.predict_proba(X_input)[0, 1])

        st.divider()
        rc1, rc2 = st.columns(2)

        with rc1:
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob * 100,
                number={'suffix': "%"},
                title={'text': "Churn Probability"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': 'darkred' if prob > 0.5 else 'darkgreen'},
                    'steps': [
                        {'range': [0, 30], 'color': '#1b5e20'},
                        {'range': [30, 55], 'color': '#f9a825'},
                        {'range': [55, 100], 'color': '#b71c1c'},
                    ],
                }
            ))
            fig.update_layout(height=300, margin=dict(t=50, b=10))
            st.plotly_chart(fig, use_container_width=True)

        with rc2:
            risk_label = ("🔴 CRITICAL" if prob > 0.70 else
                          "🟠 HIGH" if prob > 0.55 else
                          "🟡 MEDIUM" if prob > 0.35 else "🟢 LOW")
            st.metric("Risk Category", risk_label)
            st.metric("Churn Probability", f"{prob*100:.1f}%")
            st.metric("Satellite Disruption Risk (circle)", f"{row['satellite_disruption_risk_score']:.2f}")

            st.markdown("#### Recommended Action")
            if prob > 0.70:
                st.error("Immediate retention call + matched competitor offer. Escalate to retention team.")
            elif prob > 0.55:
                st.warning("Proactive outbound call within 48 hours. Consider loyalty discount.")
            elif prob > 0.35:
                st.info("Send satisfaction survey. Monitor for 1 billing cycle.")
            else:
                st.success("No action needed — low churn risk.")

        # ── Top contributing factors (simple, explainable) ──
        st.markdown("#### Key Risk Factors for This Customer")
        factor_data = {
            "Satellite Disruption Risk (circle)": row['satellite_disruption_risk_score'],
            "Behavioral Risk Score": row['behavioral_risk_score'],
            "Competitor Pressure": row['competitor_pressure'],
            "Support Distress": row['support_distress_score'],
            "Composite Churn Risk": row['churn_risk_composite'],
        }
        factor_df = pd.DataFrame(list(factor_data.items()), columns=['Factor', 'Score (0-1)'])
        st.bar_chart(factor_df.set_index('Factor'))

        st.markdown("#### Business Explanation")

        if monthly_arpu_inr >= 450:
            value_segment = "Premium At-Risk Customer"
        elif monthly_arpu_inr <= 150 and prob > 0.55:
            value_segment = "Price-Sensitive Churn Risk"
        elif row['rural_flag'] == 1 and row['satellite_disruption_risk_score'] >= 0.65:
            value_segment = "Satellite Threat Segment"
        elif prob < 0.35:
            value_segment = "Stable Low-Risk Customer"
        else:
            value_segment = "Standard Retention Watchlist"

        st.info(f"Customer Segment: **{value_segment}**")

        reason_lines = []
        if row['satellite_disruption_risk_score'] >= 0.65:
            reason_lines.append("The selected circle has high satellite disruption risk, so customers may see satellite broadband as a practical alternative.")
        if row['rural_flag'] == 1:
            reason_lines.append("The customer is in a rural or remote-style zone where local network reach can be weaker and satellite reach can become more attractive.")
        if network_satisfaction_score <= 2:
            reason_lines.append("Network satisfaction is low, which means service quality is already pushing the customer toward switching.")
        if dropped_calls_last_30d >= 6:
            reason_lines.append("Dropped calls are high, indicating a visible day-to-day network pain point.")
        if competitor_offer_count_90d >= 2:
            reason_lines.append("Competitor offers are active, so the customer has a clear switching trigger.")
        if port_out_search_flag:
            reason_lines.append("Recent port-out search is a strong behavioral signal that the customer is already exploring exit options.")
        if app_engagement_score <= 0.4:
            reason_lines.append("Low app engagement suggests weak relationship depth with the operator.")
        if not reason_lines:
            reason_lines.append("The customer does not show severe churn triggers, so normal monitoring is enough.")

        st.write("**Why this risk level?**")
        for line in reason_lines:
            st.write(f"- {line}")

        if row['rural_flag'] == 1 or row['satellite_disruption_risk_score'] >= 0.65:
            st.write(
                "**Satellite vs local network context:** In rural, mountain, island, marine, or low-coverage areas, "
                "building or upgrading towers can be slow and expensive. Satellite connectivity can cover such areas faster, "
                "especially when many users in the same village, campus, highway point, or community hub can share the connection."
            )
            st.write(
                "**Money feasibility:** For one low-ARPU individual customer, satellite may be expensive compared with a mobile plan. "
                "For a group connection, village Wi-Fi point, enterprise site, school, panchayat office, or shared community access, "
                "satellite becomes more feasible because the monthly cost is distributed across many users. Free or subsidized access "
                "is realistic only when sponsored by government, CSR, disaster recovery programs, or operator-led pilot schemes."
            )
        else:
            st.write(
                "**Satellite vs local network context:** In urban or well-covered areas, mobile or fiber retention is usually more feasible "
                "than satellite replacement because the operator can fix experience through plan upgrades, 5G or fiber bundles, service credits, "
                "and faster complaint resolution."
            )

        st.markdown("#### Retention Playbook")
        if prob > 0.70:
            st.error(
                "Priority action: retention callback within 24 hours, complaint escalation, targeted discount, and competitor-price matching. "
                "If the circle has weak reach, offer a group broadband, fixed wireless, or satellite-partner bundle instead of only a mobile recharge discount."
            )
        elif prob > 0.55:
            st.warning(
                "Action: proactive service recovery call, loyalty benefit, and network issue follow-up within 48 hours. "
                "Monitor port-out and complaint behavior for the next billing cycle."
            )
        elif prob > 0.35:
            st.info(
                "Action: satisfaction survey, small data or OTT benefit, and passive monitoring. Avoid expensive retention offers unless risk increases."
            )
        else:
            st.success("Action: no paid retention needed. Keep the customer in normal engagement campaigns.")

        st.markdown("#### What-If Improvement Simulator")
        improved_row = row.copy()
        improved_row['dropped_calls_last_30d'] = max(0, dropped_calls_last_30d - 5)
        improved_row['support_sentiment_score'] = min(5.0, support_sentiment_score + 1.0)
        improved_row['competitor_offer_count_90d'] = max(0, competitor_offer_count_90d - 1)
        improved_row['payment_failures_6m'] = max(0, payment_failures_6m - 1)
        improved_row['app_engagement_score'] = min(1.0, app_engagement_score + 0.20)
        improved_row['network_ticket_reopen_count'] = max(0, network_ticket_reopen_count - 1)
        improved_row['port_out_search_flag'] = 0
        improved_row['recent_plan_downgrade_flag'] = 0
        improved_row['behavioral_risk_score'] = (
            0.25 * improved_row['port_out_search_flag'] +
            0.20 * ((5 - improved_row['support_sentiment_score']) / 4) +
            0.20 * min(improved_row['competitor_offer_count_90d'] / 5, 1) +
            0.15 * min(improved_row['payment_failures_6m'] / 3, 1) +
            0.10 * min(improved_row['network_ticket_reopen_count'] / 3, 1) +
            0.10 * (1 - improved_row['app_engagement_score'])
        )
        improved_row['support_distress_score'] = min(improved_row['dropped_calls_last_30d'] / 20, 1) * 0.5 + 0.15
        improved_row['competitor_pressure'] = min(improved_row['competitor_offer_count_90d'] / 5, 1) * 0.6 + 0.12

        X_improved = pd.DataFrame([[improved_row.get(f, 0) for f in feature_names]], columns=feature_names)
        improved_prob = float(model.predict_proba(X_improved)[0, 1])
        delta = (prob - improved_prob) * 100
        st.metric(
            "If service recovery succeeds",
            f"{improved_prob*100:.1f}%",
            delta=f"{delta:.1f} pp lower risk"
        )


# ════════════════════════════════════════════════════════════════════════
# TAB 2: MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════
with tab2:
    st.subheader("Model Performance Comparison")
    scorecard = pd.DataFrame({
        'Model': ['Stacking v2 (XGB+CB+FFNN)', 'CatBoost', 'Deep Learning (FFNN)',
                  'LightGBM', 'XGBoost', 'Stacking v1 (3x GBM)', 'Random Forest'],
        'AUC-ROC': [0.8585, 0.8571, 0.8559, 0.8541, 0.8535, 0.8520, 0.8469],
        'F1 Score': [0.7361, 0.7340, 0.7229, 0.7213, 0.7270, 0.7315, 0.7205],
    })
    st.dataframe(scorecard, use_container_width=True, hide_index=True)
    st.bar_chart(scorecard.set_index('Model')[['AUC-ROC', 'F1 Score']])
    st.caption("Deployed model: **CatBoost** — best balance of accuracy (0.857 AUC) and deployment simplicity. "
               "Stacking v2 scored marginally higher (0.859) but requires bundling 3 models.")
    st.markdown("#### Why CatBoost Was Deployed")
    st.write(
        "Stacking v2 gives the highest score, but it combines multiple models and is harder to package, explain, and maintain. "
        "CatBoost is nearly as accurate, handles telecom-style categorical features well, and is simpler for a Streamlit deployment."
    )
    st.write(
        "The model works best with mixed customer data: operator, telecom circle, zone type, tenure, ARPU, network experience, "
        "complaints, payment behavior, support sentiment, competitor pressure, and satellite-risk features."
    )


# ════════════════════════════════════════════════════════════════════════
# TAB 3: SATELLITE THREAT MAP
# ════════════════════════════════════════════════════════════════════════
with tab3:
    st.subheader("Satellite Disruption Risk by Telecom Circle")
    st.write(
        "This tab explains where emerging satellite connectivity can pressure traditional telecom operators. "
        "The risk is higher in circles where local coverage gaps are larger, terrain is harder, or customers have fewer reliable wired/mobile alternatives."
    )
    map_data = (df_circle[['telecom_circle', 'zone_type', 'composite_disruption_index', 'coverage_gap_pct']]
                .sort_values('composite_disruption_index', ascending=False))
    st.dataframe(map_data, use_container_width=True, hide_index=True)
    st.bar_chart(map_data.set_index('telecom_circle')['composite_disruption_index'].head(15))

    st.subheader("Satellite Adoption Trend (2023 \u2192 2026)")
    sat_trend = df_ts.groupby('year_quarter')['satellite_adoption_rate'].mean()
    st.line_chart(sat_trend)

    st.subheader("Business Interpretation")
    st.write(
        "In rural or remote areas, poor local network reach creates a practical opening for satellite internet. "
        "For a single low-income mobile user, satellite may be too expensive. But for a group connection, village Wi-Fi hub, school, "
        "enterprise site, highway point, mining site, or disaster-recovery zone, satellite can become financially feasible because the cost is shared."
    )
    st.write(
        "For urban customers, satellite is less likely to fully replace mobile or fiber service. In those areas, the better retention strategy is usually "
        "network improvement, 5G/fiber bundling, faster complaint resolution, and targeted loyalty offers."
    )
