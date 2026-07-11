# Product Requirements Document
## The Golden Signature Engine — AI-Driven Manufacturing Intelligence

**Document type:** PRD
**Project status:** Personal / college project (not a hackathon submission)
**Prepared for:** Solo developer, phased build

---

## 1. Project Overview

The Golden Signature Engine is a decision-support system for pharmaceutical tablet manufacturing. It analyzes historical production batches to find the mathematically best-performing "Golden Signature" batch, then compares live (initially simulated) production runs against that benchmark to recommend real-time parameter adjustments — improving product quality consistency and reducing energy waste, without removing the human operator from the loop.

This is being built as a personal/college project on top of two real, linked historical datasets: a 60-row batch outcome dataset (`_h_batch_production_data.xlsx`) and a full minute-level process telemetry dataset (`_h_batch_process_data.xlsx` — 14,526 readings across 60 batches × 8 manufacturing phases: Preparation, Granulation, Drying, Milling, Blending, Compression, Coating, Quality_Testing, with real Temperature, Pressure, Humidity, Motor Speed, Compression Force, Flow Rate, Power Consumption, and Vibration). Live plant sensor data from an actual factory is not available, so *future* real-time batches are demonstrated using a Python-based simulator that generates synthetic batches in the same schema as this historical data, deliberately injected with anomalies — but the historical energy, vibration, and phase-trajectory analysis itself is now based entirely on real measured data, not assumptions.

## 2. Product Vision

Replace static, guesswork-based operating guidelines with a system that has actually looked at every historical batch, mathematically identified the best one, and can tell an operator — in plain language, in real time — exactly what to adjust and why, while staying auditable and never overriding human judgment.

## 3. Target User

**Primary user:** A pharmaceutical manufacturing operator or process engineer monitoring tablet compression/granulation batches.

**Pain points this addresses:**
- No standardized "best known" operating profile — every shift relies on individual operator experience.
- Quality variability (hardness, dissolution rate) is discovered only after the batch is done, not during it.
- Energy waste from suboptimal operating states (e.g., excess compression force) is invisible in real time.
- No system currently explains *why* a recommendation is made — critical in a regulated, audit-heavy environment.

**Secondary user (for this project's scope):** You, as the developer/student, using the system as a portfolio-grade demonstration of applied ML in an industrial setting — so the PRD should also optimize for "explainable, demoable, and defensible in a viva/presentation."

## 4. Core Features

1. **Golden Signature Discovery**
   - Input: the merged dataset — 60 rows of batch outcomes joined with per-batch summary stats (real average power, peak compression force, duration) computed from the minute-level process telemetry.
   - Behavior: cluster batches (K-Means) by operating similarity, then apply Pareto-optimal filtering within the best cluster across Hardness, Dissolution_Rate, Friability, Moisture_Content, **and real Avg_Power_Consumption as the energy dimension** (not a proxy).
   - **Important correction from earlier analysis:** using real measured energy instead of a compression-force proxy, the Golden Signature is not a single uniquely-dominant batch — roughly 25 of the 60 batches sit on the true Pareto front (e.g., T048 has lower real energy than T003, though slightly lower dissolution rate). The system must therefore pick a Golden Signature via an explicit, transparent tiebreaker within the Pareto set — e.g., a configurable weighted score (energy weight vs. quality-margin weight) or K-Means cluster-centroid proximity — rather than silently presenting one batch as the sole "best." The chosen tiebreaker rule must be shown to the operator, not hidden.
   - Output: a stored reference profile (exact parameter values) plus a human-readable justification that names the tiebreaker rule used (e.g., "T003 selected: on the Pareto front, closest to cluster centroid; T048 also Pareto-optimal with lower energy but lower dissolution rate — see Golden Signature comparison view").

2. **Quality & Outcome Prediction**
   - Input: the 8 process parameters of any batch (historical, simulated, or hypothetical).
   - Behavior: XGBoost regression models predict Hardness, Dissolution_Rate, and Friability from process inputs. Models are validated via 5-fold cross-validation with an explicit train/test R² comparison (not just headline R²) to avoid overstating performance on a 60-row dataset.
   - Output: predicted quality values + SHAP-based feature importance for each prediction.

3. **Synthetic Real-Time Batch Simulator**
   - Behavior: a standalone Python module generates new "live" batches using the same 15-column outcome schema *and*, where needed, minute-level telemetry in the same 11-column process schema, sampling from realistic distributions derived from the real historical set, with a configurable anomaly-injection mode (e.g., 1 in N batches has a compression-force drift, a temperature spike, or a slow degradation trend across a simulated multi-phase run).
   - **Generation cadence is now sourced directly from real data, not estimated.** The process dataset's Summary sheet gives an actual `Duration_Minutes` per historical batch (real range: 193–284 minutes, mean ~241 minutes). The simulator samples from this real duration distribution to pace how often new simulated batches are emitted (compressed to a faster demo-speed multiplier for practical testing/viva purposes), so "real-time" genuinely reflects your plant's real batch-to-batch cadence.
   - Output: a stream (or batch file) of synthetic records that the rest of the system treats exactly like real plant telemetry — this is what "Monitor" and "Advise" run against.

4. **Deviation Detection & Recommendation**
   - Input: a live/simulated batch's minute-level trajectory + the Golden Signature batch's **real recorded** minute-level trajectory (no longer a "stretch, if time-series exists" caveat — you have real 8-phase telemetry for every historical batch, including whichever one is selected as Golden Signature).
   - Behavior: Dynamic Time Warping scores deviation between the live batch's phase-by-phase curve (Temperature, Motor Speed, Compression Force, Vibration, Power) and the Golden Signature's real curve. Feed deviation + XGBoost predictions into a Bayesian Optimization step that proposes a concrete parameter adjustment within defined safe/regulatory bounds.
   - **Recommendation logic correction:** the historical data shows compression force does *not* reliably predict a batch's average power at the batch-setpoint level (r=0.065) — the strong power correlation (r=0.79) is a phase-level effect, not a continuous per-batch dial. So recommendations should be framed primarily around **minimizing time-in-phase for Compression/Milling and suppressing high-vibration events within those phases** (which the data does support, 2.7–2.83x power difference), rather than promising a specific "reduce force by X kN → Y% power saved" figure as if it were a validated continuous relationship. Any such numeric promise must come from the trained model's actual prediction, not be asserted.
   - Output: a plain-language recommendation, e.g. "Batch trajectory shows extended high-vibration state in Compression phase (4 min longer than Golden Signature) — recommend reducing Motor Speed by X RPM to shorten high-vibration duration; projected power impact from model: ~Y%."

5. **Anomaly / Equipment Stress Detection**
   - Input: real minute-level telemetry (14,526 readings across 60 batches) for initial training, then the simulated live stream for ongoing detection.
   - Behavior: Isolation Forest is trained on the real Vibration/Power/Compression Force distributions (giving it a genuine baseline of normal operating variation, not a guessed one), then flags statistically abnormal parameter combinations in incoming batches — including genuinely unsupervised detection, not just the deliberately injected anomalies.
   - Output: a flagged event log distinct from the quality-recommendation stream (this is framed as "early equipment stress warning," separate from "quality tuning").

6. **Human-in-the-Loop Review Dashboard**
   - Behavior: operator views incoming simulated batches, sees Golden Signature comparison, sees the recommendation and its confidence/reasoning (SHAP + predicted interval), and can Accept / Reject / Modify.
   - Output: every decision is logged with timestamp, batch ID, original recommendation, and operator action — this log is itself a dataset for future model improvement.

7. **Self-Improving Golden Signature — runs automatically on every incoming batch**
   - Behavior: **every single new batch (simulated or real) is automatically checked against the current Golden Signature the moment it's processed** — this is not a periodic or manual audit, it's part of the same pipeline as prediction and recommendation (Feature 4). If the new batch Pareto-dominates the current benchmark (better or equal on all quality metrics — Hardness, Dissolution_Rate, Friability, Moisture_Content — while also scoring lower on real Avg_Power_Consumption), the system immediately flags it as a Golden Signature candidate.
   - The system never auto-replaces the benchmark on its own — it still requires explicit operator approval (Flow B), consistent with the human-in-the-loop principle. But the *detection* is fully automatic and happens on every batch, not just occasionally.
   - Output: versioned Golden Signature history, so you can show "the benchmark evolved from T003 → T0XX on this date, approved by [operator]."

8. **Public Shareable Deployment**
   - Behavior: the dashboard and its backend are deployed to free-tier public hosting, so the project can be opened via a URL by anyone (a professor, a friend, a recruiter) without them installing anything locally.
   - This is a real requirement now, not a stretch goal — see PRD Section 9 (Development Phases) and the TRD's Deployment Strategy for the concrete plan.
   - Constraint: since this will be publicly reachable, write actions (approving a Golden Signature, logging a decision) need a lightweight protection so a random visitor can't corrupt your data — see TRD Section 6 (Security).

## 5. Screen Inventory

1. **Dashboard / Home** — current Golden Signature summary, live batch feed status, count of pending recommendations.
2. **Batch Detail View** — single batch's parameters vs. Golden Signature, prediction, real (or simulated) minute-level trajectory chart per phase overlaid against the Golden Signature's real trajectory, DTW deviation score, SHAP explanation.
3. **Recommendation Review** — Accept/Reject/Modify interface with reasoning shown.
4. **Anomaly Log** — Isolation Forest flags over time, filterable by severity/phase.
5. **Golden Signature History** — versioned record of benchmark changes and approvals.
6. **Model Performance / Admin** — R², cross-validation scores, SHAP global importance, model retrain status (mainly for your own demo/viva credibility, not a "real operator" screen).

## 6. Key User Flows

**Flow A — Reviewing a new batch:**
1. Simulator emits a new batch record, paced according to the historical cycle-time distribution (see Feature 3).
2. System runs it through XGBoost prediction + Golden Signature comparison + DTW trajectory comparison against the Golden Signature's real recorded curve, **and simultaneously checks Pareto dominance against the current Golden Signature (Feature 7)** — this check is automatic on every batch, not a separate manual step.
3. Dashboard surfaces the batch in the pending queue with a recommendation; if it's a Golden Signature candidate, it's also surfaced in Golden Signature History as "pending approval."
4. Operator opens Batch Detail, reviews SHAP explanation and predicted outcome.
5. Operator Accepts / Rejects / Modifies the recommendation (and, separately, approves/dismisses the Golden Signature candidacy if flagged).
6. Decision is logged; if rejected/modified, reason is captured for future model context.

**Flow B — Golden Signature candidate promotion:**
1. A new batch is Pareto-dominant over the current Golden Signature.
2. System flags it in Golden Signature History as "candidate, pending approval."
3. Operator reviews side-by-side comparison and approves or dismisses.
4. If approved, all future comparisons/recommendations reference the new benchmark; old benchmark is archived, not deleted.

**Flow C — Anomaly review:**
1. Isolation Forest flags a batch/phase as anomalous.
2. Anomaly Log surfaces it separately from quality recommendations.
3. Operator marks it Reviewed / Escalated.

## 7. Success Metrics

Since this has no live plant deployment, success is measured in model and system quality, not live ROI:
- Cross-validated R² > 0.85 on Hardness and Dissolution_Rate prediction (report both train and test — don't just repeat the deck's >0.98 without validating it holds on a held-out split).
- Golden Signature discovery reproducibly identifies the full Pareto-optimal set (not a single hardcoded batch) and applies a transparent, documented tiebreaker to pick one — verifiable against the real merged dataset, not just asserted.
- DTW deviation scoring is validated against real historical trajectories first (e.g., show that a batch's own recorded trajectory scores near-zero deviation against itself, and that batches with known quality issues score meaningfully higher deviation) before being trusted on simulated data.
- Simulator-injected anomalies are correctly flagged by Isolation Forest at a defined precision/recall (e.g., report both, don't cherry-pick one), benchmarked against the real 60-batch telemetry as the "normal" baseline.
- End-to-end demo runs without manual intervention: simulate batch → prediction → recommendation → dashboard, in under a few seconds per batch.
- Decision log is queryable and shows a clear audit trail for any given batch.
- The project is reachable via a public URL (not just running on your own machine), so it can be demonstrated or reviewed remotely without setup.

## 8. Out of Scope (for this build)

- Real integration with plant PLCs, Kafka/MQTT ingestion, or InfluxDB — the deck describes this for a real deployment; this project scope explicitly uses the two provided historical datasets plus the simulator instead of a live plant connection.
- Multi-tenant / multi-plant support.
- User authentication / role-based access (single-user assumption for a student project).
- Mobile app.
- Real regulatory validation or FDA/GxP compliance processes — the system should *reference* regulatory bounds as configuration, not implement actual compliance workflows.
- Automatic (non-human-approved) parameter changes to real equipment — this system is advisory only, always.

## 9. Development Phases

- **Phase 1 (Foundation):** Load and merge both real datasets (60-row outcomes + 14,526-row minute-level telemetry), validate the deck's claims against real data (as already done: 26% Hardness CV confirmed, 2.7-2.83x power ratio confirmed, phase-level vs batch-level compression-force/power correlation distinction confirmed).
- **Phase 2 (Golden Signature):** K-Means clustering + full Pareto-front computation using real Avg_Power_Consumption as the energy dimension, plus a documented tiebreaker rule to select one Golden Signature from the Pareto set.
- **Phase 3 (Prediction):** XGBoost models + SHAP + cross-validation reporting.
- **Phase 4 (Simulation):** Build the synthetic real-time batch generator (outcome + telemetry schema), with generation cadence sampled from the real `Duration_Minutes` distribution and configurable anomaly injection.
- **Phase 5 (Recommendation + Detection):** DTW comparison against the Golden Signature's real trajectory, Bayesian Optimization recommender scoped around phase-time/vibration control (not a naive compression-force dial), Isolation Forest anomaly detector trained on real telemetry.
- **Phase 6 (Interface):** Dashboard (screens above), decision logging.
- **Phase 7 (Polish):** Golden Signature self-improvement flow, model performance/admin screen, documentation for viva/presentation.
- **Phase 8 (Public Deployment):** Deploy backend + dashboard to free public hosting so the project is reachable via a shareable URL (see TRD Deployment Strategy).

## 10. Privacy & Safety

- All data is synthetic or from the provided anonymized batch dataset — no PII involved.
- The system must never present a recommendation as auto-applied; every action requires explicit human confirmation.
- Recommendations must stay within configurable safety/regulatory bounds — the system should refuse (or clearly flag) any suggestion that would fall outside them, rather than silently clipping it.

## 11. Definition of Done

- All core features implemented and demoable end-to-end, using real historical data where it exists and clearly-labeled simulated data for anything beyond it.
- Model performance numbers are real, reproducible, and reported honestly (not copied from the pitch deck without re-validation) — including the corrected findings that the Golden Signature is one of several Pareto-optimal batches (not uniquely dominant) and that the compression-force/power relationship holds at the phase level but not as a simple per-batch dial.
- Dashboard shows the full flow: simulated batch in → recommendation out → operator decision logged.
- A short written report/appendix exists explaining exactly which parts use real historical data vs. simulated data — this transparency is itself a deliverable, especially for a college project.

## 12. Design System

- **Vibe:** Industrial-clean, not consumer-flashy — think dense data dashboards (Grafana/Datadog-adjacent), not a marketing site.
- **Color:** Dark neutral background (charcoal/near-black) with a single accent color for "Golden Signature" references (a genuine gold/amber, used sparingly) — reflects the product's own naming without becoming garish. Status colors: green (in-spec/accepted), amber (deviation/pending), red (anomaly/rejected).
- **Typography:** A clean monospace or semi-condensed sans for data-heavy tables (e.g., IBM Plex Mono / Inter), avoid decorative fonts.
- **Layout:** Left nav for the 6 screens, main panel data-dense with charts front and center, minimal whitespace-as-decoration — every pixel should carry information given this is an engineering audience.
