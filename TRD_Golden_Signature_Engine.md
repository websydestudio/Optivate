# Technical Requirements Document
## The Golden Signature Engine — AI-Driven Manufacturing Intelligence

**Document type:** TRD (companion to PRD)
**Built for:** Solo developer, "vibe coding" with AI tools (Claude, Cursor), college/personal project
**Constraint context:** No real-time plant data available — real-time behavior is demonstrated via a self-built Python simulator producing synthetic batches in the historical schema, with injected anomalies.

---

## 1. Document Overview

This TRD translates the PRD's 8 core features into a concrete, buildable architecture. It assumes: no existing cloud accounts, a single developer, no fixed hard deadline (college project pacing, not hackathon pacing), and a target cost of $0/month wherever possible. Two real datasets ground the build: `_h_batch_production_data.xlsx` (60 rows, batch outcomes) and `_h_batch_process_data.xlsx` (14,526 rows, minute-level telemetry across 60 batches × 8 phases, plus a Summary sheet with per-batch duration/averages) — both linked by `Batch_ID`.

## 2. System Architecture

```
     ┌──────────────────────┐        ┌───────────────────────────┐
     │ Historical Batch      │        │ Historical Process         │
     │ Outcomes (60 rows)    │        │ Telemetry (14,526 rows,    │
     │ → SQLite `batches`    │        │ 8 phases/batch, +Summary)  │
     │                        │        │ → SQLite `process_telemetry`│
     └───────────┬────────────┘        └─────────────┬─────────────┘
                 │        merged on Batch_ID          │
                 └───────────────────┬─────────────────┘
                                     ▼
                     ┌─────────────────────────┐
                     │  Offline Analysis Layer  │
                     │  K-Means + full Pareto   │
                     │  front (real energy) →   │
                     │  Golden Signature +       │
                     │  tiebreaker rule          │
                     └────────────┬─────────────┘
                                  │
        ┌─────────────────────────┼─────────────────────────┐
        │                         ▼                         │
        │            ┌─────────────────────────┐            │
        │            │   XGBoost Prediction      │            │
        │            │   + SHAP explainability   │            │
        │            └────────────┬─────────────┘            │
        │                         │                          │
┌───────▼────────┐                ▼                ┌─────────▼────────┐
│  Simulator      │   ┌─────────────────────────┐   │  Isolation Forest │
│  (outcomes +    │──▶│  Recommendation Engine   │   │  trained on real  │
│  telemetry,     │   │  (DTW vs. real Golden    │   │  telemetry, run   │
│  paced by real  │   │  Signature trajectory +  │   │  on live/sim data │
│  duration dist.)│   │  Bayesian Opt)            │   └─────────┬────────┘
└─────────────────┘   └────────────┬─────────────┘             │
                                    ▼                           ▼
                       ┌─────────────────────────────────────────┐
                       │           FastAPI Backend                │
                       │  /predict  /recommend  /anomalies /log   │
                       └────────────────┬──────────────────────────┘
                                        │
                                        ▼
                       ┌─────────────────────────────────────────┐
                       │        Streamlit Operator Dashboard       │
                       │   (6 screens per PRD, calls FastAPI)      │
                       └─────────────────────────────────────────┘
                                        │
                                        ▼
                       ┌─────────────────────────────────────────┐
                       │     Decision Log (SQLite table)           │
                       │  batch_id, recommendation, action, time   │
                       └─────────────────────────────────────────┘
```

**Client → Backend → Database → AI/APIs, in this project's terms:**
Streamlit (client) → FastAPI (backend) → SQLite (database) → scikit-learn/XGBoost/PyOD models (the "AI" — all local, no external AI API needed for the core pipeline).

## 3. Technology Stack

| Component | Technology | Why This Choice |
|---|---|---|
| Language | Python 3.11+ | Single language across ML, backend, simulator — minimizes context switching for a solo build. |
| Data storage | SQLite | Zero-config, file-based, free, perfectly sufficient for ~60 historical + simulated batches. Upgrade path to Postgres exists but isn't needed at this scale. |
| Clustering | scikit-learn `KMeans` | Standard, well-documented, exactly what the PRD specifies. |
| Pareto filtering | Custom function (numpy) | No standard library needed — Pareto dominance is a simple pairwise comparison; a custom ~20-line function is more transparent than a dependency. |
| Prediction | `xgboost` (XGBRegressor) | Matches PRD; strong performance on small tabular data; native SHAP support. |
| Explainability | `shap` | Direct integration with XGBoost (`TreeExplainer`), industry standard for this exact use case. |
| Baseline comparison | scikit-learn `Ridge` | Cheap sanity check against XGBoost to catch overfitting on the small dataset — include this in every model report. |
| Trajectory comparison | `dtaidistance` or `fastdtw` | Both are lightweight pure-Python/Cython DTW implementations; `dtaidistance` has better docs for this use case. **No longer conditional** — you have real minute-level trajectories for all 60 batches, so this compares live/simulated batches against the Golden Signature's actual recorded curve from day one. |
| Recommendation search | `scikit-optimize` (`skopt`) | Simpler API than BoTorch for a solo dev; sufficient for a low-dimensional (8-parameter) Bayesian Optimization problem. |
| Anomaly detection | scikit-learn `IsolationForest` | Matches PRD; no external dependency needed. |
| Synthetic data simulator | Custom Python module (`numpy`/`pandas` sampling) | No library does "generate synthetic batches with injected anomalies" out of the box — this needs to be hand-built and is actually one of the more interesting engineering pieces of the whole project. |
| Backend API | FastAPI + `uvicorn` | Free, async, auto-generates OpenAPI docs (useful for your own testing and for a viva demo). |
| Frontend/dashboard | Streamlit | Fastest path to a working, presentable dashboard for a solo developer with no fixed deadline pressure toward a polished custom UI; can be swapped for React/Next.js later if the project continues beyond college scope. |
| Charts | `plotly` (inside Streamlit) | Interactive, free, integrates natively with Streamlit. |
| Model persistence | `joblib` | Standard way to pickle scikit-learn/XGBoost models between training and serving. |
| Environment/deps | `venv` + `requirements.txt` | Simplest possible dependency management for a solo, single-machine project. |
| Version control | Git + GitHub (private or public repo) | Free, and doubles as your project documentation trail for a college submission. |

**Total monthly cost: $0.** Everything above runs locally or on a free-tier static host if you choose to deploy the Streamlit app (Streamlit Community Cloud is free for public repos).

## 4. Database Schema

**Table: `batches`** (historical + simulated, same schema — this is deliberate, per PRD)
| Field | Type | Notes |
|---|---|---|
| batch_id | TEXT (PK) | e.g. "T001", "SIM00042" |
| source | TEXT | `"historical"` or `"simulated"` |
| granulation_time | REAL | minutes |
| binder_amount | REAL | % |
| drying_temp | REAL | °C |
| drying_time | REAL | minutes |
| compression_force | REAL | kN (production-data setpoint) |
| machine_speed | REAL | RPM |
| lubricant_conc | REAL | % |
| moisture_content | REAL | % |
| tablet_weight | REAL | mg |
| hardness | REAL | actual outcome (null if not yet measured for a live/simulated batch pending prediction) |
| friability | REAL | % |
| disintegration_time | REAL | minutes |
| dissolution_rate | REAL | % |
| content_uniformity | REAL | % |
| duration_minutes | REAL | real (from Summary sheet) for historical batches; sampled from that distribution for simulated ones |
| avg_power_consumption | REAL | real (from Summary sheet) for historical batches; computed from generated telemetry for simulated ones — this is the actual energy dimension used in Pareto filtering, not a proxy |
| created_at | TEXT (ISO timestamp) | |
| is_anomaly_injected | BOOLEAN | ground truth flag, simulator-only, used to evaluate Isolation Forest precision/recall |

**Table: `process_telemetry`** (minute-level, real for historical batches, generated for simulated ones)
| Field | Type | Notes |
|---|---|---|
| reading_id | INTEGER (PK, autoincrement) | |
| batch_id | TEXT (FK → batches.batch_id) | |
| time_minutes | INTEGER | minute offset within the batch |
| phase | TEXT | one of: Preparation, Granulation, Drying, Milling, Blending, Compression, Coating, Quality_Testing |
| temperature_c | REAL | |
| pressure_bar | REAL | |
| humidity_percent | REAL | |
| motor_speed_rpm | REAL | |
| compression_force_kn | REAL | |
| flow_rate_lpm | REAL | |
| power_consumption_kw | REAL | |
| vibration_mm_s | REAL | |

This table holds all 14,526 real readings on load (Phase 1 of the dev checklist) and grows with simulator-generated rows as new batches are produced — it's what DTW and Isolation Forest actually run against.

**Table: `golden_signature_history`**
| Field | Type | Notes |
|---|---|---|
| version_id | INTEGER (PK, autoincrement) | |
| batch_id | TEXT (FK → batches.batch_id) | |
| pareto_set_json | TEXT | serialized list of all batch_ids that were Pareto-optimal at selection time — keeps the "T003 vs T048" tradeoff visible, not hidden |
| tiebreaker_rule | TEXT | e.g. `"weighted_score(energy=0.5, quality_margin=0.5)"` or `"cluster_centroid_proximity"` — must always be recorded, never implicit |
| approved_at | TEXT (ISO timestamp) | null if pending |
| approved_by | TEXT | free text, e.g. "operator" or your name for the demo |
| status | TEXT | `"active"`, `"archived"`, `"pending"` |

**Table: `predictions`**
| Field | Type | Notes |
|---|---|---|
| prediction_id | INTEGER (PK, autoincrement) | |
| batch_id | TEXT (FK) | |
| predicted_hardness | REAL | |
| predicted_dissolution_rate | REAL | |
| predicted_friability | REAL | |
| model_version | TEXT | e.g. "xgb_v1" |
| shap_summary_json | TEXT | serialized top-3 feature contributions |
| created_at | TEXT | |

**Table: `recommendations`**
| Field | Type | Notes |
|---|---|---|
| recommendation_id | INTEGER (PK, autoincrement) | |
| batch_id | TEXT (FK) | |
| parameter_changed | TEXT | e.g. "motor_speed_rpm", "compression_force_kn" — per the corrected recommendation logic (Section 7 of PRD), expect this to be motor speed / phase-duration-related levers more often than compression force alone |
| suggested_delta | REAL | e.g. -0.8 |
| rationale_text | TEXT | plain-language explanation |
| dtw_deviation_score | REAL | populated for any batch with process_telemetry rows (true for all historical batches and any simulated batch once its telemetry is generated) |
| created_at | TEXT | |

**Table: `decision_log`**
| Field | Type | Notes |
|---|---|---|
| log_id | INTEGER (PK, autoincrement) | |
| recommendation_id | INTEGER (FK) | |
| action | TEXT | `"accepted"`, `"rejected"`, `"modified"` |
| operator_note | TEXT | nullable | |
| logged_at | TEXT | |

**Table: `anomaly_flags`**
| Field | Type | Notes |
|---|---|---|
| flag_id | INTEGER (PK, autoincrement) | |
| batch_id | TEXT (FK) | |
| anomaly_score | REAL | Isolation Forest raw score |
| phase | TEXT | which of the 8 phases the anomaly occurred in (always known — real and simulated telemetry are both phase-tagged) |
| reviewed | BOOLEAN | default false |
| created_at | TEXT | |

## 5. API Design (FastAPI)

| Function | Purpose | Input | Output |
|---|---|---|---|
| `GET /golden-signature` | Return current active Golden Signature batch | none | batch record + justification text, including the full Pareto set it was chosen from and the tiebreaker rule used |
| `GET /golden-signature/candidates` | List any batches currently sitting in `pending` status in `golden_signature_history` — i.e. detected candidates awaiting operator approval | none | list of pending candidate records with their Pareto comparison |
| `POST /golden-signature/approve` | Approve a pending candidate as new benchmark | version_id | updated history record |
| `POST /predict` | Run XGBoost prediction on a batch's process parameters | batch_id or raw parameter set | predicted hardness/dissolution/friability + SHAP top features |
| `POST /recommend` | Generate a recommendation for a batch vs. Golden Signature | batch_id | parameter_changed, suggested_delta, rationale_text |
| `POST /simulate/batch` | Trigger the simulator to generate N new synthetic batches, paced per the historical cycle-time distribution (or an accelerated demo-speed multiplier) | count, anomaly_rate, speed_multiplier | list of new batch_ids created, with scheduled emission timestamps |
| `POST /golden-signature/check` | Internal: run Pareto-dominance check for one batch against the active Golden Signature. Called automatically by the pipeline on every new batch (see Section 2), not just exposed for manual use. | batch_id | is_candidate boolean + comparison table; if true, auto-creates a `pending` row in `golden_signature_history` |
| `GET /anomalies` | List anomaly flags | filter: reviewed/unreviewed | list of anomaly_flags records |
| `POST /anomalies/{flag_id}/review` | Mark an anomaly as reviewed | flag_id, note | updated record |
| `POST /decisions` | Log an operator's accept/reject/modify action | recommendation_id, action, note | confirmation |
| `GET /model-metrics` | Return current model performance (R², CV scores) for the admin screen | none | metrics JSON |

## 6. Security & Rate Limiting

- Single-user, local/personal-project context — full auth (JWT/OAuth) is explicitly **out of scope** per the PRD, but:
- **Since public deployment is now required (PRD Feature 8), a simple shared-secret header check on all write endpoints is required, not optional** (`/golden-signature/approve`, `/decisions`, `/anomalies/.../review`, `/simulate/batch`) — a static secret string set as an environment variable, checked on each write request, so a public demo link can't be used by a random visitor to corrupt your data or spam your free-tier hosting.
- Rate-limit `/simulate/batch` to a sane max count per call (e.g., 500) to prevent accidental or malicious resource exhaustion on shared hosting.
- No PII is ever stored, so standard data-privacy rate-limiting/anonymization concerns don't apply here.

## 7. AI Integration

This project's "AI" is entirely classical ML (scikit-learn/XGBoost), not an LLM API — no external AI service calls are required for the core pipeline described in the PRD. If you want an LLM-generated natural-language layer (e.g., turning `rationale_text` into a more conversational explanation, or letting an operator ask "why did you suggest this?" in plain English), that would be an optional post-core-build add-on (PRD Phase 7, Polish, or later) using the Anthropic API (Claude) called server-side from FastAPI, with the batch's SHAP values and recommendation passed in as context. This is genuinely optional and shouldn't be treated as core-path — it's a nice differentiator for a college presentation, not a dependency for the system to function.

## 8. Deployment Strategy

Public shareable deployment is now a firm requirement (PRD Feature 8), not optional. Plan:

1. Develop and run everything locally first (`uvicorn` for API, `streamlit run` for dashboard) — get the full pipeline working end-to-end before touching hosting, so you're not debugging deployment and logic simultaneously.
2. Push code to a GitHub repo (public or private — Streamlit Community Cloud's free tier requires a **public** repo, so plan for that if you go that route).
3. **Backend (FastAPI):** deploy to Render's free web service tier (or Railway's free tier as an alternative). Both support Python out of the box, auto-deploy on `git push`, and give you a public HTTPS URL like `https://golden-signature-api.onrender.com`.
4. **Frontend (Streamlit):** deploy to Streamlit Community Cloud (free for public GitHub repos), pointed at the same GitHub repo. It gives you a public URL like `https://golden-signature-engine.streamlit.app`. The Streamlit app calls the Render-hosted FastAPI backend over HTTPS.
5. **Database persistence:** free tiers on Render/Railway often use ephemeral disk (resets on redeploy/restart). Since your dataset is small, mitigate this by: (a) re-running the historical data load + Golden Signature discovery automatically on backend startup as a fallback, and (b) periodically exporting the SQLite file as a downloadable backup from an admin endpoint, so a redeploy never truly loses your simulated batch history.
6. **Config/secrets:** even with no required API keys for the core pipeline, use environment variables (Render/Railway's built-in env var settings, or Streamlit Cloud's "Secrets" panel) for the shared-secret write-protection header (Section 6) and the backend URL the frontend points to — never hardcode these in the repo.
7. No CI/CD pipeline is necessary at this scale — Render/Railway/Streamlit Cloud all auto-deploy on `git push` to your main branch, which is sufficient.
8. Total cost for this deployment path: **$0/month**, as long as you stay within Render/Railway/Streamlit Cloud free-tier limits (typically fine for a low-traffic personal/college project — expect the free backend to "sleep" after inactivity and take a few seconds to wake on first request, which is normal and worth mentioning if a professor tries the link cold).

## 9. Performance Requirements

- Prediction latency: under 1 second per batch (trivial for XGBoost on 8 features — no real engineering effort needed here, just don't accidentally reload the model from disk on every request).
- Simulator throughput: able to generate at least 100 synthetic batches in under 5 seconds (simple, since it's sampling from distributions, not running heavy simulation).
- Dashboard should comfortably display a few hundred batch records without pagination issues — not a concern at this data scale, but structure queries to filter by `source`/date range so this doesn't become a problem if you generate thousands of simulated batches later.
- No specific animation/fps requirements — this is a data dashboard, not a consumer app; correctness and clarity matter far more than motion polish.

## 10. Cost Estimate

| Users/Scale | Estimated Monthly Cost |
|---|---|
| Solo dev, local only | $0 |
| Public demo link (Streamlit Cloud + Render/Railway free tier) — **this is the required deployment path per PRD Feature 8** | $0, within free-tier limits |
| If project grows beyond free tiers (unlikely at college-project scale) | Render/Railway paid tier starts around $7/month; Streamlit Cloud remains free for public repos |

There is no per-request AI API cost because the core pipeline uses local scikit-learn/XGBoost models, not a hosted LLM. The optional Claude integration (Section 7) would incur standard Anthropic API token costs only if you choose to build it — budget a few dollars total for demo-scale usage if you go that route.

## 11. Development Checklist (in order)

1. Load historical Excel (production data) into SQLite `batches` table (`source="historical"`), and load the process telemetry workbook's 60 batch sheets + Summary sheet into `process_telemetry` and the `duration_minutes`/`avg_power_consumption` fields on `batches`. Merge on `Batch_ID` and sanity-check the join (all 60 IDs should match on both sides).
2. Implement K-Means clustering + a full Pareto-front computation using real `avg_power_consumption` (not a proxy) alongside Hardness/Dissolution_Rate/Friability/Moisture_Content. Verify the front contains multiple batches (expect ~25 of 60 under reasonable spec thresholds), then implement and apply an explicit, documented tiebreaker to select one Golden Signature — store the full Pareto set and the rule used, not just the winner.
3. Train XGBoost models for Hardness/Dissolution_Rate/Friability; run 5-fold CV; train a Ridge baseline for comparison; log both train and test R².
4. Add SHAP explainability output for each prediction.
5. Build the synthetic batch simulator: sample from historical parameter distributions, add configurable anomaly injection, write to `batches`/`process_telemetry` with `source="simulated"` and `is_anomaly_injected` ground truth. Sample emission timing directly from the real `Duration_Minutes` distribution in the Summary sheet (with a demo-speed multiplier for practical testing) — no estimation needed, this is real data.
5b. Wire the Pareto-dominance check (`/golden-signature/check`) to run automatically as part of the same pipeline step as prediction — every batch gets checked the moment it's processed, not on a separate schedule.
6. Implement DTW comparison between any batch's minute-level trajectory (real or simulated) and the Golden Signature's real recorded trajectory — validate first on historical data alone (a batch compared to itself should score ~0 deviation) before trusting it on simulated data.
7. Implement Bayesian Optimization recommendation function using `skopt`.
8. Train Isolation Forest on the real 14,526-row telemetry set to establish a genuine "normal operation" baseline, then evaluate it on the simulated stream's `is_anomaly_injected` ground truth column for precision/recall.
9. Build FastAPI endpoints per Section 5.
10. Build Streamlit dashboard screens per PRD Section 5, wired to the FastAPI endpoints.
11. Implement decision logging end-to-end.
12. Implement Golden Signature versioning/approval flow.
13. Write the transparency README/report distinguishing real vs. simulated data sources.
14. Deploy backend to Render/Railway free tier and dashboard to Streamlit Community Cloud, wire shared-secret write protection via environment variables, verify the public URL works end-to-end (including a cold-start test after inactivity).
15. (Optional) Add the Claude-powered natural-language explanation layer.

## 12. Technical Success Criteria

- Every model metric reported in your final documentation is reproducible by re-running your own scripts — no numbers copied from the original pitch deck without independent verification. (Note: independent verification already found the deck's headline numbers — 26% CV, 2.83x power, r=0.79 — hold up on the real data, but that r=0.79 is a phase-level effect, not a batch-level compression-force lever; document this distinction explicitly.)
- The Golden Signature discovery process surfaces the full Pareto-optimal set (not a single hardcoded winner) and applies a named, documented tiebreaker — reproducible and inspectable, not asserted.
- DTW deviation scoring is validated first against real historical trajectories (self-comparison ≈ 0 deviation) before being trusted on simulated data.
- The synthetic simulator's injected anomalies are recoverable by Isolation Forest at a stated, honestly-measured precision/recall — not just "it detects anomalies" asserted without a number.
- The full pipeline (simulate → predict → recommend → log) runs end-to-end without manual steps, demonstrable in a single sitting for a viva or presentation.
- The README clearly and honestly states which components use real historical data (Golden Signature discovery, quality prediction, DTW reference trajectories, Isolation Forest training baseline) versus simulated data (future incoming batches, injected anomalies) — this honesty is itself part of the technical success criteria, not just a nice-to-have.
