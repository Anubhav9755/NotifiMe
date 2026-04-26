# NOTIFIMe — Production Engineering Specification

A full-platform Android notification intelligence system: smart inbox triage,
ML-powered focus mode, and behavioral analytics. Built for Play Store deployment.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  Android App (Kotlin + Compose)                                 │
│                                                                 │
│  :core:notification  ──►  :core:ml  ──►  :core:data           │
│        │                    TFLite           Room + DataStore   │
│        │                    Inference                           │
│  :feature:inbox  :feature:focus  :feature:analytics  :settings │
└──────────────────────────────────┬──────────────────────────────┘
                                   │ anonymized behavioral sync
                                   ▼
┌─────────────────────────────────────────────────────────────────┐
│  Cloud ML Pipeline (Python)                                     │
│  LightGBM training → TFLite export → Model Registry            │
└─────────────────────────────────────────────────────────────────┘
```

---

## Module Map

| Module | Responsibility | Key classes |
|---|---|---|
| `:core:common` | Domain models, Result<T>, dispatcher qualifiers | `NotificationEvent`, `NotificationLabel`, `Result` |
| `:core:notification` | Service, EventBus, Pipeline, FocusController | `NOTIFIMeListenerService`, `NotificationEventBus`, `NotificationPipeline` |
| `:core:ml` | TFLite inference, feature extraction, model sync | `ClassifierEngine`, `FeatureExtractor`, `ModelSyncWorker` |
| `:core:data` | Room schema, DAOs, repositories, mappers | `NOTIFIMeDatabase`, `NotificationRepository`, `NotificationMapper` |
| `:feature:inbox` | Smart Inbox screen + ViewModel | `InboxViewModel`, `InboxScreen` |
| `:feature:focus` | Focus Mode screen + ViewModel | `FocusViewModel`, `FocusScreen` |
| `:feature:analytics` | Analytics screen + ViewModel | `AnalyticsViewModel`, `AnalyticsScreen` |
| `:feature:settings` | Settings screen + ViewModel | TBD |
| `ml-pipeline/` | Python training pipeline | `pipeline.py` |

---

## Data Flow (Notification Lifecycle)

```
onNotificationPosted (Android OS)
  │
  └─► NOTIFIMeListenerService.processPostedNotification()
         │  strips plaintext, hashes title, builds NotificationEvent
         │
         ├─► FocusModeController.shouldSuppress()
         │      └─► if suppressed → EventBus.emitSuppressed()
         │
         └─► EventBus.emitPosted(event)
                │
                └─► NotificationPipeline (subscribes via SharedFlow)
                       │
                       ├─► repository.saveEvent()          ← immediate DB persist
                       ├─► FeatureContextProvider.getContextFor()
                       ├─► FeatureExtractor.extract()      ← pure function, ~0.1ms
                       ├─► ClassifierEngine.classify()     ← TFLite, ~3ms
                       └─► repository.updateClassification()
```

---

## ML Feature Schema v1.0

All features normalized to [0.0, 1.0]. **This schema is a contract between
Python and Kotlin. Any change requires a `FEATURE_SCHEMA_VERSION` bump.**

| Index | Name | Encoding |
|---|---|---|
| 0 | `normalized_hour` | hour / 23 |
| 1 | `day_of_week` | (ordinal - 1) / 6, Mon=0 |
| 2 | `app_category_index` | AppCategory.featureIndex / 10 |
| 3 | `importance_norm` | androidImportanceLevel / 5 |
| 4 | `body_length_bucket` | log(length + 1) / 8, capped at 1 |
| 5 | `has_actions` | 0.0 or 1.0 |
| 6 | `historical_response_rate` | rolling 30d, [0, 1] |
| 7 | `time_since_last_same_app` | minutes / 60, capped at 1 |
| 8 | `is_weekend` | 0.0 or 1.0 |

**Label ordering (must match `NotificationLabel.ordinal` in Kotlin):**
`[SYSTEM, TRANSACTIONAL, URGENT, SOCIAL, PROMOTIONAL, UNKNOWN]`

---

## Privacy Architecture

- **No plaintext content is ever stored.** Notification titles are SHA-256 hashed
  on the first line of `processPostedNotification()` before any persistence.
- Body content is represented as a length integer only, never as text.
- Data synced to the cloud pipeline: feature vectors (all numeric) + hashed identifiers.
- All sync payloads are anonymized — no package names, no timestamps below hour granularity.

---

## Setup

### Android

```bash
# Clone and open in Android Studio Ladybug+
git clone https://github.com/your-org/notifime.git
cd notifime/android

# Build debug APK
./gradlew :app:assembleDebug

# Run all unit tests
./gradlew test

# Run instrumented tests
./gradlew connectedAndroidTest
```

**First run:** On launch, you'll be redirected to Settings → Notification Access.
Enable NOTIFIMe. The service connects automatically after permission is granted.

### ML Pipeline

```bash
cd notifime/ml-pipeline

# Create virtualenv
python -m venv .venv && source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run tests
pytest tests/ -v --cov=notifime_ml

# Run training (dry run)
python -m notifime_ml.pipeline \
  --data-path data/sample_events.parquet \
  --output-dir dist/ \
  --dry-run

# Full training + export
python -m notifime_ml.pipeline \
  --data-path data/events.parquet \
  --output-dir dist/ \
  --version 20240901_120000 \
  --registry-url https://api.notifime.com
```

---

## Model Update Flow

```
1. Cloud pipeline trains new model (nightly cron or manual trigger)
2. Pipeline gates on CV macro F1 ≥ 0.72
3. .tflite + .metadata.json written to model registry (GCS/S3)
4. Android ModelSyncWorker polls registry every 24h (unmetered WiFi only)
5. Worker validates:
   - SHA-256 checksum
   - FEATURE_SCHEMA_VERSION match
   - F1 ≥ 0.72
6. Valid model written to filesDir atomically (temp → rename)
7. ClassifierEngine.swapModel() acquires Mutex, swaps interpreter
8. ModelMetadata inserted into Room — audit trail preserved
```

---

## Key Engineering Decisions

### Why SharedFlow over StateFlow for EventBus?
`StateFlow` holds a single current value and replays it to new subscribers.
For an event stream, this would cause every new subscriber to immediately
receive the last notification — incorrect behavior. `SharedFlow(replay=0)`
ensures events are only delivered to currently active subscribers.

### Why append-only Room schema?
Behavioral data is a log, not a state. Updating rows would mask history
that the ML training pipeline needs. When a user responds to a notification,
a new `UserInteractionEntity` row is inserted. The original `NotificationEntity`
row is only updated for derived fields (dismissedAt, label) that don't exist at
insert time. This preserves the full event sequence for training.

### Why LightGBM over a neural net?
The feature vector has 9 dimensions. Neural nets need far more data to
outperform GBTs on low-dimensional tabular data. LightGBM achieves better
accuracy with 10K samples than an MLP needs 500K samples to match.
Additionally, LightGBM models are interpretable — you can tell users exactly
which feature drove a classification, which is valuable for trust in the product.

### Why a Mutex on the TFLite interpreter?
TFLite `Interpreter` instances are not thread-safe. The notification pipeline
processes events on `Dispatchers.Default` (a thread pool). Without a Mutex,
two concurrent `classify()` calls would corrupt the interpreter's internal state.
The Mutex ensures sequential access. Inference at ~3ms and notifications arriving
at ~1/second makes queuing behind the Mutex imperceptible to users.

### Why `HiltWorkerFactory` instead of default WorkManager init?
WorkManager's default initialization runs before `Application.onCreate()`,
before Hilt's component is set up. `ModelSyncWorker` needs injected dependencies
(OkHttpClient, ClassifierEngine). The solution is to disable WorkManager's
`InitializationProvider` in the manifest and implement `Configuration.Provider`
in the Application class to provide a `HiltWorkerFactory`.

---

## Operational Runbook

### Model quality regression
If CV F1 drops below 0.72 on the next training run:
1. Check the class distribution — UNKNOWN label may have grown from user corrections
2. Inspect feature importances — if `historical_response_rate` weight collapsed,
   the context provider may be returning 0.5 for all events (bug in DB query)
3. Check for feature schema drift — if the Android app was updated with new
   AppCategory values, re-run `app_category_map.json` generation

### NotificationListenerService disconnects
The service requests rebind in `onListenerDisconnected()`. If the service
repeatedly disconnects, check:
1. Battery optimization — the OS may be killing the service. Guide users to
   disable battery optimization for NOTIFIMe
2. Android 14+ behavior change — `requestRebind()` may require foreground state

### Room database growth
A cleanup job (not yet implemented) should run weekly:
```kotlin
repository.purgeOlderThan(Instant.now().minus(90, ChronoUnit.DAYS))
```
At 200 notifications/day × 90 days = 18K rows — well within SQLite's performance
envelope, but the index on `posted_at` keeps analytics queries fast at this scale.
```
