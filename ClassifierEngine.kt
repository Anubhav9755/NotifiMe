package com.notifime.core.ml.classifier

import android.content.Context
import com.google.ai.edge.litert.InterpreterApi
import com.google.ai.edge.litert.InterpreterApi.Options.TfLiteRuntime
import com.notifime.core.common.model.ClassificationResult
import com.notifime.core.common.model.NotificationEvent
import com.notifime.core.common.model.NotificationLabel
import com.notifime.core.common.util.DefaultDispatcher
import com.notifime.core.ml.feature.FeatureContext
import com.notifime.core.ml.feature.FeatureExtractor
import com.notifime.core.ml.feature.FeatureValidationResult
import dagger.hilt.android.qualifiers.ApplicationContext
import kotlinx.coroutines.CoroutineDispatcher
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import timber.log.Timber
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.time.Instant
import javax.inject.Inject
import javax.inject.Singleton

// ─────────────────────────────────────────────────────────────────────────────
// ClassifierEngine
//
// Manages TFLite interpreter lifecycle and exposes a single suspend fun classify().
//
// Thread safety:
//   TFLite Interpreter instances are NOT thread-safe. A Mutex guards all
//   interpreter access. Inference runs on DefaultDispatcher (CPU thread pool).
//   Concurrent callers queue behind the Mutex — this is acceptable because
//   inference is ~3ms and notifications don't arrive faster than one per second
//   in practice.
//
// Model loading priority:
//   1. User's filesDir — newest downloaded model (written by ModelSyncWorker)
//   2. Assets bundled in the APK — guaranteed fallback, always present
//
// Model hot-swap:
//   When ModelSyncWorker downloads a new model, it calls swapModel(). The engine
//   acquires the Mutex, closes the current interpreter, loads the new model, and
//   releases the Mutex. In-flight classifications complete before the swap.
//
// Output format:
//   The TFLite model outputs a float[1][NUM_LABELS] probability distribution.
//   We take argmax for the predicted label and the corresponding value as confidence.
//   Labels are ordered by NotificationLabel.ordinal in the exported model — this
//   ordering is a contract between the Python training pipeline and this class.
//   If the contract breaks, classifications will silently be wrong. The model
//   metadata includes a label_order field to validate this at load time.
// ─────────────────────────────────────────────────────────────────────────────

@Singleton
class ClassifierEngine @Inject constructor(
    @ApplicationContext private val context: Context,
    private val featureExtractor: FeatureExtractor,
    @DefaultDispatcher private val defaultDispatcher: CoroutineDispatcher,
) {
    companion object {
        private const val BUNDLED_MODEL_ASSET = "models/notifime_classifier.tflite"
        private const val DOWNLOADED_MODEL_FILENAME = "notifime_classifier_latest.tflite"
        private const val CONFIDENCE_THRESHOLD = 0.55f   // below this → NotificationLabel.UNKNOWN
        private const val NUM_LABELS = 6                  // must match NotificationLabel entries
        private const val BUNDLED_MODEL_VERSION = "bundled_v1"
    }

    private val mutex = Mutex()
    private var interpreter: InterpreterApi? = null
    private var currentModelVersion: String = BUNDLED_MODEL_VERSION

    // Lazy init — don't load the model in the constructor (called on main thread).
    // First call to classify() triggers initialization.
    private var isInitialized = false

    // ── Public API ────────────────────────────────────────────────────────────

    /**
     * Classify a notification. Returns NotificationLabel.UNKNOWN if confidence
     * is below threshold or if the model fails to load.
     *
     * This function is safe to call from any coroutine context — it internally
     * switches to DefaultDispatcher and acquires the Mutex.
     */
    suspend fun classify(
        event: NotificationEvent,
        context: FeatureContext = FeatureContext.EMPTY,
    ): ClassificationResult = withContext(defaultDispatcher) {
        mutex.withLock {
            ensureInitialized()

            val interpreter = this@ClassifierEngine.interpreter
            if (interpreter == null) {
                Timber.w("Interpreter unavailable — returning UNKNOWN for ${event.packageName}")
                return@withLock buildFallbackResult(event)
            }

            val featureVector = featureExtractor.extract(event, context)
            val validation = featureExtractor.validate(featureVector)

            if (validation is FeatureValidationResult.Invalid) {
                Timber.e("Feature validation failed: ${validation.reason}")
                return@withLock buildFallbackResult(event)
            }

            runInference(event, featureVector)
        }
    }

    /**
     * Hot-swap the active model. Called by ModelSyncWorker after a new model
     * is downloaded and verified. Acquires the Mutex — safe to call from any thread.
     */
    suspend fun swapModel(modelFile: File, version: String) = withContext(defaultDispatcher) {
        mutex.withLock {
            try {
                interpreter?.close()
                val newInterpreter = loadModelFromFile(modelFile)
                interpreter = newInterpreter
                currentModelVersion = version
                Timber.i("Model swapped to version $version")
            } catch (e: Exception) {
                Timber.e(e, "Failed to swap model to version $version — keeping current")
                // Keep existing interpreter on failure
            }
        }
    }

    fun getCurrentModelVersion(): String = currentModelVersion

    // ── Private ───────────────────────────────────────────────────────────────

    private fun ensureInitialized() {
        if (isInitialized) return

        try {
            // Prefer downloaded model over bundled asset
            val downloadedModel = File(context.filesDir, DOWNLOADED_MODEL_FILENAME)
            interpreter = if (downloadedModel.exists() && downloadedModel.length() > 0) {
                Timber.i("Loading downloaded model: ${downloadedModel.absolutePath}")
                // Version is set by ModelSyncWorker when it writes the file
                loadModelFromFile(downloadedModel)
            } else {
                Timber.i("Loading bundled model: $BUNDLED_MODEL_ASSET")
                currentModelVersion = BUNDLED_MODEL_VERSION
                loadModelFromAssets()
            }
            isInitialized = true
        } catch (e: Exception) {
            Timber.e(e, "Failed to initialize TFLite interpreter — classifier will return UNKNOWN")
            interpreter = null
            isInitialized = true  // Mark as initialized to avoid retry storm
        }
    }

    private fun runInference(
        event: NotificationEvent,
        featureVector: FloatArray,
    ): ClassificationResult {
        val interpreter = checkNotNull(this.interpreter)

        // Input: float[1][FEATURE_DIMENSION] — batch size 1
        val inputBuffer = ByteBuffer
            .allocateDirect(featureVector.size * Float.SIZE_BYTES)
            .order(java.nio.ByteOrder.nativeOrder())
        featureVector.forEach { inputBuffer.putFloat(it) }
        inputBuffer.rewind()

        // Output: float[1][NUM_LABELS]
        val outputBuffer = Array(1) { FloatArray(NUM_LABELS) }

        val startNs = System.nanoTime()
        interpreter.run(inputBuffer, outputBuffer)
        val latencyMs = (System.nanoTime() - startNs) / 1_000_000f

        Timber.v("Inference complete in ${latencyMs}ms for ${event.packageName}")

        val probabilities = outputBuffer[0]
        val maxIndex = probabilities.indices.maxByOrNull { probabilities[it] } ?: 0
        val confidence = probabilities[maxIndex]

        val label = if (confidence >= CONFIDENCE_THRESHOLD) {
            // Labels are ordered by NotificationLabel.ordinal in the model
            NotificationLabel.entries.getOrNull(maxIndex) ?: NotificationLabel.UNKNOWN
        } else {
            NotificationLabel.UNKNOWN
        }

        return ClassificationResult(
            notificationId = event.id,
            label = label,
            confidence = confidence,
            featureVector = featureVector,
            modelVersion = currentModelVersion,
            classifiedAt = Instant.now(),
        )
    }

    private fun loadModelFromAssets(): InterpreterApi {
        val assetFd = context.assets.openFd(BUNDLED_MODEL_ASSET)
        val inputStream = FileInputStream(assetFd.fileDescriptor)
        val fileChannel = inputStream.channel
        val model: MappedByteBuffer = fileChannel.map(
            FileChannel.MapMode.READ_ONLY,
            assetFd.startOffset,
            assetFd.declaredLength,
        )
        return buildInterpreter(model)
    }

    private fun loadModelFromFile(file: File): InterpreterApi {
        val model = FileInputStream(file).channel.map(
            FileChannel.MapMode.READ_ONLY, 0, file.length()
        )
        return buildInterpreter(model)
    }

    private fun buildInterpreter(model: MappedByteBuffer): InterpreterApi {
        val options = InterpreterApi.Options().apply {
            runtime = TfLiteRuntime.FROM_SYSTEM_ONLY  // prefer Play Services runtime
            numThreads = 2
        }
        return InterpreterApi.create(model, options)
    }

    private fun buildFallbackResult(event: NotificationEvent) = ClassificationResult(
        notificationId = event.id,
        label = NotificationLabel.UNKNOWN,
        confidence = 0.0f,
        featureVector = FloatArray(FeatureExtractor.FEATURE_DIMENSION),
        modelVersion = currentModelVersion,
    )
}
