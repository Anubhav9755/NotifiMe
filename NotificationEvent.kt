package com.notifime.core.common.model

import java.security.MessageDigest
import java.time.Instant

// ─────────────────────────────────────────────────────────────────────────────
// NotificationEvent
//
// Immutable domain model representing a single notification lifecycle event.
// This is the lingua franca of the entire system — the service layer produces
// it, the ML layer consumes it, and the data layer persists it.
//
// Privacy contract:
//   - title/body are NEVER stored in plaintext. titleHash is SHA-256(title + packageName).
//   - Only structural features of content are kept (bodyLength, hasAmount, etc.)
//   - This model is safe to sync to the cloud pipeline without PII exposure.
// ─────────────────────────────────────────────────────────────────────────────

data class NotificationEvent(
    val id: String,                          // UUID, generated at capture time
    val packageName: String,
    val appCategory: AppCategory,
    val importance: NotificationImportance,
    val titleHash: String,                   // SHA-256(title + packageName) — for dedup
    val bodyLength: Int,                     // character count, not content
    val hasActions: Boolean,                 // notification has inline reply / action buttons
    val hasLargeIcon: Boolean,
    val postedAt: Instant,
    val dismissedAt: Instant? = null,        // null until dismissed/removed
    val interactedAt: Instant? = null,       // null until user taps/replies
    val channel: NotificationChannel? = null,
    val groupKey: String? = null,            // for bundled notifications
    val isOngoing: Boolean = false,
    val isClearable: Boolean = true,
) {
    // Derived fields used by FeatureExtractor — computed, never stored
    val responseLatencyMs: Long?
        get() = interactedAt?.let { it.toEpochMilli() - postedAt.toEpochMilli() }

    val dwellTimeMs: Long?
        get() = dismissedAt?.let { it.toEpochMilli() - postedAt.toEpochMilli() }

    val wasIgnored: Boolean
        get() = dismissedAt != null && interactedAt == null

    val wasActedOn: Boolean
        get() = interactedAt != null

    companion object {
        fun hashTitle(title: String, packageName: String): String {
            val digest = MessageDigest.getInstance("SHA-256")
            val input = "$title:$packageName"
            return digest.digest(input.toByteArray(Charsets.UTF_8))
                .joinToString("") { "%02x".format(it) }
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Classification result — output of ClassifierEngine
// ─────────────────────────────────────────────────────────────────────────────

data class ClassificationResult(
    val notificationId: String,
    val label: NotificationLabel,
    val confidence: Float,               // [0.0, 1.0]
    val featureVector: FloatArray,       // stored for model feedback loop
    val modelVersion: String,
    val classifiedAt: Instant = Instant.now(),
) {
    // Equals/hashCode ignore FloatArray by default in data classes — override explicitly
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is ClassificationResult) return false
        return notificationId == other.notificationId &&
                label == other.label &&
                confidence == other.confidence &&
                featureVector.contentEquals(other.featureVector) &&
                modelVersion == other.modelVersion
    }

    override fun hashCode(): Int {
        var result = notificationId.hashCode()
        result = 31 * result + label.hashCode()
        result = 31 * result + confidence.hashCode()
        result = 31 * result + featureVector.contentHashCode()
        result = 31 * result + modelVersion.hashCode()
        return result
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Enumerations
// ─────────────────────────────────────────────────────────────────────────────

/**
 * ML output classes. Maps directly to inbox priority tiers in the UI.
 * Order is significant — higher ordinal = higher default priority.
 */
enum class NotificationLabel(val displayName: String, val priority: Int) {
    SYSTEM("System", 10),
    TRANSACTIONAL("Transaction", 9),    // OTP, payment confirmation, booking
    URGENT("Urgent", 8),                // direct messages, calls
    SOCIAL("Social", 5),                // likes, comments, follows
    PROMOTIONAL("Promo", 2),            // marketing, offers
    UNKNOWN("Unknown", 0);              // fallback — classifier below threshold

    val isHighPriority: Boolean get() = priority >= 8
    val shouldInterrupt: Boolean get() = priority >= 9
}

/**
 * Coarse app category — used as a categorical feature in the ML model.
 * Derived from Play Store category or a local packageName→category lookup table.
 */
enum class AppCategory(val featureIndex: Int) {
    MESSAGING(0),
    SOCIAL_MEDIA(1),
    EMAIL(2),
    FINANCE(3),
    PRODUCTIVITY(4),
    ENTERTAINMENT(5),
    NEWS(6),
    SHOPPING(7),
    HEALTH(8),
    SYSTEM(9),
    UNKNOWN(10);

    companion object {
        // Fast O(1) lookup — populated from assets/app_category_map.json at startup
        private val packageMap = mutableMapOf<String, AppCategory>()

        fun fromPackageName(packageName: String): AppCategory =
            packageMap[packageName] ?: inferFromPackageName(packageName)

        fun registerMapping(packageName: String, category: AppCategory) {
            packageMap[packageName] = category
        }

        private fun inferFromPackageName(packageName: String): AppCategory = when {
            packageName.containsAny("whatsapp", "telegram", "signal", "messenger") -> MESSAGING
            packageName.containsAny("instagram", "twitter", "facebook", "snapchat", "linkedin") -> SOCIAL_MEDIA
            packageName.containsAny("gmail", "outlook", "yahoo.mail", "proton") -> EMAIL
            packageName.containsAny("paytm", "phonepe", "gpay", "bank", "razorpay") -> FINANCE
            packageName.containsAny("youtube", "netflix", "spotify", "prime") -> ENTERTAINMENT
            packageName.containsAny("amazon", "flipkart", "meesho", "myntra") -> SHOPPING
            else -> UNKNOWN
        }

        private fun String.containsAny(vararg tokens: String) = tokens.any { this.contains(it, ignoreCase = true) }
    }
}

enum class NotificationImportance(val androidLevel: Int) {
    NONE(0),
    MIN(1),
    LOW(2),
    DEFAULT(3),
    HIGH(4),
    MAX(5);

    companion object {
        fun fromAndroidImportance(level: Int): NotificationImportance =
            entries.firstOrNull { it.androidLevel == level } ?: DEFAULT
    }
}

data class NotificationChannel(
    val id: String,
    val name: String,
    val importance: NotificationImportance,
)

// ─────────────────────────────────────────────────────────────────────────────
// UserInteraction — logged when user acts on or dismisses a notification.
// Used as the training label for the cloud ML pipeline.
// ─────────────────────────────────────────────────────────────────────────────

data class UserInteraction(
    val notificationId: String,
    val interactionType: InteractionType,
    val occurredAt: Instant,
    val userLabel: NotificationLabel? = null, // set when user manually corrects classification
)

enum class InteractionType {
    TAPPED,
    REPLIED_INLINE,
    DISMISSED_SWIPE,
    DISMISSED_ALL,
    SNOOZED,
    LABEL_CORRECTED,   // user explicitly said "this is not promotional"
    NO_ACTION,         // notification expired/auto-dismissed
}

// ─────────────────────────────────────────────────────────────────────────────
// FocusSchedule — stored in DataStore, drives DND logic
// ─────────────────────────────────────────────────────────────────────────────

data class FocusSchedule(
    val id: String,
    val name: String,
    val startHour: Int,          // 0–23
    val startMinute: Int,
    val endHour: Int,
    val endMinute: Int,
    val activeDays: Set<DayOfWeek>,
    val allowedLabels: Set<NotificationLabel>,    // labels that bypass DND
    val allowedPackages: Set<String>,              // apps that always get through
    val isEnabled: Boolean,
)

enum class DayOfWeek { MON, TUE, WED, THU, FRI, SAT, SUN }

// ─────────────────────────────────────────────────────────────────────────────
// Analytics domain models
// ─────────────────────────────────────────────────────────────────────────────

data class AppNotificationStats(
    val packageName: String,
    val appCategory: AppCategory,
    val totalCount: Int,
    val actedOnCount: Int,
    val dismissedCount: Int,
    val avgResponseLatencyMs: Long?,
    val labelBreakdown: Map<NotificationLabel, Int>,
    val peakHour: Int,    // hour-of-day (0–23) with highest notification volume
)

data class DailyDigest(
    val date: java.time.LocalDate,
    val totalNotifications: Int,
    val interruptedCount: Int,      // notifs that arrived outside focus mode
    val blockedCount: Int,          // notifs suppressed by focus mode
    val actedOnRate: Float,         // [0,1]
    val topApp: String?,
    val labelDistribution: Map<NotificationLabel, Int>,
)
